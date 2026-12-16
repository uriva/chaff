import { assert, assertEquals } from "@std/assert";
import { z } from "zod/v4";
import { runAgent } from "../mod.ts";
import { agentDeps } from "../test_helpers.ts";
import {
  estimatedMediaAttachmentTokens,
  estimateEventTokenUpperBound,
  estimateTokensLocal,
  type HistoryEvent,
  injectCallModel,
  maxRetainedParticipantMediaEvents,
  maxRetainedToolResultMediaEvents,
  omittedParticipantMediaNoticePrefix,
  omittedToolMediaNoticePrefix,
  ownUtteranceTurn,
  participantUtteranceTurn,
  projectHistoryToModelContext,
  tool,
  toolResultTurn,
  toolUseTurn,
  toolUseTurnWithMetadata,
} from "../src/agent.ts";
import { isMediaUrlAlreadyVisibleInHistory } from "../src/inspectMediaTool.ts";

const makeGcsImageAttachment = (name: string) => ({
  kind: "file" as const,
  mimeType: "image/jpeg",
  fileUri: `https://storage.googleapis.com/example-bucket/${name}.jpg`,
  caption: `/work/${name}.jpg`,
  renderInline: true,
});

Deno.test("projectHistoryToModelContext caps retained tool_result media attachments while keeping user media", async () => {
  const userAttachment = {
    kind: "file" as const,
    mimeType: "image/jpeg",
    fileUri: "https://storage.googleapis.com/example-bucket/user-photo.jpg",
    caption: "user-photo.jpg",
  };
  const imageNames = ["img1", "img2", "img3", "img4", "img5", "img6"];
  const rawHistory: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "compare these",
      attachments: [userAttachment],
    }),
    ...imageNames.flatMap((name, index) => [
      toolUseTurn({ id: `call-${index}`, name: "read_image", args: { name } }),
      toolResultTurn({
        toolCallId: `call-${index}`,
        result: `Image read successfully: /work/${name}.jpg`,
        attachments: [makeGcsImageAttachment(name)],
      }),
    ]),
  ];

  const projected = await projectHistoryToModelContext({
    rawHistory,
    timezoneIANA: "UTC",
  });

  const userEvent = projected.find((e) => e.type === "participant_utterance");
  assert(
    userEvent && userEvent.type === "participant_utterance" &&
      userEvent.attachments?.length === 1,
    "Participant media attachment must be preserved",
  );

  const toolResults = projected.filter(
    (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
      e.type === "tool_result",
  );
  const withAttachments = toolResults.filter((e) =>
    (e.attachments ?? []).length > 0
  );
  assertEquals(
    withAttachments.length,
    maxRetainedToolResultMediaEvents,
    `Expected at most ${maxRetainedToolResultMediaEvents} retained tool_result media events, got ${withAttachments.length}`,
  );
  assertEquals(
    withAttachments.map((e) => e.attachments?.[0]?.caption),
    ["/work/img4.jpg", "/work/img5.jpg", "/work/img6.jpg"],
  );
  const strippedResults = toolResults.slice(0, 3);
  for (const r of strippedResults) {
    assertEquals(r.attachments ?? [], []);
    assert(
      r.result.includes(omittedToolMediaNoticePrefix),
      `Expected omitted media placeholder in older tool_result, got: ${r.result}`,
    );
    assert(
      r.result.includes(`${maxRetainedToolResultMediaEvents}`) &&
        r.result.toLowerCase().includes("context"),
      `Expected omitted media placeholder to explain context-window retention cap (${maxRetainedToolResultMediaEvents}), got: ${r.result}`,
    );
  }
});

Deno.test("projectHistoryToModelContext drops superseded duplicate tool_result image with same caption", async () => {
  const rawHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "iterate preview" }),
    toolUseTurn({
      id: "call-1",
      name: "read_image",
      args: { path: "/work/preview.png" },
    }),
    toolResultTurn({
      toolCallId: "call-1",
      result: "Image read successfully: /work/preview.png",
      attachments: [{
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://storage.googleapis.com/example-bucket/preview-v1.png",
        caption: "/work/preview.png",
        renderInline: true,
      }],
    }),
    toolUseTurn({
      id: "call-2",
      name: "read_image",
      args: { path: "/work/preview.png" },
    }),
    toolResultTurn({
      toolCallId: "call-2",
      result: "Image read successfully: /work/preview.png",
      attachments: [{
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://storage.googleapis.com/example-bucket/preview-v2.png",
        caption: "/work/preview.png",
        renderInline: true,
      }],
    }),
  ];

  const projected = await projectHistoryToModelContext({
    rawHistory,
    timezoneIANA: "UTC",
  });
  const toolResults = projected.filter(
    (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
      e.type === "tool_result",
  );
  assertEquals(toolResults[0].attachments ?? [], []);
  assertEquals(toolResults[1].attachments?.length, 1);
  assertEquals(
    toolResults[1].attachments?.[0]?.kind === "file"
      ? toolResults[1].attachments[0].fileUri
      : undefined,
    "https://storage.googleapis.com/example-bucket/preview-v2.png",
  );
});

Deno.test("runAgent bounds accumulated tool_result images passed to callModel across iterations", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "inspect 5 images" }),
  ];
  const readImageTool = tool({
    name: "read_image",
    description: "Read image.",
    parameters: z.object({ name: z.string() }),
    handler: ({ name }) =>
      Promise.resolve({
        result: `Image read successfully: /work/${name}.jpg`,
        attachments: [makeGcsImageAttachment(name)],
      }),
  });
  const observedImageCounts: number[] = [];
  let iter = 0;

  await injectCallModel((events) => {
    iter++;
    const toolImages = events.filter((e) =>
      e.type === "tool_result" && (e.attachments ?? []).length > 0
    ).length;
    observedImageCounts.push(toolImages);
    if (iter <= 5) {
      return Promise.resolve([
        toolUseTurnWithMetadata(
          {
            id: `call-${iter}`,
            name: "read_image",
            args: { name: `shot${iter}` },
          },
          {
            type: "gemini",
            responseId: `resp-${iter}`,
            thoughtSignature: `sig-${iter}`,
          },
        ),
      ]);
    }
    return Promise.resolve([ownUtteranceTurn("All 5 images checked.")]);
  })(async () => {
    await agentDeps(history)(runAgent)({
      maxIterations: 10,
      tools: [readImageTool],
      prompt: "You are a helpful assistant.",
      timezoneIANA: "UTC",
    });
  })();

  assertEquals(observedImageCounts, [0, 1, 2, 3, 3, 3]);
});

Deno.test("isMediaUrlAlreadyVisibleInHistory allows re-inspecting a media URL once pruned from active window", async () => {
  const imageNames = ["a", "b", "c", "d", "e"];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "inspect all" }),
    ...imageNames.flatMap((name, index) => [
      toolUseTurn({ id: `call-${index}`, name: "read_image", args: { name } }),
      toolResultTurn({
        toolCallId: `call-${index}`,
        result: `Image read successfully: /work/${name}.jpg`,
        attachments: [makeGcsImageAttachment(name)],
      }),
    ]),
  ];

  assertEquals(
    await isMediaUrlAlreadyVisibleInHistory(
      history,
      "https://storage.googleapis.com/example-bucket/a.jpg",
    ),
    false,
    "Pruned older tool image must no longer be treated as visible",
  );
  assertEquals(
    await isMediaUrlAlreadyVisibleInHistory(
      history,
      "https://storage.googleapis.com/example-bucket/e.jpg",
    ),
    true,
    "Recent retained tool image must still be treated as visible",
  );
});

Deno.test("runAgent preserves all images in an unread parallel tool_result batch before pruning on later turns", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "inspect all 6 pages" }),
  ];
  const pages = ["page-1", "page-2", "page-3", "page-4", "page-5", "page-6"];
  const readImageTool = tool({
    name: "read_image",
    description: "Read image.",
    parameters: z.object({ name: z.string() }),
    handler: ({ name }) =>
      Promise.resolve({
        result: `Image read successfully: /work/${name}.png`,
        attachments: [makeGcsImageAttachment(name)],
      }),
  });
  const observedCaptionsPerIter: string[][] = [];
  let iter = 0;

  await injectCallModel((events) => {
    iter++;
    const visibleCaptions = events
      .filter((e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && (e.attachments ?? []).length > 0
      )
      .flatMap((e) => (e.attachments ?? []).map((a) => a.caption ?? ""));
    observedCaptionsPerIter.push(visibleCaptions);
    if (iter === 1) {
      return Promise.resolve(
        pages.map((name, idx) =>
          toolUseTurnWithMetadata(
            { id: `call-p-${idx}`, name: "read_image", args: { name } },
            {
              type: "gemini",
              responseId: "resp-parallel-batch",
              thoughtSignature: `sig-${idx}`,
            },
          )
        ),
      );
    }
    if (iter === 2) {
      return Promise.resolve([
        toolUseTurnWithMetadata(
          { id: "call-after", name: "read_image", args: { name: "page-7" } },
          {
            type: "gemini",
            responseId: "resp-after",
            thoughtSignature: "sig-after",
          },
        ),
      ]);
    }
    return Promise.resolve([ownUtteranceTurn("Inspected all pages.")]);
  })(async () => {
    await agentDeps(history)(runAgent)({
      maxIterations: 10,
      tools: [readImageTool],
      prompt: "You are a helpful assistant.",
      timezoneIANA: "UTC",
    });
  })();

  assertEquals(
    observedCaptionsPerIter[1],
    pages.map((p) => `/work/${p}.jpg`),
    "All 6 parallel read_image results must be visible to the model on the immediately following iteration",
  );
  assertEquals(
    observedCaptionsPerIter[2].length,
    maxRetainedToolResultMediaEvents,
    "After the parallel batch has been seen, older images should prune back to maxRetainedToolResultMediaEvents",
  );
});

Deno.test("projectHistoryToModelContext does not collapse distinct file paths that share identical content-hashed URI", async () => {
  const sharedUri =
    "https://storage.googleapis.com/example-bucket/shared-content-hash.png";
  const rawHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "compare page 1 and 2" }),
    toolUseTurn({
      id: "call-1",
      name: "read_image",
      args: { path: "/work/page-1.png" },
    }),
    toolUseTurn({
      id: "call-2",
      name: "read_image",
      args: { path: "/work/page-2.png" },
    }),
    toolResultTurn({
      toolCallId: "call-1",
      result: "Image read successfully: /work/page-1.png",
      attachments: [{
        kind: "file",
        mimeType: "image/png",
        fileUri: sharedUri,
        caption: "/work/page-1.png",
        renderInline: true,
      }],
    }),
    toolResultTurn({
      toolCallId: "call-2",
      result: "Image read successfully: /work/page-2.png",
      attachments: [{
        kind: "file",
        mimeType: "image/png",
        fileUri: sharedUri,
        caption: "/work/page-2.png",
        renderInline: true,
      }],
    }),
  ];

  const projected = await projectHistoryToModelContext({
    rawHistory,
    timezoneIANA: "UTC",
  });
  const withAttachments = projected.filter(
    (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
      e.type === "tool_result" && (e.attachments ?? []).length > 0,
  );
  assertEquals(
    withAttachments.map((e) => e.attachments?.[0]?.caption),
    ["/work/page-1.png", "/work/page-2.png"],
  );
});

Deno.test("projectHistoryToModelContext does not count non-rendered file attachments toward rendered image retention budget", async () => {
  const rawHistory: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "inspect images and generate files",
    }),
    toolUseTurn({
      id: "call-img-1",
      name: "read_image",
      args: { name: "chart1" },
    }),
    toolResultTurn({
      toolCallId: "call-img-1",
      result: "Image read successfully: /work/chart1.jpg",
      attachments: [makeGcsImageAttachment("chart1")],
    }),
    toolUseTurn({
      id: "call-img-2",
      name: "read_image",
      args: { name: "chart2" },
    }),
    toolResultTurn({
      toolCallId: "call-img-2",
      result: "Image read successfully: /work/chart2.jpg",
      attachments: [makeGcsImageAttachment("chart2")],
    }),
    ...[1, 2, 3, 4].flatMap((n) => [
      toolUseTurn({ id: `call-file-${n}`, name: "export_asset", args: { n } }),
      toolResultTurn({
        toolCallId: `call-file-${n}`,
        result: `Exported asset ${n}`,
        attachments: [{
          kind: "file" as const,
          mimeType: "image/png",
          fileUri:
            `https://storage.googleapis.com/example-bucket/asset-${n}.png`,
          caption: `/work/asset-${n}.png`,
          renderInline: false,
        }],
      }),
    ]),
  ];

  const projected = await projectHistoryToModelContext({
    rawHistory,
    timezoneIANA: "UTC",
  });

  const img1 = projected.find(
    (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
      e.type === "tool_result" && e.toolCallId === "call-img-1",
  );
  const img2 = projected.find(
    (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
      e.type === "tool_result" && e.toolCallId === "call-img-2",
  );
  assertEquals(
    img1?.attachments?.length,
    1,
    "Rendered image 1 must not be evicted by subsequent renderInline: false file attachments",
  );
  assertEquals(
    img2?.attachments?.length,
    1,
    "Rendered image 2 must not be evicted by subsequent renderInline: false file attachments",
  );
});

Deno.test("isMediaUrlAlreadyVisibleInHistory allows re-inspecting an image from a compacted settled session", async () => {
  const oldSessionStart = Date.parse("2026-06-01T10:00:00Z");
  const newSessionStart = oldSessionStart + 2 * 60 * 60 * 1000;
  const oldImageUrl =
    "https://storage.googleapis.com/example-bucket/settled-photo.jpg";
  const activeImageUrl =
    "https://storage.googleapis.com/example-bucket/active-photo.jpg";
  const filler = "historical session transcript detail ".repeat(400);

  const history: HistoryEvent[] = [
    {
      id: "old-u1",
      type: "participant_utterance",
      isOwn: false,
      name: "user",
      text: `Please review this older image. ${filler}`,
      timestamp: oldSessionStart,
      attachments: [{
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: oldImageUrl,
        caption: "settled-photo.jpg",
      }],
    },
    {
      id: "old-a1",
      type: "own_utterance",
      isOwn: true,
      text: `Reviewed the older image in detail. ${filler}`,
      timestamp: oldSessionStart + 60_000,
    },
    {
      id: "old-u2",
      type: "participant_utterance",
      isOwn: false,
      name: "user",
      text: `Follow-up notes from the earlier session. ${filler}`,
      timestamp: oldSessionStart + 120_000,
    },
    {
      id: "old-a2",
      type: "own_utterance",
      isOwn: true,
      text: `Noted all earlier session follow-ups. ${filler}`,
      timestamp: oldSessionStart + 180_000,
    },
    {
      id: "new-u1",
      type: "participant_utterance",
      isOwn: false,
      name: "user",
      text: "Now inspect the older photo again and compare with this new one.",
      timestamp: newSessionStart,
      attachments: [{
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: activeImageUrl,
        caption: "active-photo.jpg",
      }],
    },
  ];

  assertEquals(
    await isMediaUrlAlreadyVisibleInHistory(history, oldImageUrl),
    false,
    "Image from a settled session exceeding settledTokenThreshold must not be treated as already visible",
  );
  assertEquals(
    await isMediaUrlAlreadyVisibleInHistory(history, activeImageUrl),
    true,
    "Image from the current active session must still be treated as already visible",
  );
});

Deno.test("projectHistoryToModelContext prunes older read participant media and updates inspect visibility", async () => {
  const imageNames = ["u1", "u2", "u3", "u4", "u5", "u6"];
  const rawHistory: HistoryEvent[] = [
    ...imageNames.flatMap((name) => [
      participantUtteranceTurn({
        name: "user",
        text: `Here is photo ${name}`,
        attachments: [{
          kind: "file",
          mimeType: "image/jpeg",
          fileUri: `https://storage.googleapis.com/example-bucket/${name}.jpg`,
          caption: `${name}.jpg`,
        }],
      }),
      ownUtteranceTurn(`Received ${name}.`),
    ]),
    participantUtteranceTurn({ name: "user", text: "Thanks, quick question" }),
  ];

  const projected = await projectHistoryToModelContext({
    rawHistory,
    timezoneIANA: "UTC",
  });

  const userTurns = projected.filter(
    (e): e is Extract<HistoryEvent, { type: "participant_utterance" }> =>
      e.type === "participant_utterance",
  );
  const withAttachments = userTurns.filter((e) =>
    (e.attachments ?? []).length > 0
  );
  assertEquals(
    withAttachments.length,
    maxRetainedParticipantMediaEvents,
    `Expected at most ${maxRetainedParticipantMediaEvents} retained earlier participant media events`,
  );
  assertEquals(
    withAttachments.map((e) => e.attachments?.[0]?.caption),
    ["u4.jpg", "u5.jpg", "u6.jpg"],
  );

  for (const name of ["u1", "u2", "u3"]) {
    const turn = userTurns.find((e) => e.text.includes(`photo ${name}`));
    assert(turn, `Missing turn for ${name}`);
    assertEquals(turn.attachments ?? [], []);
    assert(
      turn.text.includes(omittedParticipantMediaNoticePrefix),
      `Expected omitted participant media notice on ${name}, got: ${turn.text}`,
    );
    assert(
      turn.text.includes(
        `https://storage.googleapis.com/example-bucket/${name}.jpg`,
      ),
      `Expected omitted notice to retain URL for ${name}, got: ${turn.text}`,
    );
    assertEquals(
      await isMediaUrlAlreadyVisibleInHistory(
        rawHistory,
        `https://storage.googleapis.com/example-bucket/${name}.jpg`,
      ),
      false,
      `Pruned earlier user media ${name} must not report as already visible`,
    );
  }
  for (const name of ["u4", "u5", "u6"]) {
    assertEquals(
      await isMediaUrlAlreadyVisibleInHistory(
        rawHistory,
        `https://storage.googleapis.com/example-bucket/${name}.jpg`,
      ),
      true,
      `Retained earlier user media ${name} must still report as already visible`,
    );
  }
});

Deno.test("projectHistoryToModelContext keeps full unread trailing participant media burst while pruning older read turns", async () => {
  const earlierNames = ["old1", "old2", "old3", "old4"];
  const burstNames = ["new1", "new2", "new3", "new4", "new5"];
  const rawHistory: HistoryEvent[] = [
    ...earlierNames.map((name) =>
      participantUtteranceTurn({
        name: "user",
        text: `Earlier ${name}`,
        attachments: [{
          kind: "file",
          mimeType: "image/jpeg",
          fileUri: `https://storage.googleapis.com/example-bucket/${name}.jpg`,
          caption: `${name}.jpg`,
        }],
      })
    ),
    ownUtteranceTurn("Reviewed earlier photos."),
    ...burstNames.map((name) =>
      participantUtteranceTurn({
        name: "user",
        text: `Burst ${name}`,
        attachments: [{
          kind: "file",
          mimeType: "image/jpeg",
          fileUri: `https://storage.googleapis.com/example-bucket/${name}.jpg`,
          caption: `${name}.jpg`,
        }],
      })
    ),
  ];

  const projected = await projectHistoryToModelContext({
    rawHistory,
    timezoneIANA: "UTC",
  });

  const retainedCaptions = projected
    .filter(
      (e): e is Extract<HistoryEvent, { type: "participant_utterance" }> =>
        e.type === "participant_utterance" && (e.attachments ?? []).length > 0,
    )
    .map((e) => e.attachments?.[0]?.caption);

  assertEquals(retainedCaptions, [
    "new1.jpg",
    "new2.jpg",
    "new3.jpg",
    "new4.jpg",
    "new5.jpg",
  ]);
  for (const name of earlierNames) {
    const oldTurn = projected.find(
      (e): e is Extract<HistoryEvent, { type: "participant_utterance" }> =>
        e.type === "participant_utterance" &&
        e.text.includes(`Earlier ${name}`),
    );
    assert(oldTurn, `Missing turn for ${name}`);
    assertEquals(oldTurn.attachments ?? [], []);
    assert(oldTurn.text.includes(omittedParticipantMediaNoticePrefix));
  }
});

Deno.test("projectHistoryToModelContext deduplicates repeated earlier user media attachments", async () => {
  const repeatedUrl =
    "https://storage.googleapis.com/example-bucket/repeated.jpg";
  const rawHistory: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "First copy",
      attachments: [{
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: repeatedUrl,
        caption: "same-photo.jpg",
      }],
    }),
    participantUtteranceTurn({
      name: "user",
      text: "Second copy",
      attachments: [{
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: repeatedUrl,
        caption: "same-photo.jpg",
      }],
    }),
    ownUtteranceTurn("Got both copies."),
    participantUtteranceTurn({ name: "user", text: "Follow up" }),
  ];

  const projected = await projectHistoryToModelContext({
    rawHistory,
    timezoneIANA: "UTC",
  });

  const userTurns = projected.filter(
    (e): e is Extract<HistoryEvent, { type: "participant_utterance" }> =>
      e.type === "participant_utterance",
  );
  assertEquals(userTurns[0].attachments ?? [], []);
  assert(userTurns[0].text.includes(omittedParticipantMediaNoticePrefix));
  assertEquals(userTurns[1].attachments?.length, 1);
});

Deno.test("estimateTokensLocal and estimateEventTokenUpperBound account for multimodal attachments consistently", () => {
  const textOnly = participantUtteranceTurn({
    name: "user",
    text: "Check attached file",
  });
  const withTwoImages = participantUtteranceTurn({
    name: "user",
    text: "Check attached file",
    attachments: [
      {
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: "https://storage.googleapis.com/example-bucket/a.jpg",
      },
      {
        kind: "file",
        mimeType: "image/png",
        fileUri: "https://storage.googleapis.com/example-bucket/b.png",
      },
    ],
  });
  const nonRenderedToolResult = toolResultTurn({
    toolCallId: "call-non-rendered",
    result: "Generated artifact",
    attachments: [{
      kind: "file",
      mimeType: "image/png",
      fileUri: "https://storage.googleapis.com/example-bucket/out.png",
      renderInline: false,
    }],
  });
  const plainToolResult = toolResultTurn({
    toolCallId: "call-non-rendered",
    result: "Generated artifact",
  });

  const deltaLocal = estimateTokensLocal(withTwoImages) -
    estimateTokensLocal(textOnly);
  assert(
    deltaLocal >= 2 * estimatedMediaAttachmentTokens,
    `Expected multimodal attachment token delta >= ${
      2 * estimatedMediaAttachmentTokens
    }, got ${deltaLocal}`,
  );
  assert(
    estimateEventTokenUpperBound(withTwoImages) >=
      estimateTokensLocal(withTwoImages),
    "Upper bound must remain >= local token estimate for multimodal events",
  );
  assertEquals(
    estimateTokensLocal(nonRenderedToolResult) -
        estimateTokensLocal(plainToolResult) < estimatedMediaAttachmentTokens,
    true,
    "Non-rendered tool_result attachments must not add multimodal image token overhead",
  );
});
