import { assert, assertEquals } from "@std/assert";
import { z } from "zod/v4";
import { runAgent } from "../mod.ts";
import { agentDeps } from "../test_helpers.ts";
import {
  type HistoryEvent,
  injectCallModel,
  maxRetainedToolResultMediaEvents,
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

Deno.test("isMediaUrlAlreadyVisibleInHistory allows re-inspecting a media URL once pruned from active window", () => {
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
    isMediaUrlAlreadyVisibleInHistory(
      history,
      "https://storage.googleapis.com/example-bucket/a.jpg",
    ),
    false,
    "Pruned older tool image must no longer be treated as visible",
  );
  assertEquals(
    isMediaUrlAlreadyVisibleInHistory(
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
