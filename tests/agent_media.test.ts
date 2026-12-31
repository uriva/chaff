import { assert, assertEquals } from "@std/assert";
import { type Content, type Part, ThinkingLevel } from "@google/genai";
import { pipe } from "gamla";
import { z } from "zod/v4";
import { injectAllowLoopbackMediaFetch } from "../mod.ts";
import {
  type HistoryEvent,
  participantUtteranceTurn,
  toolResultTurn,
  toolUseTurn,
} from "../src/agent.ts";
import { buildReq } from "../src/geminiAgent.ts";
import {
  agentDeps,
  b64,
  recognizedTheDog,
  runForAllProviders,
} from "../test_helpers.ts";

runForAllProviders(
  "tool inline attachment is forwarded to model",
  async (runAgentWithProvider) => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text:
          "Please call returnRawImageForVisualChoiceTest and describe the attached animal directly.",
      }),
    ];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 3,
      tools: [{
        name: "returnRawImageForVisualChoiceTest",
        description: "Returns raw image bytes as an inline attachment",
        parameters: z.object({}),
        handler: () =>
          Promise.resolve({
            result: "Raw image attached.",
            attachments: [{
              kind: "inline" as const,
              mimeType: "image/jpeg",
              dataBase64: b64,
            }],
          }),
      }],
      prompt:
        "You can see raw images returned by tools. Do not call inspect_media_url for inline media; describe the attached image directly.",
      timezoneIANA: "UTC",
    });
    assert(
      mockHistory.some(recognizedTheDog),
      `AI did not describe the raw tool image as a dog. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
  3,
  true,
  false,
);

runForAllProviders(
  "user attachments are forwarded to model",
  async (runAgentWithProvider) => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Please describe the attached image.",
        attachments: [
          { kind: "inline", mimeType: "image/jpeg", dataBase64: b64 },
        ],
      }),
    ];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 3,
      tools: [],
      prompt: "You can see images attached by the user.",
      timezoneIANA: "UTC",
    });
    assert(
      mockHistory.some(recognizedTheDog),
      `AI did not describe the image as a dog. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
  3,
  false,
  false,
);

runForAllProviders(
  "attachment captions are included in model input",
  async (runAgentWithProvider) => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "What do you see?",
        attachments: [{
          kind: "inline",
          mimeType: "image/jpeg",
          dataBase64: b64,
          caption: "This is my beloved golden retriever named Buddy",
        }],
      }),
    ];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 3,
      tools: [],
      prompt:
        "You can see images and their captions. Always mention the caption information in your response.",
      timezoneIANA: "UTC",
    });
    assert(
      mockHistory.some((e) =>
        e.type === "own_utterance" &&
        (e.text.toLowerCase().includes("buddy") ||
          recognizedTheDog(e))
      ),
      `AI did not mention the caption information. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
  3,
  false,
  false,
);

runForAllProviders(
  "user file attachment with external url is uploaded to gemini",
  async (runAgentWithProvider) => {
    const ac = new AbortController();
    const server = Deno.serve({ port: 0, signal: ac.signal }, async (req) => {
      const url = new URL(req.url);
      if (url.pathname === "/dog.jpg") {
        const data = await Deno.readFile("./dog.jpg");
        return new Response(data, {
          headers: { "content-type": "image/jpeg" },
        });
      }
      return new Response("Not found", { status: 404 });
    });
    const addr = server.addr as Deno.NetAddr;
    const imageUrl = `http://localhost:${addr.port}/dog.jpg`;

    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Please describe the attached image.",
        attachments: [
          { kind: "file", mimeType: "image/jpeg", fileUri: imageUrl },
        ],
      }),
    ];

    await pipe(
      agentDeps(mockHistory),
      injectAllowLoopbackMediaFetch(() => true),
    )(runAgentWithProvider)({
      maxIterations: 3,
      tools: [],
      prompt: "You can see images attached by the user.",
      timezoneIANA: "UTC",
    });

    ac.abort();
    try {
      await server.finished;
    } catch {
      // expected on abort
    }

    assert(
      mockHistory.some(recognizedTheDog),
      `AI did not describe the image as a dog. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
  3,
  true,
  false,
);

const nonBufferingFetch =
  (targetUrl: string, baseFetch: typeof fetch): typeof fetch =>
  async (input, init) => {
    const res = await baseFetch(input, init);
    const urlStr = typeof input === "string"
      ? input
      : input instanceof Request
      ? input.url
      : input.toString();
    if (urlStr === targetUrl) {
      res.blob = () =>
        Promise.reject(
          new Error("Must stream response body without buffering via blob()"),
        );
      res.arrayBuffer = () =>
        Promise.reject(
          new Error(
            "Must stream response body without buffering via arrayBuffer()",
          ),
        );
    }
    return res;
  };

runForAllProviders(
  "user file attachment url is streamed to gemini without buffering blob or arrayBuffer in memory",
  async (runAgentWithProvider) => {
    const ac = new AbortController();
    const server = Deno.serve({ port: 0, signal: ac.signal }, async (req) => {
      const url = new URL(req.url);
      if (url.pathname === "/dog-stream-only.jpg") {
        const data = await Deno.readFile("./dog.jpg");
        return new Response(data, {
          headers: { "content-type": "image/jpeg" },
        });
      }
      return new Response("Not found", { status: 404 });
    });
    const port = "port" in server.addr ? server.addr.port : 0;
    const imageUrl = `http://localhost:${port}/dog-stream-only.jpg`;

    const originalFetch = globalThis.fetch;
    globalThis.fetch = nonBufferingFetch(imageUrl, originalFetch);

    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Please describe the attached image.",
        attachments: [
          { kind: "file", mimeType: "image/jpeg", fileUri: imageUrl },
        ],
      }),
    ];

    await pipe(
      agentDeps(mockHistory),
      injectAllowLoopbackMediaFetch(() => true),
    )(runAgentWithProvider)({
      maxIterations: 3,
      tools: [],
      prompt: "You can see images attached by the user.",
      timezoneIANA: "UTC",
    }).finally(() => {
      globalThis.fetch = originalFetch;
      ac.abort();
    });
    await server.finished.catch(() => {});

    assert(
      mockHistory.some(recognizedTheDog),
      `AI did not describe the streamed image as a dog. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
  3,
  true,
  false,
);

runForAllProviders(
  "tool file attachment url is inspected only by explicit tool call",
  async (runAgentWithProvider) => {
    const ac = new AbortController();
    const server = Deno.serve({ port: 0, signal: ac.signal }, async (req) => {
      const url = new URL(req.url);
      if (url.pathname === "/photo-a.jpg") {
        const data = await Deno.readFile("./dog.jpg");
        return new Response(data, {
          headers: { "content-type": "image/jpeg" },
        });
      }
      return new Response("Not found", { status: 404 });
    });
    const addr = server.addr as Deno.NetAddr;
    const imageUrl = `http://localhost:${addr.port}/photo-a.jpg`;

    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text:
          "Please call returnMediaUrl and inspect the returned URL before describing the image.",
      }),
    ];

    await pipe(
      agentDeps(mockHistory),
      injectAllowLoopbackMediaFetch(() => true),
    )(runAgentWithProvider)({
      maxIterations: 5,
      tools: [{
        name: "returnMediaUrl",
        description: "Returns an image URL as a file attachment",
        parameters: z.object({}),
        handler: () =>
          Promise.resolve({
            result: `Download URL: ${imageUrl}`,
            attachments: [{
              kind: "file" as const,
              mimeType: "image/jpeg",
              fileUri: imageUrl,
              caption: "photo",
            }],
          }),
      }],
      prompt:
        "When a tool returns a media URL, call inspect_media_url to look at it before answering.",
      timezoneIANA: "UTC",
    });

    ac.abort();
    try {
      await server.finished;
    } catch {
      // expected on abort
    }

    assert(
      mockHistory.some((event) =>
        event.type === "tool_call" && event.name === "inspect_media_url"
      ),
      `AI did not explicitly inspect the media URL. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
    assert(
      mockHistory.some(recognizedTheDog),
      `AI did not describe the inspected image as a dog. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
  3,
  true,
  false,
);

Deno.test("tool_result attachments are rendered as media parts in the gemini request", () => {
  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "go" }),
    toolUseTurn({ id: "call-1", name: "some_tool", args: {} }),
    toolResultTurn({
      result: "Done.",
      toolCallId: "call-1",
      attachments: [
        { kind: "inline", mimeType: "video/mp4", dataBase64: "QUFB" },
        {
          kind: "file",
          mimeType: "image/jpeg",
          fileUri: "https://generativelanguage.googleapis.com/v1beta/files/abc",
        },
        {
          kind: "file",
          mimeType: "image/png",
          fileUri: "https://example.com/external.png",
          caption: "screenshot",
        },
      ],
    }),
  ];
  const req = buildReq(ThinkingLevel.HIGH, "p", [], "UTC", undefined)(
    // deno-lint-ignore no-explicit-any
    events as any[],
  );
  const contents = req.contents as unknown as Content[];
  const parts = (contents[2].parts ?? []) as Part[];
  const responseText = JSON.stringify(
    parts.find((p) => "functionResponse" in p),
  );
  const mediaParts = parts.filter((p) => "inlineData" in p || "fileData" in p);
  assertEquals(mediaParts.length, 2);
  assert(
    mediaParts.some((p) =>
      "inlineData" in p && p.inlineData?.mimeType === "video/mp4"
    ),
  );
  assert(
    mediaParts.some((p) =>
      "fileData" in p &&
      p.fileData?.fileUri ===
        "https://generativelanguage.googleapis.com/v1beta/files/abc"
    ),
  );
  assert(responseText.includes("inspect_media_url"));
  assert(responseText.includes("screenshot"));
});

Deno.test("inspect_media_url tool_result with GCS fileUri renders as fileData without looping", () => {
  const gcsUri = "https://storage.googleapis.com/example-bucket/inspected.jpg";
  const uninspectedGcsUri =
    "https://storage.googleapis.com/example-bucket/other.jpg";
  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "go" }),
    toolUseTurn({ id: "call-other", name: "other_tool", args: {} }),
    toolResultTurn({
      result: "Returned link.",
      toolCallId: "call-other",
      attachments: [{
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: uninspectedGcsUri,
      }],
    }),
    toolUseTurn({
      id: "call-inspect",
      name: "inspect_media_url",
      args: { url: gcsUri },
    }),
    toolResultTurn({
      result: `Fetched media from ${gcsUri} (image/jpeg).`,
      toolCallId: "call-inspect",
      attachments: [{
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: gcsUri,
      }],
    }),
  ];
  const req = buildReq(ThinkingLevel.HIGH, "p", [], "UTC", undefined)(
    // deno-lint-ignore no-explicit-any
    events as any[],
  );
  const contents = req.contents as unknown as Content[];
  const otherParts = (contents[2].parts ?? []) as Part[];
  const otherMedia = otherParts.filter((p) => "fileData" in p);
  const otherText = JSON.stringify(
    otherParts.find((p) => "functionResponse" in p),
  );
  assertEquals(otherMedia.length, 0);
  assert(otherText.includes("inspect_media_url"));

  const inspectParts = (contents[4].parts ?? []) as Part[];
  const inspectMedia = inspectParts.filter((p) => "fileData" in p);
  const inspectText = JSON.stringify(
    inspectParts.find((p) => "functionResponse" in p),
  );
  assertEquals(inspectMedia.length, 1);
  assert(
    inspectMedia.some((p) => "fileData" in p && p.fileData?.fileUri === gcsUri),
  );
  assert(!inspectText.includes("call inspect_media_url"));
});

import { normalizeMimeType } from "../src/gemini.ts";

Deno.test("normalizeMimeType maps TypeScript and code files to text/plain", () => {
  assertEquals(
    normalizeMimeType("video/vnd.dlna.mpeg-tts", "file.ts"),
    "text/plain",
  );
  assertEquals(
    normalizeMimeType("application/octet-stream", "App.tsx"),
    "text/plain",
  );
  assertEquals(
    normalizeMimeType("application/octet-stream", "index.ts"),
    "text/plain",
  );
  assertEquals(
    normalizeMimeType("application/octet-stream", "data.json"),
    "text/plain",
  );
  assertEquals(normalizeMimeType("image/jpeg", "dog.jpg"), "image/jpeg");
  assertEquals(
    normalizeMimeType(
      "text/vnd.google.email-reaction+json",
      "https://storage.googleapis.com/bucket/abc-attachment?X-Goog-Signature=123",
    ),
    "text/plain",
  );
  assertEquals(
    normalizeMimeType("text/calendar; charset=utf-8"),
    "text/plain",
  );
  assertEquals(
    normalizeMimeType("text/plain; charset=utf-8"),
    "text/plain",
  );
  assertEquals(normalizeMimeType("text/csv"), "text/csv");
  assertEquals(
    normalizeMimeType(
      "application/octet-stream",
      "https://storage.googleapis.com/bucket/data.json?X-Goog-Signature=123",
    ),
    "text/plain",
  );
});
