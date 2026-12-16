import { assert, assertEquals } from "@std/assert";
import type { Injector } from "@uri/inject";
import { pipe } from "gamla";
import {
  genJson,
  type HistoryEvent,
  injectAccessHistory,
  injectCacher,
  injectMetadataStore,
  injectMetaModel,
  injectMetaToken,
  injectOutputEvent,
  injectTokenUsage,
  metaModelVersion,
  noResponseTag,
  ownThoughtTurn,
  ownThoughtTurnWithMetadata,
  ownUtteranceTurn,
  ownUtteranceTurnWithMetadata,
  participantUtteranceTurn,
  runAgent,
  ThinkingLevel,
  type TokenUsage,
  tool,
  toolResultTurn,
  toolUseTurn,
  toolUseTurnWithMetadata,
  z,
} from "../mod.ts";
import {
  buildMetaReq,
  maxMetaCallIdLength,
  maxMetaImagesPerRequest,
  metaAgentCaller,
  type MetaMetadata,
  normalizeMetaCallId,
  thinkingLevelToMetaEffort,
} from "../src/metaAgent.ts";
import {
  injectMetaResponse,
  injectMetaResponseStream,
  type MetaResponseObject,
  type MetaResponseRequest,
  type MetaStreamEvent,
} from "../src/metaJson.ts";
import { encodeBase64 } from "../src/runtime.ts";

const noopMetadataStore = () => ({
  get: () => Promise.resolve(null),
  set: () => Promise.resolve(),
  mget: () => Promise.resolve([]),
});

const memoryCacher =
  (store: Record<string, unknown>) => (_cacheId: string): Injector =>
    ((f: (...args: unknown[]) => Promise<unknown>) =>
    async (...args: unknown[]) => {
      const key = JSON.stringify(args);
      if (key in store) return store[key];
      const result = await f(...args);
      store[key] = result;
      return result;
    }) as Injector;

const createAsyncStream = async function* (
  events: MetaStreamEvent[],
): AsyncIterable<MetaStreamEvent> {
  for (const event of events) {
    yield event;
  }
};

Deno.test("buildMetaReq defaults to muse-ember-1.1, stateless encrypted replay, and maps ThinkingLevel", async () => {
  const events = [participantUtteranceTurn({ name: "Alice", text: "Hi" })];
  const weatherTool = tool({
    name: "get_weather",
    description: "Get weather",
    parameters: z.object({ city: z.string() }),
    handler: () => Promise.resolve("Sunny"),
  });

  const defaultReq = await buildMetaReq(
    "You are helpful.",
    [weatherTool],
    undefined,
    "UTC",
    undefined,
  )(events);

  assertEquals(defaultReq.model, metaModelVersion);
  assertEquals(defaultReq.store, false);
  assertEquals(defaultReq.include, ["reasoning.encrypted_content"]);
  assertEquals(defaultReq.prompt_cache_retention, "24h");
  assertEquals(defaultReq.reasoning, { summary: "auto" });
  assertEquals(defaultReq.tools?.length, 1);
  assertEquals(defaultReq.tools?.[0].type, "function");
  assertEquals(defaultReq.tools?.[0].name, "get_weather");
  assert(!("tool_choice" in defaultReq));

  assertEquals(thinkingLevelToMetaEffort(ThinkingLevel.MINIMAL), "minimal");
  assertEquals(thinkingLevelToMetaEffort(ThinkingLevel.LOW), "low");
  assertEquals(thinkingLevelToMetaEffort(ThinkingLevel.MEDIUM), "medium");
  assertEquals(thinkingLevelToMetaEffort(ThinkingLevel.HIGH), "high");
  assertEquals(thinkingLevelToMetaEffort(undefined), undefined);

  const lowReq = await buildMetaReq(
    "You are helpful.",
    [weatherTool],
    undefined,
    "UTC",
    4000,
    undefined,
    true,
    ThinkingLevel.LOW,
  )(events);

  assertEquals(lowReq.reasoning, { summary: "auto", effort: "low" });
  assertEquals(lowReq.max_output_tokens, 4000);
  assertEquals(lowReq.tools, undefined);
  assert(!("tool_choice" in lowReq));
});

Deno.test("buildMetaReq replays encrypted reasoning once per response, tags commentary, and pairs tool calls", async () => {
  const longCallId = `call_${"x".repeat(80)}`;
  const normalizedLongId = normalizeMetaCallId(longCallId);
  assert(normalizedLongId.length <= maxMetaCallIdLength);

  const reasoningItem = {
    type: "reasoning" as const,
    id: "rs_turn_1",
    summary: [{ type: "summary_text" as const, text: "Need to check tools" }],
    encrypted_content: "enc_blob_1",
  };
  const meta1: MetaMetadata = {
    type: "meta",
    responseId: "resp_1",
    reasoningItems: [reasoningItem],
    phase: "commentary",
  };
  const meta1Tool: MetaMetadata = {
    type: "meta",
    responseId: "resp_1",
    reasoningItems: [reasoningItem],
  };

  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "Check two things" }),
    // Model-generated thought event should not be replayed as a user message
    ownThoughtTurnWithMetadata("Need to check tools", {
      type: "meta",
      responseId: "resp_1",
    }),
    ownUtteranceTurnWithMetadata("Checking now.", meta1),
    toolUseTurnWithMetadata({
      id: longCallId,
      name: "tool_a",
      args: { q: 1 },
    }, meta1Tool),
    toolUseTurnWithMetadata({
      id: "call_b",
      name: "tool_b",
      args: { q: 2 },
    }, meta1Tool),
    // Orphaned tool result should be dropped
    toolResultTurn({ toolCallId: "orphan_id", result: "should be dropped" }),
    // Out-of-order result for tool_b, and missing result for tool_a (pending)
    toolResultTurn({
      toolCallId: "call_b",
      result: "result_b",
      attachments: [
        { kind: "inline", mimeType: "image/png", dataBase64: "iVBORw0=" },
      ],
    }),
    // Assistant text from another provider before a tool call must auto-tag commentary
    ownUtteranceTurn("Unlabeled preamble before tool call"),
    toolUseTurn({ id: "call_c", name: "tool_c", args: {} }),
    toolResultTurn({ toolCallId: "call_c", result: "result_c" }),
  ];

  const req = await buildMetaReq(
    "System",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const types = req.input.map((item) =>
    item.type === "message" ? `${item.type}:${item.role}` : item.type
  );
  assertEquals(types, [
    "message:user",
    "reasoning",
    "message:assistant",
    "function_call",
    "function_call",
    "function_call_output",
    "function_call_output",
    "message:user",
    "message:assistant",
    "function_call",
    "function_call_output",
  ]);

  // Reasoning emitted exactly once with encrypted_content
  const reasoningItems = req.input.filter((i) => i.type === "reasoning");
  assertEquals(reasoningItems.length, 1);
  assertEquals(reasoningItems[0].encrypted_content, "enc_blob_1");

  // Both pre-tool assistant messages have phase: "commentary"
  const assistantMessages = req.input.filter(
    (i) => i.type === "message" && i.role === "assistant",
  );
  assertEquals(assistantMessages.length, 2);
  assertEquals(assistantMessages[0].phase, "commentary");
  assertEquals(assistantMessages[1].phase, "commentary");

  // Pending output placeholder + matched output with normalized call_id
  const outputs = req.input.filter((i) => i.type === "function_call_output");
  assertEquals(outputs.length, 3);
  assertEquals(outputs[0].call_id, normalizedLongId);
  assert(outputs[0].output.includes("Tool result pending"));
  assertEquals(outputs[1].call_id, "call_b");
  assert(outputs[1].output.includes("result_b"));

  // Tool result image forwarded as a user message immediately after tool outputs
  const mediaUserMsg = req.input[7];
  assertEquals(mediaUserMsg.type, "message");
  if (mediaUserMsg.type === "message" && mediaUserMsg.role === "user") {
    assert(mediaUserMsg.content.some((p) => p.type === "input_image"));
  }
});

Deno.test("buildMetaReq encodes image, video, audio (mp3/wav), PDF, text attachments and caps at 50 images", async () => {
  const sampleTextB64 = encodeBase64("hello file text");
  const events: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "Alice",
      text: "Analyze all of these",
      attachments: [
        { kind: "inline", mimeType: "image/jpeg", dataBase64: "img1" },
        { kind: "inline", mimeType: "video/mp4", dataBase64: "vid1" },
        { kind: "inline", mimeType: "audio/mpeg", dataBase64: "mp3data" },
        { kind: "inline", mimeType: "audio/wav", dataBase64: "wavdata" },
        {
          kind: "inline",
          mimeType: "application/pdf",
          dataBase64: "pdfdata",
          caption: "report.pdf",
        },
        {
          kind: "inline",
          mimeType: "text/plain",
          dataBase64: sampleTextB64,
          caption: "notes.txt",
        },
      ],
    }),
  ];

  const req = await buildMetaReq("Sys", [], undefined, "UTC", undefined)(
    events,
  );
  const first = req.input[0];
  assert(first.type === "message" && first.role === "user");
  const partTypes = first.content.map((p) => p.type);
  assertEquals(partTypes, [
    "input_text",
    "input_image",
    "input_video",
    "input_audio",
    "input_audio",
    "input_file",
    "input_text",
  ]);
  const mp3Part = first.content[3];
  const wavPart = first.content[4];
  const pdfPart = first.content[5];
  const txtPart = first.content[6];
  assert(
    mp3Part.type === "input_audio" && mp3Part.input_audio.format === "mp3",
  );
  assert(
    wavPart.type === "input_audio" && wavPart.input_audio.format === "wav",
  );
  assert(
    pdfPart.type === "input_file" &&
      pdfPart.filename === "report.pdf" &&
      pdfPart.file_data === "data:application/pdf;base64,pdfdata",
  );
  assert(
    txtPart.type === "input_text" && txtPart.text.includes("hello file text"),
  );

  // Verify 50-image cap preserves the newest 50 images
  const manyImageEvents: HistoryEvent[] = Array.from(
    { length: maxMetaImagesPerRequest + 3 },
    (_, i) =>
      participantUtteranceTurn({
        name: "Alice",
        text: `Image ${i}`,
        attachments: [
          { kind: "inline", mimeType: "image/jpeg", dataBase64: `b64_${i}` },
        ],
      }),
  );
  const cappedReq = await buildMetaReq("Sys", [], undefined, "UTC", undefined)(
    manyImageEvents,
  );
  const keptImages = cappedReq.input.flatMap((item) =>
    item.type === "message" && item.role === "user"
      ? item.content.filter((p) => p.type === "input_image")
      : []
  );
  assertEquals(keptImages.length, maxMetaImagesPerRequest);
  assertEquals(keptImages[0].image_url, "data:image/jpeg;base64,b64_3");
});

Deno.test("metaAgentCaller streams reasoning summaries and text, preserves encrypted reasoning, and retries 503 stream errors", async () => {
  const streamedChunks: string[] = [];
  const streamedThinking: string[] = [];
  let attempts = 0;

  const mockStream = (_req: MetaResponseRequest) => {
    attempts++;
    if (attempts === 1) {
      return Promise.resolve(createAsyncStream([
        {
          type: "error",
          code: "server_shutting_down",
          message: "Server is shutting down. Please retry.",
        },
      ]));
    }
    const finalResponse: MetaResponseObject = {
      id: "resp_stream_1",
      status: "completed",
      output: [
        {
          type: "reasoning",
          id: "rs_stream_1",
          summary: [{ type: "summary_text", text: "Planned the reply." }],
          encrypted_content: "enc_stream_1",
        },
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "Hello from Ember!" }],
        },
      ],
    };
    return Promise.resolve(createAsyncStream([
      { type: "response.reasoning_summary_text.delta", delta: "Planned " },
      { type: "response.reasoning_summary_text.delta", delta: "the reply." },
      { type: "response.output_text.delta", delta: "Hello " },
      { type: "response.output_text.delta", delta: "from Ember!" },
      { type: "response.completed", response: finalResponse },
    ]));
  };

  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Bob", text: "Hey" }),
  ];

  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectMetaResponseStream(mockStream),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((e) => {
      history.push(e);
      return Promise.resolve();
    }),
  )(() =>
    runAgent({
      provider: "meta",
      prompt: "Be friendly.",
      tools: [],
      maxIterations: 2,
      timezoneIANA: "UTC",
      onStreamChunk: (c) => {
        streamedChunks.push(c);
      },
      onStreamThinkingChunk: (t) => {
        streamedThinking.push(t);
      },
    })
  )();

  assertEquals(attempts, 2);
  assertEquals(streamedThinking.join(""), "Planned the reply.");
  assertEquals(streamedChunks.join(""), "Hello from Ember!");

  const thought = history.find((e) => e.type === "own_thought");
  const utterance = history.find((e) => e.type === "own_utterance");
  assert(thought && thought.type === "own_thought");
  assertEquals(thought.text, "Planned the reply.");
  assert(utterance && utterance.type === "own_utterance");
  assertEquals(utterance.text, "Hello from Ember!");
  const meta = utterance.modelMetadata as MetaMetadata;
  assertEquals(meta.type, "meta");
  assertEquals(meta.reasoningItems?.[0]?.encrypted_content, "enc_stream_1");
});

Deno.test("runAgent with provider: 'meta' runs multi-turn tool loop, replays encrypted reasoning, and handles [no response]", async () => {
  const capturedRequests: MetaResponseRequest[] = [];
  let callIndex = 0;

  const mockResponse = (
    req: MetaResponseRequest,
  ): Promise<MetaResponseObject> => {
    capturedRequests.push(req);
    callIndex++;
    if (callIndex === 1) {
      return Promise.resolve({
        id: "resp_turn_1",
        status: "completed",
        output: [
          {
            type: "reasoning",
            id: "rs_1",
            summary: [{ type: "summary_text", text: "Calling add tool." }],
            encrypted_content: "enc_turn_1",
          },
          {
            type: "message",
            role: "assistant",
            phase: "commentary",
            content: [{ type: "output_text", text: "Let me compute that." }],
          },
          {
            type: "function_call",
            call_id: "call_add_1",
            name: "add",
            arguments: JSON.stringify({ a: 2, b: 3 }),
          },
        ],
      });
    }
    return Promise.resolve({
      id: "resp_turn_2",
      status: "completed",
      output: [
        {
          type: "reasoning",
          id: "rs_2",
          summary: [],
          encrypted_content: "enc_turn_2",
        },
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "The sum is 5." }],
        },
      ],
    });
  };

  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Bob", text: "What is 2 + 3?" }),
  ];

  const addTool = tool({
    name: "add",
    description: "Add two numbers",
    parameters: z.object({ a: z.number(), b: z.number() }),
    handler: ({ a, b }) => Promise.resolve(String(a + b)),
  });

  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectMetaResponse(mockResponse),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((e) => {
      history.push(e);
      return Promise.resolve();
    }),
  )(() =>
    runAgent({
      provider: "meta",
      prompt: "Use tools to compute answers.",
      tools: [addTool],
      maxIterations: 4,
      disableStreaming: true,
      thinkingLevel: ThinkingLevel.MEDIUM,
      timezoneIANA: "UTC",
    })
  )();

  assertEquals(capturedRequests.length, 2);
  assertEquals(capturedRequests[0].reasoning?.effort, "medium");

  // Turn 2 must replay turn 1's encrypted reasoning, commentary phase, call, and output
  const turn2Input = capturedRequests[1].input;
  const replayedReasoning = turn2Input.find((i) => i.type === "reasoning");
  assert(replayedReasoning && replayedReasoning.type === "reasoning");
  assertEquals(replayedReasoning.encrypted_content, "enc_turn_1");
  const commentaryMsg = turn2Input.find(
    (i) => i.type === "message" && i.role === "assistant",
  );
  assert(commentaryMsg && commentaryMsg.type === "message");
  assertEquals(commentaryMsg.phase, "commentary");
  const toolOut = turn2Input.find((i) => i.type === "function_call_output");
  assert(toolOut && toolOut.type === "function_call_output");
  assertEquals(toolOut.call_id, "call_add_1");
  assert(toolOut.output.includes("5"));

  const ownUtterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(ownUtterances.length, 1);
  assertEquals(ownUtterances[0].text, "The sum is 5.");

  // Also check [no response] -> do_nothing via runAgent
  const silentHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Bob", text: "ok" }),
  ];
  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectMetaToken("test-meta-key"),
    injectAccessHistory(() => Promise.resolve(silentHistory)),
    injectOutputEvent((event) => {
      silentHistory.push(event);
      return Promise.resolve();
    }),
    injectMetaResponse(() =>
      Promise.resolve({
        id: "resp_silent",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: noResponseTag }],
        }],
      })
    ),
  )(() =>
    runAgent({
      provider: "meta",
      prompt: "Stay silent if nothing to say.",
      tools: [],
      maxIterations: 2,
      disableStreaming: true,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
    })
  )();

  assertEquals(
    silentHistory.filter((e) => e.type === "do_nothing").length,
    1,
  );
  assertEquals(
    silentHistory.filter((e) => e.type === "own_utterance").length,
    0,
  );
});

Deno.test("metaAgentCaller drops oldest half and retries on Meta context-window-exceeded 400", async () => {
  const inputCounts: number[] = [];
  const mockResponse = (
    req: MetaResponseRequest,
  ): Promise<MetaResponseObject> => {
    inputCounts.push(req.input.length);
    if (inputCounts.length === 1) {
      const err = new Error(
        "You passed 1200064 input tokens and requested 1 output tokens. However, the model's context length is only 1048576 tokens.",
      );
      Object.assign(err, { status: 400 });
      return Promise.reject(err);
    }
    return Promise.resolve({
      id: "resp_trimmed",
      status: "completed",
      output: [{
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "Recovered!" }],
      }],
    });
  };

  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "A", text: "msg 1" }),
    ownUtteranceTurn("reply 1"),
    participantUtteranceTurn({ name: "A", text: "msg 2" }),
    ownThoughtTurn("note"),
    participantUtteranceTurn({ name: "A", text: "msg 3" }),
    participantUtteranceTurn({ name: "A", text: "msg 4" }),
  ];

  const result = await pipe(
    injectMetadataStore(noopMetadataStore),
    injectMetaResponse(mockResponse),
  )(() =>
    metaAgentCaller({
      provider: "meta",
      prompt: "Sys",
      tools: [],
      maxIterations: 1,
      disableStreaming: true,
      timezoneIANA: "UTC",
    })(events)
  )();

  assertEquals(inputCounts, [6, 3]);
  assertEquals(result[0].type, "own_utterance");
  if (result[0].type === "own_utterance") {
    assertEquals(result[0].text, "Recovered!");
  }
});

Deno.test("genJson with provider: 'meta' uses Responses text.format json_schema and forwards attachments", async () => {
  let capturedReq: MetaResponseRequest | undefined;
  const cacheStore: Record<string, unknown> = {};

  const mockResponse = (
    req: MetaResponseRequest,
  ): Promise<MetaResponseObject> => {
    capturedReq = req;
    return Promise.resolve({
      id: "resp_json_1",
      status: "completed",
      output_text: JSON.stringify({ label: "dog", confidence: 0.98 }),
    });
  };

  const schema = z.object({
    label: z.string(),
    confidence: z.number(),
  });

  const result = await pipe(
    injectCacher(memoryCacher(cacheStore)),
    injectMetaToken("LLM_test_key"),
    injectMetaModel("muse-ember-1.1"),
    injectMetaResponse(mockResponse),
  )(() =>
    genJson(
      { provider: "meta", disableDecisionRouting: true, tier: "lite" },
      "Classify the image.",
      schema,
    )("What animal is this?", [
      { kind: "inline", mimeType: "image/jpeg", dataBase64: "abc123" },
    ])
  )();

  assertEquals(result, { label: "dog", confidence: 0.98 });
  assert(capturedReq);
  assertEquals(capturedReq.model, "muse-ember-1.1");
  assertEquals(capturedReq.store, false);
  assertEquals(capturedReq.reasoning?.effort, "minimal");
  assertEquals(capturedReq.text?.format.type, "json_schema");
  const userMsg = capturedReq.input[0];
  assert(userMsg.type === "message" && userMsg.role === "user");
  assert(userMsg.content.some((p) => p.type === "input_image"));
});

Deno.test("metaAgent reports token usage via injectTokenUsage for non-streaming and streaming calls", async () => {
  const reported: Array<{ model: string; usage: TokenUsage }> = [];
  const captureUsage = (usage: TokenUsage, model: string) => {
    reported.push({ model, usage });
  };

  const caller = metaAgentCaller({
    prompt: "You are a concise assistant.",
    provider: "meta",
    tools: [],
    maxIterations: 5,
    timezoneIANA: "UTC",
    disableStreaming: true,
  });

  await pipe(
    injectTokenUsage(captureUsage),
    injectMetaResponse(() =>
      Promise.resolve({
        id: "resp_usage_1",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "Hi!" }],
        }],
        usage: {
          input_tokens: 120,
          output_tokens: 70,
          total_tokens: 190,
          input_tokens_details: { cached_tokens: 30 },
          output_tokens_details: { reasoning_tokens: 40 },
        },
      })
    ),
  )(() =>
    caller([participantUtteranceTurn({ name: "user", text: "Hello" })])
  )();

  const streamingCaller = metaAgentCaller({
    prompt: "You are a concise assistant.",
    provider: "meta",
    tools: [],
    maxIterations: 5,
    timezoneIANA: "UTC",
    disableStreaming: false,
  });

  await pipe(
    injectTokenUsage(captureUsage),
    injectMetaResponseStream(() =>
      Promise.resolve((async function* () {
        yield { type: "response.output_text.delta", delta: "Streamed!" };
        yield {
          type: "response.completed",
          response: {
            id: "resp_usage_2",
            status: "completed",
            output: [{
              type: "message",
              role: "assistant",
              content: [{ type: "output_text", text: "Streamed!" }],
            }],
            usage: {
              input_tokens: 200,
              output_tokens: 55,
              total_tokens: 255,
              input_tokens_details: { cached_tokens: 50 },
              output_tokens_details: { reasoning_tokens: 15 },
            },
          },
        };
      })())
    ),
  )(() =>
    streamingCaller([
      participantUtteranceTurn({ name: "user", text: "Hello again" }),
    ])
  )();

  assertEquals(reported, [
    {
      model: metaModelVersion,
      usage: {
        promptTokenCount: 120,
        cachedContentTokenCount: 30,
        candidatesTokenCount: 30,
        thoughtsTokenCount: 40,
        totalTokenCount: 190,
      },
    },
    {
      model: metaModelVersion,
      usage: {
        promptTokenCount: 200,
        cachedContentTokenCount: 50,
        candidatesTokenCount: 40,
        thoughtsTokenCount: 15,
        totalTokenCount: 255,
      },
    },
  ]);
});
