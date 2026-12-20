import { assert, assertEquals, assertThrows } from "@std/assert";
import type { Injector } from "@uri/inject";
import { pipe } from "gamla";
import {
  assertAllowedOpenRouterModel,
  autoRouterPluginsForModel,
  defaultOpenRouterAutoExcludedModels,
  genJson,
  hasOpenRouterToken,
  type HistoryEvent,
  injectAccessHistory,
  injectCacher,
  injectMetadataStore,
  injectOpenRouterAutoCostTier,
  injectOpenRouterAutoExcludedModels,
  injectOpenRouterMaxPrice,
  injectOpenRouterModel,
  injectOpenRouterResponse,
  injectOpenRouterResponseStream,
  injectOpenRouterToken,
  injectOpenRouterTranscription,
  injectOutputEvent,
  injectTokenUsage,
  inspectMediaUrlToolName,
  isForbiddenOpenRouterModel,
  noResponseTag,
  openrouterModelVersion,
  openrouterProviderForMaxPrice,
  openrouterSttModelVersion,
  type OpenRouterTranscriptionRequest,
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
  buildOpenRouterReq,
  maxOpenRouterCallIdLength,
  normalizeOpenRouterCallId,
  openrouterAgentCaller,
  type OpenRouterMetadata,
  thinkingLevelToOpenRouterEffort,
} from "../src/openrouterAgent.ts";
import type {
  OpenRouterResponseObject,
  OpenRouterResponseRequest,
  OpenRouterStreamEvent,
} from "../src/openrouterJson.ts";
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
  events: OpenRouterStreamEvent[],
): AsyncIterable<OpenRouterStreamEvent> {
  for (const event of events) {
    yield event;
  }
};

Deno.test("buildOpenRouterReq defaults to openrouter/auto, stateless mode, maps ThinkingLevel, and attaches cost_tier plugin", async () => {
  const events = [participantUtteranceTurn({ name: "Alice", text: "Hi" })];
  const weatherTool = tool({
    name: "get_weather",
    description: "Get weather",
    parameters: z.object({ city: z.string() }),
    handler: () => Promise.resolve("Sunny"),
  });

  const defaultReq = await buildOpenRouterReq(
    "You are helpful.",
    [weatherTool],
    undefined,
    "UTC",
    undefined,
  )(events);

  assertEquals(defaultReq.model, openrouterModelVersion);
  assertEquals(defaultReq.model, "openrouter/auto");
  assertEquals(defaultReq.store, false);
  assertEquals(defaultReq.reasoning, undefined);
  assertEquals(defaultReq.plugins, [{
    id: "auto-router",
    excluded_models: [...defaultOpenRouterAutoExcludedModels],
  }]);
  assertEquals(defaultReq.tools?.length, 1);
  assertEquals(defaultReq.tools?.[0].type, "function");
  assertEquals(defaultReq.tools?.[0].name, "get_weather");
  assertEquals(defaultReq.tools?.[0].strict, false);

  assertEquals(
    thinkingLevelToOpenRouterEffort(ThinkingLevel.MINIMAL),
    "minimal",
  );
  assertEquals(thinkingLevelToOpenRouterEffort(ThinkingLevel.LOW), "low");
  assertEquals(thinkingLevelToOpenRouterEffort(ThinkingLevel.MEDIUM), "medium");
  assertEquals(thinkingLevelToOpenRouterEffort(ThinkingLevel.HIGH), "high");
  assertEquals(thinkingLevelToOpenRouterEffort(undefined), undefined);

  const lowTierReq = await injectOpenRouterAutoCostTier("low")(async () =>
    await buildOpenRouterReq(
      "You are helpful.",
      [weatherTool],
      undefined,
      "UTC",
      4000,
      undefined,
      true,
      ThinkingLevel.LOW,
    )(events)
  )();

  assertEquals(lowTierReq.plugins, [{
    id: "auto-router",
    cost_tier: "low",
    excluded_models: [...defaultOpenRouterAutoExcludedModels],
  }]);
  assertEquals(lowTierReq.reasoning, { effort: "low" });
  assertEquals(lowTierReq.max_output_tokens, 4000);
  assertEquals(lowTierReq.tools, undefined);

  const nonAutoModelReq = await pipe(
    injectOpenRouterModel("deepseek/deepseek-v4.1-flash-1017"),
    injectOpenRouterAutoCostTier("low"),
  )(async () =>
    await buildOpenRouterReq(
      "You are helpful.",
      [],
      undefined,
      "UTC",
      undefined,
    )(events)
  )();

  assertEquals(nonAutoModelReq.model, "deepseek/deepseek-v4.1-flash-1017");
  assertEquals(nonAutoModelReq.plugins, undefined);

  assertEquals(autoRouterPluginsForModel("openrouter/auto-beta", "medium"), [
    {
      id: "auto-beta-router",
      cost_tier: "medium",
      excluded_models: [...defaultOpenRouterAutoExcludedModels],
    },
  ]);
  assertEquals(
    autoRouterPluginsForModel("openrouter/auto", "low", [
      " example/bad-model ",
      "   ",
    ]),
    [{
      id: "auto-router",
      cost_tier: "low",
      excluded_models: [
        ...defaultOpenRouterAutoExcludedModels,
        "example/bad-model",
      ],
    }],
  );
  assertEquals(
    autoRouterPluginsForModel("openrouter/auto", undefined, [
      "example/bad-model",
    ]),
    [{
      id: "auto-router",
      excluded_models: [
        ...defaultOpenRouterAutoExcludedModels,
        "example/bad-model",
      ],
    }],
  );
  assertEquals(
    autoRouterPluginsForModel("openrouter/auto", "low", [
      ...defaultOpenRouterAutoExcludedModels,
      "example/bad-model",
    ]),
    [{
      id: "auto-router",
      cost_tier: "low",
      excluded_models: [
        ...defaultOpenRouterAutoExcludedModels,
        "example/bad-model",
      ],
    }],
  );
  assertEquals(
    autoRouterPluginsForModel("openrouter/auto", undefined, ["  ", ""]),
    [{
      id: "auto-router",
      excluded_models: [...defaultOpenRouterAutoExcludedModels],
    }],
  );
  assertEquals(
    autoRouterPluginsForModel("openai/gpt-6-luna", "low", [
      "example/bad-model",
    ]),
    [],
  );

  assertEquals(isForbiddenOpenRouterModel("openai/gpt-6-luna"), true);
  assertEquals(isForbiddenOpenRouterModel("openai/gpt-5.6-luna"), true);
  assertEquals(isForbiddenOpenRouterModel("openai/gpt-6-luna-pro"), true);
  assertEquals(isForbiddenOpenRouterModel("OPENAI/GPT-6-LUNA"), true);
  assertEquals(isForbiddenOpenRouterModel("openrouter/auto"), false);
  assertEquals(isForbiddenOpenRouterModel("openai/gpt-6.2-sol"), false);
  assertEquals(
    isForbiddenOpenRouterModel("deepseek/deepseek-v4.1-flash-1017"),
    false,
  );
  assertEquals(isForbiddenOpenRouterModel("sao10k/l3-lunaris-8b"), false);
  assertThrows(
    () => assertAllowedOpenRouterModel("openai/gpt-6-luna"),
    Error,
    "forbidden",
  );
  assertThrows(
    () => assertAllowedOpenRouterModel("OPENAI/GPT-6-LUNA-PRO"),
    Error,
    "forbidden",
  );
  assertAllowedOpenRouterModel("openrouter/auto");
  assertAllowedOpenRouterModel("openai/gpt-6.2-sol");
  assertAllowedOpenRouterModel("sao10k/l3-lunaris-8b");

  const excludedReq = await pipe(
    injectOpenRouterAutoCostTier("low"),
    injectOpenRouterAutoExcludedModels(["example/bad-model"]),
  )(async () =>
    await buildOpenRouterReq(
      "You are helpful.",
      [weatherTool],
      undefined,
      "UTC",
      undefined,
    )(events)
  )();
  assertEquals(excludedReq.plugins, [{
    id: "auto-router",
    cost_tier: "low",
    excluded_models: [
      ...defaultOpenRouterAutoExcludedModels,
      "example/bad-model",
    ],
  }]);
});

Deno.test("buildOpenRouterReq replays reasoning items once per response, scopes metadata to openrouter, tags commentary, and pairs tool outputs", async () => {
  const reasoningItem = {
    type: "reasoning" as const,
    id: "rs_1",
    content: [{ type: "reasoning_text" as const, text: "Check weather first" }],
    summary: [{ type: "summary_text" as const, text: "Checking weather" }],
    encrypted_content: "enc-or-1",
  };
  const turnMeta: OpenRouterMetadata = {
    type: "openrouter",
    responseId: "resp_1",
    resolvedModel: "openai/gpt-6.2-sol",
    reasoningItems: [reasoningItem],
    phase: "commentary",
  };
  const callMeta: OpenRouterMetadata = {
    type: "openrouter",
    responseId: "resp_1",
  };

  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "Check weather" }),
    ownThoughtTurnWithMetadata("Check weather first", {
      type: "openrouter",
      responseId: "resp_1",
    }),
    ownUtteranceTurnWithMetadata("Checking now...", turnMeta),
    toolUseTurnWithMetadata(
      { name: "get_weather", args: { city: "Rome" }, id: "call_1" },
      callMeta,
    ),
    toolResultTurn({ toolCallId: "call_1", result: "22C sunny" }),
    // Foreign provider reasoning must not leak into OpenRouter request
    toolUseTurnWithMetadata(
      { name: "get_weather", args: { city: "Paris" }, id: "call_2" },
      {
        type: "deepseek",
        responseId: "resp_ds_1",
        reasoningItems: [{
          type: "reasoning",
          id: "rs_ds_foreign",
          content: [{ type: "reasoning_text", text: "Foreign reasoning" }],
        }],
      },
    ),
    toolResultTurn({ toolCallId: "call_2", result: "18C cloudy" }),
    ownUtteranceTurn("Rome is 22C sunny and Paris is 18C cloudy."),
  ];

  const req = await buildOpenRouterReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const reasoningItems = req.input.filter((item) => item.type === "reasoning");
  assertEquals(reasoningItems.length, 1);
  assertEquals(reasoningItems[0], reasoningItem);

  const commentaryMsg = req.input.find(
    (item) => item.type === "message" && item.role === "assistant",
  );
  assert(commentaryMsg && commentaryMsg.type === "message");
  assertEquals(
    commentaryMsg.role === "assistant" ? commentaryMsg.phase : undefined,
    "commentary",
  );

  // Sequential tool_call/output turn boundaries must be preserved
  const itemTypes = req.input.map((item) => item.type);
  assertEquals(itemTypes, [
    "message",
    "reasoning",
    "message",
    "function_call",
    "function_call_output",
    "function_call",
    "function_call_output",
    "message",
  ]);
});

Deno.test("buildOpenRouterReq encodes inline images, text attachments, and normalizes long call IDs", async () => {
  const longId = "call_" + "x".repeat(80);
  const normalized = normalizeOpenRouterCallId(longId);
  assert(normalized.length <= maxOpenRouterCallIdLength);
  assertEquals(normalizeOpenRouterCallId(""), "call_0");

  const textPayload = encodeBase64(new TextEncoder().encode("hello csv"));
  const events: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "Bob",
      text: "Look at these",
      attachments: [
        { kind: "inline", mimeType: "image/jpg", dataBase64: "AQID" },
        {
          kind: "inline",
          mimeType: "text/csv",
          dataBase64: textPayload,
          caption: "report.csv",
        },
      ],
    }),
    toolUseTurn({ name: "inspect", args: {}, id: longId }),
    toolResultTurn({ toolCallId: longId, result: "ok" }),
  ];

  const req = await buildOpenRouterReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const userMsg = req.input[0];
  assert(userMsg.type === "message" && userMsg.role === "user");
  const imgPart = userMsg.content.find((p) => p.type === "input_image");
  assertEquals(imgPart, {
    type: "input_image",
    image_url: "data:image/jpeg;base64,AQID",
  });
  const csvPart = userMsg.content.find(
    (p) => p.type === "input_text" && p.text.includes("hello csv"),
  );
  assert(csvPart);

  const callItem = req.input.find((i) => i.type === "function_call");
  const outputItem = req.input.find((i) => i.type === "function_call_output");
  assert(callItem && callItem.type === "function_call");
  assert(outputItem && outputItem.type === "function_call_output");
  assertEquals(callItem.call_id, normalized);
  assertEquals(outputItem.call_id, normalized);
});

Deno.test("runAgent with provider='openrouter' streams deltas, executes tools, and reports usage against requested model", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Add 3 and 4" }),
  ];
  const capturedReqs: OpenRouterResponseRequest[] = [];
  const streamedChunks: string[] = [];
  const streamedThinking: string[] = [];
  const reportedUsage: Array<{
    usage: TokenUsage;
    model: string;
    resolvedModel?: string;
  }> = [];

  const addTool = tool({
    name: "add",
    description: "Add two numbers",
    parameters: z.object({ a: z.number(), b: z.number() }),
    handler: ({ a, b }) => Promise.resolve(String(a + b)),
  });

  const run = pipe(
    injectMetadataStore(noopMetadataStore),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((e) => {
      history.push(e);
      return Promise.resolve();
    }),
    injectOpenRouterAutoCostTier("low"),
    injectTokenUsage((usage, model, resolvedModel) => {
      reportedUsage.push({ usage, model, resolvedModel });
    }),
    injectOpenRouterResponseStream((req) => {
      capturedReqs.push(req);
      if (capturedReqs.length === 1) {
        const events: OpenRouterStreamEvent[] = [
          { type: "response.reasoning_text.delta", delta: "Need to add." },
          {
            type: "response.completed",
            response: {
              id: "gen-1",
              model: "openai/gpt-6.2-sol",
              status: "completed",
              output: [
                {
                  type: "reasoning",
                  id: "rs_1",
                  content: [{ type: "reasoning_text", text: "Need to add." }],
                },
                {
                  type: "function_call",
                  call_id: "call_add_1",
                  name: "add",
                  arguments: JSON.stringify({ a: 3, b: 4 }),
                },
              ],
              usage: {
                input_tokens: 100,
                output_tokens: 30,
                total_tokens: 130,
                input_tokens_details: { cached_tokens: 20 },
                output_tokens_details: { reasoning_tokens: 10 },
              },
            },
          },
        ];
        return Promise.resolve(createAsyncStream(events));
      }
      const events: OpenRouterStreamEvent[] = [
        { type: "response.output_text.delta", delta: "The sum is " },
        { type: "response.output_text.delta", delta: "7." },
        {
          type: "response.completed",
          response: {
            id: "gen-2",
            model: "z-ai/glm-5.4",
            status: "completed",
            output: [{
              type: "message",
              role: "assistant",
              phase: "final_answer",
              content: [{ type: "output_text", text: "The sum is 7." }],
            }],
            usage: {
              input_tokens: 140,
              output_tokens: 12,
              total_tokens: 152,
            },
          },
        },
      ];
      return Promise.resolve(createAsyncStream(events));
    }),
  )(() =>
    runAgent({
      provider: "openrouter",
      prompt: "You are a calculator.",
      tools: [addTool],
      maxIterations: 4,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
      onStreamChunk: (c) => {
        streamedChunks.push(c);
      },
      onStreamThinkingChunk: (t) => {
        streamedThinking.push(t);
      },
    })
  );

  await run();

  assertEquals(capturedReqs.length, 2);
  assertEquals(capturedReqs[0].model, openrouterModelVersion);
  assertEquals(capturedReqs[0].plugins, [{
    id: "auto-router",
    cost_tier: "low",
    excluded_models: [...defaultOpenRouterAutoExcludedModels],
  }]);
  assertEquals(streamedThinking, ["Need to add."]);
  assertEquals(streamedChunks, ["The sum is ", "7."]);
  assertEquals(reportedUsage, [
    {
      model: openrouterModelVersion,
      resolvedModel: "openai/gpt-6.2-sol",
      usage: {
        promptTokenCount: 100,
        cachedContentTokenCount: 20,
        candidatesTokenCount: 20,
        thoughtsTokenCount: 10,
        totalTokenCount: 130,
      },
    },
    {
      model: openrouterModelVersion,
      resolvedModel: "z-ai/glm-5.4",
      usage: {
        promptTokenCount: 140,
        candidatesTokenCount: 12,
        totalTokenCount: 152,
      },
    },
  ]);

  const finalUtterance = history.find((e) => e.type === "own_utterance");
  assert(finalUtterance && finalUtterance.type === "own_utterance");
  assertEquals(finalUtterance.text, "The sum is 7.");
  assertEquals(
    (finalUtterance.modelMetadata as OpenRouterMetadata | undefined)
      ?.resolvedModel,
    "z-ai/glm-5.4",
  );
});

Deno.test("openrouterAgentCaller handles disableStreaming and [no response]", async () => {
  const events = [participantUtteranceTurn({ name: "User", text: "ok" })];
  const caller = openrouterAgentCaller({
    provider: "openrouter",
    prompt: "Be quiet if nothing to say.",
    tools: [],
    maxIterations: 1,
    timezoneIANA: "UTC",
    disableStreaming: true,
  });

  const nonStreamReported: Array<{ model: string; resolvedModel?: string }> =
    [];
  const emptyOut = await pipe(
    injectMetadataStore(noopMetadataStore),
    injectTokenUsage((_usage, model, resolvedModel) => {
      nonStreamReported.push({ model, resolvedModel });
    }),
    injectOpenRouterResponse((): Promise<OpenRouterResponseObject> =>
      Promise.resolve({
        id: "gen-empty",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "   " }],
        }],
      })
    ),
  )(() => caller(events))();

  assertEquals(emptyOut.length, 1);
  assertEquals(emptyOut[0].type, "do_nothing");
  assertEquals(nonStreamReported, [{
    model: openrouterModelVersion,
    resolvedModel: "openai/gpt-6-luna",
  }]);

  const taggedOut = await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterResponse((): Promise<OpenRouterResponseObject> =>
      Promise.resolve({
        id: "gen-tagged",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: noResponseTag }],
        }],
      })
    ),
  )(() => caller(events))();

  assertEquals(taggedOut.length, 1);
  assertEquals(taggedOut[0].type, "own_utterance");

  const agentHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "ok" }),
  ];
  const agentCalls: OpenRouterResponseRequest[] = [];
  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterToken("test-or-key"),
    injectAccessHistory(() => Promise.resolve(agentHistory)),
    injectOutputEvent((event) => {
      agentHistory.push(event);
      return Promise.resolve();
    }),
    injectOpenRouterResponse((req): Promise<OpenRouterResponseObject> => {
      agentCalls.push(req);
      return Promise.resolve({
        id: "gen-quiet",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: noResponseTag }],
        }],
      });
    }),
  )(() =>
    runAgent({
      provider: "openrouter",
      prompt: "Be quiet if nothing to say.",
      tools: [],
      maxIterations: 2,
      disableStreaming: true,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
    })
  )();

  assertEquals(agentCalls.length, 1);
  assertEquals(agentHistory.filter((e) => e.type === "do_nothing").length, 1);
  assertEquals(
    agentHistory.filter((e) => e.type === "own_utterance").length,
    0,
  );
});

Deno.test("genJson with provider='openrouter' sends json_schema and attaches auto-router cost_tier", async () => {
  const capturedReqs: OpenRouterResponseRequest[] = [];
  const cacheStore: Record<string, unknown> = {};
  const schema = z.object({ answer: z.number() });

  const result = await pipe(
    injectCacher(memoryCacher(cacheStore)),
    injectOpenRouterAutoCostTier("low"),
    injectOpenRouterAutoExcludedModels(["example/bad-model"]),
    injectOpenRouterResponse((req): Promise<OpenRouterResponseObject> => {
      capturedReqs.push(req);
      return Promise.resolve({
        id: "gen-json-1",
        model: "z-ai/glm-5.4",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{
            type: "output_text",
            text: JSON.stringify({ answer: 4 }),
          }],
        }],
      });
    }),
  )(() =>
    genJson(
      { provider: "openrouter", tier: "lite" },
      "Return the sum.",
      schema,
    )("2+2")
  )();

  assertEquals(result, { answer: 4 });
  assertEquals(capturedReqs.length, 1);
  assertEquals(capturedReqs[0].model, openrouterModelVersion);
  assertEquals(capturedReqs[0].plugins, [{
    id: "auto-router",
    cost_tier: "low",
    excluded_models: [
      ...defaultOpenRouterAutoExcludedModels,
      "example/bad-model",
    ],
  }]);
  assertEquals(capturedReqs[0].reasoning, { effort: "low" });
  assertEquals(capturedReqs[0].text?.format.type, "json_schema");
});

Deno.test("hasOpenRouterToken reflects injected OpenRouter token", async () => {
  assertEquals(hasOpenRouterToken(), false);
  const injected = await injectOpenRouterToken("sk-or-v1-test")(() =>
    Promise.resolve(hasOpenRouterToken())
  )();
  assertEquals(injected, true);
});

Deno.test("buildOpenRouterReq encodes image captions, PDFs, wav/mp3 audio, video, YouTube URLs, and transcribes ogg/m4a audio via OpenRouter STT", async () => {
  const sttRequests: OpenRouterTranscriptionRequest[] = [];
  const cacheStore: Record<string, unknown> = {};
  const events: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "Alice",
      text: "Check all attachments",
      attachments: [
        {
          kind: "inline",
          mimeType: "image/png",
          dataBase64: "iVBORw==",
          caption: "Receipt photo",
        },
        {
          kind: "inline",
          mimeType: "application/pdf",
          dataBase64: "JVBERi0=",
          caption: "invoice.pdf",
        },
        {
          kind: "inline",
          mimeType: "audio/wav",
          dataBase64: "UklGRg==",
          caption: "Voice clip",
        },
        {
          kind: "inline",
          mimeType: "audio/mpeg",
          dataBase64: "SUQz",
        },
        {
          kind: "inline",
          mimeType: "audio/ogg",
          dataBase64: "T2dnUw==",
          caption: "ogg voice note",
        },
        {
          kind: "inline",
          mimeType: "audio/mp4",
          dataBase64: "AAAA",
        },
        {
          kind: "inline",
          mimeType: "video/quicktime",
          dataBase64: "AAAA",
        },
        {
          kind: "file",
          mimeType: "video/mp4",
          fileUri: "https://www.youtube.com/watch?v=jNQXAC9IVRw",
          caption: "Zoo clip",
        },
      ],
    }),
  ];

  const req = await pipe(
    injectCacher(memoryCacher(cacheStore)),
    injectOpenRouterTranscription((sttReq) => {
      sttRequests.push(sttReq);
      return Promise.resolve({
        text: sttReq.input_audio.format === "ogg"
          ? "Meet me at 5pm."
          : "Reminder from m4a.",
      });
    }),
  )(() =>
    buildOpenRouterReq(
      "You are helpful.",
      [],
      undefined,
      "UTC",
      undefined,
    )(events)
  )();

  assertEquals(sttRequests, [
    {
      model: openrouterSttModelVersion,
      input_audio: { data: "T2dnUw==", format: "ogg" },
    },
    {
      model: openrouterSttModelVersion,
      input_audio: { data: "AAAA", format: "m4a" },
    },
  ]);

  const userMsg = req.input[0];
  assert(userMsg.type === "message" && userMsg.role === "user");
  const parts = userMsg.content;

  assert(
    parts.some((p) =>
      p.type === "input_text" &&
      p.text === "[Attachment caption: Receipt photo]"
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_image" &&
      p.image_url === "data:image/png;base64,iVBORw=="
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_file" &&
      p.filename === "invoice.pdf" &&
      p.file_data === "data:application/pdf;base64,JVBERi0="
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_audio" &&
      p.input_audio.format === "wav" &&
      p.input_audio.data === "UklGRg=="
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_audio" &&
      p.input_audio.format === "mp3" &&
      p.input_audio.data === "SUQz"
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_text" &&
      p.text ===
        "[Audio transcript (ogg voice note (audio/ogg)): Meet me at 5pm.]"
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_text" &&
      p.text === "[Audio transcript (audio/mp4): Reminder from m4a.]"
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_video" &&
      p.video_url === "data:video/mov;base64,AAAA"
    ),
  );
  assert(
    parts.some((p) =>
      p.type === "input_video" &&
      p.video_url === "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    ),
  );
});

Deno.test("buildOpenRouterReq only renders inline/renderInline/inspect_media_url tool attachments and hints external URLs", async () => {
  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Fetch files" }),
    toolUseTurn({ name: "list_files", args: {}, id: "call_list" }),
    toolResultTurn({
      toolCallId: "call_list",
      result: "Found 2 files",
      attachments: [
        {
          kind: "inline",
          mimeType: "image/jpeg",
          dataBase64: "AQID",
        },
        {
          kind: "file",
          mimeType: "image/png",
          fileUri: "https://example.com/chart.png",
          caption: "Chart image",
        },
      ],
    }),
  ];

  const req = await buildOpenRouterReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const outputItem = req.input.find((i) => i.type === "function_call_output");
  assert(outputItem && outputItem.type === "function_call_output");
  assert(outputItem.output.includes(inspectMediaUrlToolName));
  assert(outputItem.output.includes("https://example.com/chart.png"));

  const mediaMsg = req.input.find(
    (i) =>
      i.type === "message" &&
      i.role === "user" &&
      i.content.some((p) => p.type === "input_image"),
  );
  assert(mediaMsg && mediaMsg.type === "message");
  const images = mediaMsg.content.filter((p) => p.type === "input_image");
  assertEquals(images, [{
    type: "input_image",
    image_url: "data:image/jpeg;base64,AQID",
  }]);
});

Deno.test("buildOpenRouterReq preserves summary array when replaying encrypted_content-only reasoning items", async () => {
  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Hi" }),
    toolUseTurnWithMetadata(
      { name: "ping", args: {}, id: "call_enc_1" },
      {
        type: "openrouter",
        responseId: "resp_enc_1",
        reasoningItems: [{
          type: "reasoning",
          id: "rs_enc_1",
          encrypted_content: "gAAAAABencrypted",
        }],
      },
    ),
    toolResultTurn({ toolCallId: "call_enc_1", result: "pong" }),
  ];

  const req = await buildOpenRouterReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const reasoning = req.input.find((i) => i.type === "reasoning");
  assertEquals(reasoning, {
    type: "reasoning",
    id: "rs_enc_1",
    summary: [],
    encrypted_content: "gAAAAABencrypted",
  });
});

Deno.test("openrouterAgentCaller recovers from media processing errors by stripping older media first then all media", async () => {
  const events: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "User",
      text: "Old photo",
      attachments: [{
        kind: "inline",
        mimeType: "image/jpeg",
        dataBase64: "AA==",
      }],
    }),
    ownUtteranceTurn("Got it"),
    participantUtteranceTurn({
      name: "User",
      text: "New broken photo",
      attachments: [
        {
          kind: "inline",
          mimeType: "image/webp",
          dataBase64: "bm90YW5pbWFnZQ==",
          caption: "broken.webp",
        },
      ],
    }),
  ];

  const seenRequests: OpenRouterResponseRequest[] = [];
  const caller = openrouterAgentCaller({
    provider: "openrouter",
    prompt: "Be helpful.",
    tools: [],
    maxIterations: 1,
    timezoneIANA: "UTC",
    disableStreaming: true,
  });

  const out = await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterResponse((req): Promise<OpenRouterResponseObject> => {
      seenRequests.push(req);
      const hasAnyImage = req.input.some(
        (i) =>
          i.type === "message" &&
          i.role === "user" &&
          i.content.some((p) => p.type === "input_image"),
      );
      if (hasAnyImage) {
        const err = new Error("Invalid image data: could not decode image");
        Object.assign(err, { status: 400 });
        return Promise.reject(err);
      }
      return Promise.resolve({
        id: "gen-recovered",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{
            type: "output_text",
            text: "Please resend the image in PNG or JPEG format.",
          }],
        }],
      });
    }),
  )(() => caller(events))();

  // Attempt 1: 2 images -> fails; Attempt 2: 1 image (newest kept) -> fails; Attempt 3: 0 images -> succeeds
  assertEquals(seenRequests.length, 3);
  const countImages = (req: OpenRouterResponseRequest) =>
    req.input.reduce(
      (n, item) =>
        item.type === "message" && item.role === "user"
          ? n + item.content.filter((p) => p.type === "input_image").length
          : n,
      0,
    );
  assertEquals(seenRequests.map(countImages), [2, 1, 0]);
  assertEquals(out.length, 1);
  assert(out[0].type === "own_utterance");
  assert(out[0].text.includes("resend"));
});

Deno.test("injectOpenRouterMaxPrice attaches provider.max_price to agent and genJson requests and recovers from 404 unsupported-modality routing errors", async () => {
  assertEquals(openrouterProviderForMaxPrice(undefined), undefined);
  assertEquals(openrouterProviderForMaxPrice({}), undefined);
  assertEquals(
    openrouterProviderForMaxPrice({ prompt: 0.28, completion: 0.5 }),
    { max_price: { prompt: 0.28, completion: 0.5 } },
  );

  const req = await pipe(
    injectOpenRouterAutoCostTier("low"),
    injectOpenRouterMaxPrice({ prompt: 0.28, completion: 0.5 }),
  )(async () =>
    await buildOpenRouterReq(
      "You are helpful.",
      [],
      undefined,
      "UTC",
      undefined,
    )([participantUtteranceTurn({ name: "User", text: "Hello" })])
  )();
  assertEquals(req.plugins, [{
    id: "auto-router",
    cost_tier: "low",
    excluded_models: [...defaultOpenRouterAutoExcludedModels],
  }]);
  assertEquals(req.provider, { max_price: { prompt: 0.28, completion: 0.5 } });

  const capturedJsonReqs: OpenRouterResponseRequest[] = [];
  const jsonResult = await pipe(
    injectCacher(memoryCacher({})),
    injectOpenRouterAutoCostTier("low"),
    injectOpenRouterMaxPrice({ prompt: 0.28, completion: 0.5 }),
    injectOpenRouterResponse((r): Promise<OpenRouterResponseObject> => {
      capturedJsonReqs.push(r);
      return Promise.resolve({
        id: "gen-max-price-json",
        model: "deepseek/deepseek-v4.1-flash-1017",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{
            type: "output_text",
            text: JSON.stringify({ sum: 7 }),
          }],
        }],
      });
    }),
  )(() =>
    genJson(
      { provider: "openrouter", tier: "lite" },
      "Return the sum.",
      z.object({ sum: z.number() }),
    )("3+4")
  )();
  assertEquals(jsonResult, { sum: 7 });
  assertEquals(capturedJsonReqs[0].provider, {
    max_price: { prompt: 0.28, completion: 0.5 },
  });

  // 404 from jev-router when a capped model pool lacks video support recovers by stripping the attachment
  const seenVideoReqs: OpenRouterResponseRequest[] = [];
  const videoCaller = openrouterAgentCaller({
    provider: "openrouter",
    prompt: "Be helpful.",
    tools: [],
    maxIterations: 1,
    timezoneIANA: "UTC",
    disableStreaming: true,
  });
  const videoOut = await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterMaxPrice({ prompt: 0.28, completion: 0.5 }),
    injectOpenRouterResponse((r): Promise<OpenRouterResponseObject> => {
      seenVideoReqs.push(r);
      const hasVideo = r.input.some(
        (i) =>
          i.type === "message" &&
          i.role === "user" &&
          i.content.some((p) => p.type === "input_video"),
      );
      if (hasVideo) {
        const err = new Error(
          "No jev-router pool model has an endpoint allowed by your guardrails or this request's provider preferences",
        );
        Object.assign(err, { status: 404 });
        return Promise.reject(err);
      }
      return Promise.resolve({
        id: "gen-video-fallback",
        model: "deepseek/deepseek-v4.1-flash-1017",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          content: [{
            type: "output_text",
            text: "I cannot watch video attachments directly.",
          }],
        }],
      });
    }),
  )(() =>
    videoCaller([
      participantUtteranceTurn({
        name: "User",
        text: "Watch this clip",
        attachments: [{
          kind: "inline",
          mimeType: "video/mp4",
          dataBase64: "AAAA",
          caption: "clip.mp4",
        }],
      }),
    ])
  )();
  assertEquals(seenVideoReqs.length, 2);
  assertEquals(seenVideoReqs[0].provider, {
    max_price: { prompt: 0.28, completion: 0.5 },
  });
  assertEquals(videoOut.length, 1);
  assert(videoOut[0].type === "own_utterance");
  assert(videoOut[0].text.includes("cannot watch video"));
});

Deno.test("runAgent demotes Responses commentary before synchronous tool calls while replaying reasoning and commentary phase", async () => {
  const capturedReqs: OpenRouterResponseRequest[] = [];
  const streamedChunks: string[] = [];
  const streamedThinking: string[] = [];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Update my preferences." }),
  ];

  const updateTool = tool({
    name: "update_preferences",
    description: "Update user preferences",
    parameters: z.object({ mode: z.string() }),
    handler: ({ mode }) => Promise.resolve(JSON.stringify({ updated: mode })),
  });

  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterToken("test-or-key"),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
    injectOpenRouterResponse((req): Promise<OpenRouterResponseObject> => {
      capturedReqs.push(req);
      if (capturedReqs.length === 1) {
        return Promise.resolve({
          id: "gen-commentary-1",
          model: "openai/gpt-6-luna",
          status: "completed",
          output: [
            {
              type: "reasoning",
              id: "rs_commentary_1",
              summary: [],
              encrypted_content: "enc_commentary_1",
            },
            {
              type: "message",
              role: "assistant",
              phase: "commentary",
              content: [{
                type: "output_text",
                text: "Noted, updating your search preferences.",
              }],
            },
            {
              type: "function_call",
              call_id: "call_pref_1",
              name: "update_preferences",
              arguments: JSON.stringify({ mode: "both" }),
            },
          ],
        });
      }
      return Promise.resolve({
        id: "gen-final-2",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [
          {
            type: "reasoning",
            id: "rs_final_2",
            summary: [],
            encrypted_content: "enc_final_2",
          },
          {
            type: "message",
            role: "assistant",
            phase: "final_answer",
            content: [{
              type: "output_text",
              text: "Updated your search preferences to include both options.",
            }],
          },
        ],
      });
    }),
  )(() =>
    runAgent({
      provider: "openrouter",
      prompt: "Update preferences using tools.",
      tools: [updateTool],
      maxIterations: 4,
      disableStreaming: true,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
      onStreamChunk: (chunk) => {
        streamedChunks.push(chunk);
      },
      onStreamThinkingChunk: (chunk) => {
        streamedThinking.push(chunk);
      },
    })
  )();

  assertEquals(capturedReqs.length, 2);
  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(utterances.length, 1);
  assertEquals(
    utterances[0].text,
    "Updated your search preferences to include both options.",
  );
  assert(
    history.some((e) =>
      e.type === "own_thought" &&
      e.text === "Noted, updating your search preferences."
    ),
  );
  assertEquals(streamedChunks, [
    "Updated your search preferences to include both options.",
  ]);
  assertEquals(streamedThinking, ["Noted, updating your search preferences."]);

  const turn2Input = capturedReqs[1].input;
  const replayedReasoning = turn2Input.find((i) => i.type === "reasoning");
  assert(replayedReasoning && replayedReasoning.type === "reasoning");
  assertEquals(replayedReasoning.encrypted_content, "enc_commentary_1");
  const commentaryMsg = turn2Input.find(
    (i) => i.type === "message" && i.role === "assistant",
  );
  assert(
    commentaryMsg && commentaryMsg.type === "message" &&
      commentaryMsg.role === "assistant",
  );
  assertEquals(commentaryMsg.phase, "commentary");
  assertEquals(
    commentaryMsg.content,
    [{ type: "output_text", text: "Noted, updating your search preferences." }],
  );
  assertEquals(
    turn2Input.map((i) => i.type),
    [
      "message",
      "reasoning",
      "message",
      "function_call",
      "function_call_output",
    ],
  );
});

Deno.test("runAgent keeps Responses commentary as own_utterance for deferred-only tool calls and no-tool responses", async () => {
  const deferredHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Run the background job." }),
  ];
  const deferredTool = tool({
    name: "start_job",
    description: "Starts a background job",
    parameters: z.object({}),
    handler: () => Promise.resolve(undefined),
  });

  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterToken("test-or-key"),
    injectAccessHistory(() => Promise.resolve(deferredHistory)),
    injectOutputEvent((event) => {
      deferredHistory.push(event);
      return Promise.resolve();
    }),
    injectOpenRouterResponse((): Promise<OpenRouterResponseObject> =>
      Promise.resolve({
        id: "gen-deferred-1",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [
          {
            type: "message",
            role: "assistant",
            phase: "commentary",
            content: [{
              type: "output_text",
              text: "Starting that in the background now.",
            }],
          },
          {
            type: "function_call",
            call_id: "call_job_1",
            name: "start_job",
            arguments: "{}",
          },
        ],
      })
    ),
  )(() =>
    runAgent({
      provider: "openrouter",
      prompt: "Start background jobs when asked.",
      tools: [deferredTool],
      deferredToolNames: ["start_job"],
      maxIterations: 4,
      disableStreaming: true,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
    })
  )();

  const deferredUtterances = deferredHistory.filter((e) =>
    e.type === "own_utterance"
  );
  assertEquals(deferredUtterances.length, 1);
  assertEquals(
    deferredUtterances[0].text,
    "Starting that in the background now.",
  );

  // Dynamically deferred tool (not declared in deferredToolNames) still notifies the user
  const dynamicDeferredHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Run dynamic job." }),
  ];
  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterToken("test-or-key"),
    injectAccessHistory(() => Promise.resolve(dynamicDeferredHistory)),
    injectOutputEvent((event) => {
      dynamicDeferredHistory.push(event);
      return Promise.resolve();
    }),
    injectOpenRouterResponse((): Promise<OpenRouterResponseObject> =>
      Promise.resolve({
        id: "gen-deferred-2",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [
          {
            type: "message",
            role: "assistant",
            phase: "commentary",
            content: [{
              type: "output_text",
              text: "Working on that in the background.",
            }],
          },
          {
            type: "function_call",
            call_id: "call_job_2",
            name: "start_job",
            arguments: "{}",
          },
        ],
      })
    ),
  )(() =>
    runAgent({
      provider: "openrouter",
      prompt: "Start background jobs when asked.",
      tools: [deferredTool],
      maxIterations: 4,
      disableStreaming: true,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
    })
  )();

  const dynamicDeferredUtterances = dynamicDeferredHistory.filter((e) =>
    e.type === "own_utterance"
  );
  assertEquals(dynamicDeferredUtterances.length, 1);
  assertEquals(
    dynamicDeferredUtterances[0].text,
    "Working on that in the background.",
  );

  // Commentary without any tool calls is preserved as an own_utterance
  const noToolHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Say hello." }),
  ];
  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterToken("test-or-key"),
    injectAccessHistory(() => Promise.resolve(noToolHistory)),
    injectOutputEvent((event) => {
      noToolHistory.push(event);
      return Promise.resolve();
    }),
    injectOpenRouterResponse((): Promise<OpenRouterResponseObject> =>
      Promise.resolve({
        id: "gen-notool-1",
        model: "openai/gpt-6-luna",
        status: "completed",
        output: [{
          type: "message",
          role: "assistant",
          phase: "commentary",
          content: [{ type: "output_text", text: "Hello there!" }],
        }],
      })
    ),
  )(() =>
    runAgent({
      provider: "openrouter",
      prompt: "Be helpful.",
      tools: [],
      maxIterations: 4,
      disableStreaming: true,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
    })
  )();

  const noToolUtterances = noToolHistory.filter((e) =>
    e.type === "own_utterance"
  );
  assertEquals(noToolUtterances.length, 1);
  assertEquals(noToolUtterances[0].text, "Hello there!");
});

Deno.test("runAgent with streaming OpenRouter routes phase='commentary' deltas to thinking chunks instead of user stream chunks", async () => {
  const streamedChunks: string[] = [];
  const streamedThinking: string[] = [];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Check status." }),
  ];
  const statusTool = tool({
    name: "get_status",
    description: "Get status",
    parameters: z.object({}),
    handler: () => Promise.resolve("ok"),
  });
  let turn = 0;

  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectOpenRouterToken("test-or-key"),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
    injectOpenRouterResponseStream(() => {
      turn++;
      if (turn === 1) {
        return Promise.resolve(createAsyncStream([
          {
            type: "response.output_item.added",
            output_index: 0,
            item: {
              type: "message",
              role: "assistant",
              phase: "commentary",
              content: [],
            },
          },
          {
            type: "response.output_text.delta",
            output_index: 0,
            delta: "Checking now...",
          },
          {
            type: "response.completed",
            response: {
              id: "gen-stream-1",
              model: "openai/gpt-6-luna",
              status: "completed",
              output: [
                {
                  type: "message",
                  role: "assistant",
                  phase: "commentary",
                  content: [{ type: "output_text", text: "Checking now..." }],
                },
                {
                  type: "function_call",
                  call_id: "call_status_1",
                  name: "get_status",
                  arguments: "{}",
                },
              ],
            },
          },
        ]));
      }
      return Promise.resolve(createAsyncStream([
        {
          type: "response.output_item.added",
          output_index: 0,
          item: {
            type: "message",
            role: "assistant",
            phase: "final_answer",
            content: [],
          },
        },
        {
          type: "response.output_text.delta",
          output_index: 0,
          delta: "Status is ok.",
        },
        {
          type: "response.completed",
          response: {
            id: "gen-stream-2",
            model: "openai/gpt-6-luna",
            status: "completed",
            output: [{
              type: "message",
              role: "assistant",
              phase: "final_answer",
              content: [{ type: "output_text", text: "Status is ok." }],
            }],
          },
        },
      ]));
    }),
  )(() =>
    runAgent({
      provider: "openrouter",
      prompt: "Check status with tool.",
      tools: [statusTool],
      maxIterations: 4,
      timezoneIANA: "UTC",
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
      onStreamChunk: (chunk) => {
        streamedChunks.push(chunk);
      },
      onStreamThinkingChunk: (chunk) => {
        streamedThinking.push(chunk);
      },
    })
  )();

  assertEquals(streamedChunks, ["Status is ok."]);
  assertEquals(streamedThinking, ["Checking now..."]);
  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(utterances.length, 1);
  assertEquals(utterances[0].text, "Status is ok.");
});

Deno.test("runAgent with provider='openrouter' exits in 1 call on [no response] after tool_result when user is acknowledged (plain and with reasoning)", async () => {
  const sendTool = tool({
    name: "send_notice",
    description: "Send a notice.",
    parameters: z.object({}),
    handler: () => Promise.resolve("Message delivered."),
  });
  const auditTool = tool({
    name: "log_audit",
    description: "Record an audit entry.",
    parameters: z.object({}),
    handler: () => Promise.resolve("Audit logged."),
  });

  const assertSingleCallExit = async (
    includeReasoning: boolean,
    ackKind: "utterance" | "acknowledgesUser",
  ) => {
    const history: HistoryEvent[] = ackKind === "utterance"
      ? [
        participantUtteranceTurn({ name: "User", text: "Send the update." }),
        toolUseTurn({ name: "send_notice", args: {}, id: "call_notice_1" }),
        ownUtteranceTurn("Formatted update delivered."),
        toolResultTurn({
          toolCallId: "call_notice_1",
          result: "Message delivered.",
        }),
      ]
      : [
        participantUtteranceTurn({ name: "User", text: "Send the update." }),
        toolUseTurn({ name: "send_notice", args: {}, id: "call_notice_1" }),
        toolResultTurn({
          toolCallId: "call_notice_1",
          result: "Message delivered.",
          acknowledgesUser: true,
        }),
        toolUseTurn({ name: "log_audit", args: {}, id: "call_audit_1" }),
        toolResultTurn({
          toolCallId: "call_audit_1",
          result: "Audit logged.",
        }),
      ];
    const capturedReqs: OpenRouterResponseRequest[] = [];

    await pipe(
      injectMetadataStore(noopMetadataStore),
      injectOpenRouterToken("test-or-key"),
      injectAccessHistory(() => Promise.resolve(history)),
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      }),
      injectOpenRouterResponse((req): Promise<OpenRouterResponseObject> => {
        capturedReqs.push(req);
        return Promise.resolve({
          id: `gen-noresp-${includeReasoning}-${ackKind}`,
          model: "openai/gpt-6-luna",
          status: "completed",
          output: [
            ...(includeReasoning
              ? [{
                type: "reasoning" as const,
                id: "rs_noresp_1",
                content: [{
                  type: "reasoning_text" as const,
                  text: "Delivery already finished, stay silent.",
                }],
              }]
              : []),
            {
              type: "message",
              role: "assistant",
              content: [{ type: "output_text", text: noResponseTag }],
            },
          ],
        });
      }),
    )(() =>
      runAgent({
        provider: "openrouter",
        prompt: "After sending a notice, output [no response].",
        tools: [sendTool, auditTool],
        maxIterations: 4,
        disableStreaming: true,
        timezoneIANA: "UTC",
        enableCleanActiveMemory: false,
        enableHistorySearch: false,
      })
    )();

    assertEquals(
      capturedReqs.length,
      1,
      `Expected 1 OpenRouter call (reasoning=${includeReasoning}, ackKind=${ackKind}), got ${capturedReqs.length}`,
    );
    assertEquals(
      history.filter((e) => e.type === "do_nothing").length,
      1,
    );
    assertEquals(
      history.filter((e) => e.type === "own_utterance").length,
      ackKind === "utterance" ? 1 : 0,
    );
  };

  await assertSingleCallExit(false, "acknowledgesUser");
  await assertSingleCallExit(true, "acknowledgesUser");
  await assertSingleCallExit(false, "utterance");
  await assertSingleCallExit(true, "utterance");
});
