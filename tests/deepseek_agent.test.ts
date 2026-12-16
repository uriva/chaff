import { assert, assertEquals } from "@std/assert";
import type { Injector } from "@uri/inject";
import { pipe } from "gamla";
import {
  deepseekModelVersion,
  genJson,
  type HistoryEvent,
  injectAccessHistory,
  injectCacher,
  injectDeepSeekModel,
  injectDeepSeekResponse,
  injectDeepSeekResponseStream,
  injectDeepSeekToken,
  injectMetadataStore,
  injectOutputEvent,
  injectTokenUsage,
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
  buildDeepSeekReq,
  deepseekAgentCaller,
  type DeepSeekMetadata,
  maxDeepSeekCallIdLength,
  normalizeDeepSeekCallId,
  thinkingLevelToDeepSeekEffort,
} from "../src/deepseekAgent.ts";
import type {
  DeepSeekResponseObject,
  DeepSeekResponseRequest,
  DeepSeekStreamEvent,
} from "../src/deepseekJson.ts";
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
  events: DeepSeekStreamEvent[],
): AsyncIterable<DeepSeekStreamEvent> {
  for (const event of events) {
    yield event;
  }
};

Deno.test("buildDeepSeekReq defaults to deepseek-flash, stateless mode, and maps ThinkingLevel", async () => {
  const events = [participantUtteranceTurn({ name: "Alice", text: "Hi" })];
  const weatherTool = tool({
    name: "get_weather",
    description: "Get weather",
    parameters: z.object({ city: z.string() }),
    handler: () => Promise.resolve("Sunny"),
  });

  const defaultReq = await buildDeepSeekReq(
    "You are helpful.",
    [weatherTool],
    undefined,
    "UTC",
    undefined,
  )(events);

  assertEquals(defaultReq.model, deepseekModelVersion);
  assertEquals(defaultReq.store, false);
  assertEquals(defaultReq.reasoning, undefined);
  assertEquals(defaultReq.tools?.length, 1);
  assertEquals(defaultReq.tools?.[0].type, "function");
  assertEquals(defaultReq.tools?.[0].name, "get_weather");
  assert(!("include" in defaultReq));
  assert(!("prompt_cache_retention" in defaultReq));

  assertEquals(thinkingLevelToDeepSeekEffort(ThinkingLevel.MINIMAL), "minimal");
  assertEquals(thinkingLevelToDeepSeekEffort(ThinkingLevel.LOW), "low");
  assertEquals(thinkingLevelToDeepSeekEffort(ThinkingLevel.MEDIUM), "medium");
  assertEquals(thinkingLevelToDeepSeekEffort(ThinkingLevel.HIGH), "high");
  assertEquals(thinkingLevelToDeepSeekEffort(undefined), undefined);

  const lowReq = await buildDeepSeekReq(
    "You are helpful.",
    [weatherTool],
    undefined,
    "UTC",
    4000,
    undefined,
    true,
    ThinkingLevel.LOW,
  )(events);

  assertEquals(lowReq.reasoning, { effort: "low" });
  assertEquals(lowReq.max_output_tokens, 4000);
  assertEquals(lowReq.tools, undefined);
});

Deno.test("buildDeepSeekReq replays reasoning items once per response, tags commentary, and pairs tool outputs", async () => {
  const reasoningItem = {
    type: "reasoning" as const,
    id: "rs_1",
    content: [{ type: "reasoning_text" as const, text: "Check weather first" }],
    encrypted_content: "enc-ds-1",
  };
  const turnMeta: DeepSeekMetadata = {
    type: "deepseek",
    responseId: "resp_1",
    reasoningItems: [reasoningItem],
    phase: "commentary",
  };
  const callMeta: DeepSeekMetadata = {
    type: "deepseek",
    responseId: "resp_1",
  };

  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "Check weather" }),
    ownThoughtTurnWithMetadata("Check weather first", {
      type: "deepseek",
      responseId: "resp_1",
    }),
    ownUtteranceTurnWithMetadata("Checking now...", turnMeta),
    toolUseTurnWithMetadata(
      { name: "get_weather", args: { city: "Rome" }, id: "call_1" },
      callMeta,
    ),
    toolResultTurn({ toolCallId: "call_1", result: "22C sunny" }),
    ownUtteranceTurn("It is 22C and sunny in Rome."),
    ownThoughtTurn("System reminder: be concise"),
  ];

  const req = await buildDeepSeekReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const types = req.input.map((item) => item.type);
  assertEquals(types, [
    "message",
    "reasoning",
    "message",
    "function_call",
    "function_call_output",
    "message",
    "message",
  ]);

  assertEquals(req.input[1], reasoningItem);

  const commentaryMsg = req.input[2];
  assertEquals(commentaryMsg.type, "message");
  if (commentaryMsg.type === "message" && commentaryMsg.role === "assistant") {
    assertEquals(commentaryMsg.phase, "commentary");
  }

  const systemNotifMsg = req.input[6];
  assertEquals(systemNotifMsg.type, "message");
  if (systemNotifMsg.type === "message" && systemNotifMsg.role === "user") {
    const firstPart = systemNotifMsg.content[0];
    assertEquals(firstPart.type, "input_text");
    if (firstPart.type === "input_text") {
      assert(firstPart.text.includes("System reminder: be concise"));
    }
  }
});

Deno.test("buildDeepSeekReq keeps images as input_image and degrades unsupported audio/PDF to text placeholders", async () => {
  const pngBytes = new Uint8Array([137, 80, 78, 71]);
  const fakeAudioBytes = new Uint8Array([1, 2, 3, 4]);
  const textBytes = new TextEncoder().encode("hello world");

  const events: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "Alice",
      text: "Check attachments",
      attachments: [
        {
          kind: "inline",
          mimeType: "image/png",
          dataBase64: encodeBase64(pngBytes),
        },
        {
          kind: "inline",
          mimeType: "audio/mpeg",
          dataBase64: encodeBase64(fakeAudioBytes),
          caption: "voice.mp3",
        },
        {
          kind: "inline",
          mimeType: "application/pdf",
          dataBase64: encodeBase64(fakeAudioBytes),
          caption: "report.pdf",
        },
        {
          kind: "inline",
          mimeType: "text/plain",
          dataBase64: encodeBase64(textBytes),
          caption: "note.txt",
        },
      ],
    }),
  ];

  const req = await buildDeepSeekReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const userMsg = req.input[0];
  assertEquals(userMsg.type, "message");
  if (userMsg.type === "message" && userMsg.role === "user") {
    assertEquals(userMsg.content[1].type, "input_image");
    assertEquals(userMsg.content[2], {
      type: "input_text",
      text: "[Attachment: voice.mp3]",
    });
    assertEquals(userMsg.content[3], {
      type: "input_text",
      text: "[Attachment: report.pdf]",
    });
    assertEquals(userMsg.content[4], {
      type: "input_text",
      text: "[Attachment: note.txt (text/plain)]\nhello world",
    });
  }
});

Deno.test("buildDeepSeekReq normalizes oversized call_ids consistently", async () => {
  const longId = `call_${"a".repeat(90)}`;
  const normalized = normalizeDeepSeekCallId(longId);
  assert(normalized.length <= maxDeepSeekCallIdLength);
  assertEquals(normalized, normalizeDeepSeekCallId(longId));

  const req = await buildDeepSeekReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )([
    participantUtteranceTurn({ name: "Alice", text: "Run" }),
    toolUseTurn({ name: "ping", args: {}, id: longId }),
    toolResultTurn({ toolCallId: longId, result: "pong" }),
  ]);

  const callItem = req.input.find((i) => i.type === "function_call");
  const outItem = req.input.find((i) => i.type === "function_call_output");
  assert(callItem && callItem.type === "function_call");
  assert(outItem && outItem.type === "function_call_output");
  assertEquals(callItem.call_id, normalized);
  assertEquals(outItem.call_id, normalized);
});

Deno.test("deepseekAgentCaller streams reasoning_text and output_text, retries 503, and runs multi-turn tools", async () => {
  const capturedReqs: DeepSeekResponseRequest[] = [];
  let attempts = 0;

  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "What is 6 * 7?" }),
  ];

  const calcTool = tool({
    name: "multiply",
    description: "Multiply two numbers",
    parameters: z.object({ a: z.number(), b: z.number() }),
    handler: ({ a, b }) => Promise.resolve(String(a * b)),
  });

  await pipe(
    injectDeepSeekToken("test-ds-token"),
    injectMetadataStore(noopMetadataStore),
    injectAccessHistory(() => Promise.resolve([...history])),
    injectOutputEvent((e) => {
      history.push(e);
      return Promise.resolve();
    }),
    injectDeepSeekResponseStream((req) => {
      capturedReqs.push(req);
      attempts++;
      if (attempts === 1) {
        return Promise.resolve(
          createAsyncStream([
            {
              type: "response.failed",
              response: {
                id: "resp_fail",
                status: "failed",
                error: { code: "service_overloaded", message: "try again" },
              },
            },
          ]),
        );
      }
      if (attempts === 2) {
        const finalResp: DeepSeekResponseObject = {
          id: "resp_tool",
          status: "completed",
          output: [
            {
              type: "reasoning",
              id: "rs_tool",
              content: [{ type: "reasoning_text", text: "Need multiply tool" }],
              encrypted_content: "enc-tool-1",
            },
            {
              type: "message",
              role: "assistant",
              phase: "commentary",
              content: [{ type: "output_text", text: "Calculating..." }],
            },
            {
              type: "function_call",
              call_id: "call_mul_1",
              name: "multiply",
              arguments: '{"a":6,"b":7}',
            },
          ],
          usage: {
            input_tokens: 100,
            output_tokens: 40,
            total_tokens: 140,
            input_tokens_details: { cached_tokens: 50 },
            output_tokens_details: { reasoning_tokens: 20 },
          },
        };
        return Promise.resolve(
          createAsyncStream([
            { type: "response.reasoning_text.delta", delta: "Need multiply" },
            { type: "response.output_text.delta", delta: "Calculating..." },
            { type: "response.completed", response: finalResp },
          ]),
        );
      }
      const finalAnswer: DeepSeekResponseObject = {
        id: "resp_done",
        status: "completed",
        output: [
          {
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: "6 * 7 is 42." }],
          },
        ],
      };
      return Promise.resolve(
        createAsyncStream([
          { type: "response.output_text.delta", delta: "6 * 7 is 42." },
          { type: "response.completed", response: finalAnswer },
        ]),
      );
    }),
  )(() =>
    runAgent({
      provider: "deepseek",
      prompt: "You are a calculator assistant.",
      tools: [calcTool],
      timezoneIANA: "UTC",
      maxIterations: 5,
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
    })
  )();

  assertEquals(attempts, 3);
  assertEquals(capturedReqs.length, 3);
  assert(
    capturedReqs[2].input.some((item) => item.type === "reasoning"),
    "Second turn should replay reasoning item from first turn",
  );
  assert(
    capturedReqs[2].input.some(
      (item) =>
        item.type === "message" &&
        item.role === "assistant" &&
        item.phase === "commentary",
    ),
    "Second turn should replay commentary phase from first turn",
  );
  const ownUtterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(ownUtterances.length, 1);
  assert(ownUtterances[0].text.includes("6 * 7 is 42."));
});

Deno.test("deepseekAgentCaller handles noResponseTag, context-limit retry, genJson, and reports token usage", async () => {
  const usageRecords: { usage: TokenUsage; model: string }[] = [];
  const store: Record<string, unknown> = {};
  let overflowAttempt = 0;

  const noResponseHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "ok" }),
  ];

  await pipe(
    injectDeepSeekToken("test-ds-token"),
    injectMetadataStore(noopMetadataStore),
    injectAccessHistory(() => Promise.resolve(noResponseHistory)),
    injectOutputEvent((event) => {
      noResponseHistory.push(event);
      return Promise.resolve();
    }),
    injectTokenUsage((usage, model) => {
      usageRecords.push({ usage, model });
      return Promise.resolve();
    }),
    injectDeepSeekResponse(() =>
      Promise.resolve({
        id: "resp_noop",
        status: "completed",
        output: [
          {
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: noResponseTag }],
          },
        ],
        usage: {
          input_tokens: 1200,
          output_tokens: 150,
          total_tokens: 1350,
          input_tokens_details: { cached_tokens: 900 },
          output_tokens_details: { reasoning_tokens: 100 },
        },
      })
    ),
  )(() =>
    runAgent({
      provider: "deepseek",
      prompt: "Test",
      tools: [],
      timezoneIANA: "UTC",
      maxIterations: 5,
      disableStreaming: true,
      enableCleanActiveMemory: false,
      enableHistorySearch: false,
    })
  )();

  assertEquals(
    noResponseHistory.filter((e) => e.type === "do_nothing").length,
    1,
  );
  assertEquals(
    noResponseHistory.filter((e) => e.type === "own_utterance").length,
    0,
  );
  assertEquals(usageRecords, [
    {
      model: deepseekModelVersion,
      usage: {
        promptTokenCount: 1200,
        cachedContentTokenCount: 900,
        candidatesTokenCount: 50,
        thoughtsTokenCount: 100,
        totalTokenCount: 1350,
      },
    },
  ]);

  const overflowRes = await pipe(
    injectDeepSeekToken("test-ds-token"),
    injectMetadataStore(noopMetadataStore),
    injectDeepSeekModel("deepseek-flash"),
    injectDeepSeekResponse((req) => {
      overflowAttempt++;
      if (overflowAttempt === 1) {
        const err = new Error("maximum context length exceeded");
        Object.assign(err, { status: 400 });
        return Promise.reject(err);
      }
      assert(req.input.length < 4);
      return Promise.resolve({
        id: "resp_recovered",
        status: "completed",
        output: [
          {
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: "Recovered." }],
          },
        ],
      });
    }),
  )(() =>
    deepseekAgentCaller({
      provider: "deepseek",
      prompt: "Test",
      tools: [],
      timezoneIANA: "UTC",
      maxIterations: 5,
      disableStreaming: true,
    })([
      participantUtteranceTurn({ name: "Alice", text: "1" }),
      ownUtteranceTurn("2"),
      participantUtteranceTurn({ name: "Alice", text: "3" }),
      ownUtteranceTurn("4"),
    ])
  )();

  assertEquals(overflowAttempt, 2);
  assert(
    overflowRes.some((e) =>
      e.type === "own_utterance" && e.text === "Recovered."
    ),
  );

  const schema = z.object({ answer: z.number() });
  const jsonResult = await pipe(
    injectDeepSeekToken("test-ds-token"),
    injectCacher(memoryCacher(store)),
    injectDeepSeekResponse(() =>
      Promise.resolve({
        id: "resp_json",
        status: "completed",
        output_text: '{"answer":42}',
      })
    ),
  )(() =>
    genJson(
      { provider: "deepseek", disableDecisionRouting: true, tier: "lite" },
      "Return JSON",
      schema,
    )("What is the answer?")
  )();

  assertEquals(jsonResult, { answer: 42 });
});

Deno.test("buildDeepSeekReq ignores foreign provider metadata and preserves sequential tool-call/output turn boundaries", async () => {
  const foreignMetaReasoning = {
    type: "reasoning",
    id: "rs_meta_foreign",
    summary: [{ type: "summary_text", text: "Meta thought" }],
    encrypted_content: "meta-encrypted-blob",
  };
  const dsReasoning1 = {
    type: "reasoning" as const,
    id: "rs_ds_1",
    content: [{ type: "reasoning_text" as const, text: "Step 1 thought" }],
  };
  const dsReasoning2 = {
    type: "reasoning" as const,
    id: "rs_ds_2",
    content: [{ type: "reasoning_text" as const, text: "Step 2 thought" }],
  };

  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "Do two steps" }),
    // Previous turn came from Meta (foreign provider) — its reasoning MUST NOT leak to DeepSeek
    ownUtteranceTurnWithMetadata("Previous reply", {
      type: "meta",
      responseId: "meta_resp_1",
      reasoningItems: [foreignMetaReasoning],
      phase: "commentary",
    }),
    // Two sequential DeepSeek tool calls with NO assistant message in between
    toolUseTurnWithMetadata(
      { name: "step_one", args: {}, id: "call_step_1" },
      {
        type: "deepseek",
        responseId: "ds_resp_1",
        reasoningItems: [dsReasoning1],
      },
    ),
    toolResultTurn({ toolCallId: "call_step_1", result: "res 1" }),
    toolUseTurnWithMetadata(
      { name: "step_two", args: {}, id: "call_step_2" },
      {
        type: "deepseek",
        responseId: "ds_resp_2",
        reasoningItems: [dsReasoning2],
      },
    ),
    toolResultTurn({ toolCallId: "call_step_2", result: "res 2" }),
  ];

  const req = await buildDeepSeekReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  // Foreign Meta reasoning must NOT be present
  assert(
    !req.input.some(
      (i) => i.type === "reasoning" && i.id === "rs_meta_foreign",
    ),
    "Foreign Meta reasoning must not be replayed to DeepSeek",
  );

  // Sequential turns must stay strictly paired:
  // reasoning_1 -> function_call_1 -> function_call_output_1 -> reasoning_2 -> function_call_2 -> function_call_output_2
  const types = req.input.map((i) => i.type);
  assertEquals(types, [
    "message",
    "message",
    "reasoning",
    "function_call",
    "function_call_output",
    "reasoning",
    "function_call",
    "function_call_output",
  ]);
});

Deno.test("buildDeepSeekReq attaches placeholder reasoning_text before synthetic or unreasoned tool calls in active thinking turn", async () => {
  const dsReasoning = {
    type: "reasoning" as const,
    id: "rs_real",
    content: [{ type: "reasoning_text" as const, text: "Real model thought" }],
  };

  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "Older turn" }),
    toolUseTurn({ name: "old_tool", args: {}, id: "auto-clean-old" }),
    toolResultTurn({ toolCallId: "auto-clean-old", result: "Cleaned old" }),
    ownUtteranceTurn("Done earlier."),
    participantUtteranceTurn({ name: "Alice", text: "What is happening?" }),
    // Synthetic platform tool calls after last user message (no modelMetadata / reasoning)
    toolUseTurn({
      name: "clean_active_memory",
      args: {},
      id: "auto-clean-active-1",
    }),
    toolResultTurn({ toolCallId: "auto-clean-active-1", result: "Cleaned 1" }),
    toolUseTurn({
      name: "clean_active_memory",
      args: {},
      id: "auto-clean-active-2",
    }),
    toolResultTurn({ toolCallId: "auto-clean-active-2", result: "Cleaned 2" }),
    // Followed by a real model tool call with its own reasoning
    toolUseTurnWithMetadata(
      { name: "search", args: { q: "events" }, id: "call_real_1" },
      {
        type: "deepseek",
        responseId: "resp_real_1",
        reasoningItems: [dsReasoning],
      },
    ),
    toolResultTurn({ toolCallId: "call_real_1", result: "Found 2 events" }),
  ];

  const req = await buildDeepSeekReq(
    "You are helpful.",
    [],
    undefined,
    "UTC",
    undefined,
    undefined,
    false,
    ThinkingLevel.LOW,
  )(events);

  const lastUserIdx = req.input.findLastIndex(
    (item) => item.type === "message" && item.role === "user",
  );
  const activeTail = req.input.slice(lastUserIdx + 1);
  assertEquals(activeTail.map((i) => i.type), [
    "reasoning",
    "function_call",
    "function_call_output",
    "reasoning",
    "function_call",
    "function_call_output",
    "reasoning",
    "function_call",
    "function_call_output",
  ]);
  // Historical turn before last user message should NOT get synthetic reasoning injected
  const historicalBeforeUser = req.input.slice(0, lastUserIdx);
  assert(
    !historicalBeforeUser.some((i) => i.type === "reasoning"),
    "Older turns before last user message should not have synthetic reasoning injected",
  );
});
