import { assertEquals, assertRejects } from "@std/assert";
import type { GenerateContentResponse } from "@google/genai";
import type { Injector } from "@uri/inject";
import { pipe } from "gamla";
import type { OpenAI } from "openai";
import {
  emptyToolOutputPlaceholder,
  genJson,
  type HistoryEvent,
  injectAccessHistory,
  injectCacher,
  injectCallModelWrapper,
  injectGeminiToken,
  injectKimiToken,
  injectMetadataStore,
  injectOutputEvent,
  injectPromptBlockedLogger,
  invalidGenJsonMessage,
  overrideTime,
  participantUtteranceTurn,
  runAgent,
  systemNotificationPrefix,
  tool,
  z,
} from "../mod.ts";
import { injectGeminiGenerateContent } from "../src/gemini.ts";
import { injectGeminiSdkExchange } from "../src/geminiAgent.ts";
import {
  hasKimiToken,
  injectKimiChatCompletion,
  kimiModelVersion,
} from "../src/kimiJson.ts";

// When Gemini blocks a request outright (e.g. PROHIBITED_CONTENT on the prompt),
// retrying Gemini or switching to its fallback model can never succeed: every
// variant of the same payload is rejected. genJson must instead detect the
// block reason at parse time and route the structured-output call to a
// different provider (Kimi) exactly once, so callers get a schema-valid result
// instead of a misleading INVALID_ARGUMENT error after a pointless retry spiral.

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

const blockedResponse = {
  promptFeedback: { blockReason: "PROHIBITED_CONTENT" },
  // deno-lint-ignore no-explicit-any
} as any as GenerateContentResponse;

const stopResponse = (text: string) =>
  ({
    candidates: [{ finishReason: "STOP" }],
    text,
    // deno-lint-ignore no-explicit-any
  }) as any as GenerateContentResponse;

const kimiCompletion = (content: string | null) => ({
  id: "kimi-fake",
  object: "chat.completion" as const,
  created: 0,
  model: kimiModelVersion,
  choices: [{
    index: 0,
    message: {
      role: "assistant" as const,
      content,
      refusal: null,
    },
    finish_reason: "stop" as const,
    logprobs: null,
  }],
});

const schema = z.object({ answer: z.string() });

const runGenJson = (
  // deno-lint-ignore no-explicit-any
  attachments?: any[],
): Promise<z.infer<typeof schema>> =>
  genJson({ provider: "google", tier: "pro" }, "sys", schema)(
    "user",
    attachments,
  );

Deno.test("a blocked Gemini prompt routes to Kimi instead of retrying", async () => {
  let geminiCalls = 0;
  let kimiCalls = 0;
  const run = async () => {
    const result = await runGenJson();
    assertEquals(result, { answer: "kimi-ok" });
    assertEquals(geminiCalls, 1);
    assertEquals(kimiCalls, 1);
  };
  await injectGeminiToken("unused-gemini-faked")(
    injectKimiToken("unused-kimi-faked")(
      injectCacher(memoryCacher({}))(
        injectGeminiGenerateContent(() => {
          geminiCalls++;
          return Promise.resolve(blockedResponse);
        })(
          injectKimiChatCompletion((_req) => {
            kimiCalls++;
            return Promise.resolve(
              // deno-lint-ignore no-explicit-any
              kimiCompletion('{"answer":"kimi-ok"}') as any,
            );
          })(run),
        ),
      ),
    ),
  )();
});

Deno.test("an unblocked Gemini response never touches Kimi", async () => {
  let kimiCalls = 0;
  const run = async () => {
    const result = await runGenJson();
    assertEquals(result, { answer: "gemini-ok" });
    assertEquals(kimiCalls, 0);
  };
  await injectGeminiToken("unused-gemini-faked")(
    injectKimiToken("unused-kimi-faked")(
      injectCacher(memoryCacher({}))(
        injectGeminiGenerateContent(() =>
          Promise.resolve(stopResponse('{"answer":"gemini-ok"}'))
        )(
          injectKimiChatCompletion((_req) => {
            kimiCalls++;
            return Promise.resolve(kimiCompletion(null));
          })(run),
        ),
      ),
    ),
  )();
});

Deno.test("a blocked prompt with media attachments rethrows instead of losing the attachments", async () => {
  let kimiCalls = 0;
  const attachments = [{
    kind: "file",
    fileUri: "https://example.com/picture.png",
    mimeType: "image/png",
  }];
  const run = async () => {
    const error = await assertRejects(
      () => runGenJson(attachments),
      Error,
      "PROHIBITED_CONTENT",
    );
    assertEquals((error as Error).message.includes("blocked"), true);
    assertEquals(kimiCalls, 0);
  };
  await injectGeminiToken("unused-gemini-faked")(
    injectKimiToken("unused-kimi-faked")(
      injectCacher(memoryCacher({}))(
        injectGeminiGenerateContent(() => Promise.resolve(blockedResponse))(
          injectKimiChatCompletion((_req) => {
            kimiCalls++;
            return Promise.resolve(kimiCompletion('{"answer":"x"}'));
          })(run),
        ),
      ),
    ),
  )();
});

Deno.test("a schema-violating Kimi fallback result surfaces a validation error", async () => {
  const run = async () => {
    await assertRejects(
      () => runGenJson(),
      Error,
      invalidGenJsonMessage,
    );
  };
  await injectGeminiToken("unused-gemini-faked")(
    injectKimiToken("unused-kimi-faked")(
      injectCacher(memoryCacher({}))(
        injectGeminiGenerateContent(() => Promise.resolve(blockedResponse))(
          injectKimiChatCompletion((_req) =>
            Promise.resolve(
              // deno-lint-ignore no-explicit-any
              kimiCompletion('{"wrongField":1}') as any,
            )
          )(run),
        ),
      ),
    ),
  )();
});

Deno.test("a Gemini safety-blocked runAgent turn routes to Kimi instead of emitting English safetyWarningText", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "benign conversational turn that triggers false positive block",
    }),
  ];
  let geminiCalls = 0;
  let kimiCalls = 0;
  await injectGeminiToken("unused-gemini-faked")(
    injectKimiToken("unused-kimi-faked")(
      injectGeminiSdkExchange(() => {
        geminiCalls++;
        return Promise.resolve({
          parts: [],
          finishReason: undefined,
          usageMetadata: undefined,
          promptBlockReason: "PROHIBITED_CONTENT",
        });
      })(
        injectKimiChatCompletion(() => {
          kimiCalls++;
          return Promise.resolve(
            // deno-lint-ignore no-explicit-any
            kimiCompletion("Hola, estoy aquí para ayudarte.") as any,
          );
        })(
          injectAccessHistory(() => Promise.resolve(history))(
            injectOutputEvent((e) => {
              history.push(e);
              return Promise.resolve();
            })(() =>
              runAgent({
                prompt: "You are a helpful Spanish coach.",
                tools: [],
                timezoneIANA: "UTC",
                maxIterations: 2,
              })
            ),
          ),
        ),
      ),
    ),
  )();
  assertEquals(geminiCalls, 1);
  assertEquals(kimiCalls, 1);
  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(utterances.length, 1);
  assertEquals(
    utterances[0].type === "own_utterance" && utterances[0].text,
    "Hola, estoy aquí para ayudarte.",
  );
});

const kimiChatResponse = (
  message: OpenAI.Chat.Completions.ChatCompletionMessage & {
    reasoning_content?: string;
  },
  finishReason: "stop" | "tool_calls",
): OpenAI.Chat.Completions.ChatCompletion => ({
  id: "kimi-fake",
  object: "chat.completion",
  created: 0,
  model: kimiModelVersion,
  choices: [{
    index: 0,
    message,
    finish_reason: finishReason,
    logprobs: null,
  }],
});

const kimiToolCallResponse = ({
  id,
  name,
  args,
  reasoningContent,
}: {
  id: string;
  name: string;
  args: Record<string, unknown>;
  reasoningContent: string;
}): OpenAI.Chat.Completions.ChatCompletion =>
  kimiChatResponse(
    {
      role: "assistant",
      content: null,
      refusal: null,
      reasoning_content: reasoningContent,
      tool_calls: [{
        id,
        type: "function",
        function: { name, arguments: JSON.stringify(args) },
      }],
    },
    "tool_calls",
  );

const kimiStopWithReasoningResponse = (
  content: string,
  reasoningContent: string,
): OpenAI.Chat.Completions.ChatCompletion =>
  kimiChatResponse(
    {
      role: "assistant",
      content,
      refusal: null,
      reasoning_content: reasoningContent,
    },
    "stop",
  );

const noopMetadataStore = () => ({
  get: () => Promise.resolve(null),
  set: () => Promise.resolve(),
  mget: (ids: string[]) => Promise.resolve(ids.map(() => null)),
});

const isKimiEventForKey = (
  val: unknown,
): val is Record<string, unknown> & { responseId: string } =>
  typeof val === "object" &&
  val !== null &&
  "responseId" in val &&
  typeof val.responseId === "string";

const stripCacheMeta = ({
  id: _id,
  timestamp: _ts,
  ...rest
}: HistoryEvent) =>
  "modelMetadata" in rest && isKimiEventForKey(rest.modelMetadata)
    ? { ...rest, modelMetadata: { ...rest.modelMetadata, responseId: "" } }
    : rest;

Deno.test("multi-step tool loop after Gemini prompt block stays on Kimi and preserves Kimi tool history without re-blocking Gemini", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "find catalog item",
    }),
  ];
  const counts = { gemini: 0, kimi: 0, blocked: 0 };
  const observedSecondTurnMessages:
    OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [];
  const lookupTool = tool({
    name: "lookup_catalog",
    description: "Look up an item in the catalog.",
    parameters: z.object({ query: z.string() }),
    handler: ({ query }) => Promise.resolve(`Catalog match for ${query}: #42`),
  });

  await pipe(
    injectGeminiToken("unused-gemini-faked"),
    injectKimiToken("unused-kimi-faked"),
    injectMetadataStore(noopMetadataStore),
    injectPromptBlockedLogger(() => {
      counts.blocked++;
    }),
    injectGeminiSdkExchange(() => {
      counts.gemini++;
      return Promise.resolve({
        parts: [],
        finishReason: undefined,
        usageMetadata: undefined,
        promptBlockReason: "OTHER",
      });
    }),
    injectKimiChatCompletion((req) => {
      counts.kimi++;
      if (counts.kimi === 1) {
        return Promise.resolve(
          kimiToolCallResponse({
            id: "lookup_catalog_0_abc123",
            name: "lookup_catalog",
            args: { query: "item" },
            reasoningContent: "Let me check the catalog first.",
          }),
        );
      }
      observedSecondTurnMessages.push(...req.messages);
      return Promise.resolve(
        kimiStopWithReasoningResponse(
          "Found item #42.",
          "The catalog returned #42.",
        ),
      );
    }),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((e) => {
      history.push(e);
      return Promise.resolve();
    }),
  )(() =>
    runAgent({
      prompt: "You are a catalog assistant.",
      tools: [lookupTool],
      timezoneIANA: "UTC",
      maxIterations: 5,
    })
  )();

  assertEquals(counts.gemini, 1);
  assertEquals(counts.blocked, 1);
  assertEquals(counts.kimi, 2);

  const toolMessages = observedSecondTurnMessages.filter((m) =>
    m.role === "tool"
  );
  assertEquals(toolMessages.length, 1);
  assertEquals(
    typeof toolMessages[0].content === "string" &&
      toolMessages[0].content.includes("Catalog match for item: #42"),
    true,
  );

  const leakedReasoningNotifications = observedSecondTurnMessages.filter((m) =>
    m.role === "user" &&
    JSON.stringify(m.content).includes(systemNotificationPrefix) &&
    JSON.stringify(m.content).includes("Let me check the catalog first.")
  );
  assertEquals(leakedReasoningNotifications.length, 0);

  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(utterances.length, 1);
  assertEquals(
    utterances[0].type === "own_utterance" && utterances[0].text,
    "Found item #42.",
  );
});

Deno.test("follow-up runAgent turn preserves prior Kimi tool calls when Gemini blocks again and marks empty tool output explicitly", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "find missing item",
    }),
  ];
  const counts = { kimi: 0 };
  const followUpMessages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] =
    [];
  const lookupTool = tool({
    name: "lookup_catalog",
    description: "Look up an item in the catalog.",
    parameters: z.object({ query: z.string() }),
    handler: () => Promise.resolve(""),
  });

  const runOnce = () =>
    pipe(
      injectGeminiToken("unused-gemini-faked"),
      injectKimiToken("unused-kimi-faked"),
      injectMetadataStore(noopMetadataStore),
      injectGeminiSdkExchange(() =>
        Promise.resolve({
          parts: [],
          finishReason: undefined,
          usageMetadata: undefined,
          promptBlockReason: "OTHER",
        })
      ),
      injectKimiChatCompletion((req) => {
        counts.kimi++;
        if (counts.kimi === 1) {
          return Promise.resolve(
            kimiToolCallResponse({
              id: "lookup_catalog_0_empty1",
              name: "lookup_catalog",
              args: { query: "missing" },
              reasoningContent: "Searching catalog.",
            }),
          );
        }
        if (counts.kimi === 2) {
          return Promise.resolve(
            kimiStopWithReasoningResponse(
              "Nothing matched that query.",
              "Result was empty.",
            ),
          );
        }
        followUpMessages.push(...req.messages);
        return Promise.resolve(
          kimiStopWithReasoningResponse(
            "Still no matches in the catalog.",
            "Prior search already returned empty.",
          ),
        );
      }),
      injectAccessHistory(() => Promise.resolve(history)),
      injectOutputEvent((e) => {
        history.push(e);
        return Promise.resolve();
      }),
    )(() =>
      runAgent({
        prompt: "You are a catalog assistant.",
        tools: [lookupTool],
        timezoneIANA: "UTC",
        maxIterations: 5,
      })
    )();

  await runOnce();
  history.push(
    participantUtteranceTurn({
      name: "user",
      text: "check again",
    }),
  );
  await runOnce();

  assertEquals(counts.kimi, 3);
  const toolMessages = followUpMessages.filter((m) => m.role === "tool");
  assertEquals(toolMessages.length, 1);
  assertEquals(
    typeof toolMessages[0].content === "string" &&
      toolMessages[0].content.startsWith(emptyToolOutputPlaceholder),
    true,
  );
});

Deno.test("cached callModelWrapper replay of a Gemini-blocked Kimi fallback turn keeps subsequent turns on moonshot", async () => {
  const callModelCache = new Map<string, HistoryEvent[]>();
  const counts = { gemini: 0, kimi: 0 };
  const lookupTool = tool({
    name: "lookup_catalog",
    description: "Look up an item in the catalog.",
    parameters: z.object({ query: z.string() }),
    handler: ({ query }) => Promise.resolve(`Match for ${query}: #7`),
  });

  const runOnce = () =>
    overrideTime(() => 1_000_000)(() => {
      const history: HistoryEvent[] = [
        participantUtteranceTurn({ name: "user", text: "find item 7" }),
      ];
      return pipe(
        injectGeminiToken("unused-gemini-faked"),
        injectKimiToken("unused-kimi-faked"),
        injectMetadataStore(noopMetadataStore),
        injectCallModelWrapper(({ provider, inner }) => async (events) => {
          const key = `${provider ?? "google"}:${
            JSON.stringify(events.map(stripCacheMeta))
          }`;
          const hit = callModelCache.get(key);
          if (hit) return hit;
          const fresh = await inner(events);
          callModelCache.set(key, fresh);
          return fresh;
        }),
        injectGeminiSdkExchange(() => {
          counts.gemini++;
          return Promise.resolve({
            parts: [],
            finishReason: undefined,
            usageMetadata: undefined,
            promptBlockReason: "OTHER",
          });
        }),
        injectKimiChatCompletion(() => {
          counts.kimi++;
          if (counts.kimi === 1) {
            return Promise.resolve(
              kimiToolCallResponse({
                id: "lookup_catalog_0_cached",
                name: "lookup_catalog",
                args: { query: "7" },
                reasoningContent: "Checking item 7.",
              }),
            );
          }
          return Promise.resolve(
            kimiStopWithReasoningResponse("Item #7 found.", "Got #7."),
          );
        }),
        injectAccessHistory(() => Promise.resolve(history)),
        injectOutputEvent((e) => {
          history.push(e);
          return Promise.resolve();
        }),
      )(() =>
        runAgent({
          prompt: "You are a catalog assistant.",
          tools: [lookupTool],
          timezoneIANA: "UTC",
          maxIterations: 5,
        })
      )();
    })();

  await runOnce();
  assertEquals(counts.gemini, 1);
  assertEquals(counts.kimi, 2);

  await runOnce();
  assertEquals(counts.gemini, 1);
  assertEquals(counts.kimi, 2);
});

Deno.test("mid-run Gemini safety block after parallel tool calls routes to Kimi with coalesced tool_calls and preserved Gemini thought reasoning", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "Check page content and active tab, then summarize.",
    }),
  ];
  const counts = { gemini: 0, kimi: 0 };
  const capturedKimiMessages:
    OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [];
  const getContentTool = tool({
    name: "get_content",
    description: "Read current page text.",
    parameters: z.object({ sessionId: z.string() }),
    handler: () => Promise.resolve("Dashboard settings page loaded."),
  });
  const switchTabTool = tool({
    name: "switch_tab",
    description: "Inspect active tab.",
    parameters: z.object({ sessionId: z.string() }),
    handler: () => Promise.resolve("[0] Settings (active)"),
  });

  await pipe(
    injectGeminiToken("unused-gemini-faked"),
    injectKimiToken("unused-kimi-faked"),
    injectMetadataStore(noopMetadataStore),
    injectGeminiSdkExchange(() => {
      counts.gemini++;
      if (counts.gemini === 1) {
        return Promise.resolve({
          parts: [
            {
              thought: true,
              text: "I should inspect both the page content and active tab.",
            },
            {
              functionCall: {
                id: "call-content-1",
                name: "get_content",
                args: { sessionId: "sess-1" },
              },
            },
            {
              functionCall: {
                id: "call-tab-2",
                name: "switch_tab",
                args: { sessionId: "sess-1" },
              },
            },
          ],
          finishReason: "STOP",
          usageMetadata: undefined,
          promptBlockReason: undefined,
        });
      }
      return Promise.resolve({
        parts: [],
        finishReason: "PROHIBITED_CONTENT",
        usageMetadata: undefined,
        promptBlockReason: undefined,
      });
    }),
    injectKimiChatCompletion((req) => {
      counts.kimi++;
      capturedKimiMessages.push(...req.messages);
      return Promise.resolve(
        kimiStopWithReasoningResponse(
          "The Settings tab is active and the dashboard settings page is loaded.",
          "Both tool outputs show the Settings tab.",
        ),
      );
    }),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((e) => {
      history.push(e);
      return Promise.resolve();
    }),
  )(() =>
    runAgent({
      prompt: "You are a browser helper.",
      tools: [getContentTool, switchTabTool],
      timezoneIANA: "UTC",
      maxIterations: 5,
    })
  )();

  assertEquals(counts.gemini, 2);
  assertEquals(counts.kimi, 1);

  const assistantToolMsgs = capturedKimiMessages.filter(
    (m): m is OpenAI.Chat.Completions.ChatCompletionAssistantMessageParam & {
      reasoning_content?: string;
    } =>
      m.role === "assistant" && Array.isArray(m.tool_calls) &&
      m.tool_calls.length > 0,
  );
  assertEquals(assistantToolMsgs.length, 1);
  assertEquals(
    assistantToolMsgs[0].tool_calls?.map((tc) => tc.function.name),
    ["get_content", "switch_tab"],
  );
  assertEquals(
    assistantToolMsgs[0].reasoning_content,
    "I should inspect both the page content and active tab.",
  );

  const assistantIdx = capturedKimiMessages.indexOf(assistantToolMsgs[0]);
  assertEquals(capturedKimiMessages[assistantIdx + 1]?.role, "tool");
  assertEquals(capturedKimiMessages[assistantIdx + 2]?.role, "tool");

  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(utterances.length, 1);
  assertEquals(
    utterances[0].type === "own_utterance" && utterances[0].text,
    "The Settings tab is active and the dashboard settings page is loaded.",
  );
});

Deno.test("Kimi fallback errors after a Gemini safety block are logged instead of silently swallowed", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "user",
      text: "Trigger fallback error logging.",
    }),
  ];
  const loggedErrors: unknown[][] = [];
  const originalConsoleError = console.error;
  console.error = (...args: unknown[]) => {
    loggedErrors.push(args);
  };
  try {
    await pipe(
      injectGeminiToken("unused-gemini-faked"),
      injectKimiToken("unused-kimi-faked"),
      injectMetadataStore(noopMetadataStore),
      injectGeminiSdkExchange(() =>
        Promise.resolve({
          parts: [],
          finishReason: undefined,
          usageMetadata: undefined,
          promptBlockReason: "PROHIBITED_CONTENT",
        })
      ),
      injectKimiChatCompletion(() =>
        Promise.reject(new Error("Kimi HTTP 400: invalid message format"))
      ),
      injectAccessHistory(() => Promise.resolve(history)),
      injectOutputEvent((e) => {
        history.push(e);
        return Promise.resolve();
      }),
    )(() =>
      runAgent({
        prompt: "You are a helpful assistant.",
        tools: [],
        timezoneIANA: "UTC",
        maxIterations: 2,
      })
    )();
  } finally {
    console.error = originalConsoleError;
  }

  assertEquals(
    loggedErrors.some((args) =>
      String(args[0]).includes("Kimi fallback") &&
      String(args[1]).includes("Kimi HTTP 400")
    ),
    true,
  );
});

Deno.test("hasKimiToken returns false for whitespace-only strings and empty lazy proxies", async () => {
  const emptyLazyProxy = new Proxy({}, {
    get: (_, prop) =>
      prop === "toString" || prop === "valueOf" || prop === Symbol.toPrimitive
        ? () => ""
        : undefined,
  }) as unknown as string;

  assertEquals(await injectKimiToken("   ")(hasKimiToken)(), false);
  assertEquals(await injectKimiToken(emptyLazyProxy)(hasKimiToken)(), false);
  assertEquals(await injectKimiToken("sk-real-key")(hasKimiToken)(), true);
});
