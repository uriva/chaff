import type { Injector } from "@uri/inject";
import { pipe } from "gamla";
import { cache, waitAllWrites } from "rmmbr";
import { z } from "zod/v4";
import {
  accessAnthropicModel,
  injectAnthropicToken,
  injectCacher,
  injectDeepSeekToken,
  injectGeminiToken,
  injectKimiToken,
  injectMetaToken,
  injectOpenAiToken,
  injectOpenRouterModel,
  injectOpenRouterToken,
  overrideIdGenerator,
  overrideTime,
  runAgent,
  tool,
} from "./mod.ts";
import {
  type AgentSpec,
  type CallModelWrapper,
  generateTimestamp,
  type HistoryEvent,
  injectAccessHistory,
  injectCallModelWrapper,
  injectMetadataStore,
  injectOutputEvent,
  learnSkillToolName,
  type ToolReturn,
  waitAllPreModelDecisions,
} from "./src/agent.ts";

// Deterministic id generation so rmmbr cache keys are stable across runs.
// We do NOT override timestamp here — tests that care about time should
// override it explicitly (see `pipe(injectSecrets, overrideTime(...))`).
// Non-overriding tests will have wall-clock timestamps, which means their
// cache keys churn and they effectively run uncached — acceptable for now.
const makeCounter = (prefix: string) => {
  let n = 0;
  return () => `${prefix}-${++n}`;
};

const requireEnv = (name: string) => {
  const v = Deno.env.get(name);
  if (!v) throw new Error(`Missing required env var: ${name}`);
  return v;
};

const rmmbrToken = requireEnv("RMMBR_TOKEN");

// Forces every cache site to pass an explicit customKeyFn. rmmbr's default
// key function hashes the raw args, which silently includes non-deterministic
// fields (timestamps, random ids) — causing cache-miss storms that waste API
// dollars on every CI run. Crashing loudly when no customKeyFn is given is
// cheaper than learning about it from a bill.
const rmmbrCacheWithKey = <Args extends unknown[], R>(
  cacheId: string,
  customKeyFn: (...args: Args) => unknown,
  fn: (...args: Args) => Promise<R>,
): (...args: Args) => Promise<R> => {
  if (!customKeyFn) {
    throw new Error(
      `rmmbrCacheWithKey(${cacheId}) requires an explicit customKeyFn; ` +
        "without one, rmmbr would hash all args (including any timestamps " +
        "or random ids) and every call would miss the cache.",
    );
  }
  return cache({
    cacheId,
    ttl: 60 * 60 * 24 * 30,
    url: "https://rmmbr.net",
    token: rmmbrToken,
    customKeyFn: customKeyFn as (...args: unknown[]) => unknown,
  })(fn as (...args: unknown[]) => Promise<R>) as (
    ...args: Args
  ) => Promise<R>;
};

// Strip timestamps and (randomly-generated) ids before hashing so stable
// content → stable key. Only the content that semantically identifies a
// model request is kept.
const eventsCacheKey = (events: HistoryEvent[]) =>
  events.map(({ id: _id, timestamp: _ts, ...rest }) => rest);

const cachingCallModelWrapper: CallModelWrapper = (
  { provider, systemPrompt, disableTools, inner },
) => {
  const cached = rmmbrCacheWithKey(
    `callModel-${provider ?? "google"}-v6`,
    // Include the system prompt in the key: it carries the full skill/
    // instruction text, so an edited skill must invalidate the cache even when
    // the history events are byte-identical. Without this, skill changes are
    // invisible to cached test runs.
    (events: HistoryEvent[]) => ({
      systemPrompt,
      events: eventsCacheKey(events),
      ...(disableTools ? { toolMode: "disabled" } : {}),
      ...(provider === "openrouter" && optionalOpenRouterModel
        ? { openrouterModel: optionalOpenRouterModel }
        : {}),
      ...(provider === "anthropic"
        ? { anthropicModel: accessAnthropicModel() }
        : {}),
    }),
    (events: HistoryEvent[]) => {
      const maxTs = events.reduce((max, e) => Math.max(max, e.timestamp), 0);
      return pipe(
        overrideIdGenerator(makeCounter("model-id")),
        overrideTime(() => maxTs),
      )(() => inner(events))();
    },
  );
  return async (events) => {
    const maxInputTs = events.reduce(
      (max, e) => Math.max(max, e.timestamp),
      0,
    );
    const outputEvents = await cached(events);
    return outputEvents.map((e, i) => ({
      ...e,
      timestamp: Math.max(generateTimestamp(), maxInputTs + i + 1),
    }));
  };
};

const flushRmmbr = (f: () => Promise<void>) => async () => {
  try {
    await f();
  } finally {
    await waitAllPreModelDecisions();
    await waitAllWrites();
  }
};

// Fresh id counter per test so each test produces the same sequence of ids
// regardless of ordering with other tests.
const injectDeterministic = (f: () => Promise<void>) => () =>
  overrideIdGenerator(makeCounter("id"))(f)();

const rmmbrCacher = (cacheId: string, ttlSeconds?: number) =>
  cache({
    cacheId,
    ttl: ttlSeconds ??
      (cacheId.includes("upload") ? 60 * 60 * 24 : 60 * 60 * 24 * 30),
    url: "https://rmmbr.net",
    token: rmmbrToken,
  }) as Injector;

const optionalMetaToken = Deno.env.get("MODEL_API_KEY") ??
  Deno.env.get("META_API_KEY");

const injectOptionalMetaToken: Injector = optionalMetaToken
  ? injectMetaToken(optionalMetaToken)
  : ((f) => f) as Injector;

const optionalDeepSeekToken = Deno.env.get("DEEPSEEK_API_KEY");

const injectOptionalDeepSeekToken: Injector = optionalDeepSeekToken
  ? injectDeepSeekToken(optionalDeepSeekToken)
  : ((f) => f) as Injector;

const optionalOpenRouterToken = Deno.env.get("OPENROUTER_API_KEY");

const injectOptionalOpenRouterToken: Injector = optionalOpenRouterToken
  ? injectOpenRouterToken(optionalOpenRouterToken)
  : ((f) => f) as Injector;

const optionalOpenRouterModel = Deno.env.get("OPENROUTER_MODEL")?.trim();

const injectOptionalOpenRouterModel: Injector = optionalOpenRouterModel
  ? injectOpenRouterModel(optionalOpenRouterModel)
  : ((f) => f) as Injector;

export const injectSecrets = pipe(
  flushRmmbr,
  injectDeterministic,
  injectCacher(rmmbrCacher),
  injectCallModelWrapper(cachingCallModelWrapper),
  injectMetadataStore(() => ({
    get: () => Promise.resolve(null),
    set: () => Promise.resolve(),
    mget: () => Promise.resolve([]),
  })),
  injectOpenAiToken(requireEnv("OPENAI_API_KEY")),
  injectGeminiToken(requireEnv("GEMINI_API_KEY")),
  injectKimiToken(requireEnv("KIMI_API_KEY")),
  injectAnthropicToken(requireEnv("ANTHROPIC_API_KEY")),
  injectOptionalMetaToken,
  injectOptionalDeepSeekToken,
  injectOptionalOpenRouterToken,
  injectOptionalOpenRouterModel,
);

export const agentDeps = (inMemoryHistory: HistoryEvent[]): Injector =>
  pipe(
    injectAccessHistory(() => Promise.resolve(inMemoryHistory)),
    injectOutputEvent((event) => {
      inMemoryHistory.push(event);
      return Promise.resolve();
    }),
  );

// Run agent with a specific provider. Caching (via injectSecrets) applies
// regardless of which path is used; the wrapper reads provider from spec.
export const runWithProvider = (
  provider:
    | "google"
    | "moonshot"
    | "anthropic"
    | "meta"
    | "deepseek"
    | "openrouter"
    | undefined,
) =>
async (spec: AgentSpec): Promise<void> => {
  await runAgent({ ...spec, provider });
  await waitAllPreModelDecisions();
};

// Run the same test with all providers (Google, Moonshot, Anthropic, Meta, DeepSeek, OpenRouter).
// Set geminiOnly=true for tests that use Gemini-specific features/mock data
export const runForAllProviders = (
  testName: string,
  testFn: (
    runAgentWithProvider: (spec: AgentSpec) => Promise<void>,
  ) => Promise<void>,
  retries = 3,
  geminiOnly = false,
  sanitizeResources = true,
): void => {
  const requestedProvider = Deno.env.get("TEST_PROVIDER");
  if (!requestedProvider) return;

  const normalizedProvider = requestedProvider === "gemini"
    ? "google"
    : requestedProvider;
  if (
    normalizedProvider !== "google" &&
    normalizedProvider !== "moonshot" &&
    normalizedProvider !== "anthropic" &&
    normalizedProvider !== "meta" &&
    normalizedProvider !== "deepseek" &&
    normalizedProvider !== "openrouter"
  ) {
    throw new Error(
      `Invalid TEST_PROVIDER: ${requestedProvider}. Expected one of: google, moonshot, anthropic, meta, deepseek, openrouter, gemini.`,
    );
  }

  if (normalizedProvider === "moonshot" && geminiOnly) return;
  if (normalizedProvider === "anthropic" && geminiOnly) return;
  if (normalizedProvider === "meta" && geminiOnly) return;
  if (normalizedProvider === "deepseek" && geminiOnly) return;
  if (normalizedProvider === "openrouter" && geminiOnly) return;

  const runWithSelectedProvider = normalizedProvider === "google"
    ? runWithProvider(undefined)
    : runWithProvider(normalizedProvider);

  Deno.test(
    {
      name: `${testName} [${normalizedProvider}]`,
      sanitizeResources,
      fn: injectSecrets(withRetries(retries, async () => {
        await testFn(runWithSelectedProvider);
      })),
    },
  );
};

export const noopRewriteHistory = async () => {};

// Marks a skill as already-learned in a test history: activation logic only
// scans tool_call events, so a single learn_skill call suffices.
export const learnedSkillCall = (skillName: string): HistoryEvent => ({
  type: "tool_call",
  isOwn: true,
  id: `learn-${skillName}`,
  timestamp: 1,
  name: learnSkillToolName,
  parameters: { skillName },
});

export const toolResult = "43212e8e";

export const someTool = {
  name: "doSomethingUnique",
  description: "Returns a unique string so we know the tool was called.",
  parameters: z.object({}),
  handler: () => Promise.resolve(toolResult),
};

const toBase64 = (u8: Uint8Array): string => {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < u8.length; i += chunk) {
    binary += String.fromCharCode(...u8.subarray(i, i + chunk));
  }
  return btoa(binary);
};

const bytes = await Deno.readFile("./dog.jpg");

export const b64 = toBase64(bytes);

export const mediaTool = {
  name: "returnMedia",
  description: "Returns media via attachments",
  parameters: z.object({}),
  handler: () => {
    const ret: ToolReturn = {
      result: "image attached",
      attachments: [
        { kind: "inline" as const, mimeType: "image/jpeg", dataBase64: b64 },
      ],
    };
    return Promise.resolve(ret);
  },
};

export const mediaToolWithCaption = {
  name: "returnMediaWithCaption",
  description: "Returns media with caption via attachments",
  parameters: z.object({}),
  handler: () => {
    const ret: ToolReturn = {
      result: "image with caption attached",
      attachments: [
        {
          kind: "inline" as const,
          mimeType: "image/jpeg",
          dataBase64: b64,
          caption: "A friendly golden retriever sitting in the grass",
        },
      ],
    };
    return Promise.resolve(ret);
  },
};

export const recognizedTheDog = (e: HistoryEvent) =>
  e.type === "own_utterance" &&
  /dog|retriever|puppy|canine|malinois|shepherd/i.test(e.text);

export const findTextualAnswer = (events: HistoryEvent[]) =>
  events.find((event): event is Extract<HistoryEvent, {
    type: "own_utterance";
    text: string;
  }> =>
    event.type === "own_utterance" && typeof event.text === "string" &&
    event.text.length > 0
  );

export const collectAttachment = (events: HistoryEvent[]) =>
  [...events].reverse().find((
    event,
  ): event is Extract<
    HistoryEvent,
    { type: "tool_result" | "own_utterance" }
  > =>
    (event.type === "tool_result" || event.type === "own_utterance") &&
    !!event.attachments?.length
  )?.attachments?.[0];

export const addition = tool({
  name: "add",
  description: "Add two numbers",
  parameters: z.object({ a: z.number(), b: z.number() }),
  handler: ({ a, b }) => Promise.resolve(`${a + b}`),
});

export const multiplication = tool({
  name: "multiply",
  description: "Multiply two numbers",
  parameters: z.object({ x: z.number(), y: z.number() }),
  handler: ({ x, y }) => Promise.resolve(`${x * y}`),
});

export const weatherSkill = {
  name: "weather",
  description: "Get weather information",
  instructions: "Always ask for location before checking weather",
  tools: [
    tool({
      name: "get_forecast",
      description: "Get weather forecast for a location",
      parameters: z.object({ location: z.string() }),
      handler: ({ location }) => Promise.resolve(`Sunny in ${location}`),
    }),
    tool({
      name: "get_temperature",
      description: "Get current temperature",
      parameters: z.object({ location: z.string() }),
      handler: ({ location }) => Promise.resolve(`25°C in ${location}`),
    }),
  ],
};

export const withRetries = (
  maxAttempts: number,
  fn: () => Promise<void>,
) =>
async () => {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      await fn();
      return;
    } catch (e) {
      if (attempt === maxAttempts) throw e;
      console.log(`Attempt ${attempt}/${maxAttempts} failed, retrying...`);
    }
  }
};

export const llmTest = (
  name: string,
  fn: () => Promise<void>,
  retries = 3,
) => Deno.test(name, withRetries(retries, fn));
