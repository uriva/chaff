import { context, type Injection, type Injector } from "@uri/inject";
import { conditionalRetryExponential, empty } from "gamla";
import { cache } from "./rmmbrClient.ts";
import { ThinkingLevel } from "@google/genai";
import { getEnv } from "./runtime.ts";
import { isCustomCacherInjected, makeCache } from "./cacher.ts";
import {
  type ChoiceDecisionAnswer,
  decideCleanupWithDecisionModel,
  decideSkillsWithDecisionModel,
  type DecisionAnswer,
  type DecisionInputPart,
  type DecisionQuestion,
  extractCandidateToolEpisodes,
  formatAgentStateForDecisionModel,
  isDecisionInputPart,
  type NoulDecisionAnswer,
  type PastToolEpisode,
  routeThinkingLevel,
  type ScoreDecisionAnswer,
} from "./decisionModel.ts";
import { accessOptionalGeminiToken } from "./gemini.ts";
import {
  decisionThinkingLevelCriteria,
  decisionThinkingLevelInstructions,
  isRateLimitError,
  isServerError,
  isTransientFetchError,
  type ModelTier,
  parseDecisionThinkingLevel,
} from "./utils.ts";

export {
  decideCleanupWithDecisionModel as decideCleanupWithGemini,
  decideSkillsWithDecisionModel as decideSkillsWithGemini,
  extractCandidateToolEpisodes,
  formatAgentStateForDecisionModel as formatAgentStateForGemini,
  type PastToolEpisode,
  routeThinkingLevel,
};

export const geminiDecisionApiUrl =
  "https://generativelanguage.googleapis.com/v1beta/decisions";
export const defaultGeminiDecisionModel = "gemini-decision-2";
export const geminiDecisionCacheId = "gemini-decision-v1";
export const geminiThinkingLevelCacheId = "gemini-thinking-level-v1";
export const noGeminiDecisionTokenMessage =
  "No Gemini decision token available";
export const geminiDecisionApiErrorPrefix = "Gemini Decisions API error";

const rmmbrUrl = "https://rmmbr.net";
const memoryTtlMs = 60 * 60 * 1000;
const mediaDecisionTimeoutMs = 25_000;
const maxInMemoryCacheEntries = 500;

const geminiDecisionUrlInjection: Injection<() => string> = context(
  (): string => geminiDecisionApiUrl,
);

export const accessGeminiDecisionUrl = geminiDecisionUrlInjection.access;
export const injectGeminiDecisionUrl = (url: string): Injector =>
  geminiDecisionUrlInjection.inject(() => url);

const decisionTokenOverride: Injection<() => string | undefined> = context(
  (): string | undefined => undefined,
);

export const injectDecisionToken = (
  token: string | undefined,
): Injector => decisionTokenOverride.inject(() => token);

const geminiDecisionTokenOverride: Injection<() => string | undefined> =
  context((): string | undefined => undefined);

export const injectGeminiDecisionToken = (token: string): Injector =>
  geminiDecisionTokenOverride.inject(() => token);

export const accessGeminiDecisionToken = (): string | undefined => {
  const decisionOverride = decisionTokenOverride.access();
  if (decisionOverride !== undefined) return decisionOverride;
  const geminiOverride = geminiDecisionTokenOverride.access();
  if (geminiOverride !== undefined) return geminiOverride;
  return accessOptionalGeminiToken() ??
    getEnv("DECISION_API_KEY") ??
    getEnv("GEMINI_API_KEY");
};

export const accessDecisionToken = accessGeminiDecisionToken;

const requireGeminiDecisionToken = (): string => {
  const rawToken = accessGeminiDecisionToken();
  const token = rawToken ? String(rawToken).trim() : "";
  if (!token || token === "undefined") {
    throw new Error(noGeminiDecisionTokenMessage);
  }
  return token;
};

const resolveGeminiDecisionModel = (): string =>
  getEnv("GEMINI_DECISION_MODEL") || getEnv("DECISION_MODEL") ||
  defaultGeminiDecisionModel;

type WireTextPart = {
  type: "text";
  text: string;
};

type WireMediaPart =
  & {
    type: "image" | "video" | "audio" | "document";
    mime_type: string;
    resolution?: "low" | "medium" | "high" | "ultra_high";
  }
  & ({ uri: string } | { data: string });

type WireInputPart = WireTextPart | WireMediaPart;

const isRecord = (val: unknown): val is Record<string, unknown> =>
  typeof val === "object" && val !== null;

const isPlainRecord = (val: unknown): val is Record<string, unknown> =>
  isRecord(val) && !Array.isArray(val);

const serializeStateText = (state: unknown): string => {
  if (typeof state === "string") {
    return (state.trim() ? state : " ").toWellFormed();
  }
  const serialized = JSON.stringify(state ?? null) || " ";
  return (serialized.trim() ? serialized : " ").toWellFormed();
};

const toWirePart = (part: DecisionInputPart): WireInputPart => {
  if (part.type === "text") {
    return {
      type: "text",
      text: (part.text ? part.text : " ").toWellFormed(),
    };
  }
  return "uri" in part && typeof part.uri === "string"
    ? {
      type: part.type,
      uri: part.uri.toWellFormed(),
      mime_type: part.mimeType,
      ...(part.resolution ? { resolution: part.resolution } : {}),
    }
    : {
      type: part.type,
      data: (part.data ?? "").toWellFormed(),
      mime_type: part.mimeType,
      ...(part.resolution ? { resolution: part.resolution } : {}),
    };
};

const hasDecisionPartDeep = (value: unknown): boolean => {
  if (isDecisionInputPart(value)) return true;
  if (Array.isArray(value)) return value.some(hasDecisionPartDeep);
  if (isPlainRecord(value)) {
    return Object.values(value).some(hasDecisionPartDeep);
  }
  return false;
};

const flattenToWireParts = (value: unknown): WireInputPart[] => {
  if (isDecisionInputPart(value)) return [toWirePart(value)];
  if (Array.isArray(value)) return value.flatMap(flattenToWireParts);
  if (isPlainRecord(value)) {
    return Object.entries(value).flatMap(([k, v]): WireInputPart[] => {
      if (typeof v === "string" && (k === "instructions" || k === "prompt")) {
        return [{ type: "text", text: serializeStateText(v) }];
      }
      if (hasDecisionPartDeep(v)) return flattenToWireParts(v);
      return [{ type: "text", text: serializeStateText({ [k]: v }) }];
    });
  }
  return [{ type: "text", text: serializeStateText(value) }];
};

const stateToGeminiInput = (state: unknown): string | WireInputPart[] => {
  if (!hasDecisionPartDeep(state)) return serializeStateText(state);
  const parts = flattenToWireParts(state);
  return empty(parts) ? " " : parts;
};

const wireInputHasMedia = (input: string | WireInputPart[]): boolean =>
  Array.isArray(input) && input.some((part) => part.type !== "text");

const isValidQuestionKey = (key: string): boolean =>
  /^[A-Za-z0-9_-]{1,64}$/.test(key);

const invalidOptionWhitespaceOrControl =
  // deno-lint-ignore no-control-regex
  /[\u0000-\u001f\u007f-\u009f\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/;

const isValidOptionKey = (key: string): boolean =>
  key.length >= 1 &&
  key.length <= 128 &&
  key === key.trim() &&
  !invalidOptionWhitespaceOrControl.test(key) &&
  new TextEncoder().encode(key).length <= 512;

type WireNoulQuestion = {
  type: "noul";
  instructions: string;
  criteria?: {
    true_description?: string;
    false_description?: string;
  };
};

type WireChoiceQuestion = {
  type: "choice";
  instructions: string;
  criteria: Record<string, string>;
};

type WireScoreQuestion = {
  type: "score";
  instructions: string;
  criteria: string[];
};

type WireQuestion = WireNoulQuestion | WireChoiceQuestion | WireScoreQuestion;

type PreparedQuestion = {
  origKey: string;
  wireKey: string;
  wireQuestion: WireQuestion;
  optionMap?: Record<string, string>;
};

const makeSafeWireKey = (existingKeys: Set<string>, idx: number): string => {
  const candidate = `q_${idx}`;
  return existingKeys.has(candidate) ? `q_${idx}_gemini` : candidate;
};

const buildChoiceWireQuestion = (
  origKey: string,
  instructions: string | undefined,
  criteria: Record<string, string>,
): { wireQuestion: WireChoiceQuestion; optionMap?: Record<string, string> } => {
  const entries = Object.entries(criteria);
  const allValid = entries.every(([opt]) => isValidOptionKey(opt));
  if (allValid) {
    return {
      wireQuestion: {
        type: "choice",
        instructions: (instructions?.trim() || `Select ${origKey}`)
          .toWellFormed(),
        criteria: Object.fromEntries(
          entries.map(([opt, desc]) => [opt, desc.toWellFormed()]),
        ),
      },
    };
  }
  const mapped = entries.map(([opt, desc], idx) => ({
    wireOpt: `opt_${idx}`,
    origOpt: opt,
    wireDesc: (desc.trim() ? `${opt}: ${desc}` : opt).toWellFormed(),
  }));
  return {
    wireQuestion: {
      type: "choice",
      instructions: (instructions?.trim() || `Select ${origKey}`)
        .toWellFormed(),
      criteria: Object.fromEntries(
        mapped.map(({ wireOpt, wireDesc }) => [wireOpt, wireDesc]),
      ),
    },
    optionMap: Object.fromEntries(
      mapped.map(({ wireOpt, origOpt }) => [wireOpt, origOpt]),
    ),
  };
};

const prepareSingleQuestion = (existingKeys: Set<string>) =>
(
  [origKey, q]: [string, DecisionQuestion],
  idx: number,
):
  | { kind: "deterministic"; origKey: string; answer: DecisionAnswer }
  | { kind: "wire"; prepared: PreparedQuestion } => {
  if (q.type === "choice" && Object.keys(q.criteria).length <= 1) {
    const [onlyChoice = ""] = Object.keys(q.criteria);
    return {
      kind: "deterministic",
      origKey,
      answer: {
        type: "choice",
        choice: onlyChoice,
        confidence: 1,
        probabilities: onlyChoice ? { [onlyChoice]: 1 } : {},
      },
    };
  }

  const wireKey = isValidQuestionKey(origKey)
    ? origKey
    : makeSafeWireKey(existingKeys, idx);

  if (q.type === "noul") {
    const trueDesc = q.criteria?.true?.trim();
    const falseDesc = q.criteria?.false?.trim();
    return {
      kind: "wire",
      prepared: {
        origKey,
        wireKey,
        wireQuestion: {
          type: "noul",
          instructions: (q.instructions?.trim() || `Is ${origKey} true?`)
            .toWellFormed(),
          ...(trueDesc || falseDesc
            ? {
              criteria: {
                ...(trueDesc
                  ? { true_description: trueDesc.toWellFormed() }
                  : {}),
                ...(falseDesc
                  ? { false_description: falseDesc.toWellFormed() }
                  : {}),
              },
            }
            : {}),
        },
      },
    };
  }

  if (q.type === "choice") {
    const { wireQuestion, optionMap } = buildChoiceWireQuestion(
      origKey,
      q.instructions,
      q.criteria,
    );
    return {
      kind: "wire",
      prepared: { origKey, wireKey, wireQuestion, optionMap },
    };
  }

  if (q.type === "score") {
    return {
      kind: "wire",
      prepared: {
        origKey,
        wireKey,
        wireQuestion: {
          type: "score",
          instructions: (q.instructions?.trim() || `Rate ${origKey}`)
            .toWellFormed(),
          criteria: q.criteria.map((c) => (c.trim() || "-").toWellFormed()),
        },
      },
    };
  }

  throw new Error(
    `Gemini Decisions API does not support '${q.type}' questions`,
  );
};

const toNumberMap = (val: unknown): Record<string, number> | undefined =>
  isRecord(val)
    ? Object.fromEntries(
      Object.entries(val).filter((entry): entry is [string, number] =>
        typeof entry[1] === "number"
      ),
    )
    : undefined;

const toStringMap = (val: unknown): Record<string, string> | undefined =>
  isRecord(val)
    ? Object.fromEntries(
      Object.entries(val).filter((entry): entry is [string, string] =>
        typeof entry[1] === "string"
      ),
    )
    : undefined;

const remapOptionProbabilities = (
  probs: Record<string, number> | undefined,
  optionMap: Record<string, string> | undefined,
): Record<string, number> | undefined =>
  probs && optionMap
    ? Object.fromEntries(
      Object.entries(probs).map(([k, v]) => [optionMap[k] ?? k, v]),
    )
    : probs;

const parseWireAnswer = (
  prepared: PreparedQuestion,
  raw: unknown,
): DecisionAnswer | undefined => {
  if (!isRecord(raw)) return undefined;
  if (raw.type === "noul" && typeof raw.noul === "number") {
    const ans: NoulDecisionAnswer = {
      type: "noul",
      noul: raw.noul,
      ...(typeof raw.confidence === "number"
        ? { confidence: raw.confidence }
        : {}),
    };
    return ans;
  }
  if (raw.type === "choice" && typeof raw.choice === "string") {
    const mappedChoice = prepared.optionMap?.[raw.choice] ?? raw.choice;
    const probabilities = remapOptionProbabilities(
      toNumberMap(raw.probabilities),
      prepared.optionMap,
    );
    const ans: ChoiceDecisionAnswer = {
      type: "choice",
      choice: mappedChoice,
      ...(typeof raw.confidence === "number"
        ? { confidence: raw.confidence }
        : {}),
      ...(probabilities ? { probabilities } : {}),
    };
    return ans;
  }
  if (raw.type === "score" && typeof raw.score === "number") {
    const probabilities = toNumberMap(raw.probabilities);
    const legend = toStringMap(raw.legend);
    const ans: ScoreDecisionAnswer = {
      type: "score",
      score: raw.score,
      ...(typeof raw.confidence === "number"
        ? { confidence: raw.confidence }
        : {}),
      ...(legend ? { legend } : {}),
      ...(probabilities ? { probabilities } : {}),
    };
    return ans;
  }
  return undefined;
};

const isTransientDecisionError = (error: unknown): boolean =>
  isServerError(error) ||
  isRateLimitError(error) ||
  isTransientFetchError(error) ||
  error instanceof SyntaxError;

const postGeminiDecisionsOnce = (timeoutMs: number) =>
async (
  token: string,
  payload: string,
): Promise<Record<string, unknown>> => {
  const response = await fetch(accessGeminiDecisionUrl(), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-goog-api-key": token,
    },
    body: payload,
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) {
    const errorText = await response.text();
    const err = Object.assign(
      new Error(
        `${geminiDecisionApiErrorPrefix} (${response.status}): ${errorText}`,
      ),
      { status: response.status },
    );
    throw err;
  }
  const parsed: unknown = await response.json();
  return isRecord(parsed) && isRecord(parsed.answers) ? parsed.answers : {};
};

const postGeminiDecisions = (timeoutMs: number) =>
  conditionalRetryExponential(isTransientDecisionError)(
    400,
    3200,
    3,
    postGeminiDecisionsOnce(timeoutMs),
  );

const ephemeralSignedUrlParams = new Set([
  "X-Goog-Algorithm",
  "X-Goog-Credential",
  "X-Goog-Date",
  "X-Goog-Expires",
  "X-Goog-SignedHeaders",
  "X-Goog-Signature",
  "GoogleAccessId",
  "Expires",
  "Signature",
  "X-Amz-Algorithm",
  "X-Amz-Credential",
  "X-Amz-Date",
  "X-Amz-Expires",
  "X-Amz-SignedHeaders",
  "X-Amz-Signature",
  "X-Amz-Security-Token",
]);

const normalizeSignedMediaUri = (rawUri: string): string => {
  try {
    const url = new URL(rawUri);
    const paramKeys = Array.from(url.searchParams.keys());
    if (!paramKeys.some((k) => ephemeralSignedUrlParams.has(k))) return rawUri;
    paramKeys
      .filter((k) => ephemeralSignedUrlParams.has(k))
      .forEach((k) => url.searchParams.delete(k));
    url.searchParams.sort();
    return url.toString();
  } catch {
    return rawUri;
  }
};

const normalizePayloadForCacheKey = (payload: string): string => {
  try {
    const parsed: unknown = JSON.parse(payload);
    if (!isRecord(parsed) || !Array.isArray(parsed.input)) return payload;
    const normalizedInput = parsed.input.map((part) =>
      isRecord(part) && typeof part.uri === "string"
        ? { ...part, uri: normalizeSignedMediaUri(part.uri) }
        : part
    );
    return JSON.stringify({ ...parsed, input: normalizedInput });
  } catch {
    return payload;
  }
};

const setBoundedCache = <V>(
  cacheMap: Map<string, V>,
  key: string,
  value: V,
): void => {
  if (cacheMap.size >= maxInMemoryCacheEntries) {
    const oldestKey = cacheMap.keys().next().value;
    if (oldestKey !== undefined) cacheMap.delete(oldestKey);
  }
  cacheMap.set(key, value);
};

const inMemoryDecisionCache = new Map<
  string,
  { answers: Record<string, unknown>; expiresAt: number }
>();

const rmmbrDecisionCallers = new Map<
  string,
  (token: string, payload: string, timeoutMs: number) => Promise<
    Record<string, unknown>
  >
>();

const getRmmbrDecisionCaller = (rmmbrToken: string) => {
  const existing = rmmbrDecisionCallers.get(rmmbrToken);
  if (existing) return existing;
  const wrapped = cache({
    cacheId: geminiDecisionCacheId,
    ttl: 60 * 60 * 24 * 30,
    url: rmmbrUrl,
    token: rmmbrToken,
    customKeyFn: (_token: string, payload: string, _timeoutMs: number) =>
      normalizePayloadForCacheKey(payload),
  })((token: string, payload: string, timeoutMs: number) =>
    postGeminiDecisions(timeoutMs)(token, payload)
  );
  rmmbrDecisionCallers.set(rmmbrToken, wrapped);
  return wrapped;
};

const callCachedWireDecisions = async (
  token: string,
  payload: string,
  timeoutMs = 10000,
): Promise<Record<string, unknown>> => {
  const cacheKeyPayload = normalizePayloadForCacheKey(payload);
  const memKey = `${token}\n${cacheKeyPayload}`;
  const memCached = inMemoryDecisionCache.get(memKey);
  if (memCached && Date.now() < memCached.expiresAt) {
    return memCached.answers;
  }
  const rmmbrToken = getEnv("RMMBR_TOKEN");
  const rawAnswers = isCustomCacherInjected()
    ? await makeCache(geminiDecisionCacheId, 60 * 60 * 24 * 30)(
      (_cacheKey: string) => postGeminiDecisions(timeoutMs)(token, payload),
    )(cacheKeyPayload)
    : rmmbrToken
    ? await getRmmbrDecisionCaller(rmmbrToken)(token, payload, timeoutMs)
    : await postGeminiDecisions(timeoutMs)(token, payload);
  setBoundedCache(inMemoryDecisionCache, memKey, {
    answers: rawAnswers,
    expiresAt: Date.now() + memoryTtlMs,
  });
  return rawAnswers;
};

export const callGeminiDecisionModel = async (
  state: unknown,
  questions: Record<string, DecisionQuestion>,
): Promise<Record<string, DecisionAnswer>> => {
  const token = requireGeminiDecisionToken();
  const entries = Object.entries(questions);
  if (empty(entries)) return {};

  const existingKeys = new Set(entries.map(([k]) => k));
  const partitioned = entries.map(prepareSingleQuestion(existingKeys));
  const deterministicEntries = partitioned.flatMap((item) =>
    item.kind === "deterministic" ? [[item.origKey, item.answer] as const] : []
  );
  const wireItems = partitioned.flatMap((item) =>
    item.kind === "wire" ? [item.prepared] : []
  );

  if (empty(wireItems)) {
    return Object.fromEntries(deterministicEntries);
  }

  const wireInput = stateToGeminiInput(state);
  const timeoutMs = wireInputHasMedia(wireInput)
    ? mediaDecisionTimeoutMs
    : 10000;
  const payload = JSON.stringify({
    model: resolveGeminiDecisionModel(),
    input: wireInput,
    questions: Object.fromEntries(
      wireItems.map(({ wireKey, wireQuestion }) => [wireKey, wireQuestion]),
    ),
  }).toWellFormed();

  const rawAnswers = await callCachedWireDecisions(token, payload, timeoutMs);
  const wireAnswers = wireItems.flatMap((prepared) => {
    const parsed = parseWireAnswer(prepared, rawAnswers[prepared.wireKey]);
    return parsed ? [[prepared.origKey, parsed] as const] : [];
  });

  return Object.fromEntries([...deterministicEntries, ...wireAnswers]);
};

const rawCallGeminiRoute = async (
  token: string,
  payload: string,
): Promise<ThinkingLevel> => {
  const rawAnswers = await postGeminiDecisions(5000)(token, payload);
  const ans = isRecord(rawAnswers.thinking_level)
    ? rawAnswers.thinking_level
    : isRecord(rawAnswers.model_selection)
    ? rawAnswers.model_selection
    : undefined;
  const choice = ans && typeof ans.choice === "string" ? ans.choice : undefined;
  const confidence = ans && typeof ans.confidence === "number"
    ? ans.confidence
    : undefined;
  return parseDecisionThinkingLevel(choice, confidence) ?? ThinkingLevel.HIGH;
};

const inMemoryRouteCache = new Map<
  string,
  { level: ThinkingLevel; expiresAt: number }
>();

const rmmbrRouteCallers = new Map<
  string,
  (token: string, payload: string) => Promise<ThinkingLevel>
>();

const getRmmbrRouteCaller = (rmmbrToken: string) => {
  const existing = rmmbrRouteCallers.get(rmmbrToken);
  if (existing) return existing;
  const wrapped = cache({
    cacheId: geminiThinkingLevelCacheId,
    ttl: 60 * 60 * 24 * 7,
    url: rmmbrUrl,
    token: rmmbrToken,
    customKeyFn: (_token: string, payload: string) =>
      normalizePayloadForCacheKey(payload),
  })(rawCallGeminiRoute);
  rmmbrRouteCallers.set(rmmbrToken, wrapped);
  return wrapped;
};

export const routeThinkingLevelWithGemini = async (
  state: string | Record<string, unknown> | unknown[],
): Promise<ThinkingLevel> => {
  const token = requireGeminiDecisionToken();
  const payload = JSON.stringify({
    model: resolveGeminiDecisionModel(),
    input: stateToGeminiInput(state),
    questions: {
      thinking_level: {
        type: "choice",
        instructions: decisionThinkingLevelInstructions,
        criteria: decisionThinkingLevelCriteria,
      },
    },
  }).toWellFormed();

  const memKey = `${token}\n${normalizePayloadForCacheKey(payload)}`;
  const memCached = inMemoryRouteCache.get(memKey);
  if (memCached && Date.now() < memCached.expiresAt) {
    return memCached.level;
  }

  const rmmbrToken = getEnv("RMMBR_TOKEN");
  const level = isCustomCacherInjected()
    ? await makeCache(geminiThinkingLevelCacheId, 60 * 60 * 24 * 7)(
      (p: string) => rawCallGeminiRoute(token, p),
    )(payload)
    : rmmbrToken
    ? await getRmmbrRouteCaller(rmmbrToken)(token, payload)
    : await rawCallGeminiRoute(token, payload);

  setBoundedCache(inMemoryRouteCache, memKey, {
    level,
    expiresAt: Date.now() + memoryTtlMs,
  });
  return level;
};

export const routeTaskWithGemini = async (
  state: string | Record<string, unknown> | unknown[],
): Promise<ModelTier> => {
  const level = await routeThinkingLevelWithGemini(state);
  return level === ThinkingLevel.LOW ? "lite" : "flash";
};
