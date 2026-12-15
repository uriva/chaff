import { context, type Injection, type Injector } from "@uri/inject";
import { empty, nonempty } from "gamla";
import type { z, ZodType } from "zod/v4";
import { ThinkingLevel } from "@google/genai";
import { getEnv } from "./runtime.ts";
import type {
  HistoryEvent,
  MediaAttachment,
  ParticipantUtterance,
  Skill,
  Tool,
} from "./agent.ts";
import { hasInterveningConversationTurn } from "./compaction.ts";
import {
  accessDecisionToken,
  accessGeminiDecisionToken,
  callGeminiDecisionModel,
  injectDecisionToken,
  routeThinkingLevelWithGemini,
} from "./geminiDecision.ts";
import {
  accessJevToken,
  callJevDecisionModel,
  routeThinkingLevelWithJev,
} from "./jev.ts";
import {
  accessRespanToken,
  callRespanDecisionModel,
  routeThinkingLevelWithRespan,
} from "./respan.ts";
import {
  cleanActiveMemoryToolName,
  decisionModelSelectionCriteria,
  decisionModelSelectionInstructions,
  decisionThinkingLevelCriteria,
  decisionThinkingLevelInstructions,
  type ModelOpts,
  type ModelTier,
  parseDecisionThinkingLevel,
  setThinkingLevelToolName,
  validateAgainstSchema,
} from "./utils.ts";

export {
  decisionModelSelectionCriteria,
  decisionModelSelectionInstructions,
  decisionThinkingLevelCriteria,
  decisionThinkingLevelInstructions,
};

export type ChoiceDecisionQuestion = {
  type: "choice";
  instructions?: string;
  criteria: Record<string, string>;
};

export type NoulDecisionQuestion = {
  type: "noul";
  instructions?: string;
  criteria?: { true?: string; false?: string };
};

export type ScoreDecisionQuestion = {
  type: "score";
  instructions?: string;
  criteria: string[];
};

export type NumberDecisionQuestion = {
  type: "number";
  instructions?: string;
};

export type DecisionQuestion =
  | ChoiceDecisionQuestion
  | NoulDecisionQuestion
  | ScoreDecisionQuestion
  | NumberDecisionQuestion;

export type ChoiceDecisionAnswer = {
  type: "choice";
  choice: string;
  confidence?: number;
  probabilities?: Record<string, number>;
};

export { accessDecisionToken, injectDecisionToken };

export type NoulDecisionAnswer = {
  type: "noul";
  noul: number;
  confidence?: number;
};

export type ScoreDecisionAnswer = {
  type: "score";
  score: number;
  confidence?: number;
  legend?: Record<string, string>;
  probabilities?: Record<string, number>;
};

export type NumberDecisionAnswer = {
  type: "number";
  number: number;
  text?: string;
  confidence?: number;
};

export type DecisionAnswer =
  | ChoiceDecisionAnswer
  | NoulDecisionAnswer
  | ScoreDecisionAnswer
  | NumberDecisionAnswer;

export type DecisionMediaResolution = "low" | "medium" | "high" | "ultra_high";

export type DecisionTextPart = {
  type: "text";
  text: string;
};

type DecisionMediaSource =
  | { uri: string; data?: never }
  | { data: string; uri?: never };

type DecisionMediaBase = DecisionMediaSource & {
  mimeType: string;
  resolution?: DecisionMediaResolution;
};

export type DecisionImagePart = DecisionMediaBase & { type: "image" };
export type DecisionVideoPart = DecisionMediaBase & { type: "video" };
export type DecisionAudioPart = DecisionMediaBase & { type: "audio" };
export type DecisionDocumentPart = DecisionMediaBase & { type: "document" };

export type DecisionMediaPart =
  | DecisionImagePart
  | DecisionVideoPart
  | DecisionAudioPart
  | DecisionDocumentPart;

export type DecisionInputPart = DecisionTextPart | DecisionMediaPart;

export type DecisionInput =
  | string
  | DecisionInputPart
  | DecisionInputPart[]
  | Record<string, unknown>;

export type DecisionCandidate<T = unknown> = {
  id: string;
  label?: string;
  input: DecisionInput;
  item?: T;
};

export type ScoredDecisionCandidate<T = unknown> = {
  id: string;
  score: number;
  confidence?: number;
  candidate: DecisionCandidate<T>;
};

export type ScoreCandidatesOpts<T = unknown> = {
  prompt: string;
  context?: DecisionInput;
  candidates: DecisionCandidate<T>[];
  criterion?: { true?: string; false?: string };
  questionKeyPrefix?: string;
};

const decisionMediaTypes = new Set(["image", "video", "audio", "document"]);

const isPlainRecord = (val: unknown): val is Record<string, unknown> =>
  typeof val === "object" && val !== null && !Array.isArray(val);

export const isDecisionMediaPart = (val: unknown): val is DecisionMediaPart =>
  isPlainRecord(val) &&
  typeof val.type === "string" &&
  decisionMediaTypes.has(val.type) &&
  typeof val.mimeType === "string" &&
  (typeof val.uri === "string" || typeof val.data === "string");

export const isDecisionInputPart = (val: unknown): val is DecisionInputPart =>
  (isPlainRecord(val) && val.type === "text" && typeof val.text === "string") ||
  isDecisionMediaPart(val);

export const hasDecisionMedia = (state: unknown): boolean => {
  if (isDecisionMediaPart(state)) return true;
  if (Array.isArray(state)) return state.some(hasDecisionMedia);
  if (isPlainRecord(state)) return Object.values(state).some(hasDecisionMedia);
  return false;
};

export const mediaAttachmentToDecisionPart = (
  att: MediaAttachment,
): DecisionMediaPart | undefined => {
  const mime = att.mimeType.toLowerCase();
  const type = mime.startsWith("image/")
    ? "image"
    : mime.startsWith("video/")
    ? "video"
    : mime.startsWith("audio/")
    ? "audio"
    : mime === "application/pdf"
    ? "document"
    : undefined;
  if (!type) return undefined;
  if (att.kind === "file") {
    return /^https?:\/\//i.test(att.fileUri)
      ? { type, uri: att.fileUri, mimeType: att.mimeType }
      : undefined;
  }
  return { type, data: att.dataBase64, mimeType: att.mimeType };
};

export type DecisionModelCaller = (
  state: unknown,
  questions: Record<string, DecisionQuestion>,
) => Promise<Record<string, DecisionAnswer>>;

export type DecisionProvider = "gemini" | "jev" | "respan";

const multimodalDecisionProviders: readonly DecisionProvider[] = ["gemini"];

const decisionProviderInjection: Injection<() => DecisionProvider | undefined> =
  context((): DecisionProvider | undefined => {
    const env = getEnv("DECISION_PROVIDER");
    return env === "gemini" ? env : undefined;
  });

export const accessDecisionProvider = decisionProviderInjection.access;
export const injectDecisionProvider = (provider: DecisionProvider): Injector =>
  decisionProviderInjection.inject(() => provider);

const hasNonEmptyToken = (raw: string | undefined): boolean => {
  const s = raw ? String(raw).trim() : "";
  return Boolean(s && s !== "undefined");
};

const hasProviderToken = (provider: DecisionProvider): boolean =>
  provider === "gemini"
    ? hasNonEmptyToken(accessGeminiDecisionToken())
    : provider === "jev"
    ? hasNonEmptyToken(accessJevToken())
    : hasNonEmptyToken(accessRespanToken());

export const resolveDecisionProvider = (): DecisionProvider => {
  const configured = accessDecisionProvider();
  if (configured) return configured;
  return multimodalDecisionProviders.find(hasProviderToken) ?? "gemini";
};

const candidateProviders = (
  requireMultimodal = false,
): DecisionProvider[] => {
  const primary = resolveDecisionProvider();
  if (requireMultimodal && !multimodalDecisionProviders.includes(primary)) {
    return [...multimodalDecisionProviders];
  }
  return [
    primary,
    ...multimodalDecisionProviders.filter((p) =>
      p !== primary && hasProviderToken(p)
    ),
  ];
};

const runWithProviderFallbacks = async <T>(
  providers: DecisionProvider[],
  runOne: (provider: DecisionProvider) => Promise<T>,
): Promise<T> => {
  const [head = "gemini", ...tail] = providers;
  try {
    return await runOne(head);
  } catch (err) {
    if (empty(tail)) throw err;
    console.warn(
      `[decision-model] ${head} failed, falling back to ${tail[0]}:`,
      err,
    );
    return await runWithProviderFallbacks(tail, runOne);
  }
};

const callProviderDecisionModel = (
  state: unknown,
  questions: Record<string, DecisionQuestion>,
) =>
(provider: DecisionProvider): Promise<Record<string, DecisionAnswer>> =>
  provider === "gemini"
    ? callGeminiDecisionModel(state, questions)
    : provider === "jev"
    ? callJevDecisionModel(state, questions)
    : callRespanDecisionModel(state, questions);

const decisionModelOverrideInjection: Injection<
  () => DecisionModelCaller | null
> = context((): DecisionModelCaller | null => null);

export const injectDecisionModel = (
  caller: DecisionModelCaller,
): Injector => decisionModelOverrideInjection.inject(() => caller);

export const isDecisionModelInjected = (): boolean =>
  Boolean(decisionModelOverrideInjection.access());

export const isDecisionModelAvailable = (): boolean =>
  Boolean(decisionModelOverrideInjection.access()) ||
  candidateProviders().some(hasProviderToken);

export const callDecisionModel = (
  state: unknown,
  questions: Record<string, DecisionQuestion>,
): Promise<Record<string, DecisionAnswer>> => {
  const override = decisionModelOverrideInjection.access();
  if (override) {
    return override(state, questions);
  }
  return runWithProviderFallbacks(
    candidateProviders(hasDecisionMedia(state)),
    callProviderDecisionModel(state, questions),
  );
};

const isRecord = (val: unknown): val is Record<string, unknown> =>
  typeof val === "object" && val !== null;

export const unwrapZod = (schema: unknown): unknown => {
  if (!isRecord(schema)) return schema;
  const def = isRecord(schema._def)
    ? schema._def
    : isRecord(schema.def)
    ? schema.def
    : undefined;
  if (!def) return schema;
  const inner = def.innerType ?? def.schema;
  if (inner) return unwrapZod(inner);
  return schema;
};

export const getZodTypeName = (schema: unknown): string => {
  const unwrapped = unwrapZod(schema);
  if (!isRecord(unwrapped)) return "";
  const def = isRecord(unwrapped._def)
    ? unwrapped._def
    : isRecord(unwrapped.def)
    ? unwrapped.def
    : undefined;
  const ctor = unwrapped.constructor;
  return typeof def?.typeName === "string"
    ? def.typeName
    : typeof def?.type === "string"
    ? def.type
    : isRecord(ctor) && typeof ctor.name === "string"
    ? ctor.name
    : "";
};

export const isLiteralField = (schema: unknown): boolean => {
  const t = getZodTypeName(schema);
  return t === "literal" || t === "ZodLiteral";
};

export const isStringField = (schema: unknown): boolean => {
  const t = getZodTypeName(schema);
  return t === "string" || t === "ZodString";
};

export const isDecisionField = (schema: unknown): boolean => {
  const t = getZodTypeName(schema);
  if (t === "boolean" || t === "ZodBoolean") return true;
  if (t === "enum" || t === "ZodEnum") return true;
  if (t === "literal" || t === "ZodLiteral") return true;
  if (t === "nativeEnum" || t === "ZodNativeEnum") return true;
  if (t === "union" || t === "ZodUnion") {
    const unwrapped = unwrapZod(schema);
    if (!isRecord(unwrapped)) return false;
    const def = isRecord(unwrapped.def)
      ? unwrapped.def
      : isRecord(unwrapped._def)
      ? unwrapped._def
      : undefined;
    const options = Array.isArray(unwrapped.options)
      ? unwrapped.options
      : def && Array.isArray(def.options)
      ? def.options
      : [];
    if (!empty(options) && options.every(isLiteralField)) {
      return true;
    }
  }
  return false;
};

export const fieldToDecisionQuestion = (
  name: string,
  rawField: unknown,
): DecisionQuestion | undefined => {
  if (!isRecord(rawField)) return undefined;
  const unwrapped = unwrapZod(rawField);
  if (!isRecord(unwrapped)) return undefined;

  const t = getZodTypeName(rawField);
  const description = typeof rawField.description === "string"
    ? rawField.description
    : typeof unwrapped.description === "string"
    ? unwrapped.description
    : undefined;

  if (t === "boolean" || t === "ZodBoolean") {
    return {
      type: "noul",
      instructions: description || `Is ${name} true?`,
    };
  }

  if (t === "enum" || t === "ZodEnum") {
    const options = Array.isArray(unwrapped.options)
      ? unwrapped.options
      : isRecord(unwrapped.def) && isRecord(unwrapped.def.entries)
      ? Object.keys(unwrapped.def.entries)
      : [];
    return {
      type: "choice",
      instructions: description || `Select ${name}`,
      criteria: Object.fromEntries(
        options.map((opt) => [String(opt), String(opt)]),
      ),
    };
  }

  if (t === "literal" || t === "ZodLiteral") {
    const def = isRecord(unwrapped.def) ? unwrapped.def : undefined;
    const values = def && Array.isArray(def.values) ? def.values : undefined;
    const val = String(unwrapped.value ?? values?.[0] ?? "");
    return {
      type: "choice",
      instructions: description || `Value of ${name}`,
      criteria: { [val]: val },
    };
  }

  if (t === "union" || t === "ZodUnion") {
    const def = isRecord(unwrapped.def)
      ? unwrapped.def
      : isRecord(unwrapped._def)
      ? unwrapped._def
      : undefined;
    const rawOptions = Array.isArray(unwrapped.options)
      ? unwrapped.options
      : def && Array.isArray(def.options)
      ? def.options
      : [];
    const entries = rawOptions.map((opt) => {
      if (!isRecord(opt)) return ["", ""];
      const optDef = isRecord(opt.def) ? opt.def : undefined;
      const optValues = optDef && Array.isArray(optDef.values)
        ? optDef.values
        : undefined;
      const val = String(opt.value ?? optValues?.[0] ?? "");
      const desc = typeof opt.description === "string" ? opt.description : val;
      return [val, desc];
    });
    return {
      type: "choice",
      instructions: description || `Select ${name}`,
      criteria: Object.fromEntries(entries),
    };
  }

  return undefined;
};

export const parseDecisionAnswer = (
  rawField: unknown,
  answer: DecisionAnswer | undefined,
): unknown => {
  if (!answer) return undefined;
  const unwrapped = unwrapZod(rawField);
  const t = getZodTypeName(rawField);

  if (t === "boolean" || t === "ZodBoolean") {
    if (answer.type === "noul") return answer.noul >= 0.5;
    if (answer.type === "choice") {
      return answer.choice === "true" || answer.choice === "yes";
    }
  }

  if (t === "enum" || t === "ZodEnum") {
    if (answer.type === "choice") return answer.choice;
  }

  if (t === "literal" || t === "ZodLiteral") {
    if (!isRecord(unwrapped)) return undefined;
    const def = isRecord(unwrapped.def) ? unwrapped.def : undefined;
    const values = def && Array.isArray(def.values) ? def.values : undefined;
    return unwrapped.value ?? values?.[0];
  }

  if (t === "union" || t === "ZodUnion") {
    if (answer.type === "choice" && isRecord(unwrapped)) {
      const def = isRecord(unwrapped.def)
        ? unwrapped.def
        : isRecord(unwrapped._def)
        ? unwrapped._def
        : undefined;
      const rawOptions = Array.isArray(unwrapped.options)
        ? unwrapped.options
        : def && Array.isArray(def.options)
        ? def.options
        : [];
      const matched = rawOptions.find((opt) => {
        if (!isRecord(opt)) return false;
        const optDef = isRecord(opt.def) ? opt.def : undefined;
        const optValues = optDef && Array.isArray(optDef.values)
          ? optDef.values
          : undefined;
        return String(opt.value ?? optValues?.[0]) === answer.choice;
      });
      if (isRecord(matched)) {
        const matchedDef = isRecord(matched.def) ? matched.def : undefined;
        const matchedValues = matchedDef && Array.isArray(matchedDef.values)
          ? matchedDef.values
          : undefined;
        return matched.value ?? matchedValues?.[0];
      }
      return answer.choice;
    }
  }

  if (answer.type === "choice") return answer.choice;
  if (answer.type === "noul") return answer.noul >= 0.5;
  if (answer.type === "score") return answer.score;
  if (answer.type === "number") return answer.number;
  return undefined;
};

const formatStateForDecision = (
  systemMsg: string,
  userMsg: unknown,
): unknown => {
  if (typeof userMsg === "string") {
    return systemMsg ? { instructions: systemMsg, content: userMsg } : userMsg;
  }
  if (isDecisionInputPart(userMsg)) {
    return systemMsg
      ? [{ type: "text" as const, text: systemMsg }, userMsg]
      : [userMsg];
  }
  if (Array.isArray(userMsg)) {
    if (userMsg.some(isDecisionInputPart)) {
      return systemMsg
        ? [{ type: "text" as const, text: systemMsg }, ...userMsg]
        : userMsg;
    }
    return userMsg;
  }
  if (isPlainRecord(userMsg)) {
    return systemMsg && !("instructions" in userMsg) && !("prompt" in userMsg)
      ? { instructions: systemMsg, ...userMsg }
      : userMsg;
  }
  return userMsg;
};

export const decideSingleField = async <T extends ZodType>(
  systemMsg: string,
  zodType: T,
  userMsg: unknown,
): Promise<z.infer<T>> => {
  const q = fieldToDecisionQuestion("decision", zodType);
  if (!q) {
    throw new Error(
      `Cannot convert schema of type '${
        getZodTypeName(zodType)
      }' to a decision question`,
    );
  }
  const state = formatStateForDecision(systemMsg, userMsg);
  const answers = await callDecisionModel(state, {
    decision: {
      ...q,
      instructions: systemMsg || q.instructions,
    },
  });
  const parsed = parseDecisionAnswer(zodType, answers.decision);
  return validateAgainstSchema(zodType, parsed);
};

export const decideObject = async <T extends ZodType>(
  systemMsg: string,
  zodType: T,
  userMsg: unknown,
): Promise<z.infer<T>> => {
  const shape = isRecord(zodType) && isRecord(zodType.shape)
    ? (zodType.shape as Record<string, unknown>)
    : undefined;
  if (!shape) {
    throw new Error("Schema must be an object with shape for decideObject");
  }

  const questions: Record<string, DecisionQuestion> = {};
  for (const [k, field] of Object.entries(shape)) {
    const q = fieldToDecisionQuestion(k, field);
    if (!q) {
      throw new Error(`Cannot convert field '${k}' to a decision question`);
    }
    questions[k] = q;
  }

  const state = formatStateForDecision(systemMsg, userMsg);
  const answers = await callDecisionModel(state, questions);
  const result: Record<string, unknown> = {};
  for (const [k, field] of Object.entries(shape)) {
    result[k] = parseDecisionAnswer(field, answers[k]);
  }

  return validateAgainstSchema(zodType, result);
};

export function decide<T extends ZodType>(
  systemMsg: string,
  zodType: T,
): (userMsg: unknown) => Promise<z.infer<T>>;
export function decide<T extends ZodType>(
  opts: ModelOpts,
  systemMsg: string,
  zodType: T,
): (userMsg: unknown) => Promise<z.infer<T>>;
export function decide<T extends ZodType>(
  optsOrSystemMsg: ModelOpts | string,
  systemMsgOrZodType: string | T,
  maybeZodType?: T,
): (userMsg: unknown) => Promise<z.infer<T>> {
  const systemMsg = typeof optsOrSystemMsg === "string"
    ? optsOrSystemMsg
    : (systemMsgOrZodType as string);
  const zodType = typeof optsOrSystemMsg === "string"
    ? (systemMsgOrZodType as T)
    : (maybeZodType as T);

  return (userMsg: unknown): Promise<z.infer<T>> => {
    const isObject = isRecord(zodType) && isRecord(zodType.shape);
    if (isObject) {
      return decideObject(systemMsg, zodType, userMsg);
    }
    return decideSingleField(systemMsg, zodType, userMsg);
  };
}

export const genDecision = decide;

const normalizeToDecisionParts = (
  input: DecisionInput,
): DecisionInputPart[] => {
  if (typeof input === "string") {
    return input.trim() ? [{ type: "text", text: input }] : [];
  }
  if (isDecisionInputPart(input)) return [input];
  if (Array.isArray(input)) {
    return input.flatMap((item): DecisionInputPart[] =>
      isDecisionInputPart(item)
        ? [item]
        : [{ type: "text", text: JSON.stringify(item) }]
    );
  }
  return [{ type: "text", text: JSON.stringify(input) }];
};

const sanitizeKeyPrefix = (raw: string): string => {
  const cleaned = raw.replace(/[^A-Za-z0-9_-]/g, "_").replace(/^_+|_+$/g, "");
  return cleaned || "candidate";
};

export const scoreCandidates = async <T = unknown>(
  opts: ScoreCandidatesOpts<T>,
): Promise<ScoredDecisionCandidate<T>[]> => {
  if (empty(opts.candidates)) return [];
  const prefix = sanitizeKeyPrefix(opts.questionKeyPrefix ?? "candidate");
  const stateParts: DecisionInputPart[] = [
    ...(opts.prompt.trim()
      ? [{ type: "text" as const, text: opts.prompt }]
      : []),
    ...(opts.context !== undefined
      ? normalizeToDecisionParts(opts.context)
      : []),
    ...opts.candidates.flatMap((candidate, idx): DecisionInputPart[] => [
      {
        type: "text" as const,
        text: `\nCandidate [${idx}] (${candidate.label ?? candidate.id}):`,
      },
      ...normalizeToDecisionParts(candidate.input),
    ]),
  ];

  const questions = Object.fromEntries(
    opts.candidates.map((candidate, idx) => [
      `${prefix}_${idx}`,
      {
        type: "noul" as const,
        instructions: `Evaluate Candidate [${idx}] (${
          candidate.label ?? candidate.id
        }) against: ${opts.prompt}`,
        ...(opts.criterion ? { criteria: opts.criterion } : {}),
      },
    ]),
  );

  const answers = await callDecisionModel(stateParts, questions);
  return opts.candidates.map((candidate, idx): ScoredDecisionCandidate<T> => {
    const ans = answers[`${prefix}_${idx}`];
    const score = ans?.type === "noul"
      ? ans.noul
      : ans?.type === "score"
      ? ans.score
      : 0;
    const confidence = ans && "confidence" in ans ? ans.confidence : undefined;
    return {
      id: candidate.id,
      score,
      ...(confidence !== undefined ? { confidence } : {}),
      candidate,
    };
  }).sort((a, b) => b.score - a.score);
};

export const lastParticipantUtterance = (
  history: HistoryEvent[],
): ParticipantUtterance | undefined =>
  [...history].reverse().find((e): e is ParticipantUtterance =>
    e.type === "participant_utterance"
  );

export const verifiedToolFacts = (history: HistoryEvent[]): string => {
  const toolResults = history
    .flatMap((e) => e.type === "tool_result" ? [e.result] : [])
    .join("\n\n");
  const otherFacts = history
    .flatMap((e) => {
      if (e.type === "external_event") return [e.text];
      if (e.type === "own_thought" && typeof e.text === "string") {
        return [e.text];
      }
      return [];
    })
    .join("\n\n");
  return `${toolResults}\n\n${otherFacts}`.slice(-10000).toWellFormed().trim();
};

export const cleanHistoryEventForDecision = (e: HistoryEvent) => {
  if (e.type === "participant_utterance") {
    return { type: e.type, ...(e.name ? { name: e.name } : {}), text: e.text };
  }
  if (e.type === "own_utterance") {
    return { type: e.type, text: e.text };
  }
  if (e.type === "tool_call") {
    return { type: e.type, name: e.name, parameters: e.parameters };
  }
  if (e.type === "tool_result") {
    return {
      type: e.type,
      ...(e.toolCallId ? { toolCallId: e.toolCallId } : {}),
      result: e.result,
    };
  }
  if (e.type === "own_thought" && typeof e.text === "string") {
    return { type: e.type, text: e.text };
  }
  if ("text" in e && typeof e.text === "string") {
    return { type: e.type, text: e.text };
  }
  return undefined;
};

export const historyEventsToDecisionJson = (
  prompt: string,
  history: HistoryEvent[],
): string =>
  JSON.stringify({
    system_prompt: prompt,
    history: history.map(cleanHistoryEventForDecision).filter(Boolean),
  });

export const eventContent = (event: HistoryEvent): string | undefined => {
  if ("text" in event && typeof event.text === "string") return event.text;
  if ("result" in event && typeof event.result === "string") {
    return event.result;
  }
  if (event.type === "tool_call") {
    return `${event.name}(${JSON.stringify(event.parameters ?? {})})`;
  }
  return undefined;
};

const isThinkingStateEvent = (e: HistoryEvent): boolean =>
  (e.type === "tool_call" && e.name === setThinkingLevelToolName) ||
  (e.type === "tool_result" &&
    typeof e.toolCallId === "string" &&
    e.toolCallId.startsWith("auto-thinking-"));

export const formatAgentStateForDecisionModel = (
  prompt: string,
  history: HistoryEvent[],
  tools?: { name: string }[],
): Record<string, unknown> => {
  const visibleHistory = history.filter((e) => !isThinkingStateEvent(e));
  const lastEvent = visibleHistory[visibleHistory.length - 1];
  const lastUserMsg = [...visibleHistory]
    .reverse()
    .find((e) => e.type === "participant_utterance");
  const lastEventText = lastEvent ? eventContent(lastEvent) : undefined;
  const triggerContent = lastEventText
    ? lastEventText.slice(0, 1000).toWellFormed()
    : (lastUserMsg && "text" in lastUserMsg &&
        typeof lastUserMsg.text === "string"
      ? lastUserMsg.text.slice(0, 1000).toWellFormed()
      : "Empty user request");
  const triggerType = lastEvent ? lastEvent.type : "conversation_start";
  const recentEvents = visibleHistory.slice(-4).map((e) => ({
    type: e.type,
    text: eventContent(e)?.slice(0, 300).toWellFormed(),
  }));
  return {
    trigger_type: triggerType,
    trigger_content: triggerContent,
    agent_role: prompt.slice(0, 500).toWellFormed(),
    tools_available: (tools ?? []).map((t) => t.name).slice(0, 15),
    recent_turns: recentEvents,
  };
};

export const formatAgentStateForGemini = formatAgentStateForDecisionModel;
export const formatAgentStateForRespan = formatAgentStateForDecisionModel;
export const formatAgentStateForJev = formatAgentStateForDecisionModel;

const routeThinkingLevelTimeoutMsInjection: Injection<() => number> = context(
  () => 1500,
);

export const injectRouteThinkingLevelTimeoutMs =
  routeThinkingLevelTimeoutMsInjection.inject;
export const accessRouteThinkingLevelTimeoutMs =
  routeThinkingLevelTimeoutMsInjection.access;

const routeProviderThinkingLevel = (
  state: string | Record<string, unknown> | unknown[],
) =>
(provider: DecisionProvider): Promise<ThinkingLevel> =>
  provider === "gemini"
    ? routeThinkingLevelWithGemini(state)
    : provider === "jev"
    ? routeThinkingLevelWithJev(state)
    : routeThinkingLevelWithRespan(state);

export const routeThinkingLevel = async (
  state: string | Record<string, unknown> | unknown[],
): Promise<ThinkingLevel> => {
  const override = decisionModelOverrideInjection.access();
  if (override) {
    const answers = await override(state, {
      thinking_level: {
        type: "choice",
        criteria: decisionThinkingLevelCriteria,
        instructions: decisionThinkingLevelInstructions,
      },
    });
    const ans = answers.thinking_level ?? answers.requires_flash;
    if (ans && ans.type === "choice") {
      return parseDecisionThinkingLevel(ans.choice, ans.confidence) ??
        ThinkingLevel.HIGH;
    }
    return ThinkingLevel.HIGH;
  }
  const providers = candidateProviders(hasDecisionMedia(state));
  if (!providers.some(hasProviderToken)) {
    return ThinkingLevel.HIGH;
  }
  try {
    return await runWithProviderFallbacks(
      providers,
      routeProviderThinkingLevel(state),
    );
  } catch (err) {
    console.warn(
      "[decision-model] all routeThinkingLevel providers failed:",
      err,
    );
    return ThinkingLevel.HIGH;
  }
};

export const decideThinkingLevelWithDecisionModel = async (
  prompt: string,
  history: HistoryEvent[],
  tools?: { name: string }[],
): Promise<ThinkingLevel | undefined> => {
  if (!isDecisionModelAvailable()) {
    return undefined;
  }
  const lastUser = lastParticipantUtterance(history);
  if (!lastUser || typeof lastUser.text !== "string" || !lastUser.text.trim()) {
    return undefined;
  }
  const state = formatAgentStateForDecisionModel(prompt, history, tools);
  const override = decisionModelOverrideInjection.access();
  if (override) {
    try {
      const answers = await override(state, {
        thinking_level: {
          type: "choice",
          criteria: decisionThinkingLevelCriteria,
          instructions: decisionThinkingLevelInstructions,
        },
      });
      const ans = answers.thinking_level ?? answers.requires_flash;
      if (!ans || ans.type !== "choice") return undefined;
      return parseDecisionThinkingLevel(ans.choice, ans.confidence);
    } catch (err) {
      console.warn(
        "[decision-model-thinking] thinking level decision check failed, failing open:",
        err,
      );
      return undefined;
    }
  }
  try {
    return await runWithProviderFallbacks(
      candidateProviders(hasDecisionMedia(state)),
      routeProviderThinkingLevel(state),
    );
  } catch (err) {
    console.warn(
      "[decision-model] all routeThinkingLevel providers failed:",
      err,
    );
    return undefined;
  }
};

export const routeTask = async (
  state: string | Record<string, unknown> | unknown[],
): Promise<ModelTier> => {
  const level = await routeThinkingLevel(state);
  return level === ThinkingLevel.LOW ? "lite" : "flash";
};

export type PastToolEpisode = {
  turnIndex: number;
  startTime: number;
  endTime: number;
  startTimeStr: string;
  endTimeStr: string;
  userText: string;
  botText: string;
  toolCalls: { name: string; params: unknown }[];
  toolResultsSummary: string[];
  eventsCount: number;
};

export const isLifecycleToolCallName = (name: string): boolean =>
  name === "learn_skill" ||
  name === "unlearn_skill" ||
  name === setThinkingLevelToolName ||
  name === cleanActiveMemoryToolName;

const isCrossTurnToolEvent = (
  history: HistoryEvent[],
  callId: string,
): boolean => {
  const callIdx = history.findIndex(
    (e) => e.type === "tool_call" && e.id === callId,
  );
  const resIdx = history.findIndex(
    (e) => e.type === "tool_result" && e.toolCallId === callId,
  );
  if (callIdx === -1 || resIdx === -1) return false;
  return hasInterveningConversationTurn(
    history,
    Math.min(callIdx, resIdx),
    Math.max(callIdx, resIdx),
  );
};

export const extractCandidateToolEpisodes = (
  history: HistoryEvent[],
): PastToolEpisode[] => {
  const lifecycleCallIds = new Set(
    history
      .filter(
        (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
          e.type === "tool_call" && isLifecycleToolCallName(e.name),
      )
      .map((e) => e.id),
  );
  const episodes: PastToolEpisode[] = [];
  let currentEpisode:
    | (Partial<PastToolEpisode> & {
      hasCrossTurnTool?: boolean;
      hasReplyAfterTools?: boolean;
    })
    | null = null;
  let turnIdx = 0;

  for (let i = 0; i < history.length; i++) {
    const e = history[i];
    if (e.type === "participant_utterance") {
      if (
        currentEpisode &&
        currentEpisode.toolCalls &&
        currentEpisode.toolCalls.length > 0 &&
        currentEpisode.toolResultsSummary &&
        currentEpisode.toolResultsSummary.length >=
          currentEpisode.toolCalls.length &&
        !currentEpisode.hasCrossTurnTool &&
        currentEpisode.hasReplyAfterTools &&
        currentEpisode.botText
      ) {
        episodes.push(currentEpisode as PastToolEpisode);
      }
      turnIdx++;
      currentEpisode = {
        turnIndex: turnIdx,
        startTime: e.timestamp,
        endTime: e.timestamp,
        startTimeStr: new Date(e.timestamp).toISOString(),
        endTimeStr: new Date(e.timestamp).toISOString(),
        userText: e.text ?? "",
        botText: "",
        toolCalls: [],
        toolResultsSummary: [],
        eventsCount: 1,
        hasCrossTurnTool: false,
        hasReplyAfterTools: false,
      };
    } else if (currentEpisode) {
      currentEpisode.endTime = e.timestamp;
      currentEpisode.endTimeStr = new Date(e.timestamp).toISOString();
      currentEpisode.eventsCount = (currentEpisode.eventsCount ?? 0) + 1;

      if (e.type === "tool_call") {
        if (!isLifecycleToolCallName(e.name)) {
          currentEpisode.toolCalls?.push({
            name: e.name,
            params: e.parameters,
          });
          currentEpisode.hasReplyAfterTools = false;
          if (isCrossTurnToolEvent(history, e.id)) {
            currentEpisode.hasCrossTurnTool = true;
          }
        }
      } else if (e.type === "tool_result") {
        if (!e.toolCallId || !lifecycleCallIds.has(e.toolCallId)) {
          const preview = typeof e.result === "string"
            ? e.result.slice(0, 150).toWellFormed().replace(/\n/g, " ")
            : "";
          currentEpisode.toolResultsSummary?.push(preview);
          if (e.toolCallId && isCrossTurnToolEvent(history, e.toolCallId)) {
            currentEpisode.hasCrossTurnTool = true;
          }
        }
      } else if (e.type === "own_utterance") {
        currentEpisode.botText = e.text ?? "";
        if ((currentEpisode.toolCalls?.length ?? 0) > 0) {
          currentEpisode.hasReplyAfterTools = true;
        }
      }
    }
  }

  if (episodes.length < 2) return [];

  const candidatePool = episodes.slice(0, -1);

  return candidatePool.filter((ep) => {
    const alreadyCompacted = history.some((e) =>
      e.type === "tool_call" &&
      e.name === cleanActiveMemoryToolName &&
      // deno-lint-ignore no-explicit-any
      (e.parameters as any)?.start_time === ep.startTimeStr
    );
    return !alreadyCompacted;
  });
};

export const isDeferredToolWakeupHistory = (
  history: HistoryEvent[],
): boolean => {
  const lifecycleCallIds = new Set(
    history
      .filter(
        (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
          e.type === "tool_call" && isLifecycleToolCallName(e.name),
      )
      .map((e) => e.id),
  );
  const lastSubstantive = history.findLast(
    (e) =>
      e.type !== "own_thought" &&
      !(e.type === "tool_call" && isLifecycleToolCallName(e.name)) &&
      !(e.type === "tool_result" && e.toolCallId &&
        lifecycleCallIds.has(e.toolCallId)),
  );
  return lastSubstantive?.type === "tool_result";
};

const isPostAnswerExternalTrigger = (e: HistoryEvent): boolean =>
  e.type === "external_event" ||
  (e.type === "own_thought" &&
    !e.modelMetadata &&
    typeof e.text === "string" &&
    Boolean(e.text.trim()) &&
    !e.text.startsWith("[This summary covers"));

const activeDecisionRequestText = (
  history: HistoryEvent[],
): string | undefined => {
  const lastUserIndex = history.findLastIndex(
    (e) =>
      e.type === "participant_utterance" ||
      e.type === "participant_edit_message",
  );
  const tailAfterUser = lastUserIndex >= 0
    ? history.slice(lastUserIndex + 1)
    : history;
  const userAlreadyAnswered = lastUserIndex === -1 ||
    tailAfterUser.some((e) =>
      e.type === "own_utterance" || e.type === "do_nothing"
    );
  if (userAlreadyAnswered) {
    const lastAnswerIndex = tailAfterUser.findLastIndex((e) =>
      e.type === "own_utterance" || e.type === "do_nothing"
    );
    const postAnswerSlice = lastAnswerIndex >= 0
      ? tailAfterUser.slice(lastAnswerIndex + 1)
      : tailAfterUser;
    const trigger = postAnswerSlice.findLast(isPostAnswerExternalTrigger);
    if (trigger && "text" in trigger && typeof trigger.text === "string") {
      const trimmed = trigger.text.trim();
      if (trimmed) return trimmed;
    }
  }
  const lastUser = lastParticipantUtterance(history);
  return lastUser && typeof lastUser.text === "string" && lastUser.text.trim()
    ? lastUser.text
    : undefined;
};

const maxSkillDecisionPromptChars = 4000;
const maxTopLevelToolDescriptionChars = 140;

const formatTopLevelToolsForSkillDecision = (
  // deno-lint-ignore no-explicit-any
  tools: Tool<any>[],
): string =>
  tools
    .map((t) => {
      const desc = (t.description ?? "").replace(/\s+/g, " ").trim();
      const shortDesc = desc.length > maxTopLevelToolDescriptionChars
        ? `${desc.slice(0, maxTopLevelToolDescriptionChars - 1)}…`
        : desc;
      return shortDesc ? `- ${t.name}: ${shortDesc}` : `- ${t.name}`;
    })
    .join("\n")
    .toWellFormed();

export const decideSkillsWithDecisionModel = async (
  prompt: string,
  history: HistoryEvent[],
  candidateSkills: Skill[],
  currentlyActiveSkills: Set<string>,
  // deno-lint-ignore no-explicit-any
  topLevelTools?: Tool<any>[],
): Promise<{ toLearn: Skill[]; toUnlearn: Skill[] }> => {
  if (!isDecisionModelAvailable()) {
    return { toLearn: [], toUnlearn: [] };
  }
  if (empty(candidateSkills)) {
    return { toLearn: [], toUnlearn: [] };
  }
  const currentRequestText = activeDecisionRequestText(history);
  if (!currentRequestText) {
    return { toLearn: [], toUnlearn: [] };
  }

  const inactiveSkills = candidateSkills.filter(
    (s) => !currentlyActiveSkills.has(s.name.toLowerCase()),
  );
  const activeSkills = candidateSkills.filter(
    (s) => currentlyActiveSkills.has(s.name.toLowerCase()),
  );
  const unlearnCandidates = isDeferredToolWakeupHistory(history)
    ? []
    : activeSkills;
  if (empty(inactiveSkills) && empty(unlearnCandidates)) {
    return { toLearn: [], toUnlearn: [] };
  }

  const recentDialogue = history
    .filter((e) =>
      e.type === "participant_utterance" || e.type === "own_utterance"
    )
    .slice(-4)
    .map((e) =>
      `${e.type === "participant_utterance" ? "User" : "Assistant"}: ${
        "text" in e && typeof e.text === "string" ? e.text : ""
      }`
    )
    .join("\n");

  const facts = verifiedToolFacts(history);
  const formattedTopLevelTools = topLevelTools && nonempty(topLevelTools)
    ? formatTopLevelToolsForSkillDecision(topLevelTools)
    : undefined;

  const state = {
    agent_role: prompt.slice(0, maxSkillDecisionPromptChars).toWellFormed(),
    ...(formattedTopLevelTools
      ? { available_top_level_tools: formattedTopLevelTools }
      : {}),
    verified_conversation_facts_and_history:
      (recentDialogue + (facts ? `\n\nFacts:\n${facts}` : "")).slice(-10000)
        .toWellFormed(),
    current_user_request: currentRequestText.toWellFormed(),
  };

  const questions = Object.fromEntries([
    ...inactiveSkills.map((s) => [
      s.name,
      {
        type: "noul" as const,
        instructions:
          `Does THIS conversation directly require loading the '${s.name}' skill (${s.description}) on this turn? Answer NO if available_top_level_tools already covers this turn, if the user message is only a greeting, acknowledgment, confirmation, or brief conversational reply needing no skill action, or if agent_role instructs delegating this work to a background child thread instead of running it here.`,
      },
    ]),
    ...unlearnCandidates.map((s) => [
      s.name,
      {
        type: "noul" as const,
        instructions:
          `Could answering this turn, looking up facts, or continuing this conversation require or benefit from the '${s.name}' skill (${s.description})? Answer YES if the conversation is still in an active workflow, onboarding/setup flow, or topic where '${s.name}' is likely to be needed on the next reply.`,
      },
    ]),
  ]);

  try {
    const answers = await callDecisionModel(state, questions);
    const scores = Object.fromEntries(
      candidateSkills.map((s) => {
        const ans = answers[s.name];
        return [s.name, ans && ans.type === "noul" ? ans.noul : 0];
      }),
    );

    const candidateToLearn = inactiveSkills
      .filter((s) => (scores[s.name] ?? 0) >= 0.75)
      .sort((a, b) => (scores[b.name] ?? 0) - (scores[a.name] ?? 0));

    const toLearn = candidateToLearn.length > 0
      ? [
        candidateToLearn[0],
        ...candidateToLearn.slice(1).filter((s) =>
          (scores[s.name] ?? 0) >= 0.80
        ),
      ]
      : [];

    const toUnlearn = unlearnCandidates
      .filter((s) => (scores[s.name] ?? 1) < 0.20);

    return { toLearn, toUnlearn };
  } catch (err) {
    console.warn(
      "[decision-model-skills] skill decision check failed, failing open:",
      err,
    );
    return { toLearn: [], toUnlearn: [] };
  }
};

export const decideSkillsWithGemini = decideSkillsWithDecisionModel;
export const decideSkillsWithRespan = decideSkillsWithDecisionModel;
export const decideSkillsWithJev = decideSkillsWithDecisionModel;

export const decideCleanupWithDecisionModel = async (
  prompt: string,
  history: HistoryEvent[],
): Promise<PastToolEpisode[]> => {
  if (!isDecisionModelAvailable()) {
    return [];
  }

  const candidateEpisodes = extractCandidateToolEpisodes(history);
  if (empty(candidateEpisodes)) return [];

  const lastUser = lastParticipantUtterance(history);
  const currentUserRequest = lastUser && typeof lastUser.text === "string"
    ? lastUser.text
    : "No prompt";

  const state = {
    agent_role: prompt.slice(0, 1000).toWellFormed(),
    current_user_request: currentUserRequest.toWellFormed(),
    past_tool_episodes: candidateEpisodes.map((ep) => ({
      turn_id: `turn_${ep.turnIndex}`,
      user_request: ep.userText.slice(0, 150).toWellFormed(),
      tools_invoked: ep.toolCalls.map((t) => t.name).join(", "),
      tool_results_preview: ep.toolResultsSummary.slice(0, 2).join(" | ")
        .slice(0, 200).toWellFormed(),
      bot_response: ep.botText.slice(0, 150).toWellFormed(),
    })),
  };

  const questions = Object.fromEntries(
    candidateEpisodes.map((ep) => [
      `compact_turn_${ep.turnIndex}`,
      {
        type: "noul" as const,
        instructions:
          `Should the intermediate tool execution logs of Turn ${ep.turnIndex} ("${
            ep.userText.slice(0, 60).toWellFormed()
          }") be compacted into a summary?`,
        criteria: {
          true:
            `The action or subtask in Turn ${ep.turnIndex} has been completed and responded to. The current user request ("${
              currentUserRequest.slice(0, 60).toWellFormed()
            }") does not require re-inspecting the exact raw tool output, error stack traces, or intermediate line numbers from Turn ${ep.turnIndex}.`,
          false:
            `The current user request is directly asking about, debugging, or relying on specific raw details from Turn ${ep.turnIndex} that would be lost if summarized.`,
        },
      },
    ]),
  );

  try {
    const answers = await callDecisionModel(state, questions);
    return candidateEpisodes.filter((ep) => {
      const ans = answers[`compact_turn_${ep.turnIndex}`];
      const score = ans && ans.type === "noul" ? ans.noul : 0;
      return score >= 0.60;
    });
  } catch (err) {
    console.warn(
      "[decision-model-cleanup] active memory cleanup check failed, failing open:",
      err,
    );
    return [];
  }
};

export const decideCleanupWithGemini = decideCleanupWithDecisionModel;
export const decideCleanupWithRespan = decideCleanupWithDecisionModel;
export const decideCleanupWithJev = decideCleanupWithDecisionModel;
