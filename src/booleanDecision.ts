import { tryCatch } from "gamla";
import { z } from "zod/v4";
import {
  callDecisionModel,
  isDecisionModelAvailable,
  isDecisionModelInjected,
  type NoulDecisionQuestion,
} from "./decisionModel.ts";
import { genJson } from "./genJson.ts";

export const defaultBooleanDecisionThreshold = 0.65;

export const booleanDecisionFallbackSchema: z.ZodObject<{
  decision: z.ZodBoolean;
}> = z.object({
  decision: z.boolean().describe(
    "True only if the condition is clearly satisfied with confidence meeting the threshold; otherwise false.",
  ),
}).strict();

export type BooleanDecisionFallbackArgs = {
  systemPrompt: string;
  userInput: string;
  schema: typeof booleanDecisionFallbackSchema;
};

export type BooleanDecisionInput = {
  question: string;
  context: unknown;
  instructions?: string | null;
  threshold?: number | null;
  fallback?: (
    args: BooleanDecisionFallbackArgs,
  ) => Promise<{ decision: boolean }>;
  onPrimaryError?: (err: unknown) => void;
  allowFallbackOnPrimaryError?: boolean;
};

export type BooleanDecisionResult = {
  trigger: boolean;
  score: number | null;
  threshold: number;
  source: "decision_model" | "gen_json_fallback";
};

const normalizeThreshold = (raw: number | null | undefined): number =>
  raw != null && Number.isFinite(raw)
    ? Math.max(0, Math.min(1, raw))
    : defaultBooleanDecisionThreshold;

const normalizeState = (context: unknown): Record<string, unknown> =>
  typeof context === "object" && context !== null && !Array.isArray(context)
    ? Object.fromEntries(Object.entries(context))
    : { context: context ?? "" };

const buildFallbackPrompt = (
  questionText: string,
  instructions: string | null,
  threshold: number,
): string =>
  [
    instructions ??
      `Decide whether the condition or question is true: ${questionText}`,
    `Question: ${questionText}`,
    `Return {"decision": true} only if the condition is clearly true/satisfied (confidence >= ${threshold}); otherwise return {"decision": false}.`,
  ].join("\n\n");

const runDefaultFallback = (
  { systemPrompt, userInput, schema }: BooleanDecisionFallbackArgs,
): Promise<{ decision: boolean }> =>
  genJson(
    {
      provider: "google",
      tier: "lite",
      disableThinking: true,
      disableDecisionRouting: true,
    },
    systemPrompt,
    schema,
  )(userInput);

const runFallback = async (
  state: Record<string, unknown>,
  questionText: string,
  instructions: string | null,
  threshold: number,
  fallback?: BooleanDecisionInput["fallback"],
): Promise<BooleanDecisionResult> => {
  const args: BooleanDecisionFallbackArgs = {
    systemPrompt: buildFallbackPrompt(questionText, instructions, threshold),
    userInput: JSON.stringify(state),
    schema: booleanDecisionFallbackSchema,
  };
  const raw = await (fallback ?? runDefaultFallback)(args);
  const parsed = booleanDecisionFallbackSchema.parse(raw);
  return {
    trigger: parsed.decision,
    score: null,
    threshold,
    source: "gen_json_fallback",
  };
};

const runPrimary = async (
  state: Record<string, unknown>,
  questionText: string,
  instructions: string | null,
  threshold: number,
): Promise<BooleanDecisionResult> => {
  const decisionQuestion: NoulDecisionQuestion = {
    type: "noul",
    instructions: instructions ??
      `Decide whether the condition or question is true: ${questionText}`,
    criteria: {
      true: `The condition '${questionText}' is clearly true / satisfied.`,
      false:
        `The condition '${questionText}' is false / not satisfied or negative.`,
    },
  };
  const answers = await callDecisionModel(state, {
    decision: decisionQuestion,
  });
  const answer = answers.decision;
  return answer?.type === "noul" && Number.isFinite(answer.noul)
    ? {
      trigger: answer.noul >= threshold,
      score: answer.noul,
      threshold,
      source: "decision_model",
    }
    : {
      trigger: false,
      score: null,
      threshold,
      source: "decision_model",
    };
};

export const evaluateBooleanDecision = (
  input: BooleanDecisionInput,
): Promise<BooleanDecisionResult> => {
  const questionText =
    typeof input.question === "string" && input.question.trim()
      ? input.question.trim()
      : "Should action be taken?";
  const threshold = normalizeThreshold(input.threshold);
  const instructions = input.instructions?.trim() || null;
  const state = normalizeState(input.context);

  if (!isDecisionModelAvailable()) {
    return runFallback(
      state,
      questionText,
      instructions,
      threshold,
      input.fallback,
    );
  }

  const allowFallback = input.allowFallbackOnPrimaryError ??
    (!isDecisionModelInjected() || Boolean(input.fallback));

  return tryCatch((err: unknown) => {
    if (!allowFallback) return Promise.reject(err);
    input.onPrimaryError?.(err);
    return runFallback(
      state,
      questionText,
      instructions,
      threshold,
      input.fallback,
    );
  })(() => runPrimary(state, questionText, instructions, threshold))();
};
