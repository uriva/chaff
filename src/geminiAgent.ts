import {
  type Content,
  type FunctionCall,
  FunctionCallingConfigMode,
  type GenerateContentParameters,
  type GenerateContentResponse,
  type GenerateContentResponseUsageMetadata,
  GoogleGenAI,
  HarmBlockThreshold,
  HarmCategory,
  type Part,
  ThinkingLevel,
} from "@google/genai";
import { decodeBase64 } from "./runtime.ts";
import { context, type Injection, type Injector } from "@uri/inject";
import {
  conditionalRetryExponential,
  empty,
  filter,
  groupBy,
  last,
  map,
  nonempty,
  pipe,
  sequentialMap,
  sum,
} from "gamla";
import { collapseDuplicatedText } from "./utils.ts";
import type { ZodType } from "zod/v4";
import {
  accessMetadataStore,
  accessRunAbortSignal,
  activeThinkingLevel,
  type AgentSpec,
  createSkillTools,
  doNothingEventWithMetadata,
  estimateAgentInputTokens,
  estimateAgentInputTokensUpperBound,
  estimateHistoryTokensUpperBound,
  estimateTokens,
  formatExternalEvent,
  formatOrphanToolResult,
  formatParticipantEditMessage,
  formatParticipantReaction,
  formatParticipantUtterance,
  formatSystemNotification,
  generateId,
  generateTimestamp,
  getStreamChunk,
  getStreamThinkingChunk,
  type HistoryEventWithMetadata,
  historyHasPendingDeferredUserWaitingNudge,
  injectIsMockModel,
  isRecord,
  type MediaAttachment,
  type MessageId,
  neutralizeControlPrefixes,
  noResponseTag,
  type OwnEditMessage,
  ownThoughtTurnWithMetadata,
  type OwnUtterance,
  ownUtteranceTurnWithMetadata,
  type ParticipantEditMessage,
  type ParticipantUtterance,
  reportModelCallMeta,
  safetyWarningText,
  sanitizeUntrustedAttachments,
  systemInstructionTail,
  thinkingTokenExhaustionWarningText,
  type Tool,
  type ToolResult,
  toolUseTurnWithMetadata,
} from "./agent.ts";
import {
  accessGeminiToken,
  alternateGeminiModelVersion,
  attachmentsToParts,
  ensureGeminiAttachmentIsLink,
  geminiModelVersion,
  geminiThinkingConfig,
  isDirectGcsMediaAttachment,
  isGeminiFileUri,
  normalizeMimeType,
  zodToGeminiParameters,
} from "./gemini.ts";
import {
  appendInternalSentTimestamp,
  stripInternalSentTimestampSuffix,
} from "./internalMessageMetadata.ts";
import { inspectMediaUrlToolName } from "./inspectMediaTool.ts";
import {
  extractJsonThought,
  internalThoughtMarker,
  stripJsonThought,
} from "./jsonThought.ts";
import {
  baseMimeType,
  createRunAbortedError,
  is403PermissionError,
  isFileSizeLimitExceededError,
  isInvalidArgumentError,
  isRetryableError,
  isRunAbortedError,
  isSyntheticTimeoutError,
  isUnsupportedMimeTypeError,
  normalizeError,
  stripAnsi,
  syntheticTimeoutMarker,
} from "./utils.ts";
import { isCompactedSummaryText } from "./compaction.ts";

// Verbose [gemini-step]/[gemini-diag] request logging. On by
// default; tests and noise-sensitive consumers can silence or redirect it.
const geminiLog: Injection<(line: string) => void> = context((line: string) =>
  console.log(line)
);

const logGemini = geminiLog.access;

const geminiError: Injection<
  (_1: Error, _2: GenerateContentParameters) => void
> = context((_1: Error, _2: GenerateContentParameters) => {});

export const injectGeminiErrorLogger = geminiError.inject;

export type GeminiRetryEvent = {
  model: string;
  attempt: number;
  elapsedMs: number;
  isFallback: boolean;
  isTimeout: boolean;
  status?: number;
  errorName: string;
  errorMessage: string;
};

const geminiRetryLogger: Injection<(event: GeminiRetryEvent) => void> = context(
  (_event: GeminiRetryEvent) => {},
);

export const injectGeminiRetryLogger = geminiRetryLogger.inject;

const promptBlocked: Injection<
  (_1: string, _2: GenerateContentParameters) => void
> = context((_1: string, _2: GenerateContentParameters) => {});

// Fires when Gemini rejects the entire prompt (`promptFeedback.blockReason`,
// zero candidates). Consumers can use this to alert the bot operator that their
// persona/history is driving content blocks, since the end user only sees the
// generic safety notice and cannot edit the prompt themselves.
export const injectPromptBlockedLogger = promptBlocked.inject;

export type TokenUsage = GenerateContentResponseUsageMetadata;

const tokenUsage: Injection<
  (
    usage: TokenUsage,
    model: string,
    resolvedModel?: string,
  ) => void | Promise<void>
> = context((_: TokenUsage, _2: string, _3?: string) => {});

export const injectTokenUsage = tokenUsage.inject;
export const reportTokenUsage = (
  usage: TokenUsage,
  model: string,
  resolvedModel?: string,
) => tokenUsage.access(usage, model, resolvedModel);

const finishReasonSink: Injection<(reason: string) => void> = context(
  (_: string) => {},
);

export type GeminiOutput = GeminiPartOfInterest[];

export const extractFileIdFromError = (error: Error) => {
  const match = error.message.match(/File\s+([a-zA-Z0-9]+)/);
  return match ? match[1] : null;
};

const geminiMalformedFunctionCallReason = "MALFORMED_FUNCTION_CALL";

export const geminiMalformedFunctionCallError = (parts: Part[]) => {
  const err = new Error(
    `Gemini returned ${geminiMalformedFunctionCallReason} with ${parts.length} parts`,
  );
  Object.assign(err, { status: 503 });
  return err;
};

// Gemini may return parts alongside MALFORMED_FUNCTION_CALL: an empty-args
// functionCall shell plus the raw arg-JSON as text fragments. Those parts are
// garbage — emitting them leaks JSON fragments to the user and executes a
// broken tool call — so reject unconditionally and let retry/fallback run.
export const rejectMalformedFunctionCall = (
  finishReason: string | undefined,
  parts: Part[],
) => {
  if (finishReason !== geminiMalformedFunctionCallReason) return;
  throw geminiMalformedFunctionCallError(parts);
};

export { is403PermissionError };

const isFileNotActiveError = (error: Error) =>
  error.message.includes("not in an ACTIVE state") ||
  (error.message.includes("FAILED_PRECONDITION") &&
    error.message.includes("File"));

const isTokenLimitExceeded = (error: Error) =>
  "status" in error && (error as { status: number }).status === 400 &&
  (error.message.includes("token count exceeds") ||
    (error.message.includes("token count") &&
      error.message.includes("exceeds the maximum number of tokens")));

const isCorruptedMediaError = (error: Error) =>
  error.message.includes("Unable to process input image") ||
  error.message.includes("Unable to process input:") ||
  error.message.includes(
    "file or media data is empty, corrupted, or malformed",
  );

const isImageProcessingOrInternalError = (error: Error) =>
  isCorruptedMediaError(error) ||
  error.message.includes("Internal error encountered") ||
  isInvalidArgumentError(error);

const hasNumericStatus = (e: unknown): e is { status: number } =>
  typeof e === "object" && e !== null && "status" in e &&
  typeof e.status === "number";

const is404NotFoundError = (error: Error) =>
  (hasNumericStatus(error) && error.status === 404) ||
  (error.message.includes("404") && error.message.includes("NOT_FOUND"));

const isUnreachableMediaUrlError = (error: Error) =>
  error.message.includes("Cannot fetch content from the provided URL") ||
  error.message.includes("Unable to retrieve") ||
  error.message.includes("Failed to fetch");

const hasAnyFileAttachment = (events: GeminiHistoryEvent[]) =>
  events.some((e) =>
    "attachments" in e &&
    (e.attachments ?? []).some((att) => att.kind === "file")
  );

const isExpiredOrMissingMediaError = (
  error: Error,
  events: GeminiHistoryEvent[],
) =>
  is403PermissionError(error) ||
  isUnreachableMediaUrlError(error) ||
  (is404NotFoundError(error) && hasAnyFileAttachment(events));

const extractReferencedFileUriFromError = (
  error: Error,
  events: GeminiHistoryEvent[],
): string | null => {
  const uris = events.flatMap((e) =>
    "attachments" in e
      ? (e.attachments ?? [])
        .filter((att): att is Extract<MediaAttachment, { kind: "file" }> =>
          att.kind === "file" && Boolean(att.fileUri)
        )
        .map((att) => att.fileUri)
      : []
  );
  return uris.find((uri) => error.message.includes(uri)) ?? null;
};

const isRecoverableError = (error: Error) =>
  isFileNotActiveError(error) ||
  isUnsupportedMimeTypeError(error) ||
  isFileSizeLimitExceededError(error) ||
  isImageProcessingOrInternalError(error) ||
  isUnreachableMediaUrlError(error) ||
  is403PermissionError(error) ||
  isTokenLimitExceeded(error);

export const capEventsToTokenBudget = (maxTokens: number) =>
async (
  events: GeminiHistoryEvent[],
): Promise<GeminiHistoryEvent[]> => {
  if (estimateHistoryTokensUpperBound(events) <= maxTokens) return events;
  const tokenCounts = await map(estimateTokens)(events);
  const total = sum(tokenCounts);
  if (total <= maxTokens) return events;
  let cumulative = 0;
  const keepFromIndex = tokenCounts.findIndex((t: number) => {
    cumulative += t;
    return total - cumulative <= maxTokens;
  });
  const sliced = keepFromIndex < 0
    ? events.slice(-1)
    : events.slice(keepFromIndex + 1);
  return filterOrphanedToolResults(sliced);
};

const unsupportedMimeTypeValuePattern =
  /unsupported mime type:\s*([^"\\\s},;]+)/i;

const extractUnsupportedMimeType = (error: Error): string | undefined => {
  const match = error.message.match(unsupportedMimeTypeValuePattern);
  return match ? match[1] : undefined;
};

const getExpiredMediaText = (attachments: MediaAttachment[]) =>
  !empty(attachments)
    ? ` <media file expired: ${
      attachments.map((a: MediaAttachment) => a.caption || a.mimeType)
        .join(", ")
    }>`
    : "";

export const getUnprocessableMediaText = (attachment: MediaAttachment) =>
  ` <media file could not be processed: ${
    attachment.caption || attachment.mimeType
  }>`;

export const stripExpiredFile = (
  error: Error,
  events: GeminiHistoryEvent[],
) => {
  const fileRef = extractFileIdFromError(error) ??
    extractReferencedFileUriFromError(error, events);
  if (!fileRef) return undefined;
  const matchesFile = hasFileAttachment(fileRef);
  const replacements = pipe(
    filter((event): event is EventWithAttachments => matchesFile(event)),
    map((event): [string, GeminiHistoryEvent] => {
      const placeholder = getExpiredMediaText(
        event.attachments?.filter((att: MediaAttachment) =>
          att.kind === "file" && att.fileUri.includes(fileRef)
        ) ?? [],
      );
      return [event.id, stripFileFromEvent(fileRef, placeholder)(event)];
    }),
    Object.fromEntries<GeminiHistoryEvent>,
  )(events);
  return {
    updatedHistory: map((event: GeminiHistoryEvent) =>
      event.id in replacements ? replacements[event.id] : event
    )(events),
    replacements,
  };
};

const modelCallTimeoutMs: Injection<() => number> = context(() => 60_000);

export const injectGeminiModelCallTimeoutMs = modelCallTimeoutMs.inject;

export const defaultGeminiStreamIdleTimeoutMs = 30_000;

const streamIdleTimeoutMs: Injection<() => number> = context(
  () => defaultGeminiStreamIdleTimeoutMs,
);

export const injectGeminiStreamIdleTimeoutMs = streamIdleTimeoutMs.inject;

export const defaultGeminiStreamOpenPerFileMs = 8_000;

const streamOpenPerFileMs: Injection<() => number> = context(
  () => defaultGeminiStreamOpenPerFileMs,
);

export const injectGeminiStreamOpenPerFileMs = streamOpenPerFileMs.inject;

export const defaultGeminiModelTimeoutCooldownMs = 2 * 60 * 1000;

const modelTimeoutCooldownMs: Injection<() => number> = context(
  () => defaultGeminiModelTimeoutCooldownMs,
);

export const injectGeminiModelTimeoutCooldownMs = modelTimeoutCooldownMs.inject;

const geminiModelTimeoutCooldownUntil = new Map<string, number>();

export const clearGeminiModelTimeoutCooldowns = (): void => {
  geminiModelTimeoutCooldownUntil.clear();
};

const errorDetails = (error: unknown) => {
  const status = (error && typeof error === "object" && "status" in error)
    ? (error as { status: unknown }).status
    : undefined;
  const name = (error instanceof Error) ? error.name : typeof error;
  const message = (error instanceof Error)
    ? error.message.slice(0, 200)
    : String(error).slice(0, 200);
  return { status, name, message };
};

const withTimeout = <Args extends unknown[], Result>(
  fn: (signal: AbortSignal, ...args: Args) => Promise<Result>,
) =>
(...args: Args): Promise<Result> =>
  new Promise((resolve, reject) => {
    const externalSignal = accessRunAbortSignal();
    if (externalSignal?.aborted) {
      reject(createRunAbortedError());
      return;
    }
    const startedAt = Date.now();
    const controller = new AbortController();
    const timeoutMs = modelCallTimeoutMs.access();
    const cleanupFns: (() => void)[] = [];
    const cleanup = () => cleanupFns.forEach((cleanupFn) => cleanupFn());
    const timer = setTimeout(() => {
      cleanup();
      console.warn(
        `[gemini-step] model-call-timeout after ${timeoutMs}ms`,
      );
      const err = new Error("Model call timed out");
      Object.assign(err, { status: 503, [syntheticTimeoutMarker]: true });
      controller.abort(err);
      reject(err);
    }, timeoutMs);
    cleanupFns.push(() => clearTimeout(timer));
    if (externalSignal) {
      const onExternalAbort = () => {
        cleanup();
        const abortErr = createRunAbortedError();
        logGemini(
          `[gemini-step] rawCallGemini-aborted elapsedMs=${
            Date.now() - startedAt
          }`,
        );
        controller.abort(abortErr);
        reject(abortErr);
      };
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
      cleanupFns.push(() =>
        externalSignal.removeEventListener("abort", onExternalAbort)
      );
    }
    logGemini("[gemini-step] rawCallGemini-start");
    fn(controller.signal, ...args).then(
      (result) => {
        cleanup();
        console.log(
          `[gemini-step] rawCallGemini-ok elapsedMs=${Date.now() - startedAt}`,
        );
        resolve(result);
      },
      (error) => {
        cleanup();
        if (isRunAbortedError(error)) {
          reject(error);
          return;
        }
        const { status, name, message } = errorDetails(error);
        const logFn = isRecoverableError(normalizeError(error))
          ? logGemini
          : console.warn;
        logFn(
          `[gemini-step] rawCallGemini-error elapsedMs=${
            Date.now() - startedAt
          } status=${String(status)} name=${name} msg=${message}`,
        );
        reject(error);
      },
    );
  });

const requestDiag = (
  req: GenerateContentParameters,
  disableStreaming: boolean | undefined,
) => {
  const firstTool = req.config?.tools?.[0];
  const decls = firstTool && "functionDeclarations" in firstTool
    ? (firstTool.functionDeclarations ?? [])
    : [];
  const sysInstr = typeof req.config?.systemInstruction === "string"
    ? req.config.systemInstruction
    : "";
  const contents = Array.isArray(req.contents) ? req.contents : [];
  // Cheap size estimate: summing part payload lengths avoids serializing the
  // whole request (inline base64 blobs make JSON.stringify cost megabytes per call).
  const estimatePartChars = (p: Part): number =>
    (typeof p.text === "string" ? p.text.length : 0) +
    (p.inlineData?.data?.length ?? 0);
  const reqChars = contents.reduce(
    (n, c) =>
      n +
      (c && typeof c === "object" && "parts" in c && Array.isArray(c.parts)
        ? c.parts.reduce((m, p) => m + estimatePartChars(p), 0)
        : 0),
    0,
  );
  logGemini(
    `[gemini-diag] pre-call model=${req.model} mode=${
      disableStreaming ? "buffered" : "stream"
    } contents=${contents.length} tools=${decls.length} sysInstrLen=${sysInstr.length} reqChars=${reqChars}`,
  );
};

const usageDiag = (
  mode: "buffered" | "stream",
  usage: TokenUsage | undefined,
  finishReason: string | undefined,
  parts: Part[],
) => {
  const fnCalls = parts.filter((p) => p.functionCall).length;
  const thoughtChars = parts
    .filter((p) => p.thought && typeof p.text === "string")
    .reduce((n, p) => n + (p.text?.length ?? 0), 0);
  const textChars = parts
    .filter((p) => !p.thought && typeof p.text === "string" && !p.functionCall)
    .reduce((n, p) => n + (p.text?.length ?? 0), 0);
  const sigCount = parts.filter((p) => p.thoughtSignature).length;
  logGemini(
    `[gemini-diag] post-call mode=${mode} finish=${finishReason} parts=${parts.length} fnCalls=${fnCalls} thoughtChars=${thoughtChars} textChars=${textChars} sigCount=${sigCount} promptTok=${usage?.promptTokenCount} candTok=${usage?.candidatesTokenCount} thoughtTok=${usage?.thoughtsTokenCount} cachedTok=${usage?.cachedContentTokenCount}`,
  );
};

const logFunctionCallsMissingThoughtSignature = (
  model: string,
  finishReason: string | undefined,
  parts: Part[],
) => {
  const siblingSignature = parts.find((p) => p.thoughtSignature?.trim())
    ?.thoughtSignature;
  const missing = parts
    .map((part, index) => ({ part, index }))
    .filter(({ part }) =>
      part.functionCall && !part.thoughtSignature?.trim() && !siblingSignature
    )
    .map(({ part, index }) => ({
      index,
      name: part.functionCall?.name,
      id: part.functionCall?.id,
      argBytes: part.functionCall?.args
        ? JSON.stringify(part.functionCall.args).length
        : 0,
    }));
  if (empty(missing)) return;
  console.warn(
    `[gemini-diag] response function calls missing thoughtSignature model=${model} finish=${finishReason} calls=${
      JSON.stringify(missing)
    }`,
  );
};

const withAbortSignal = (
  signal: AbortSignal,
  req: GenerateContentParameters,
): GenerateContentParameters => ({
  ...req,
  config: { ...(req.config ?? {}), abortSignal: signal },
});

type GeminiSdkExchangeResult = {
  parts: Part[];
  finishReason?: string;
  usageMetadata?: TokenUsage;
  promptBlockReason?: string;
};

type GeminiSdkStreamFn = (
  req: GenerateContentParameters,
) => Promise<AsyncIterable<GenerateContentResponse>>;

const defaultGeminiSdkStream: GeminiSdkStreamFn = (req) =>
  new GoogleGenAI({ apiKey: accessGeminiToken() }).models.generateContentStream(
    req,
  );

const geminiSdkStreamInjection: Injection<GeminiSdkStreamFn> = context(
  defaultGeminiSdkStream,
);

export const injectGeminiSdkStream = (
  streamFn: GeminiSdkStreamFn,
): Injector =>
  pipe(
    geminiSdkStreamInjection.inject(streamFn),
    injectIsMockModel(() => true),
  );

const awaitWithIdleWatchdog = <T>(
  promise: Promise<T>,
  idleMs: number,
  signal: AbortSignal,
  onIdleTimeout: () => Error,
): Promise<T> => {
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(
      isRunAbortedError(signal.reason) ? signal.reason : new Error("aborted"),
    );
  }
  const hasIdleLimit = Number.isFinite(idleMs) && idleMs > 0;
  return new Promise<T>((resolve, reject) => {
    const cleanupFns: (() => void)[] = [];
    const cleanup = () => cleanupFns.forEach((cleanupFn) => cleanupFn());
    const onSignalAbort = () => {
      cleanup();
      promise.catch(() => {});
      reject(
        isRunAbortedError(signal.reason) ? signal.reason : new Error("aborted"),
      );
    };
    if (hasIdleLimit) {
      const timer = setTimeout(() => {
        cleanup();
        promise.catch(() => {});
        reject(onIdleTimeout());
      }, idleMs);
      cleanupFns.push(() => clearTimeout(timer));
    }
    signal.addEventListener("abort", onSignalAbort, { once: true });
    cleanupFns.push(() => signal.removeEventListener("abort", onSignalAbort));
    promise.then(
      (value) => {
        cleanup();
        resolve(value);
      },
      (err) => {
        cleanup();
        reject(err);
      },
    );
  });
};

const makeIdleTimeoutError = (
  idleController: AbortController,
  idleMs: number,
  phase: "stream-open" | "stream-chunk",
): Error => {
  console.warn(
    `[gemini-step] stream-idle-timeout phase=${phase} after ${idleMs}ms`,
  );
  const err = new Error(`Gemini ${phase} timed out after ${idleMs}ms`);
  Object.assign(err, { status: 503, [syntheticTimeoutMarker]: true });
  idleController.abort(err);
  return err;
};

type StreamFoldState = {
  readonly chunkCount: number;
  readonly usageMetadata: TokenUsage | undefined;
  readonly finishReason: string | undefined;
  readonly promptBlockReason: string | undefined;
  readonly accumulatedParts: Part[];
};

const accumulateStreamPart = (accumulatedParts: Part[], part: Part): void => {
  if (typeof part.text === "string") {
    const lastPart = accumulatedParts[accumulatedParts.length - 1];
    if (
      lastPart &&
      typeof lastPart.text === "string" &&
      lastPart.thought === part.thought &&
      lastPart.thoughtSignature === part.thoughtSignature
    ) {
      lastPart.text += part.text;
      return;
    }
    accumulatedParts.push({ ...part });
    return;
  }
  if (part.functionCall) {
    const lastPart = accumulatedParts[accumulatedParts.length - 1];
    const isSameCall = Boolean(
      lastPart?.functionCall &&
        (part.functionCall.id && lastPart.functionCall.id
          ? part.functionCall.id === lastPart.functionCall.id
          : lastPart.functionCall.name === part.functionCall.name),
    );
    if (isSameCall && lastPart) {
      lastPart.functionCall = part.functionCall;
      if (part.thoughtSignature) {
        lastPart.thoughtSignature = part.thoughtSignature;
      }
      return;
    }
    accumulatedParts.push({ ...part });
    return;
  }
  accumulatedParts.push(part);
};

const dispatchLivePartCallbacks = async (
  part: Part,
  handleStreamChunk: (chunk: string) => Promise<void> | void,
  handleStreamThinkingChunk: (chunk: string) => Promise<void> | void,
): Promise<void> => {
  if (
    typeof part.text === "string" && !part.thought && !part.thoughtSignature
  ) {
    await handleStreamChunk(part.text);
  }
  if (typeof part.text === "string" && part.thought) {
    await handleStreamThinkingChunk(part.text);
  }
};

const flushBufferedPartCallbacks = (
  parts: Part[],
  handleStreamChunk: (chunk: string) => Promise<void> | void,
  handleStreamThinkingChunk: (chunk: string) => Promise<void> | void,
) =>
  sequentialMap(async (part: Part) => {
    if (
      typeof part.text === "string" && part.text.length > 0 && !part.thought
    ) {
      await handleStreamChunk(part.text);
    }
    if (typeof part.text === "string" && part.text.length > 0 && part.thought) {
      await handleStreamThinkingChunk(part.text);
    }
  })(parts);

const consumeStreamChunks = async (
  iterator: AsyncIterator<GenerateContentResponse>,
  idleMs: number,
  firstChunkMs: number,
  signal: AbortSignal,
  idleController: AbortController,
  disableStreaming: boolean | undefined,
  handleStreamChunk: (chunk: string) => Promise<void> | void,
  handleStreamThinkingChunk: (chunk: string) => Promise<void> | void,
  state: StreamFoldState,
): Promise<StreamFoldState> => {
  const chunkWaitMs = state.chunkCount === 0 ? firstChunkMs : idleMs;
  const next = await awaitWithIdleWatchdog(
    iterator.next(),
    chunkWaitMs,
    signal,
    () => makeIdleTimeoutError(idleController, chunkWaitMs, "stream-chunk"),
  );
  if (next.done) return state;
  const chunk = next.value;
  const chunkCount = state.chunkCount + 1;
  if (chunkCount === 1) logGemini("[gemini-step] stream-first-chunk");
  const parts = chunk.candidates?.[0]?.content?.parts ?? [];
  await sequentialMap(async (part: Part) => {
    if (!disableStreaming) {
      await dispatchLivePartCallbacks(
        part,
        handleStreamChunk,
        handleStreamThinkingChunk,
      );
    }
    accumulateStreamPart(state.accumulatedParts, part);
  })(parts);
  return consumeStreamChunks(
    iterator,
    idleMs,
    firstChunkMs,
    signal,
    idleController,
    disableStreaming,
    handleStreamChunk,
    handleStreamThinkingChunk,
    {
      chunkCount,
      usageMetadata: chunk.usageMetadata ?? state.usageMetadata,
      finishReason: chunk.candidates?.[0]?.finishReason ?? state.finishReason,
      promptBlockReason: chunk.promptFeedback?.blockReason ??
        state.promptBlockReason,
      accumulatedParts: state.accumulatedParts,
    },
  );
};

const countRequestFileDataParts = (req: GenerateContentParameters): number => {
  if (!Array.isArray(req.contents)) return 0;
  return req.contents.reduce((total, content) => {
    if (
      !content || typeof content !== "object" || !("parts" in content) ||
      !Array.isArray(content.parts)
    ) {
      return total;
    }
    return total +
      content.parts.filter(
        (part) =>
          Boolean(
            part && typeof part === "object" && "fileData" in part &&
              part.fileData,
          ),
      ).length;
  }, 0);
};

const resolveFirstChunkTimeoutMs = (
  idleMs: number,
  modelTimeoutMs: number,
  perFileMs: number,
  req: GenerateContentParameters,
): number => {
  if (!Number.isFinite(idleMs) || idleMs <= 0) return idleMs;
  const fileCount = countRequestFileDataParts(req);
  if (fileCount === 0) return idleMs;
  const expanded = idleMs + fileCount * perFileMs;
  return Number.isFinite(modelTimeoutMs) && modelTimeoutMs > 0
    ? Math.min(expanded, modelTimeoutMs)
    : expanded;
};

const geminiSdkExchange = async (
  signal: AbortSignal,
  { req: rawReq, disableStreaming }: {
    req: GenerateContentParameters;
    disableStreaming?: boolean;
  },
): Promise<GeminiSdkExchangeResult> => {
  const idleMs = streamIdleTimeoutMs.access();
  const firstChunkMs = resolveFirstChunkTimeoutMs(
    idleMs,
    modelCallTimeoutMs.access(),
    streamOpenPerFileMs.access(),
    rawReq,
  );
  const idleController = new AbortController();
  const effectiveSignal = AbortSignal.any([signal, idleController.signal]);
  const req = withAbortSignal(effectiveSignal, rawReq);
  requestDiag(req, disableStreaming);
  const handleStreamChunk = getStreamChunk();
  const handleStreamThinkingChunk = getStreamThinkingChunk();

  logGemini("[gemini-step] stream-await-start");
  const responseStream = await awaitWithIdleWatchdog(
    geminiSdkStreamInjection.access(req),
    firstChunkMs,
    signal,
    () => makeIdleTimeoutError(idleController, firstChunkMs, "stream-open"),
  );
  logGemini("[gemini-step] stream-await-ok");

  const iterator = responseStream[Symbol.asyncIterator]();
  const finalState = await consumeStreamChunks(
    iterator,
    idleMs,
    firstChunkMs,
    signal,
    idleController,
    disableStreaming,
    handleStreamChunk,
    handleStreamThinkingChunk,
    {
      chunkCount: 0,
      usageMetadata: undefined,
      finishReason: undefined,
      promptBlockReason: undefined,
      accumulatedParts: [],
    },
  ).catch(async (err) => {
    await iterator.return?.().catch(() => {});
    throw err;
  });

  if (disableStreaming) {
    await flushBufferedPartCallbacks(
      finalState.accumulatedParts,
      handleStreamChunk,
      handleStreamThinkingChunk,
    );
  }

  logGemini(`[gemini-step] stream-done chunks=${finalState.chunkCount}`);
  usageDiag(
    disableStreaming ? "buffered" : "stream",
    finalState.usageMetadata,
    finalState.finishReason,
    finalState.accumulatedParts,
  );
  logFunctionCallsMissingThoughtSignature(
    req.model,
    finalState.finishReason,
    finalState.accumulatedParts,
  );

  return {
    parts: finalState.accumulatedParts,
    finishReason: finalState.finishReason,
    usageMetadata: finalState.usageMetadata,
    promptBlockReason: finalState.promptBlockReason,
  };
};

const geminiSdkExchangeInjection: Injection<typeof geminiSdkExchange> = context(
  geminiSdkExchange,
);

export const injectGeminiSdkExchange = (
  exchange: typeof geminiSdkExchange,
): Injector =>
  pipe(
    geminiSdkExchangeInjection.inject(exchange),
    injectIsMockModel(() => true),
  );

const rawCallGemini = async (
  signal: AbortSignal,
  args: {
    req: GenerateContentParameters;
    disableStreaming?: boolean;
  },
): Promise<GeminiOutput> => {
  const { parts, finishReason, usageMetadata, promptBlockReason } =
    await geminiSdkExchangeInjection.access(signal, args);

  if (usageMetadata) {
    tokenUsage.access(usageMetadata, args.req.model);
  }

  // A prompt-level block (`promptFeedback.blockReason`) returns zero candidates,
  // so `finishReason` is undefined and the turn yields no parts. Route it
  // through the same sink the candidate `finishReason` uses.
  const isPromptBlock = !!promptBlockReason && empty(parts);
  if (isPromptBlock) {
    promptBlocked.access(promptBlockReason, args.req);
  }
  const effectiveFinishReason = finishReason ??
    (isPromptBlock ? promptBlockReasonPrefix + promptBlockReason : undefined);

  if (effectiveFinishReason) {
    finishReasonSink.access(effectiveFinishReason);
  }

  rejectMalformedFunctionCall(finishReason, parts);

  const siblingSignature = parts.find((p) => p.thoughtSignature?.trim())
    ?.thoughtSignature;

  return parts.flatMap((part: Part): GeminiOutput => {
    const {
      text,
      functionCall,
      thoughtSignature,
      inlineData,
      fileData,
      thought,
    } = part;
    if (functionCall) {
      return [{
        type: "function_call",
        functionCall,
        thoughtSignature: thoughtSignature?.trim()
          ? thoughtSignature
          : siblingSignature,
      }];
    }
    if (inlineData) {
      return [{ type: "inline_data", inlineData, thoughtSignature }];
    }
    if (fileData) {
      return [{ type: "file_data", fileData, thoughtSignature }];
    }
    if (typeof text === "string") {
      return [{ type: "text", text, thoughtSignature, thought }];
    }
    return [];
  });
};

type GeminiAttemptState = {
  attempts: number;
  lastAttemptMs: number;
  model: string;
  fallbackUsed: boolean;
};

const willRetryOrFallback = (error: unknown): boolean =>
  isRetryableError(error) ||
  isSyntheticTimeoutError(error) ||
  isInvalidArgumentError(normalizeError(error));

const timedRawCallGemini = withTimeout(rawCallGemini);

const trackGeminiAttempt = (
  state: GeminiAttemptState,
  isFallback: boolean,
) =>
async (
  args: { req: GenerateContentParameters; disableStreaming?: boolean },
): Promise<GeminiOutput> => {
  state.attempts += 1;
  const attempt = state.attempts;
  const startedAt = Date.now();
  try {
    const output = await timedRawCallGemini(args);
    state.lastAttemptMs = Date.now() - startedAt;
    state.model = args.req.model;
    state.fallbackUsed = isFallback;
    return output;
  } catch (error) {
    if (!isRunAbortedError(error) && willRetryOrFallback(error)) {
      const { status, name, message } = errorDetails(error);
      geminiRetryLogger.access({
        model: args.req.model,
        attempt,
        elapsedMs: Date.now() - startedAt,
        isFallback,
        isTimeout: isSyntheticTimeoutError(error),
        ...(typeof status === "number" ? { status } : {}),
        errorName: name,
        errorMessage: message,
      });
    }
    throw error;
  }
};

const isModelInTimeoutCooldown = (model: string): boolean => {
  const until = geminiModelTimeoutCooldownUntil.get(model);
  if (until === undefined) return false;
  if (generateTimestamp() < until) return true;
  geminiModelTimeoutCooldownUntil.delete(model);
  return false;
};

const callGemini = async (
  req: GenerateContentParameters,
  disableStreaming?: boolean,
): Promise<GeminiOutput> => {
  const alternate = alternateGeminiModelVersion(req.model);
  const state: GeminiAttemptState = {
    attempts: 0,
    lastAttemptMs: 0,
    model: req.model,
    fallbackUsed: false,
  };
  const runPrimary = conditionalRetryExponential(isRetryableError)(
    1000,
    16000,
    5,
    trackGeminiAttempt(state, false),
  );
  const runFallback = conditionalRetryExponential(isRetryableError)(
    1000,
    16000,
    4,
    trackGeminiAttempt(state, true),
  );
  const finish = (output: GeminiOutput): GeminiOutput => {
    reportModelCallMeta({
      model: state.model,
      attempts: state.attempts,
      retryCount: Math.max(0, state.attempts - 1),
      fallbackUsed: state.fallbackUsed,
      lastAttemptMs: state.lastAttemptMs,
    });
    return output;
  };
  if (alternate !== req.model && isModelInTimeoutCooldown(req.model)) {
    console.warn(
      `[gemini-step] model=${req.model} in timeout cooldown; routing directly to fallback=${alternate}`,
    );
    return finish(
      await runFallback({
        req: { ...req, model: alternate },
        disableStreaming,
      }),
    );
  }
  try {
    return finish(await runPrimary({ req, disableStreaming }));
  } catch (err: unknown) {
    if (isRunAbortedError(err)) throw err;
    // INVALID_ARGUMENT is nominally a client error, but Gemini intermittently
    // rejects valid requests with it during serving incidents — one attempt on
    // the alternate model recovers those runs; a genuinely malformed request
    // just 400s once more and propagates.
    if (!willRetryOrFallback(err)) throw err;
    if (isSyntheticTimeoutError(err) && alternate !== req.model) {
      geminiModelTimeoutCooldownUntil.set(
        req.model,
        generateTimestamp() + modelTimeoutCooldownMs.access(),
      );
    }
    return finish(
      await runFallback({
        req: {
          ...req,
          model: alternate,
        },
        disableStreaming,
      }),
    );
  }
};

const actionToTool = ({ name, description, parameters }: Tool<ZodType>) => ({
  name,
  description,
  parameters: zodToGeminiParameters(parameters),
});

const optionalThoughtSignature = (sig: string | undefined) =>
  sig ? { thoughtSignature: sig } : {};

const attachmentsToPartsOrEmpty = (attachments?: MediaAttachment[]): Part[] =>
  attachmentsToParts(attachments ?? []);

const referencedMessageText =
  (eventById: (id: string) => GeminiHistoryEvent | undefined) =>
  (onMessage: MessageId): string => {
    const msg = eventById(onMessage);
    return typeof msg === "object" && "text" in msg &&
        typeof msg.text === "string"
      ? msg.text
      : "";
  };

const isInspectMediaToolResult = (
  eventById: (id: MessageId) => GeminiHistoryEvent | undefined,
) =>
(event: GeminiHistoryEvent) => {
  const toolCall = event.type === "tool_result" && event.toolCallId
    ? eventById(event.toolCallId)
    : undefined;
  return toolCall?.type === "tool_call" &&
    toolCall.name === inspectMediaUrlToolName;
};

const isRenderableToolAttachment =
  (isInspectMedia: boolean) => (att: MediaAttachment): boolean =>
    att.kind === "inline" ||
    (att.kind === "file" &&
      (isGeminiFileUri(att.fileUri) ||
        ((isInspectMedia || Boolean(att.renderInline)) &&
          isDirectGcsMediaAttachment(
            att.fileUri,
            normalizeMimeType(att.mimeType, att.fileUri),
          ))));

type ExternalFileAttachment = Extract<MediaAttachment, { kind: "file" }>;

const isExternalFileAttachment =
  (isInspectMedia: boolean) =>
  (att: MediaAttachment): att is ExternalFileAttachment =>
    att.kind === "file" && !isRenderableToolAttachment(isInspectMedia)(att);

const toolResultMediaParts = (
  isInspectMedia: boolean,
  attachments?: MediaAttachment[],
): Part[] =>
  attachmentsToParts(
    (attachments ?? []).filter(isRenderableToolAttachment(isInspectMedia)),
  );

const toolResultExternalMediaText = (
  isInspectMedia: boolean,
  attachments?: MediaAttachment[],
): string => {
  const external = (attachments ?? []).filter(
    isExternalFileAttachment(isInspectMedia),
  );
  return empty(external)
    ? ""
    : `\nTool returned media URLs. If you need to inspect them visually, call ${inspectMediaUrlToolName}:\n${
      external.map((att) => `- ${att.caption ?? att.mimeType}: ${att.fileUri}`)
        .join("\n")
    }`;
};

const historyEventToContent = (
  eventById: (id: string) => GeminiHistoryEvent | undefined,
  timezoneIANA: string,
) =>
(e: GeminiHistoryEvent): Content => {
  const getRefText = referencedMessageText(eventById);
  const stampText = (text: string) =>
    appendInternalSentTimestamp(text, e.timestamp, timezoneIANA);
  if (
    e.type === "participant_utterance" ||
    e.type === "participant_edit_message"
  ) {
    const text = e.type === "participant_edit_message"
      ? formatParticipantEditMessage(e.name, getRefText(e.onMessage), e.text)
      : formatParticipantUtterance(e.name, e.text);
    const parts = [
      text
        ? {
          text: stampText(text),
        }
        : undefined,
      ...attachmentsToPartsOrEmpty(sanitizeUntrustedAttachments(e.attachments)),
    ].filter((x): x is Part => !!x);
    return wrapUserContent(nonempty(parts) ? parts : [{ text: " " }]);
  }
  if (e.type === "own_utterance" || e.type === "own_edit_message") {
    const text = e.type === "own_edit_message"
      ? `You edited message "${
        getRefText(e.onMessage).slice(0, 100)
      }" to: ${e.text}`
      : e.text;
    const parts: Part[] = [];
    if (text) {
      parts.push({
        ...optionalThoughtSignature(e.modelMetadata?.thoughtSignature),
        text,
      });
    }
    if (e.attachments && !empty(e.attachments)) {
      parts.push(...attachmentsToParts(e.attachments));
    }
    // When the utterance has no real content we emit a `" "` placeholder. A
    // thoughtSignature must travel with the exact text Gemini signed, so it must
    // NOT be attached to this synthesized placeholder (Gemini can reject a
    // signature on content it never produced).
    return wrapModelContent(
      !empty(parts) ? parts : [{ text: " " }],
    );
  }
  if (e.type === "tool_call") {
    return wrapModelContent([{
      ...optionalThoughtSignature(e.modelMetadata?.thoughtSignature),
      functionCall: {
        id: e.id,
        name: e.name,
        args: isRecord(e.parameters) ? e.parameters : {},
      },
    }]);
  }
  if (e.type === "tool_result") {
    const toolCall = e.toolCallId ? eventById(e.toolCallId) : undefined;
    const name = toolCall && "name" in toolCall && toolCall.name &&
        toolCall.name !== "unknown"
      ? toolCall.name
      : undefined;
    const isInspectMedia = name === inspectMediaUrlToolName;
    const safeAttachments = sanitizeUntrustedAttachments(e.attachments);
    const rawResult = stripAnsi(
      e.result + toolResultExternalMediaText(isInspectMedia, safeAttachments),
    );
    if (!name) {
      return wrapUserContent([
        { text: stampText(formatOrphanToolResult(rawResult)) },
        ...toolResultMediaParts(false, safeAttachments),
      ]);
    }
    const formattedResult = stampText(rawResult);
    const parts: Part[] = [
      {
        functionResponse: {
          id: e.toolCallId,
          name,
          response: {
            result: formattedResult,
          },
        },
      },
      ...toolResultMediaParts(isInspectMedia, safeAttachments),
    ];
    return wrapUserContent(parts);
  }
  if (e.type === "own_thought") {
    return e.modelMetadata?.thoughtSignature
      ? wrapModelContent([{
        text: e.text,
        thought: true,
        thoughtSignature: e.modelMetadata.thoughtSignature,
      }])
      : e.modelMetadata
      ? wrapModelContent([{
        text: e.text || " ",
        thought: true,
      }])
      : wrapUserContent([
        {
          text: isCompactedSummaryText(e.text)
            ? stampText(e.text)
            : stampText(formatSystemNotification(e.text)),
        },
        ...attachmentsToPartsOrEmpty(e.attachments),
      ]);
  }
  if (e.type === "external_event") {
    return wrapUserContent([
      { text: stampText(formatExternalEvent(e.text)) },
      ...attachmentsToPartsOrEmpty(e.attachments),
    ]);
  }
  if (e.type === "own_reaction") {
    return wrapModelContent([{
      ...optionalThoughtSignature(e.modelMetadata?.thoughtSignature),
      text: `You reacted ${e.reaction}`,
    }]);
  }
  if (e.type === "participant_reaction") {
    return wrapUserContent([{
      text: formatParticipantReaction(e.name, e.reaction),
    }]);
  }
  if (e.type === "do_nothing") {
    // `do_nothing` renders as a synthesized `" "` placeholder. Do not attach a
    // thoughtSignature to it — the signature belongs to the exact text Gemini
    // produced, not to this placeholder, and Gemini can reject the mismatch.
    return wrapModelContent([{ text: " " }]);
  }
  throw new Error(
    `Unknown history event type: ${JSON.stringify(e, null, 2)}`,
  );
};

// A thoughtSignature is only valid on the exact part Gemini returned it on.
// Round-tripping means every part must carry back precisely its own signature —
// no more. The previous implementation smeared one part's signature onto ALL
// parts in the combined content, which attaches signatures to synthesized
// placeholder text parts (e.g. the " " emitted for a signature-less thought or
// do_nothing) and to plain utterances that never had one. Gemini rejects a
// signature on such a part with 400 INVALID_ARGUMENT.
//
// The only legitimate repair is for a functionCall part that lost its own
// signature during grouping: it may inherit a sibling's signature, since a
// functionCall always requires one. Everything else keeps exactly its own.
const isFunctionCallPart = (part: Part): boolean =>
  "functionCall" in part && !!part.functionCall;

const combineContent = (contents: Content[]): Content => {
  const parts = contents.flatMap((c) => c.parts ?? []);
  const siblingSignature = parts.find((p) => p.thoughtSignature)
    ?.thoughtSignature;
  const repair = (part: Part): Part =>
    isFunctionCallPart(part) && !part.thoughtSignature && siblingSignature
      ? { ...part, thoughtSignature: siblingSignature }
      : part;
  return {
    role: contents.some((c) => c.role === "model") ? "model" : "user",
    parts: parts.map(repair),
  };
};

const wrapRole = (role: "user" | "model") => (parts: Part[]): Content => ({
  role,
  parts,
});

const wrapModelContent = wrapRole("model");

const wrapUserContent = wrapRole("user");

const getOriginalId = (e: GeminiHistoryEvent): string =>
  "modelMetadata" in e ? e.modelMetadata?.responseId ?? e.id : e.id;

const groupConsecutiveBy =
  <T>(keyFn: (item: T) => string) => (items: T[]): T[][] =>
    items.reduce<T[][]>((acc, item) => {
      const currentGroup = last(acc);
      if (currentGroup && keyFn(last(currentGroup)) === keyFn(item)) {
        currentGroup.push(item);
        return acc;
      }
      return [...acc, [item]];
    }, []);

const fixStart = (history: Content[]) =>
  (empty(history) || history[0].role !== "user")
    ? [
      { role: "user", parts: [{ text: "<conversation started>" }] },
      ...history,
    ]
    : history;

const fixEnd = (history: Content[]) => {
  if (empty(history)) {
    return [{ role: "user", parts: [{ text: "<conversation started>" }] }];
  }
  const nonEmpty = history.filter((c) => nonempty(c.parts ?? []));
  if (empty(nonEmpty)) {
    return [{ role: "user", parts: [{ text: "<conversation started>" }] }];
  }
  const last = nonEmpty[nonEmpty.length - 1];
  if (last.role === "model") {
    return [
      ...nonEmpty,
      { role: "user", parts: [{ text: "<continue>" }] },
    ];
  }
  return nonEmpty;
};

const mergeConsecutiveRoles = (contents: Content[]): Content[] => {
  if (empty(contents)) return [];
  const result: Content[] = [{ ...contents[0] }];
  for (let i = 1; i < contents.length; i++) {
    const last = result[result.length - 1];
    const current = contents[i];
    if (last.role === current.role) {
      last.parts = [...(last.parts ?? []), ...(current.parts ?? [])];
    } else {
      result.push({ ...current });
    }
  }
  return result;
};

// With no function declarations, force `NONE` so the model cannot emit a
// (hallucinated) function call by mimicking function_call parts already in
// history — it must answer with text. With declarations present, leave the
// config empty (AUTO) so the model decides.
const toolingConfig = (tools: Tool<ZodType>[], disableTools?: boolean) =>
  empty(tools) || disableTools
    ? {
      toolConfig: {
        functionCallingConfig: { mode: FunctionCallingConfigMode.NONE },
      },
    }
    : {
      tools: [{ functionDeclarations: tools.map(actionToTool) }],
      toolConfig: { functionCallingConfig: {} },
    };

const textSafetyCategories = [
  HarmCategory.HARM_CATEGORY_HARASSMENT,
  HarmCategory.HARM_CATEGORY_HATE_SPEECH,
  HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
  HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
  HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
];

const prefixCacheSessionNotice = "Conversation session initialized.";

const prependConversationContext = (
  conversationContext: string | undefined,
  includeCacheAnchor: boolean,
) =>
(contents: Content[]): Content[] => [
  ...(includeCacheAnchor
    ? [
      {
        role: "user" as const,
        parts: [{
          text: formatSystemNotification(prefixCacheSessionNotice),
        }],
      },
      {
        role: "model" as const,
        parts: [{ text: noResponseTag }],
      },
    ]
    : []),
  ...(conversationContext
    ? [{
      role: "user" as const,
      parts: [{ text: formatSystemNotification(conversationContext) }],
    }]
    : []),
  ...contents,
];

export const buildReq = (
  thinkingLevel: ThinkingLevel | undefined,
  prompt: string,
  tools: Tool<ZodType>[],
  timezoneIANA: string,
  maxOutputTokens: number | undefined,
  conversationContext?: string,
  includeCacheAnchor = false,
  disableTools?: boolean,
) =>
(events: GeminiHistoryEvent[]): GenerateContentParameters => ({
  model: geminiModelVersion("flash"),
  config: {
    systemInstruction: prompt,
    safetySettings: textSafetyCategories.map((category) => ({
      category,
      threshold: HarmBlockThreshold.OFF,
    })),
    ...toolingConfig(tools, disableTools),
    thinkingConfig: geminiThinkingConfig(thinkingLevel),
    ...(maxOutputTokens ? { maxOutputTokens } : {}),
  },
  contents: pipe(
    groupConsecutiveBy(getOriginalId),
    map(
      pipe(
        map(historyEventToContent(indexById(events), timezoneIANA)),
        combineContent,
      ),
    ),
    prependConversationContext(conversationContext, includeCacheAnchor),
    mergeConsecutiveRoles,
    fixStart,
    fixEnd,
  )(events),
});

const indexById = (events: GeminiHistoryEvent[]) => {
  const eventIdToEvents = groupBy(({ id }: GeminiHistoryEvent) => id)(events);
  return (id: MessageId) => eventIdToEvents[id]?.[0];
};

type GeminiFunctiontoolPart = {
  type: "function_call";
  functionCall: FunctionCall;
  thoughtSignature?: string;
};

type GeminiInlinePart = {
  type: "inline_data";
  inlineData: NonNullable<Part["inlineData"]>;
  thoughtSignature?: string;
};

type GeminiFilePart = {
  type: "file_data";
  fileData: NonNullable<Part["fileData"]>;
  thoughtSignature?: string;
};

export type GeminiMetadata = {
  type: "gemini";
  thoughtSignature?: string;
  responseId?: string;
  isSafetyBlock?: boolean;
};

export type GeminiHistoryEvent = HistoryEventWithMetadata<GeminiMetadata>;

export type GeminiPartOfInterest =
  | { type: "text"; text: string; thoughtSignature?: string; thought?: boolean }
  | GeminiFunctiontoolPart
  | GeminiInlinePart
  | GeminiFilePart;

const sawFunction = (output: GeminiOutput) =>
  output.some(({ type }: GeminiPartOfInterest) => type === "function_call");

const didNothing = (output: GeminiOutput) =>
  !sawFunction(output) &&
  !output.some((p: GeminiPartOfInterest) =>
    (p.type === "text" && !p.thought &&
      p.text.replace(/['"\s\u200B\u200C\u200D\uFEFF\u200E\u200F]/g, "")) ||
    p.type === "inline_data" ||
    p.type === "file_data"
  );

// MIME types Gemini rejects with "Unsupported MIME type". Keeping this list
// explicit (rather than waiting for the API to 400 us) lets us strip the
// attachment once, up front, in the projected context on the first call.
const knownUnsupportedGeminiMimeTypes = new Set<string>([
  "application/octet-stream",
  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  "application/vnd.ms-excel",
  "application/vnd.ms-powerpoint",
  "application/msword",
]);

const isUnsupportedGeminiMimeType = (mimeType: string | undefined): boolean => {
  if (!mimeType) return true;
  const normalized = mimeType.trim().toLowerCase();
  if (!normalized) return true;
  return knownUnsupportedGeminiMimeTypes.has(normalized);
};

const filterDoNothing = (
  history: GeminiHistoryEvent[],
): GeminiHistoryEvent[] => history.filter((e) => e.type !== "do_nothing");

const stripUnsupportedAttachmentsFromEvent = (
  event: GeminiHistoryEvent,
): { event: GeminiHistoryEvent; changed: boolean } => {
  if (!("attachments" in event)) return { event, changed: false };
  const attachments = event.attachments ?? [];
  if (empty(attachments)) return { event, changed: false };
  const kept = attachments.filter((att) =>
    !isUnsupportedGeminiMimeType(att.mimeType)
  );
  if (kept.length === attachments.length) return { event, changed: false };
  const removed = attachments.filter((att) =>
    isUnsupportedGeminiMimeType(att.mimeType)
  );
  console.warn(
    `Warning: Filtering out unsupported Gemini attachment mime types on event ${event.id}: ${
      removed.map((att) => att.mimeType).join(", ")
    }`,
  );
  return {
    event: { ...event, attachments: empty(kept) ? undefined : kept },
    changed: true,
  };
};

export const filterUnsupportedGeminiAttachments = (
  history: GeminiHistoryEvent[],
): GeminiHistoryEvent[] =>
  history.map((event) => stripUnsupportedAttachmentsFromEvent(event).event);

export const filterOrphanedToolResults = (
  history: GeminiHistoryEvent[],
): GeminiHistoryEvent[] => {
  const unconsumedCounts = new Map<string, number>();
  for (const e of history) {
    if (e.type === "tool_call") {
      unconsumedCounts.set(e.id, (unconsumedCounts.get(e.id) ?? 0) + 1);
    }
  }
  return history.filter((e) => {
    if (e.type !== "tool_result") return true;
    const count = e.toolCallId ? unconsumedCounts.get(e.toolCallId) ?? 0 : 0;
    if (count <= 0) {
      console.warn(
        `Warning: Filtering out orphaned tool_result (id: ${e.id}, toolCallId: ${e.toolCallId}). ` +
          `No unclaimed matching tool_call found with that ID.`,
      );
      return false;
    }
    unconsumedCounts.set(e.toolCallId!, count - 1);
    return true;
  });
};

const eventHasThoughtSignature = (e: GeminiHistoryEvent): boolean =>
  !!("modelMetadata" in e && e.modelMetadata?.thoughtSignature?.trim());

const toolCallToOwnThought = (e: GeminiHistoryEvent): GeminiHistoryEvent => ({
  type: "own_thought",
  isOwn: true,
  id: e.id,
  timestamp: e.timestamp,
  text: `I previously called the tool ${
    "name" in e ? e.name : "unknown"
  } with parameters: ${JSON.stringify("parameters" in e ? e.parameters : {})}`,
});

const toolResultToOwnThought = (e: GeminiHistoryEvent): GeminiHistoryEvent => ({
  type: "own_thought",
  isOwn: true,
  id: e.id,
  timestamp: e.timestamp,
  text: `The tool returned: ${
    neutralizeControlPrefixes("result" in e ? e.result : "")
  }`,
});

const textToOwnThought = (e: GeminiHistoryEvent): GeminiHistoryEvent => ({
  type: "own_thought",
  isOwn: true,
  id: e.id,
  timestamp: e.timestamp,
  text: "text" in e ? (e.text as string) : "",
});

const responseIdToThoughtSignature = (
  history: GeminiHistoryEvent[],
): Map<string, string> => {
  const map = new Map<string, string>();
  for (const e of history) {
    if (eventHasThoughtSignature(e) && "modelMetadata" in e) {
      const sig = e.modelMetadata?.thoughtSignature?.trim();
      const id = getOriginalId(e);
      if (sig && id && !map.has(id)) {
        map.set(id, sig);
      }
    }
  }
  return map;
};

const inheritSiblingSignature =
  (signaturesByResponseId: Map<string, string>) =>
  (e: GeminiHistoryEvent): GeminiHistoryEvent => {
    if (e.type !== "tool_call" || eventHasThoughtSignature(e)) return e;
    const respId = getOriginalId(e);
    const sig = signaturesByResponseId.get(respId);
    if (!sig) return e;
    return {
      ...e,
      modelMetadata: {
        ...("modelMetadata" in e && e.modelMetadata
          ? e.modelMetadata
          : { type: "gemini" as const }),
        responseId: respId,
        thoughtSignature: sig,
      },
    };
  };

export const computeInvalidToolCallReplacements = (
  history: GeminiHistoryEvent[],
): {
  filtered: GeminiHistoryEvent[];
  replacements: Record<string, GeminiHistoryEvent>;
} => {
  const toolCallsByResponseId = new Map<string, GeminiHistoryEvent[]>();
  for (const e of history) {
    if (e.type === "tool_call") {
      const id = getOriginalId(e);
      const group = toolCallsByResponseId.get(id) || [];
      group.push(e);
      toolCallsByResponseId.set(id, group);
    }
  }

  const signaturesByResponseId = responseIdToThoughtSignature(history);

  // A response group is tainted if it contains tool calls, but NONE of the events
  // in that response group have a thoughtSignature.
  const taintedResponseIds = new Set<string>();
  for (const [responseId, toolCalls] of toolCallsByResponseId.entries()) {
    const hasSignature = toolCalls.some(eventHasThoughtSignature) ||
      signaturesByResponseId.has(responseId);
    if (!hasSignature) taintedResponseIds.add(responseId);
  }

  const inheritSignature = inheritSiblingSignature(signaturesByResponseId);

  if (taintedResponseIds.size === 0) {
    return {
      filtered: history.map(inheritSignature),
      replacements: {},
    };
  }

  const isTainted = (e: GeminiHistoryEvent) =>
    taintedResponseIds.has(getOriginalId(e));

  const replacements: Record<string, GeminiHistoryEvent> = {};
  const filtered = history
    .filter((e) => {
      if (e.type === "tool_call" && isTainted(e)) {
        replacements[e.id] = toolCallToOwnThought(e);
        return false;
      }
      if (e.type === "tool_result" && "toolCallId" in e && e.toolCallId) {
        const parentCall = history.find((h) => h.id === e.toolCallId);
        if (parentCall && isTainted(parentCall)) {
          replacements[e.id] = toolResultToOwnThought(e);
          return false;
        }
      }
      if (
        (e.type === "own_utterance" || e.type === "own_thought") && isTainted(e)
      ) {
        replacements[e.id] = textToOwnThought(e);
        return false;
      }
      return true;
    })
    .map(inheritSignature);

  return { filtered, replacements };
};

export const filterInvalidToolCalls = (
  history: GeminiHistoryEvent[],
): GeminiHistoryEvent[] => computeInvalidToolCallReplacements(history).filtered;

export const filterAndRewriteInvalidToolCalls = (_rewriteHistory?: unknown) =>
  filterInvalidToolCalls;

const hasFileAttachment =
  (fileId: string) =>
  (event: GeminiHistoryEvent): event is EventWithAttachments =>
    "attachments" in event &&
    !!event.attachments?.some((att) =>
      att.kind === "file" && att.fileUri.includes(fileId)
    );

type EventWithAttachments =
  | ParticipantUtterance
  | OwnUtterance<GeminiMetadata>
  | ParticipantEditMessage
  | OwnEditMessage<GeminiMetadata>
  | ToolResult;

const stripFileFromEvent =
  (fileId: string, placeholder: string) =>
  (event: EventWithAttachments): EventWithAttachments => ({
    ...event,
    ...event.type === "tool_result"
      ? { result: event.result + placeholder }
      : { text: (event.text ?? "") + placeholder },
    attachments: event.attachments?.filter((att) =>
      att.kind === "inline" ||
      (att.kind === "file" && !att.fileUri.includes(fileId))
    ),
  });

const stripAttachmentsByMimeType = (
  mimeType: string,
  events: GeminiHistoryEvent[],
): {
  updatedHistory: GeminiHistoryEvent[];
  replacements: Record<string, GeminiHistoryEvent>;
} => {
  const targetBaseMime = baseMimeType(mimeType);
  const replacements: Record<string, GeminiHistoryEvent> = {};
  const updatedHistory = map(
    (event: GeminiHistoryEvent): GeminiHistoryEvent => {
      if (!("attachments" in event) || !event.attachments) return event;
      const kept = event.attachments.filter((att) =>
        baseMimeType(att.mimeType) !== targetBaseMime
      );
      if (kept.length === event.attachments.length) return event;
      const placeholder = ` <unsupported file type removed: ${mimeType}>`;
      const updated = {
        ...event,
        ...event.type === "tool_result"
          ? { result: event.result + placeholder }
          : { text: ((event as { text?: string }).text ?? "") + placeholder },
        attachments: empty(kept) ? undefined : kept,
      } as GeminiHistoryEvent;
      replacements[event.id] = updated;
      return updated;
    },
  )(events);
  return { updatedHistory, replacements };
};

const replaceFileWithProcessingPlaceholder = (
  fileId: string,
  events: GeminiHistoryEvent[],
) => {
  const shouldReplace = hasFileAttachment(fileId);
  const replace = stripFileFromEvent(
    fileId,
    " <user sent a file which is still being processed>",
  );
  return map((event: GeminiHistoryEvent): GeminiHistoryEvent =>
    shouldReplace(event) ? replace(event) : event
  )(events);
};

const handleFileNotActiveError = (
  error: Error,
  events: GeminiHistoryEvent[],
) => {
  if (!isFileNotActiveError(error)) return undefined;
  const fileId = extractFileIdFromError(error);
  if (!fileId) return undefined;
  return replaceFileWithProcessingPlaceholder(fileId, events);
};

const stripAllNotActiveFiles = async (
  events: GeminiHistoryEvent[],
  eventsToRequest: (events: GeminiHistoryEvent[]) => GenerateContentParameters,
  disableStreaming?: boolean,
): Promise<GeminiOutput> => {
  let currentEvents = events;
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      return await callGemini(eventsToRequest(currentEvents), disableStreaming);
    } catch (error) {
      const err = normalizeError(error);
      const fixed = handleFileNotActiveError(err, currentEvents);
      if (!fixed) throw err;
      currentEvents = fixed;
    }
  }
  return callGemini(eventsToRequest(currentEvents), disableStreaming);
};

const isUnsupportedOrImageProcessingError = (err: Error): boolean =>
  isUnsupportedMimeTypeError(err) || isImageProcessingOrInternalError(err);

const stripAllUnsupportedMimeTypesAttempt = async (
  attempt: number,
  currentError: Error,
  currentEvents: GeminiHistoryEvent[],
  eventsToRequest: (events: GeminiHistoryEvent[]) => GenerateContentParameters,
  disableStreaming?: boolean,
): Promise<GeminiOutput> => {
  const mimeType = attempt < 5
    ? extractUnsupportedMimeType(currentError)
    : undefined;
  const stripped = mimeType
    ? stripAttachmentsByMimeType(mimeType, currentEvents)
    : undefined;
  if (!mimeType || !stripped || empty(Object.keys(stripped.replacements))) {
    return stripMediaAttachmentsAndRetry(
      currentError,
      currentEvents,
      eventsToRequest,
      disableStreaming,
      {
        getPlaceholder: getCorruptedMediaText,
        reason: "unsupported MIME type error",
        isRetryableMediaError: isUnsupportedOrImageProcessingError,
      },
    );
  }
  console.warn(
    `Stripping unsupported MIME type from history: ${mimeType}`,
  );
  try {
    return await callGemini(
      eventsToRequest(stripped.updatedHistory),
      disableStreaming,
    );
  } catch (error) {
    const err = normalizeError(error);
    if (!isUnsupportedMimeTypeError(err)) throw err;
    return stripAllUnsupportedMimeTypesAttempt(
      attempt + 1,
      err,
      stripped.updatedHistory,
      eventsToRequest,
      disableStreaming,
    );
  }
};

const stripAllUnsupportedMimeTypes = (
  initialError: Error,
  events: GeminiHistoryEvent[],
  eventsToRequest: (events: GeminiHistoryEvent[]) => GenerateContentParameters,
  disableStreaming?: boolean,
): Promise<GeminiOutput> =>
  stripAllUnsupportedMimeTypesAttempt(
    0,
    initialError,
    events,
    eventsToRequest,
    disableStreaming,
  );

const getCorruptedMediaText = (attachments: MediaAttachment[]) =>
  !empty(attachments)
    ? ` <media file corrupted or unsupported: ${
      attachments.map((a: MediaAttachment) => a.caption || a.mimeType)
        .join(", ")
    }>`
    : "";

export const getOversizedMediaText = (
  attachments: MediaAttachment[],
): string =>
  !empty(attachments)
    ? ` <media file too large for model context: ${
      attachments.map((a: MediaAttachment) => a.caption || a.mimeType)
        .join(", ")
    }>`
    : "";

const stripAllFileAttachmentsWithPlaceholder =
  (getPlaceholder: (attachments: MediaAttachment[]) => string) =>
  (
    events: GeminiHistoryEvent[],
  ): {
    updatedHistory: GeminiHistoryEvent[];
    replacements: Record<string, GeminiHistoryEvent>;
  } => {
    const replacements: Record<string, GeminiHistoryEvent> = {};
    const updatedHistory = map(
      (event: GeminiHistoryEvent): GeminiHistoryEvent => {
        if (!("attachments" in event) || !event.attachments) return event;
        const fileAttachments = event.attachments.filter((att) =>
          att.kind === "file"
        );
        if (empty(fileAttachments)) return event;
        const placeholder = getPlaceholder(fileAttachments);
        const kept = event.attachments.filter((att) => att.kind !== "file");
        const updated = {
          ...event,
          ...event.type === "tool_result"
            ? { result: event.result + placeholder }
            : { text: ((event as { text?: string }).text ?? "") + placeholder },
          attachments: empty(kept) ? undefined : kept,
        } as GeminiHistoryEvent;
        replacements[event.id] = updated;
        return updated;
      },
    )(events);
    return { updatedHistory, replacements };
  };

const stripMediaAttachmentsWithPlaceholder = (
  getPlaceholder: (attachments: MediaAttachment[]) => string,
  preserveEventId?: string,
) =>
(
  events: GeminiHistoryEvent[],
): {
  updatedHistory: GeminiHistoryEvent[];
  replacements: Record<string, GeminiHistoryEvent>;
} => {
  const replacements: Record<string, GeminiHistoryEvent> = {};
  const updatedHistory = map(
    (event: GeminiHistoryEvent): GeminiHistoryEvent => {
      if (
        event.id === preserveEventId ||
        !("attachments" in event) ||
        !event.attachments ||
        empty(event.attachments)
      ) {
        return event;
      }
      const placeholder = getPlaceholder(event.attachments);
      const updated = {
        ...event,
        ...event.type === "tool_result"
          ? { result: event.result + placeholder }
          : { text: ((event as { text?: string }).text ?? "") + placeholder },
        attachments: undefined,
      } as GeminiHistoryEvent;
      replacements[event.id] = updated;
      return updated;
    },
  )(events);
  return { updatedHistory, replacements };
};

const stripAllFileAttachments = stripAllFileAttachmentsWithPlaceholder(
  getExpiredMediaText,
);

const stripAllOversizedFileAttachments = stripAllFileAttachmentsWithPlaceholder(
  getOversizedMediaText,
);

const newestMediaEventId = (
  events: GeminiHistoryEvent[],
): string | undefined => {
  const mediaEvents = events.filter(
    (e) => "attachments" in e && nonempty(e.attachments ?? []),
  );
  return mediaEvents.length >= 2
    ? mediaEvents[mediaEvents.length - 1].id
    : undefined;
};

const stripMediaAttachmentsAndRetry = async (
  originalError: Error,
  events: GeminiHistoryEvent[],
  eventsToRequest: (events: GeminiHistoryEvent[]) => GenerateContentParameters,
  disableStreaming: boolean | undefined,
  {
    getPlaceholder,
    reason,
    isRetryableMediaError,
  }: {
    getPlaceholder: (attachments: MediaAttachment[]) => string;
    reason: string;
    isRetryableMediaError: (err: Error) => boolean;
  },
): Promise<GeminiOutput> => {
  const keepNewestId = newestMediaEventId(events);
  if (keepNewestId) {
    const olderStripped = stripMediaAttachmentsWithPlaceholder(
      getPlaceholder,
      keepNewestId,
    )(events);
    if (nonempty(Object.keys(olderStripped.replacements))) {
      console.warn(
        `Stripping older media attachments while preserving newest media event due to ${reason}:`,
        originalError.message,
      );
      try {
        return await callGemini(
          eventsToRequest(olderStripped.updatedHistory),
          disableStreaming,
        );
      } catch (retryError) {
        const err = normalizeError(retryError);
        if (!isRetryableMediaError(err)) throw err;
      }
    }
  }
  const nuclear = stripMediaAttachmentsWithPlaceholder(getPlaceholder)(events);
  if (empty(Object.keys(nuclear.replacements))) {
    throw originalError;
  }
  console.warn(
    `Stripping all media attachments due to ${reason}:`,
    originalError.message,
  );
  return await callGemini(
    eventsToRequest(nuclear.updatedHistory),
    disableStreaming,
  );
};

const recoverFromTokenLimitExceeded = async (
  originalError: Error,
  events: GeminiHistoryEvent[],
  eventsToRequest: (events: GeminiHistoryEvent[]) => GenerateContentParameters,
  disableStreaming?: boolean,
): Promise<GeminiOutput> => {
  const stripped = stripAllOversizedFileAttachments(events);
  if (nonempty(Object.keys(stripped.replacements))) {
    console.warn(
      "Stripping file attachments due to token limit exceeded:",
      originalError.message,
    );
    return await callGeminiWithFixHistory(
      eventsToRequest,
      disableStreaming,
    )(stripped.updatedHistory);
  }
  const truncated = events.length > 1
    ? filterOrphanedToolResults(events.slice(Math.floor(events.length / 2)))
    : events;
  if (nonempty(truncated) && truncated.length < events.length) {
    const totalTokens = sum(await map(estimateTokens)(events));
    console.warn(
      `Token limit exceeded (estimated ${totalTokens} tokens, ${events.length} events). Dropping oldest half.`,
    );
    return await callGeminiWithFixHistory(
      eventsToRequest,
      disableStreaming,
    )(truncated);
  }
  const totalTokens = sum(await map(estimateTokens)(events));
  throw new Error(
    `Token limit exceeded (estimated ${totalTokens} tokens, ${events.length} events). This should never happen due to history compaction.`,
  );
};

export const stripAllExpiredFiles = async (
  initialError: Error,
  events: GeminiHistoryEvent[],
  eventsToRequest: (events: GeminiHistoryEvent[]) => GenerateContentParameters,
  disableStreaming?: boolean,
): Promise<GeminiOutput> => {
  let currentEvents = events;
  let currentError = initialError;
  for (let attempt = 0; attempt < 20; attempt++) {
    const fixed = stripExpiredFile(currentError, currentEvents);
    if (!fixed || empty(Object.keys(fixed.replacements))) {
      const keepNewestId = newestMediaEventId(currentEvents);
      if (keepNewestId) {
        const olderStripped = stripMediaAttachmentsWithPlaceholder(
          getExpiredMediaText,
          keepNewestId,
        )(currentEvents);
        if (nonempty(Object.keys(olderStripped.replacements))) {
          console.warn(
            "Stripping older media attachments while preserving newest media event due to expired/missing file error:",
            currentError.message,
          );
          try {
            return await callGemini(
              eventsToRequest(olderStripped.updatedHistory),
              disableStreaming,
            );
          } catch (retryError) {
            const err = normalizeError(retryError);
            if (
              !isExpiredOrMissingMediaError(err, olderStripped.updatedHistory)
            ) {
              throw err;
            }
            currentEvents = olderStripped.updatedHistory;
          }
        }
      }
      console.warn(
        `Could not isolate expired file from error. Stripping all file attachments as fallback.`,
      );
      const nuclear = stripAllFileAttachments(currentEvents);
      if (empty(Object.keys(nuclear.replacements))) throw currentError;
      currentEvents = nuclear.updatedHistory;
      try {
        return await callGemini(
          eventsToRequest(currentEvents),
          disableStreaming,
        );
      } catch (nuclearError) {
        const err = normalizeError(nuclearError);
        throw new Error(
          `Expired media error persists after stripping all file attachments: ${err.message}`,
        );
      }
    }
    currentEvents = fixed.updatedHistory;
    try {
      return await callGemini(
        eventsToRequest(currentEvents),
        disableStreaming,
      );
    } catch (error) {
      const err = normalizeError(error);
      if (
        !isFileNotActiveError(err) &&
        !isExpiredOrMissingMediaError(err, currentEvents)
      ) {
        throw err;
      }
      currentError = err;
    }
  }
  return callGemini(eventsToRequest(currentEvents), disableStreaming);
};

const isInvalidThoughtSignatureError = (err: Error): boolean =>
  err.message.includes("thought_signature") ||
  err.message.includes("thoughtSignature");

const isValidBase64 = (value: string): boolean => {
  try {
    return decodeBase64(value.trim()).length > 0;
  } catch {
    return false;
  }
};

const stripMalformedThoughtSignaturesFromEvents = (
  events: GeminiHistoryEvent[],
): GeminiHistoryEvent[] => {
  const hasMalformed = events.some((e) =>
    "modelMetadata" in e &&
    Boolean(e.modelMetadata?.thoughtSignature) &&
    !isValidBase64(e.modelMetadata?.thoughtSignature ?? "")
  );
  return filterInvalidToolCalls(
    events.map((e) => {
      if (!("modelMetadata" in e) || !e.modelMetadata?.thoughtSignature) {
        return e;
      }
      const stripThis = hasMalformed
        ? !isValidBase64(e.modelMetadata.thoughtSignature)
        : true;
      return stripThis
        ? {
          ...e,
          modelMetadata: { ...e.modelMetadata, thoughtSignature: undefined },
        }
        : e;
    }),
  );
};

export const callGeminiWithFixHistory = (
  eventsToRequest: (events: GeminiHistoryEvent[]) => GenerateContentParameters =
    buildReq(ThinkingLevel.HIGH, "", [], "UTC", undefined),
  disableStreaming?: boolean,
) =>
async (events: GeminiHistoryEvent[]): Promise<GeminiOutput> => {
  try {
    const req = eventsToRequest(events);
    try {
      return await callGemini(req, disableStreaming);
    } catch (error) {
      const err = normalizeError(error);
      if (isInvalidThoughtSignatureError(err)) {
        return await callGemini(
          eventsToRequest(stripMalformedThoughtSignaturesFromEvents(events)),
          disableStreaming,
        );
      }
      if (isTokenLimitExceeded(err)) {
        return recoverFromTokenLimitExceeded(
          err,
          events,
          eventsToRequest,
          disableStreaming,
        );
      }
      if (isFileNotActiveError(err)) {
        return stripAllNotActiveFiles(
          events,
          eventsToRequest,
          disableStreaming,
        );
      }
      if (isUnsupportedMimeTypeError(err)) {
        return stripAllUnsupportedMimeTypes(
          err,
          events,
          eventsToRequest,
          disableStreaming,
        );
      }
      if (isFileSizeLimitExceededError(err)) {
        return stripMediaAttachmentsAndRetry(
          err,
          events,
          eventsToRequest,
          disableStreaming,
          {
            getPlaceholder: getOversizedMediaText,
            reason: "file size limit exceeded error",
            isRetryableMediaError: isFileSizeLimitExceededError,
          },
        );
      }
      if (isImageProcessingOrInternalError(err)) {
        return stripMediaAttachmentsAndRetry(
          err,
          events,
          eventsToRequest,
          disableStreaming,
          {
            getPlaceholder: getCorruptedMediaText,
            reason: "image processing or internal error",
            isRetryableMediaError: isImageProcessingOrInternalError,
          },
        );
      }
      if (!isExpiredOrMissingMediaError(err, events)) throw err;
      return stripAllExpiredFiles(
        err,
        events,
        eventsToRequest,
        disableStreaming,
      );
    }
  } catch (terminalError) {
    const err = normalizeError(terminalError);
    geminiError.access(err, eventsToRequest(events));
    throw err;
  }
};

export { safetyWarningText };

const maxHistoryTokens = 800_000;

const noResponseInstruction =
  `\n\nWhen you have nothing to say (e.g. the message is irrelevant), respond with exactly ${noResponseTag} and nothing else.`;

const enhancePrompt = (
  prompt: string,
  toolOutputScratchPad?: AgentSpec["toolOutputScratchPad"],
) => `${prompt}\n\n${systemInstructionTail(toolOutputScratchPad)}`;

// Rehydrates `modelMetadata` on events that lack it (e.g. re-read from Deno
// KV in prompt2bot, where we strip metadata before write to stay under the
// 64KB value cap). Events that already carry inline `modelMetadata` are left
// untouched — inline data is authoritative for the current run and may be
// fresher than whatever rmmbr has persisted.
const canHaveGeminiMetadata = (
  event: HistoryEventWithMetadata<GeminiMetadata>,
): boolean => {
  if ("modelMetadata" in event && event.modelMetadata) return false;
  if (
    event.type === "own_utterance" ||
    event.type === "own_reaction" ||
    event.type === "own_edit_message"
  ) {
    return true;
  }
  if (event.type === "own_thought") {
    return !event.id.startsWith("summary-");
  }
  return event.type === "tool_call" &&
    !event.id.startsWith("auto-learn-") &&
    !event.id.startsWith("auto-unlearn-") &&
    !event.id.startsWith("auto-clean-") &&
    !event.id.startsWith("auto-thinking-");
};

const enrichGeminiEventsWithMetadata = async (
  events: HistoryEventWithMetadata<GeminiMetadata>[],
): Promise<HistoryEventWithMetadata<GeminiMetadata>[]> => {
  const missingIds = [
    ...new Set(events.filter(canHaveGeminiMetadata).map((e) => e.id)),
  ];
  if (empty(missingIds)) return events;
  const metadataList = await accessMetadataStore().mget(missingIds);
  const metadataById = new Map<string, GeminiMetadata | null>(
    missingIds.map((id, i) => [id, metadataList[i] as GeminiMetadata | null]),
  );
  return events.map((event) => {
    if ("modelMetadata" in event && event.modelMetadata) return event;
    const metadata = metadataById.get(event.id);
    if (!metadata) return event;
    return { ...event, modelMetadata: metadata };
  });
};

type ResolvedAttachment =
  | { resolved: MediaAttachment }
  | { unprocessable: MediaAttachment };

const isResolved = (
  r: ResolvedAttachment,
): r is { resolved: MediaAttachment } => "resolved" in r;

const isUnprocessable = (
  r: ResolvedAttachment,
): r is { unprocessable: MediaAttachment } => "unprocessable" in r;

const resolveSingleAttachment =
  (event: GeminiHistoryEvent, events: GeminiHistoryEvent[]) =>
  async (att: MediaAttachment): Promise<ResolvedAttachment> => {
    const needsUpload = (att.kind === "file" && !isGeminiFileUri(att.fileUri) &&
      !(event.type === "tool_result" &&
        !isInspectMediaToolResult(indexById(events))(event))) ||
      att.kind === "inline";
    if (!needsUpload) return { resolved: att };
    try {
      return { resolved: await ensureGeminiAttachmentIsLink(att) };
    } catch (error) {
      console.warn(
        `Degrading un-uploadable attachment on event ${event.id} to placeholder: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
      return { unprocessable: att };
    }
  };

const degradeEventWithUnprocessableAttachments = (
  event: GeminiHistoryEvent & { attachments?: MediaAttachment[] },
  resolved: ResolvedAttachment[],
): GeminiHistoryEvent => {
  const placeholder = resolved.filter(isUnprocessable)
    .map((r) => getUnprocessableMediaText(r.unprocessable))
    .join("");
  const attachments = resolved.filter(isResolved).map((r) => r.resolved);
  return {
    ...event,
    ...event.type === "tool_result"
      ? { result: event.result + placeholder }
      : { text: ((event as { text?: string }).text ?? "") + placeholder },
    attachments: empty(attachments) ? undefined : attachments,
  } as GeminiHistoryEvent;
};

const resolveAttachments = async (
  events: GeminiHistoryEvent[],
): Promise<
  {
    updatedHistory: GeminiHistoryEvent[];
    replacements: Record<string, GeminiHistoryEvent>;
  }
> => {
  if (
    !events.some((e) => "attachments" in e && nonempty(e.attachments ?? []))
  ) {
    return { updatedHistory: events, replacements: {} };
  }
  const replacements: Record<string, GeminiHistoryEvent> = {};
  const updatedHistory = await Promise.all(
    events.map(async (event) => {
      if (!("attachments" in event) || !event.attachments) return event;
      const resolved = await Promise.all(
        event.attachments.map(resolveSingleAttachment(event, events)),
      );
      if (resolved.every(isResolved)) {
        return { ...event, attachments: resolved.map((r) => r.resolved) };
      }
      const degraded = degradeEventWithUnprocessableAttachments(
        event,
        resolved,
      );
      replacements[event.id] = degraded;
      return degraded;
    }),
  );
  return { updatedHistory, replacements };
};

export const prepareGeminiHistory = async (
  events: HistoryEventWithMetadata<GeminiMetadata>[],
): Promise<HistoryEventWithMetadata<GeminiMetadata>[]> => {
  const enriched = await enrichGeminiEventsWithMetadata(events);
  const filtered = pipe(
    filterInvalidToolCalls,
    filterUnsupportedGeminiAttachments,
  )(enriched);
  const { updatedHistory } = await resolveAttachments(filtered);
  return updatedHistory;
};

const geminiMaxTokensReason = "MAX_TOKENS";

const markTruncatedUtterances = (
  events: GeminiHistoryEvent[],
): GeminiHistoryEvent[] => {
  const hasOwnUtterance = events.some((e) => e.type === "own_utterance");
  if (!hasOwnUtterance) {
    const responseId = generateId();
    const warningEvent: OwnUtterance<GeminiMetadata> =
      ownUtteranceTurnWithMetadata(
        thinkingTokenExhaustionWarningText,
        {
          type: "gemini",
          responseId,
        },
      );
    return [
      ...events.filter((e) => e.type !== "do_nothing"),
      { ...warningEvent, truncated: true },
    ];
  }
  return events.map((e) =>
    e.type === "own_utterance" ? { ...e, truncated: true } : e
  );
};

// Marks a reason that came from Gemini's `promptFeedback.blockReason` (the whole
// prompt was rejected, zero candidates) as opposed to a candidate
// `finishReason`. Any prompt-level block means the model refused to produce
// output, so it must always surface as a user-facing safety message rather than
// a silent `do_nothing`.
export const promptBlockReasonPrefix = "PROMPT_BLOCK:";

export const isSafetyBlockReason = (reason: string | undefined): boolean => {
  if (!reason) return false;
  if (reason.startsWith(promptBlockReasonPrefix)) return true;
  const upper = reason.toUpperCase();
  return (
    upper === "SAFETY" ||
    upper === "RECITATION" ||
    upper === "BLOCKLIST" ||
    upper === "PROHIBITED_CONTENT" ||
    upper === "SPII"
  );
};

export const geminiAgentCaller =
  (spec: AgentSpec) =>
  async (events: GeminiHistoryEvent[]): Promise<GeminiHistoryEvent[]> => {
    if (estimateAgentInputTokensUpperBound(spec, events) > 1040000) {
      const totalTokens = await estimateAgentInputTokens(spec, events);
      if (totalTokens > 1040000) {
        throw new Error(
          `Token budget exceeded! Estimated ${totalTokens} tokens, limit is 1040000. This should never happen due to history compaction.`,
        );
      }
    }

    const box: { reason?: string } = {};
    const result = await finishReasonSink.inject((r: string) => {
      box.reason = r;
    })(() => geminiAgentCallerInner(spec)(events))();
    if (isSafetyBlockReason(box.reason)) {
      const responseId = generateId();
      return [
        ownUtteranceTurnWithMetadata(
          safetyWarningText,
          {
            type: "gemini",
            responseId,
            isSafetyBlock: true,
          },
        ) as GeminiHistoryEvent,
      ];
    }
    return box.reason === geminiMaxTokensReason
      ? markTruncatedUtterances(result)
      : result;
  };

const geminiAgentCallerInner = ({
  thinkingLevel,
  prompt,
  conversationContext,
  tools,
  skills,
  allSkills,
  timezoneIANA,
  maxOutputTokens,
  disableStreaming,
  disableTools,
  toolOutputScratchPad,
}: AgentSpec & { thinkingLevel?: ThinkingLevel }) =>
(
  events: GeminiHistoryEvent[],
): Promise<GeminiHistoryEvent[]> => {
  // Suppress the `[no response]` silence license when a pending deferred
  // tool_call has the user waiting on a reply. Otherwise the light model emits
  // the no-response tag it was taught here even though a higher-authority system
  // notification (injected by normalizeHistoryForModel) tells it to answer. The
  // notification alone is not enough — the competing license must be removed too.
  const silenceLicense =
    disableTools || historyHasPendingDeferredUserWaitingNudge(events)
      ? ""
      : noResponseInstruction;
  return pipe(
    filterInvalidToolCalls,
    filterOrphanedToolResults,
    filterDoNothing,
    filterUnsupportedGeminiAttachments,
    capEventsToTokenBudget(maxHistoryTokens),
    callGeminiWithFixHistory(
      buildReq(
        thinkingLevel ?? activeThinkingLevel(events),
        `${enhancePrompt(prompt, toolOutputScratchPad)}${silenceLicense}`,
        [
          ...tools,
          ...((allSkills ?? skills ?? []).length > 0
            ? createSkillTools(allSkills ?? skills ?? [])
            : []),
        ],
        timezoneIANA,
        maxOutputTokens,
        conversationContext,
        Boolean(silenceLicense) &&
          (Boolean(conversationContext) ||
            nonempty(allSkills ?? skills ?? [])),
        disableTools,
      ),
      disableStreaming,
    ),
    (geminiOutput: GeminiOutput): GeminiHistoryEvent[] =>
      geminiOutputToHistoryEvents(geminiOutput),
  )(events);
};

const embeddedThoughtPattern = new RegExp(internalThoughtMarker, "g");

export const stripEmbeddedThoughtPatterns = (text: string): string =>
  stripJsonThought(text.replace(embeddedThoughtPattern, "")).trim();

const extractEmbeddedThoughts = (text: string): string => {
  const bracketThoughts = [...text.matchAll(embeddedThoughtPattern)]
    .map((m) => m[1])
    .join("\n")
    .trim();
  const jsonThoughts = extractJsonThought(text);
  return [bracketThoughts, jsonThoughts].filter(Boolean).join("\n").trim();
};

const storeGeminiMetadata = (eventId: string, metadata: GeminiMetadata) =>
  accessMetadataStore().set(eventId, metadata).catch((e) => {
    console.error("Failed to store Gemini metadata:", e);
  });

// Returns the event with inline `modelMetadata` for same-run use, and also
// fire-and-forgets a persistent store so the data survives a round-trip
// through storage layers that strip `modelMetadata` to stay under size caps
// (see `prompt2bot` fitEventToKv). The inline copy is what downstream
// filters like `filterInvalidToolCalls` read.
const withPersistedMetadata = <E extends GeminiHistoryEvent>(
  event: E,
  metadata: GeminiMetadata,
): E => {
  storeGeminiMetadata(event.id, metadata);
  return { ...event, modelMetadata: metadata };
};

const geminiOutputPartToHistoryEvent =
  (responseId: string) =>
  (p: GeminiPartOfInterest): GeminiHistoryEvent | null => {
    if (p.type === "text") {
      const metadata: GeminiMetadata = {
        type: "gemini",
        responseId,
        thoughtSignature: p.thoughtSignature ?? "",
      };
      const text = collapseDuplicatedText(
        typeof p.text === "string" ? p.text : "",
      );

      const stripped = stripInternalSentTimestampSuffix(text);
      const anchoredThoughtRegex = new RegExp(
        `^${embeddedThoughtPattern.source}$`,
      );
      const match = stripped.match(anchoredThoughtRegex);

      if (match) {
        return withPersistedMetadata(
          ownThoughtTurnWithMetadata(match[1], metadata) as GeminiHistoryEvent,
          metadata,
        );
      }

      const cleanedText = stripEmbeddedThoughtPatterns(stripped);
      if (!cleanedText) {
        const embedded = extractEmbeddedThoughts(stripped);
        if (!embedded) return null;
        return withPersistedMetadata(
          ownThoughtTurnWithMetadata(embedded, metadata) as GeminiHistoryEvent,
          metadata,
        );
      }

      return withPersistedMetadata(
        (p.thought
          ? ownThoughtTurnWithMetadata(cleanedText, metadata)
          : ownUtteranceTurnWithMetadata(
            cleanedText,
            metadata,
          )) as GeminiHistoryEvent,
        metadata,
      );
    }
    if (p.type === "function_call") {
      const metadata: GeminiMetadata = {
        type: "gemini",
        responseId,
        thoughtSignature: p.thoughtSignature ?? "",
      };
      return withPersistedMetadata(
        toolUseTurnWithMetadata(
          p.functionCall,
          metadata,
        ) as GeminiHistoryEvent,
        metadata,
      );
    }
    if (p.type === "inline_data") {
      const { data, mimeType } = p.inlineData;
      const metadata: GeminiMetadata = {
        type: "gemini",
        responseId,
        thoughtSignature: data ? p.thoughtSignature ?? "" : "",
      };
      if (!data) {
        return withPersistedMetadata(
          ownUtteranceTurnWithMetadata("", metadata) as GeminiHistoryEvent,
          metadata,
        );
      }
      return withPersistedMetadata(
        ownUtteranceTurnWithMetadata("", metadata, [{
          kind: "inline",
          mimeType: mimeType ?? "application/octet-stream",
          dataBase64: data,
        }]) as GeminiHistoryEvent,
        metadata,
      );
    }
    if (p.type === "file_data") {
      const { fileUri, mimeType } = p.fileData;
      const metadata: GeminiMetadata = {
        type: "gemini",
        responseId,
        thoughtSignature: fileUri ? p.thoughtSignature ?? "" : "",
      };
      if (fileUri) {
        return withPersistedMetadata(
          ownUtteranceTurnWithMetadata("", metadata, [{
            kind: "file",
            mimeType: mimeType ?? "application/octet-stream",
            fileUri,
          }]) as GeminiHistoryEvent,
          metadata,
        );
      }
      return withPersistedMetadata(
        ownUtteranceTurnWithMetadata("", metadata) as GeminiHistoryEvent,
        metadata,
      );
    }
    throw new Error(`Unknown part type: ${JSON.stringify(p)}`);
  };

const doNothingResultEvents = (
  responseId: string,
  geminiOutput: GeminiOutput,
): GeminiHistoryEvent[] => {
  const thoughtPart = geminiOutput.find((p) => p.type === "text" && p.thought);
  const textPart = geminiOutput.find((p) =>
    p.type === "text" && p.thoughtSignature
  );
  const text =
    (thoughtPart && "text" in thoughtPart ? thoughtPart.text : undefined) ||
    (textPart && "text" in textPart ? textPart.text : undefined);
  return [doNothingEventWithMetadata(
    textPart?.thoughtSignature
      ? {
        type: "gemini",
        responseId,
        thoughtSignature: textPart.thoughtSignature,
      }
      : undefined,
    text,
  )];
};

export const geminiOutputToHistoryEvents = (
  geminiOutput: GeminiOutput,
): GeminiHistoryEvent[] => {
  const responseId = generateId();
  if (didNothing(geminiOutput)) {
    return doNothingResultEvents(responseId, geminiOutput);
  }
  const siblingSignature = geminiOutput.find((p) => p.thoughtSignature?.trim())
    ?.thoughtSignature;
  return geminiOutput.flatMap((part) => {
    const effectivePart = part.type === "function_call" &&
        !part.thoughtSignature?.trim() && siblingSignature
      ? { ...part, thoughtSignature: siblingSignature }
      : part;
    const event = geminiOutputPartToHistoryEvent(responseId)(effectivePart);
    return event ? [event] : [];
  });
};
