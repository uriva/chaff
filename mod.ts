import {
  accessCallModel,
  accessCallModelWrapper,
  activeThinkingLevel,
  type AgentSpec,
  type CallModel,
  cleanActiveMemoryTool,
  createReadScratchFileTool,
  getSpecForTurn,
  type HistoryEvent,
  injectOutputEvent,
  injectScratchPad,
  injectStreamChunk,
  injectStreamThinkingChunk,
  isSafetyBlockUtterance,
  runAbstractAgent,
  sanitizeHistorySkillsForModel,
  searchPastHistoryTool,
} from "./src/agent.ts";
import { anthropicAgentCaller } from "./src/anthropicAgent.ts";
import {
  type AudioSessionFactory,
  injectCreateAudioSession,
  runAudioTransportAgent,
} from "./src/audioTransportAgent.ts";
import { runHarnessTransportAgent } from "./src/harnessTransportAgent.ts";
import { deepseekAgentCaller } from "./src/deepseekAgent.ts";
import { geminiAgentCaller, prepareGeminiHistory } from "./src/geminiAgent.ts";
import { validateZodSchema } from "./src/gemini.ts";
import { inspectMediaUrlTool } from "./src/inspectMediaTool.ts";
import { kimiAgentCaller } from "./src/kimiAgent.ts";
import { hasKimiToken } from "./src/kimiJson.ts";
import { metaAgentCaller } from "./src/metaAgent.ts";
import { openrouterAgentCaller } from "./src/openrouterAgent.ts";
import type { ThinkingLevel } from "@google/genai";

type AgentSpecForTurn = AgentSpec & {
  thinkingLevel?: ThinkingLevel;
};

// deno-lint-ignore no-explicit-any
const widen = (caller: (events: any) => Promise<any>): CallModel => caller;

const eventsHaveAttachments = (events: HistoryEvent[]): boolean =>
  events.some(
    (e) =>
      "attachments" in e &&
      Array.isArray(e.attachments) &&
      e.attachments.length > 0,
  );

const isKimiEvent = (e: HistoryEvent): boolean =>
  "modelMetadata" in e &&
  typeof e.modelMetadata === "object" &&
  e.modelMetadata !== null &&
  "type" in e.modelMetadata &&
  e.modelMetadata.type === "kimi";

const providerCaller = (
  rawSpec: AgentSpecForTurn,
  unpreparedHistory?: HistoryEvent[],
): CallModel => {
  const spec: AgentSpecForTurn = rawSpec.staticPrompt !== undefined
    ? {
      ...rawSpec,
      prompt: rawSpec.staticPrompt,
      conversationContext: [
        rawSpec.conversationContext,
        rawSpec.activeSkillsPrompt,
      ].filter(Boolean).join("\n\n") || undefined,
    }
    : rawSpec;
  if (spec.provider === "moonshot") return widen(kimiAgentCaller(spec));
  if (spec.provider === "anthropic") return widen(anthropicAgentCaller(spec));
  if (spec.provider === "meta") return widen(metaAgentCaller(spec));
  if (spec.provider === "deepseek") return widen(deepseekAgentCaller(spec));
  if (spec.provider === "openrouter") return widen(openrouterAgentCaller(spec));
  const geminiCall = widen(geminiAgentCaller(spec));
  return async (events) => {
    const result = await geminiCall(events);
    const fallbackEvents = unpreparedHistory ?? events;
    if (
      result.some(isSafetyBlockUtterance) &&
      hasKimiToken() &&
      !eventsHaveAttachments(fallbackEvents)
    ) {
      return await widen(
        kimiAgentCaller({ ...spec, disableStreaming: true }),
      )(fallbackEvents).catch((error) => {
        console.error(
          "[chaff] Kimi fallback after Gemini safety block failed:",
          error,
        );
        return result;
      });
    }
    return result;
  };
};

// Provider-specific pre-filter that runs OUTSIDE the cached `callModel`
// boundary. Inside the provider caller the same filters still run for correctness;
// the duplication is an idempotent no-op on an already-prepared history.
// deno-lint-ignore no-explicit-any
const widenPrepare = (fn: (events: any) => Promise<any>) =>
  fn as (events: HistoryEvent[]) => Promise<HistoryEvent[]>;

const prepareHistory =
  (spec: AgentSpec) => (events: HistoryEvent[]): Promise<HistoryEvent[]> => {
    if (
      spec.provider === "moonshot" ||
      spec.provider === "anthropic" ||
      spec.provider === "meta" ||
      spec.provider === "deepseek" ||
      spec.provider === "openrouter"
    ) {
      return Promise.resolve(events);
    }
    return widenPrepare(prepareGeminiHistory)(events);
  };

// Picks the CallModel to use for this agent run.
// - injectCallModel(fake) wins outright (tests use this to bypass providers).
// - otherwise the provider-based caller is chosen from spec.provider.
// Then injectCallModelWrapper wraps whatever was chosen (tests use this to
// add rmmbr caching around a real provider caller).
const resolvePreparedCallModel = (
  spec: AgentSpecForTurn,
  unpreparedHistory?: HistoryEvent[],
): CallModel => {
  const base: CallModel = (events) => {
    try {
      return accessCallModel(events);
    } catch {
      return providerCaller(spec, unpreparedHistory)(events);
    }
  };
  return accessCallModelWrapper({
    provider: spec.provider,
    systemPrompt: spec.conversationContext
      ? `${spec.prompt}\n\n${spec.conversationContext}`
      : spec.prompt,
    thinkingLevel: spec.thinkingLevel,
    disableTools: spec.disableTools,
    inner: base,
  });
};

const builtinTools = [inspectMediaUrlTool];

const addBuiltinTools = (spec: AgentSpec): AgentSpec => {
  const existingToolNames = new Set(spec.tools.map(({ name }) => name));
  const scratchTool = spec.toolOutputScratchPad
    ? [createReadScratchFileTool(spec.toolOutputScratchPad)]
    : [];
  const cleanTool = spec.enableCleanActiveMemory !== false
    ? [cleanActiveMemoryTool()]
    : [];
  const searchTool = spec.enableHistorySearch !== false
    ? [searchPastHistoryTool()]
    : [];
  return {
    ...spec,
    tools: [
      ...spec.tools,
      ...builtinTools.filter(({ name }) => !existingToolNames.has(name)),
      ...scratchTool.filter(({ name }) => !existingToolNames.has(name)),
      ...cleanTool.filter(({ name }) => !existingToolNames.has(name)),
      ...searchTool.filter(({ name }) => !existingToolNames.has(name)),
    ],
  };
};

const runAgentInner = (spec: AgentSpec): Promise<void> => {
  const specWithBuiltins = addBuiltinTools(spec);
  const fallbackState: { provider?: "moonshot" } = {};

  const dynamicCallModel = async (history: HistoryEvent[]) => {
    const rawSpecForTurn = getSpecForTurn(specWithBuiltins, history);
    const specForTurn: AgentSpec = fallbackState.provider
      ? {
        ...rawSpecForTurn,
        provider: fallbackState.provider,
        disableStreaming: true,
      }
      : rawSpecForTurn;
    const usesThinkingLevel = specForTurn.provider !== "moonshot";
    const thinkingLevel = usesThinkingLevel
      ? (specForTurn.thinkingLevel ?? activeThinkingLevel(history))
      : undefined;
    const sanitizedHistory = sanitizeHistorySkillsForModel(history);
    const preparedHistory = await prepareHistory(specForTurn)(sanitizedHistory);
    if (thinkingLevel !== undefined) {
      console.log(`[decision-model] thinkingLevel=${thinkingLevel}`);
    }
    const modelResult = await resolvePreparedCallModel(
      {
        ...specForTurn,
        thinkingLevel,
      },
      sanitizedHistory,
    )(preparedHistory);
    if (specForTurn.provider !== "moonshot" && modelResult.some(isKimiEvent)) {
      fallbackState.provider = "moonshot";
    }
    return modelResult;
  };

  return spec.transport?.kind === "audio"
    ? runAudioTransportAgent(specWithBuiltins)
    : spec.transport?.kind === "harness"
    ? runHarnessTransportAgent(specWithBuiltins)
    : runAbstractAgent(specWithBuiltins, dynamicCallModel);
};

export {
  accessCallModel,
  accessCallModelWrapper,
  accessHistory,
  accessRunAbortSignal,
  activeThinkingLevel,
  type AgentInputs,
  type AgentSpec,
  type AudioTransportConfig,
  type CallModel,
  type CallModelWrapper,
  callToResult,
  compileGrepPattern,
  createReadScratchFileTool,
  createSkillTools,
  deduplicateSkills,
  disambiguateDuplicateToolCalls,
  doNothingEvent,
  doNothingTool,
  doNothingToolName,
  estimateAgentInputTokens,
  estimatedMediaAttachmentTokens,
  estimatedPdfAttachmentTokens,
  estimateTokens,
  estimateTokensLocal,
  externalEventPrefix,
  externalEventTurn,
  forcedStopUtterance,
  formatSkillsPrompt,
  formatSystemNotification,
  generateId,
  getSpecForTurn,
  getStreamChunk,
  getStreamThinkingChunk,
  handleFunctionCalls,
  type HistoryEvent,
  historyHasPendingDeferredUserWaitingNudge,
  idleSkillGapMs,
  idleSkillTurnWindow,
  injectAccessHistory,
  injectCallModel,
  injectCallModelWrapper,
  injectMetadataStore,
  injectOutputEvent,
  injectRunAbortSignal,
  injectScratchPad,
  injectShouldAbort,
  injectStreamChunk,
  injectStreamThinkingChunk,
  injectTextTokenCounter,
  injectTimerMs,
  injectTokenCounter,
  injectToolNotFound,
  interruptedToolResultText,
  isRecord,
  isSafetyBlockUtterance,
  learnSkillToolName,
  maxActiveTurnToolResultMediaEvents,
  maxInactiveToolDescriptionChars,
  maxRetainedParticipantMediaEvents,
  maxRetainedToolResultMediaEvents,
  maxToolOutputChars,
  maxUtteranceChars,
  type MediaAttachment,
  missingTerminalToolCorrectionText,
  type ModelCallMeta,
  noResponseTag,
  normalizeHistoryForModel,
  omittedParticipantMediaNoticePrefix,
  omittedToolMediaNoticePrefix,
  overrideIdGenerator,
  overrideTime,
  ownEditMessageTurn,
  ownThoughtTurn,
  ownThoughtTurnWithMetadata,
  ownUtteranceTurn,
  ownUtteranceTurnWithMetadata,
  participantEditMessageTurn,
  participantUtteranceTurn,
  projectHistoryToModelContext,
  type Provider,
  pruneOldParticipantMedia,
  pruneOldToolResultMedia,
  qualifiedToolName,
  readScratchFileToolName,
  referenceToolName,
  type RegularTool,
  resolveSkillToolFromUnderscore,
  resolveToolDescription,
  runAbstractAgent,
  runCommandToolName,
  sanitizeHistorySkillsForModel,
  sanitizeModelOutput,
  sanitizeWindowBoundary,
  scheduleHistoryCompaction,
  searchPastHistoryTool,
  setThinkingLevelToolName,
  type Skill,
  skillAlreadyActiveMessage,
  skillAutoLoadMarker,
  skillLearnedSuccessMessage,
  skillLoadedResultText,
  skillUnlearnAppliedMarkerText,
  skillUnlearnedSkippedMessage,
  skillUnlearnedSuccessMessage,
  skillUnlearnSkippedMarkerText,
  type SkillUnlearnSkipReason,
  stopThoughtPrefix,
  systemNotificationPrefix,
  thinkingLevelUpdatedSuccessMessage,
  thinkingTokenExhaustionWarningText,
  type Tool,
  tool,
  type ToolOutputScratchPad,
  toolResultTurn,
  type ToolReturn,
  toolUseTurn,
  toolUseTurnWithMetadata,
  topLevelToolCorrection,
  truncateToolOutput,
  turnIterationBudgetWrapUpThought,
  turnTimeBudgetWrapUpThought,
  unlearnSkillToolName,
  waitAllPreModelDecisions,
} from "./src/agent.ts";
export {
  accessAnthropicModel,
  accessAnthropicResponse,
  accessAnthropicResponseStream,
  type AnthropicEffort,
  anthropicHaikuModelVersion,
  anthropicModelVersion,
  anthropicOpusModelVersion,
  type AnthropicRequestParams,
  type AnthropicResponseBlock,
  type AnthropicResponseObject,
  anthropicSonnetModelVersion,
  type AnthropicStreamEvent,
  type AnthropicUsage,
  anthropicUsageToTokenUsage,
  buildAnthropicReq,
  hasAnthropicToken,
  injectAnthropicModel,
  injectAnthropicResponse,
  injectAnthropicResponseStream,
  injectAnthropicToken,
  thinkingLevelToAnthropicEffort,
} from "./src/anthropicAgent.ts";
export {
  alreadyVisibleMediaMessage,
  defaultInspectMediaTimeoutMs,
  injectInspectMediaTimeoutMs,
  inspectMediaUrlTool,
  inspectMediaUrlToolName,
} from "./src/inspectMediaTool.ts";
export { injectCacher } from "./src/cacher.ts";
export {
  applyCleanActiveMemoryDirectives,
  compactionRetentionTokens,
  contentPolicyFilteredContext,
  contentPolicyFilteredNotice,
  defaultSummaryRollupTokenThreshold,
  eventsToPlainText,
  eventToPlainText,
  fallbackContentFilteredSummary,
  groupToolCallPairs,
  type HistorySegment,
  isSummaryThought,
  maxRetainedSummaryCount,
  partitionSegments,
  rollUpSummaryEvents,
  segmentHistoryEvents,
  selectSummariesForRollup,
  shouldRollUpSummaries,
  summarizeEvents,
  summarizeSegmentToHistoryEvent,
} from "./src/compaction.ts";
export {
  compactedToolCallArgsMarker,
  compactToolResultsInMemory,
  containsCompactedToolCallArgsPlaceholder,
  defaultDeterministicTLDR,
  findCompactedToolCallArgsPlaceholderPaths,
  getSpillThreshold,
  isCompactedToolCallArgsPlaceholderString,
  isPlaceholderRejectionToolResult,
  sanitizeRejectedPlaceholderToolCalls,
} from "./src/continuousCompaction.ts";
export { createDuplexPair, type DuplexMessage } from "./src/duplex.ts";
export {
  createHarnessPair,
  type HarnessClientMessage,
  type HarnessEndpoint,
  type HarnessErrorKind,
  type HarnessRunnerEndpoint,
  type HarnessServerMessage,
  type HarnessToolDefinition,
  type HarnessTurnStartPayload,
  type HarnessUsage,
  isSupportedCliHarness,
  parseHarnessClientMessage,
  parseHarnessServerMessage,
  stableHash,
  type SupportedCliHarness,
  supportedCliHarnesses,
} from "./src/harnessProtocol.ts";
export {
  computeHarnessPrefixHash,
  formatHistoryEventForHarness,
  formatHistoryForHarness,
  type HarnessTransportConfig,
  type HarnessTurnError,
  isHarnessTurnError,
  runHarnessTransportAgent,
  splitHistoryPrefixAndDelta,
} from "./src/harnessTransportAgent.ts";
export {
  embedText,
  embedTexts,
  type EmbedTextsOpts,
  geminiEmbedBatchSize,
  geminiEmbeddingVersion,
  geminiEmbedTexts,
  geminiFallbackVersion,
  geminiFlashVersion,
  geminiGenText,
  geminiLiteVersion,
  geminiModelVersion,
  geminiProVersion,
  geminiSupportedTextMimeTypes,
  geminiThinkingConfig,
  injectGeminiEmbedContent,
  injectGeminiModelVersions,
  injectGeminiToken,
  isTextLikeGeminiMimeType,
  maxGeminiTextAttachmentBytes,
  normalizeMimeType,
  validateSchema,
  validateZodSchema,
  zodToGeminiParameters,
} from "./src/gemini.ts";
export { ThinkingLevel } from "@google/genai";
export {
  clearGeminiModelTimeoutCooldowns,
  defaultGeminiModelTimeoutCooldownMs,
  defaultGeminiStreamIdleTimeoutMs,
  defaultGeminiStreamOpenPerFileMs,
  type GeminiRetryEvent,
  getOversizedMediaText,
  injectGeminiErrorLogger,
  injectGeminiModelCallTimeoutMs,
  injectGeminiModelTimeoutCooldownMs,
  injectGeminiRetryLogger,
  injectGeminiSdkExchange,
  injectGeminiSdkStream,
  injectGeminiStreamIdleTimeoutMs,
  injectGeminiStreamOpenPerFileMs,
  injectPromptBlockedLogger,
  injectTokenUsage,
  safetyWarningText,
  type TokenUsage,
} from "./src/geminiAgent.ts";
export { type AudioSessionFactory, injectCreateAudioSession };
export {
  type AudioSession,
  type AudioSessionConfig,
  type AudioSessionEvent,
  type ClientContentParams,
  type ClientContentPart,
  type ClientContentTurn,
  createAudioSession,
  defaultLiveModel,
  geminiLiveVersion,
  type LiveFunctionDeclaration,
  toolsToDeclarations,
} from "./src/geminiLiveSession.ts";
export {
  accessDecisionProvider,
  accessDecisionToken,
  callDecisionModel,
  type ChoiceDecisionAnswer,
  type ChoiceDecisionQuestion,
  decide,
  decideCleanupWithDecisionModel,
  decideSkillsWithDecisionModel,
  decideThinkingLevelWithDecisionModel,
  type DecisionAnswer,
  type DecisionAudioPart,
  type DecisionCandidate,
  type DecisionDocumentPart,
  type DecisionImagePart,
  type DecisionInput,
  type DecisionInputPart,
  type DecisionMediaPart,
  type DecisionMediaResolution,
  type DecisionModelCaller,
  decisionModelSelectionCriteria,
  decisionModelSelectionInstructions,
  type DecisionProvider,
  type DecisionQuestion,
  type DecisionTextPart,
  type DecisionVideoPart,
  extractCandidateToolEpisodes,
  formatAgentStateForDecisionModel,
  genDecision,
  hasDecisionMedia,
  injectDecisionModel,
  injectDecisionProvider,
  injectDecisionToken,
  injectRouteThinkingLevelTimeoutMs,
  isDecisionField,
  isDecisionInputPart,
  isDecisionMediaPart,
  isDecisionModelAvailable,
  isDecisionModelInjected,
  isStringField,
  mediaAttachmentToDecisionPart,
  type NoulDecisionAnswer,
  type NoulDecisionQuestion,
  type NumberDecisionAnswer,
  type NumberDecisionQuestion,
  type PastToolEpisode,
  resolveDecisionProvider,
  routeTask,
  routeThinkingLevel,
  scoreCandidates,
  type ScoreCandidatesOpts,
  type ScoredDecisionCandidate,
  type ScoreDecisionAnswer,
  type ScoreDecisionQuestion,
} from "./src/decisionModel.ts";
export {
  type BooleanDecisionFallbackArgs,
  booleanDecisionFallbackSchema,
  type BooleanDecisionInput,
  type BooleanDecisionResult,
  defaultBooleanDecisionThreshold,
  evaluateBooleanDecision,
} from "./src/booleanDecision.ts";
export {
  decideWithReasoningOnPositive,
  type DecideWithReasoningOpts,
  geminiGenJson,
  genDecisionWithReasoningOnPositive,
  genJson,
  genJsonFromConvo,
  genJsonOverride,
  invalidGenJsonMessage,
} from "./src/genJson.ts";
export { injectKimiToken, kimiGenJsonFromConvo } from "./src/kimiJson.ts";
export {
  accessDeepSeekModel,
  deepseekDefaultBaseUrl,
  deepseekGenJsonFromConvo,
  deepseekModelVersion,
  type DeepSeekResponseObject,
  type DeepSeekResponseRequest,
  type DeepSeekResponseUsage,
  type DeepSeekStreamEvent,
  hasDeepSeekToken,
  injectDeepSeekBaseUrl,
  injectDeepSeekModel,
  injectDeepSeekResponse,
  injectDeepSeekResponseStream,
  injectDeepSeekToken,
} from "./src/deepseekJson.ts";
export {
  accessOpenRouterAutoCostTier,
  accessOpenRouterAutoExcludedModels,
  accessOpenRouterMaxPrice,
  accessOpenRouterModel,
  accessOpenRouterSttModel,
  assertAllowedOpenRouterModel,
  autoRouterPluginsForModel,
  defaultOpenRouterAutoExcludedModels,
  hasOpenRouterToken,
  injectOpenRouterAutoCostTier,
  injectOpenRouterAutoExcludedModels,
  injectOpenRouterBaseUrl,
  injectOpenRouterMaxPrice,
  injectOpenRouterModel,
  injectOpenRouterResponse,
  injectOpenRouterResponseStream,
  injectOpenRouterSttModel,
  injectOpenRouterToken,
  injectOpenRouterTranscription,
  isForbiddenOpenRouterModel,
  type OpenRouterAutoCostTier,
  type OpenRouterAutoRouterPlugin,
  openrouterDefaultBaseUrl,
  openrouterGenJsonFromConvo,
  openrouterModelVersion,
  openrouterProviderForMaxPrice,
  type OpenRouterProviderMaxPrice,
  type OpenRouterProviderPreferences,
  type OpenRouterResponseObject,
  type OpenRouterResponseRequest,
  type OpenRouterResponseUsage,
  type OpenRouterStreamEvent,
  type OpenRouterSttAudioFormat,
  openrouterSttModelVersion,
  type OpenRouterTranscriptionRequest,
  type OpenRouterTranscriptionResponse,
} from "./src/openrouterJson.ts";
export {
  accessMetaModel,
  hasMetaToken,
  injectMetaBaseUrl,
  injectMetaModel,
  injectMetaResponse,
  injectMetaResponseStream,
  injectMetaToken,
  metaDefaultBaseUrl,
  metaGenJsonFromConvo,
  metaModelVersion,
  type MetaResponseObject,
  type MetaResponseRequest,
  type MetaResponseUsage,
  type MetaStreamEvent,
} from "./src/metaJson.ts";
export {
  accessGeminiDecisionToken,
  accessGeminiDecisionUrl,
  callGeminiDecisionModel,
  decideCleanupWithGemini,
  decideSkillsWithGemini,
  defaultGeminiDecisionModel,
  formatAgentStateForGemini,
  geminiDecisionApiErrorPrefix,
  geminiDecisionApiUrl,
  geminiDecisionCacheId,
  geminiThinkingLevelCacheId,
  injectGeminiDecisionToken,
  injectGeminiDecisionUrl,
  noGeminiDecisionTokenMessage,
  routeTaskWithGemini,
  routeThinkingLevelWithGemini,
} from "./src/geminiDecision.ts";
export {
  accessRespanToken,
  accessRespanUrl,
  callRespanDecisionModel,
  decideCleanupWithRespan,
  decideSkillsWithRespan,
  defaultRespanModel,
  fallbackRespanModel,
  formatAgentStateForRespan,
  injectRespanToken,
  injectRespanUrl,
  proRespanModel,
  respanApiUrl,
  respanDecisionCacheId,
  respanScoresApiUrl,
  respanThinkingLevelCacheId,
  routeTaskWithRespan,
  routeThinkingLevelWithRespan,
} from "./src/respan.ts";
export {
  accessJevToken,
  callJevDecisionModel,
  decideCleanupWithJev,
  decideSkillsWithJev,
  formatAgentStateForJev,
  injectJevToken,
  jevApiUrl,
  jevDecisionCacheId,
  jevThinkingLevelCacheId,
  routeTaskWithJev,
  routeThinkingLevelWithJev,
} from "./src/jev.ts";
export { injectOpenAiToken } from "./src/openai.ts";
export {
  auditUtteranceForHallucination,
  hallucinationCorrectionText,
  HallucinationDecisionSchema,
  isUserPromptedTurn,
} from "./src/hallucinationGate.ts";
export {
  auditUnbackedAction,
  maxUnbackedActionRetries,
  referencedToolsInThoughts,
  shouldAuditUnbackedAction,
  unbackedActionCorrectionText,
  unbackedActionDecisionKey,
  unbackedActionQuestion,
  unbackedActionThreshold,
} from "./src/unbackedActionGate.ts";
export { emptyToolOutputPlaceholder } from "./src/internalMessageMetadata.ts";
export { searchPastHistoryToolName } from "./src/historySearch.ts";
export {
  catchAiRefusesToAdhereToTyping,
  cleanActiveMemoryToolName,
  isContentBlockedError,
  isKimiBlockedError,
  isRateLimitError,
  isRunAbortedError,
  isServerError,
  isTransientFetchError,
  type ModelOpts,
  type ModelTier,
  runAbortedMarker,
} from "./src/utils.ts";
export { z } from "zod/v4";

export const runAgent = (spec: AgentSpec): Promise<void> => {
  // Validate all tools and skills before starting the agent run to catch unsupported schema constructs early
  if (spec.tools) {
    for (const tool of spec.tools) {
      try {
        validateZodSchema(tool.parameters, `tool:${tool.name}`);
      } catch (e) {
        throw new Error(
          `Tool validation failed for '${tool.name}': ${
            e instanceof Error ? e.message : String(e)
          }`,
        );
      }
    }
  }
  if (spec.skills) {
    for (const skill of spec.skills) {
      if (skill.tools) {
        for (const tool of skill.tools) {
          try {
            validateZodSchema(
              tool.parameters,
              `skill:${skill.name}/tool:${tool.name}`,
            );
          } catch (e) {
            throw new Error(
              `Skill tool validation failed for '${skill.name}/${tool.name}': ${
                e instanceof Error ? e.message : String(e)
              }`,
            );
          }
        }
      }
    }
  }

  let runner = () => runAgentInner(spec);
  if (spec.toolOutputScratchPad) {
    runner = injectScratchPad(() => spec.toolOutputScratchPad)(runner);
  }
  if (spec.onOutputEvent) {
    runner = injectOutputEvent(spec.onOutputEvent)(runner);
  }
  if (spec.onStreamChunk) {
    runner = injectStreamChunk(spec.onStreamChunk)(runner);
  }
  if (spec.onStreamThinkingChunk) {
    runner = injectStreamThinkingChunk(spec.onStreamThinkingChunk)(runner);
  }
  return runner();
};
