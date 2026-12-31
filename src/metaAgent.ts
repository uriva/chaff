import type { ThinkingLevel } from "@google/genai";
import { conditionalRetry, empty, map, sum } from "gamla";
import type { ZodType } from "zod/v4";
import {
  accessMetadataStore,
  type AgentSpec,
  createSkillTools,
  doNothingEventWithMetadata,
  estimateTokens,
  formatExternalEvent,
  formatParticipantEditMessage,
  formatParticipantReaction,
  formatParticipantUtterance,
  formatSystemNotification,
  generateId,
  getStreamChunk,
  getStreamThinkingChunk,
  type HistoryEvent,
  type MessageId,
  noResponseTag,
  ownThoughtTurnWithMetadata,
  ownUtteranceTurnWithMetadata,
  sanitizeUntrustedAttachments,
  systemInstructionTail,
  systemNotificationRegex,
  type Tool,
  toolUseTurnWithMetadata,
} from "./agent.ts";
import { isCompactedSummaryText } from "./compaction.ts";
import { zodToGeminiParameters } from "./gemini.ts";
import { reportTokenUsage, type TokenUsage } from "./geminiAgent.ts";
import {
  appendInternalSentTimestamp,
  emptyToolOutputPlaceholder,
  stripInternalSentTimestampSuffix,
} from "./internalMessageMetadata.ts";
import { internalThoughtRegex } from "./jsonThought.ts";
import {
  accessMetaModel,
  accessMetaResponse,
  accessMetaResponseStream,
  attachmentsToMetaParts,
  injectMetaBaseUrl,
  injectMetaModel,
  injectMetaToken,
  type MetaAssistantPhase,
  type MetaFunctionTool,
  type MetaInputContentPart,
  type MetaInputItem,
  type MetaReasoningEffort,
  type MetaReasoningItem,
  type MetaResponseError,
  type MetaResponseObject,
  type MetaResponseOutputItem,
  type MetaResponseRequest,
  type MetaResponseUsage,
} from "./metaJson.ts";
import { isRetryableError, normalizeError } from "./utils.ts";

export { injectMetaBaseUrl, injectMetaModel, injectMetaToken };

export type MetaMetadata = {
  type: "meta";
  responseId: string;
  reasoningItems?: MetaReasoningItem[];
  phase?: MetaAssistantPhase;
};

type MetaHistoryEvent = HistoryEvent;

type MetaOutputPart =
  | {
    type: "text";
    text: string;
    phase?: MetaAssistantPhase;
  }
  | {
    type: "function_call";
    id: string;
    name: string;
    arguments: Record<string, unknown>;
  };

type ParsedMetaResponse = {
  parts: MetaOutputPart[];
  reasoningItems: MetaReasoningItem[];
  reasoningSummary?: string;
};

type AgentSpecWithThinking = AgentSpec & {
  thinkingLevel?: ThinkingLevel;
};

export const maxMetaImagesPerRequest = 50;
export const maxMetaCallIdLength = 64;
const pendingToolOutputText =
  "[Tool result pending - still processing in the background]";
const toolMediaNoticeText = "[Media attached from tool result]";
const omittedImagePlaceholder = "[Earlier image omitted due to 50-image limit]";

const isTokenLimitExceeded = (error: Error): boolean => {
  const status = "status" in error
    ? (error as { status?: number }).status
    : undefined;
  const msg = error.message.toLowerCase();
  return (status === 400 || status === undefined) && (
    msg.includes("context length") ||
    msg.includes("maximum input length") ||
    msg.includes("token count exceeds")
  );
};

const dropOldestHalf = <T extends { type: string }>(events: T[]): T[] => {
  if (events.length <= 2) return events;
  return events.slice(Math.floor(events.length / 2));
};

export const thinkingLevelToMetaEffort = (
  level?: ThinkingLevel,
): MetaReasoningEffort | undefined => {
  if (!level) return undefined;
  const normalized = String(level).toUpperCase();
  if (normalized === "MINIMAL") return "minimal";
  if (normalized === "LOW") return "low";
  if (normalized === "MEDIUM") return "medium";
  if (normalized === "HIGH") return "high";
  return undefined;
};

const fnv1aHex = (input: string): string =>
  Array.from(input).reduce(
    (hash, ch) => Math.imul(hash ^ ch.charCodeAt(0), 0x01000193) >>> 0,
    0x811c9dc5,
  ).toString(16).padStart(8, "0");

export const normalizeMetaCallId = (rawId: string): string => {
  const trimmed = rawId.trim();
  if (!trimmed) return "call_0";
  if (trimmed.length <= maxMetaCallIdLength) return trimmed;
  return `${trimmed.slice(0, maxMetaCallIdLength - 9)}_${fnv1aHex(trimmed)}`;
};

const isRecord = (val: unknown): val is Record<string, unknown> =>
  typeof val === "object" && val !== null;

const isValidReasoningItem = (val: unknown): val is MetaReasoningItem =>
  isRecord(val) &&
  val.type === "reasoning" &&
  typeof val.encrypted_content === "string" &&
  val.encrypted_content.length > 0 &&
  Array.isArray(val.summary);

const isMetaMetadataRecord = (val: unknown): val is MetaMetadata =>
  isRecord(val) && val.type === "meta";

const metadataResponseId = (metadata: unknown): string | undefined =>
  isMetaMetadataRecord(metadata) && typeof metadata.responseId === "string"
    ? metadata.responseId
    : undefined;

const metadataPhase = (metadata: unknown): MetaAssistantPhase | undefined =>
  isMetaMetadataRecord(metadata) && metadata.phase === "commentary"
    ? "commentary"
    : undefined;

const metadataReasoningItems = (metadata: unknown): MetaReasoningItem[] =>
  isMetaMetadataRecord(metadata) && Array.isArray(metadata.reasoningItems)
    ? metadata.reasoningItems.filter(isValidReasoningItem)
    : [];

// deno-lint-ignore no-explicit-any
const deduplicateToolsByName = (tools: Tool<any>[]): Tool<any>[] => {
  const seen = new Set<string>();
  return tools.filter((t) => {
    if (seen.has(t.name)) return false;
    seen.add(t.name);
    return true;
  });
};

const actionToMetaTool = (
  // deno-lint-ignore no-explicit-any
  { name, description, parameters }: Tool<any>,
): MetaFunctionTool => ({
  type: "function",
  name,
  description,
  parameters: zodToGeminiParameters(parameters as ZodType) as unknown as Record<
    string,
    unknown
  >,
});

type TaggedMetaItem = {
  item: MetaInputItem;
  responseId?: string;
  reasoningItems?: MetaReasoningItem[];
  toolResultMedia?: MetaInputContentPart[];
};

const historyEventToItems = (
  eventById: (id: string) => MetaHistoryEvent | undefined,
  timezoneIANA: string,
) =>
async (e: MetaHistoryEvent): Promise<TaggedMetaItem[]> => {
  const getRefText = (onMessage: MessageId): string => {
    const msg = eventById(onMessage);
    return msg && "text" in msg && typeof msg.text === "string" ? msg.text : "";
  };

  const stampText = (text: string) =>
    appendInternalSentTimestamp(text, e.timestamp, timezoneIANA);

  if (
    e.type === "participant_utterance" || e.type === "participant_edit_message"
  ) {
    const text = e.type === "participant_edit_message"
      ? formatParticipantEditMessage(e.name, getRefText(e.onMessage), e.text)
      : formatParticipantUtterance(e.name, e.text);
    const mediaParts = await attachmentsToMetaParts(
      sanitizeUntrustedAttachments(e.attachments),
    );
    const content: MetaInputContentPart[] = [
      {
        type: "input_text",
        text: stampText(text) || "<message with attachments>",
      },
      ...mediaParts,
    ];
    return [{ item: { type: "message", role: "user", content } }];
  }

  if (e.type === "own_utterance" || e.type === "own_edit_message") {
    const text = e.type === "own_edit_message"
      ? `You edited message "${
        getRefText(e.onMessage).slice(0, 100)
      }" to: ${e.text}`
      : e.text;
    const attachmentDescriptions = (await attachmentsToMetaParts(e.attachments))
      .flatMap((p) => (p.type === "input_text" ? [p.text] : []))
      .join("\n");
    const fullContent = attachmentDescriptions
      ? `${text || ""}\n${attachmentDescriptions}`.trim()
      : (text || "");
    const phase = metadataPhase(e.modelMetadata);
    return [{
      responseId: metadataResponseId(e.modelMetadata),
      reasoningItems: metadataReasoningItems(e.modelMetadata),
      item: {
        type: "message",
        role: "assistant",
        ...(phase ? { phase } : {}),
        content: [{ type: "output_text", text: fullContent || " " }],
      },
    }];
  }

  if (e.type === "tool_call") {
    return [{
      responseId: metadataResponseId(e.modelMetadata),
      reasoningItems: metadataReasoningItems(e.modelMetadata),
      item: {
        type: "function_call",
        call_id: normalizeMetaCallId(e.id),
        name: e.name,
        arguments: JSON.stringify(e.parameters ?? {}),
      },
    }];
  }

  if (e.type === "tool_result") {
    const mediaParts = await attachmentsToMetaParts(
      sanitizeUntrustedAttachments(e.attachments),
    );
    return [{
      item: {
        type: "function_call_output",
        call_id: normalizeMetaCallId(e.toolCallId || e.id),
        output: stampText(
          e.result.trim() ? e.result : emptyToolOutputPlaceholder,
        ),
      },
      ...(empty(mediaParts) ? {} : { toolResultMedia: mediaParts }),
    }];
  }

  if (e.type === "own_thought") {
    if (e.modelMetadata) {
      if (metadataPhase(e.modelMetadata) === "commentary") {
        return [{
          responseId: metadataResponseId(e.modelMetadata),
          reasoningItems: metadataReasoningItems(e.modelMetadata),
          item: {
            type: "message",
            role: "assistant",
            phase: "commentary",
            content: [{ type: "output_text", text: e.text || " " }],
          },
        }];
      }
      return [];
    }
    const mediaParts = await attachmentsToMetaParts(e.attachments);
    const text = isCompactedSummaryText(e.text)
      ? e.text
      : formatSystemNotification(e.text);
    return [{
      item: {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text }, ...mediaParts],
      },
    }];
  }

  if (e.type === "external_event") {
    const mediaParts = await attachmentsToMetaParts(e.attachments);
    return [{
      item: {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: stampText(formatExternalEvent(e.text)) },
          ...mediaParts,
        ],
      },
    }];
  }

  if (e.type === "own_reaction") {
    return [{
      item: {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: `You reacted ${e.reaction}` }],
      },
    }];
  }

  if (e.type === "participant_reaction") {
    return [{
      item: {
        type: "message",
        role: "user",
        content: [{
          type: "input_text",
          text: formatParticipantReaction(e.name, e.reaction),
        }],
      },
    }];
  }

  if (e.type === "do_nothing") return [];

  throw new Error(
    `Unknown history event type: ${JSON.stringify(e, null, 2)}`,
  );
};

const isAssistantOutputItem = (item: MetaInputItem): boolean =>
  (item.type === "message" && item.role === "assistant") ||
  item.type === "function_call";

const isUserOrInstructionMessage = (item: MetaInputItem): boolean =>
  item.type === "message" && item.role !== "assistant";

const collectReasoningByResponseId = (
  items: TaggedMetaItem[],
): Map<string, MetaReasoningItem[]> =>
  items.reduce((acc, entry) => {
    if (!entry.responseId || !entry.reasoningItems?.length) return acc;
    if (!acc.has(entry.responseId)) {
      acc.set(entry.responseId, entry.reasoningItems);
    }
    return acc;
  }, new Map<string, MetaReasoningItem[]>());

const pairFunctionCallsWithOutputs = (
  tagged: TaggedMetaItem[],
): TaggedMetaItem[] => {
  const validCallIds = new Set(
    tagged.flatMap(({ item }) =>
      item.type === "function_call" ? [item.call_id] : []
    ),
  );

  const outputByCallId = tagged.reduce((acc, entry) => {
    if (entry.item.type !== "function_call_output") return acc;
    if (!validCallIds.has(entry.item.call_id)) {
      console.warn(
        `Warning: Filtering out orphaned Meta tool output (call_id: ${entry.item.call_id}).`,
      );
      return acc;
    }
    acc.set(entry.item.call_id, entry);
    return acc;
  }, new Map<string, TaggedMetaItem>());

  const emittedOutputCallIds = new Set<string>();

  const flushCallBatch = (
    batch: Extract<MetaInputItem, { type: "function_call" }>[],
  ): TaggedMetaItem[] => {
    if (empty(batch)) return [];
    const outputs: TaggedMetaItem[] = batch.map((call) => {
      emittedOutputCallIds.add(call.call_id);
      const matched = outputByCallId.get(call.call_id);
      return matched ?? {
        item: {
          type: "function_call_output",
          call_id: call.call_id,
          output: pendingToolOutputText,
        },
      };
    });
    const mediaParts = outputs.flatMap((o) => o.toolResultMedia ?? []);
    const mediaMessage: TaggedMetaItem[] = empty(mediaParts) ? [] : [{
      item: {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: toolMediaNoticeText },
          ...mediaParts,
        ],
      },
    }];
    return [...outputs.map(({ item }) => ({ item })), ...mediaMessage];
  };

  type Accumulator = {
    result: TaggedMetaItem[];
    pendingCalls: Extract<MetaInputItem, { type: "function_call" }>[];
  };

  const final = tagged.reduce<Accumulator>(
    ({ result, pendingCalls }, entry) => {
      if (entry.item.type === "function_call") {
        return {
          result: [...result, entry],
          pendingCalls: [...pendingCalls, entry.item],
        };
      }
      if (entry.item.type === "function_call_output") {
        if (
          !validCallIds.has(entry.item.call_id) ||
          emittedOutputCallIds.has(entry.item.call_id)
        ) {
          return { result, pendingCalls };
        }
        return {
          result: [...result, ...flushCallBatch(pendingCalls)],
          pendingCalls: [],
        };
      }
      return {
        result: [...result, ...flushCallBatch(pendingCalls), entry],
        pendingCalls: [],
      };
    },
    { result: [], pendingCalls: [] },
  );

  return [...final.result, ...flushCallBatch(final.pendingCalls)];
};

const hasFunctionCallBeforeNextUser = (
  items: TaggedMetaItem[],
  startIndex: number,
): boolean => {
  const tail = items.slice(startIndex + 1);
  const stopIdx = tail.findIndex(({ item }) =>
    isUserOrInstructionMessage(item) || item.type === "function_call_output"
  );
  const slice = stopIdx === -1 ? tail : tail.slice(0, stopIdx);
  return slice.some(({ item }) => item.type === "function_call");
};

const tagCommentaryBeforeFunctionCalls = (
  items: TaggedMetaItem[],
): TaggedMetaItem[] =>
  items.map((entry, idx) =>
    entry.item.type === "message" &&
      entry.item.role === "assistant" &&
      entry.item.phase !== "commentary" &&
      hasFunctionCallBeforeNextUser(items, idx)
      ? { ...entry, item: { ...entry.item, phase: "commentary" } }
      : entry
  );

const injectValidReasoningItems = (
  items: TaggedMetaItem[],
): MetaInputItem[] => {
  const reasoningByResponse = collectReasoningByResponseId(items);
  const emittedResponses = new Set<string>();
  const emittedReasoningIds = new Set<string>();

  return items.flatMap((entry): MetaInputItem[] => {
    if (
      !entry.responseId ||
      !isAssistantOutputItem(entry.item) ||
      emittedResponses.has(entry.responseId)
    ) {
      return [entry.item];
    }
    emittedResponses.add(entry.responseId);
    const reasoningItems = (reasoningByResponse.get(entry.responseId) ?? [])
      .filter((r) => {
        if (!r.encrypted_content) return false;
        if (r.id && emittedReasoningIds.has(r.id)) return false;
        if (r.id) emittedReasoningIds.add(r.id);
        return true;
      })
      .map((r): MetaReasoningItem => ({
        type: "reasoning",
        ...(r.id ? { id: r.id } : {}),
        summary: r.summary ?? [],
        encrypted_content: r.encrypted_content,
      }));
    return [...reasoningItems, entry.item];
  });
};

const capMetaImages = (
  items: MetaInputItem[],
  maxImages = maxMetaImagesPerRequest,
): MetaInputItem[] => {
  const totalImages = items.reduce(
    (count, item) =>
      item.type === "message" && item.role !== "assistant"
        ? count + item.content.filter((p) => p.type === "input_image").length
        : count,
    0,
  );
  if (totalImages <= maxImages) return items;

  const toDrop = totalImages - maxImages;
  type State = { dropped: number; items: MetaInputItem[] };

  return items.reduce<State>(
    (state, item) => {
      if (
        item.type !== "message" ||
        item.role === "assistant" ||
        state.dropped >= toDrop
      ) {
        return { dropped: state.dropped, items: [...state.items, item] };
      }
      const next = item.content.reduce<
        { dropped: number; parts: MetaInputContentPart[] }
      >(
        (acc, part) => {
          if (part.type === "input_image" && acc.dropped < toDrop) {
            return {
              dropped: acc.dropped + 1,
              parts: [
                ...acc.parts,
                { type: "input_text", text: omittedImagePlaceholder },
              ],
            };
          }
          return { dropped: acc.dropped, parts: [...acc.parts, part] };
        },
        { dropped: state.dropped, parts: [] },
      );
      return {
        dropped: next.dropped,
        items: [...state.items, { ...item, content: next.parts }],
      };
    },
    { dropped: 0, items: [] },
  ).items;
};

type BuildMetaReqFn = (
  events: MetaHistoryEvent[],
) => Promise<MetaResponseRequest>;

export const buildMetaReq = (
  instructions: string,
  tools: AgentSpec["tools"],
  skills: AgentSpec["skills"],
  timezoneIANA: string,
  maxOutputTokens: number | undefined,
  conversationContext?: string,
  disableTools?: boolean,
  thinkingLevel?: ThinkingLevel,
): BuildMetaReqFn =>
async (events: MetaHistoryEvent[]): Promise<MetaResponseRequest> => {
  const eventById = (id: MessageId) => events.find((e) => e.id === id);
  const filteredEvents = events.filter((e) => e.type !== "do_nothing");

  const contextItems: TaggedMetaItem[] = conversationContext
    ? [{
      item: {
        type: "message",
        role: "user",
        content: [{
          type: "input_text",
          text: formatSystemNotification(conversationContext),
        }],
      },
    }]
    : [];

  const converted = (await Promise.all(
    filteredEvents.map(historyEventToItems(eventById, timezoneIANA)),
  )).flat();

  const paired = pairFunctionCallsWithOutputs([...contextItems, ...converted]);
  const withCommentary = tagCommentaryBeforeFunctionCalls(paired);
  const withReasoning = injectValidReasoningItems(withCommentary);
  const cappedInput = capMetaImages(withReasoning);

  const input: MetaInputItem[] = empty(cappedInput)
    ? [{
      type: "message",
      role: "user",
      content: [{ type: "input_text", text: "<conversation started>" }],
    }]
    : cappedInput;

  const allTools = disableTools ? [] : deduplicateToolsByName(
    skills && skills.length > 0
      ? [...tools, ...createSkillTools(skills)]
      : tools,
  );

  const effort = thinkingLevelToMetaEffort(thinkingLevel);

  return {
    model: accessMetaModel(),
    instructions,
    input,
    store: false,
    include: ["reasoning.encrypted_content"],
    reasoning: {
      summary: "auto",
      ...(effort ? { effort } : {}),
    },
    prompt_cache_retention: "24h",
    ...(allTools.length > 0 ? { tools: allTools.map(actionToMetaTool) } : {}),
    ...(maxOutputTokens
      ? { max_output_tokens: Math.max(16, maxOutputTokens) }
      : {}),
    stream: false,
  };
};

const statusForMetaErrorCode = (code?: string | null): number | undefined => {
  if (code === "rate_limit_exceeded") return 429;
  if (
    code === "server_shutting_down" ||
    code === "service_overloaded" ||
    code === "backend_unavailable"
  ) {
    return 503;
  }
  if (code === "server_error") return 500;
  return undefined;
};

const buildMetaStreamError = (err?: MetaResponseError | null): Error => {
  const error = new Error(
    err?.message || `Meta Responses stream failed (${err?.code || "unknown"})`,
  );
  const status = statusForMetaErrorCode(err?.code);
  if (status !== undefined) {
    Object.assign(error, { status, code: err?.code });
  } else if (err?.code) {
    Object.assign(error, { code: err.code });
  }
  return error;
};

const parseToolArgs = (raw: string): Record<string, unknown> => {
  if (!raw.trim()) return {};
  const parsed: unknown = JSON.parse(raw);
  return isRecord(parsed) ? parsed : {};
};

const parseMetaOutputItems = (
  items: MetaResponseOutputItem[],
  fallbackSummary?: string,
): ParsedMetaResponse => {
  const reasoningItems: MetaReasoningItem[] = items.flatMap((item) =>
    item.type === "reasoning" &&
      typeof item.encrypted_content === "string" &&
      item.encrypted_content.length > 0
      ? [{
        type: "reasoning" as const,
        ...(item.id ? { id: item.id } : {}),
        summary: item.summary ?? [],
        encrypted_content: item.encrypted_content,
      }]
      : []
  );

  const summaryFromOutput = items
    .flatMap((item) =>
      item.type === "reasoning"
        ? (item.summary ?? []).map((s) => s.text).filter(Boolean)
        : []
    )
    .join("\n")
    .trim();

  const parts: MetaOutputPart[] = items.flatMap((item): MetaOutputPart[] => {
    if (item.type === "message") {
      const text = (item.content ?? [])
        .flatMap((c) =>
          c.type === "output_text" && typeof c.text === "string" ? [c.text] : []
        )
        .join("");
      if (!text) return [];
      const phase: MetaAssistantPhase | undefined = item.phase === "commentary"
        ? "commentary"
        : undefined;
      return [{ type: "text", text, ...(phase ? { phase } : {}) }];
    }
    if (item.type === "function_call") {
      return [{
        type: "function_call",
        id: item.call_id,
        name: item.name,
        arguments: parseToolArgs(item.arguments || "{}"),
      }];
    }
    return [];
  });

  const reasoningSummary = summaryFromOutput || fallbackSummary?.trim() ||
    undefined;

  return { parts, reasoningItems, reasoningSummary };
};

const metaUsageToTokenUsage = (usage?: MetaResponseUsage): TokenUsage => {
  if (!usage) return {};
  const reasoning = usage.output_tokens_details?.reasoning_tokens;
  const candidates = usage.output_tokens !== undefined
    ? Math.max(0, usage.output_tokens - (reasoning ?? 0))
    : undefined;
  return {
    ...(usage.input_tokens !== undefined
      ? { promptTokenCount: usage.input_tokens }
      : {}),
    ...(usage.input_tokens_details?.cached_tokens !== undefined
      ? { cachedContentTokenCount: usage.input_tokens_details.cached_tokens }
      : {}),
    ...(candidates !== undefined ? { candidatesTokenCount: candidates } : {}),
    ...(reasoning !== undefined ? { thoughtsTokenCount: reasoning } : {}),
    ...(usage.total_tokens !== undefined
      ? { totalTokenCount: usage.total_tokens }
      : {}),
  };
};

const rawCallMeta = async ({
  req,
  disableStreaming,
}: {
  req: MetaResponseRequest;
  disableStreaming?: boolean;
}): Promise<ParsedMetaResponse> => {
  const handleStreamChunk = getStreamChunk();
  const handleStreamThinkingChunk = getStreamThinkingChunk();

  if (disableStreaming) {
    const response = await accessMetaResponse({ ...req, stream: false });
    if (response.status === "failed" || response.error) {
      throw buildMetaStreamError(response.error);
    }
    await reportTokenUsage(metaUsageToTokenUsage(response.usage), req.model);
    const parsed = parseMetaOutputItems(response.output ?? []);
    if (parsed.reasoningSummary) {
      await handleStreamThinkingChunk(parsed.reasoningSummary);
    }
    const hasFunctionCall = parsed.parts.some((p) =>
      p.type === "function_call"
    );
    await parsed.parts.reduce(
      async (prev, part) => {
        await prev;
        if (part.type === "text" && part.text) {
          if (part.phase === "commentary" && hasFunctionCall) {
            await handleStreamThinkingChunk(part.text);
          } else {
            await handleStreamChunk(part.text);
          }
        }
      },
      Promise.resolve(),
    );
    return parsed;
  }

  const stream = await accessMetaResponseStream({ ...req, stream: true });

  const streamedReasoning: string[] = [];
  const streamedText: string[] = [];
  const outputByIndex = new Map<number, MetaResponseOutputItem>();
  const completedRef: { response?: MetaResponseObject } = {};

  for await (const event of stream) {
    if (event.type === "response.reasoning_summary_text.delta") {
      const delta = (event as { delta: string }).delta;
      streamedReasoning.push(delta);
      await handleStreamThinkingChunk(delta);
    } else if (event.type === "response.output_text.delta") {
      const ev = event as { delta: string; output_index?: number };
      const outputItem = ev.output_index !== undefined
        ? outputByIndex.get(ev.output_index)
        : undefined;
      if (outputItem?.type === "message" && outputItem.phase === "commentary") {
        await handleStreamThinkingChunk(ev.delta);
      } else {
        streamedText.push(ev.delta);
        await handleStreamChunk(ev.delta);
      }
    } else if (event.type === "response.output_item.added") {
      const ev = event as {
        output_index: number;
        item: MetaResponseOutputItem;
      };
      outputByIndex.set(ev.output_index, ev.item);
    } else if (event.type === "response.function_call_arguments.delta") {
      const ev = event as { output_index: number; delta: string };
      const existing = outputByIndex.get(ev.output_index);
      if (existing?.type === "function_call") {
        outputByIndex.set(ev.output_index, {
          ...existing,
          arguments: `${existing.arguments ?? ""}${ev.delta}`,
        });
      }
    } else if (event.type === "response.output_item.done") {
      const ev = event as {
        output_index: number;
        item: MetaResponseOutputItem;
      };
      outputByIndex.set(ev.output_index, ev.item);
    } else if (
      event.type === "response.completed" ||
      event.type === "response.incomplete"
    ) {
      completedRef.response = (event as { response: MetaResponseObject })
        .response;
    } else if (event.type === "response.failed") {
      throw buildMetaStreamError(
        (event as { response?: MetaResponseObject }).response?.error,
      );
    } else if (event.type === "error") {
      const ev = event as { code?: string | null; message?: string };
      throw buildMetaStreamError({ code: ev.code, message: ev.message });
    }
  }

  const fallbackSummary = streamedReasoning.join("") || undefined;

  await reportTokenUsage(
    metaUsageToTokenUsage(completedRef.response?.usage),
    req.model,
  );

  if (completedRef.response) {
    return parseMetaOutputItems(
      completedRef.response.output ?? [],
      fallbackSummary,
    );
  }

  const orderedItems = Array.from(outputByIndex.entries())
    .sort(([a], [b]) => a - b)
    .map(([, item]) => item);

  const parsed = parseMetaOutputItems(orderedItems, fallbackSummary);
  if (empty(parsed.parts) && streamedText.length > 0) {
    return {
      ...parsed,
      parts: [{ type: "text", text: streamedText.join("") }],
    };
  }
  return parsed;
};

const callMetaWithRetry = conditionalRetry(isRetryableError)(
  1000,
  4,
  rawCallMeta,
);

const callMeta = async (
  req: MetaResponseRequest,
  disableStreaming?: boolean,
): Promise<ParsedMetaResponse> => {
  try {
    return await callMetaWithRetry({ req, disableStreaming });
  } catch (error) {
    const err = normalizeError(error);
    if (isRetryableError(err)) {
      return rawCallMeta({ req, disableStreaming });
    }
    throw err;
  }
};

const callMetaWithFixHistory = (
  eventsToRequest: BuildMetaReqFn,
  disableStreaming?: boolean,
) =>
async (events: MetaHistoryEvent[]): Promise<ParsedMetaResponse> => {
  try {
    return await callMeta(await eventsToRequest(events), disableStreaming);
  } catch (error) {
    const err = normalizeError(error);
    if (isTokenLimitExceeded(err)) {
      const totalTokens = sum(await map(estimateTokens)(events));
      console.warn(
        `Meta token limit exceeded (estimated ${totalTokens} tokens, ${events.length} events). Dropping oldest half.`,
      );
      const truncated = dropOldestHalf(events);
      if (truncated.length === events.length) throw err;
      return callMeta(await eventsToRequest(truncated), disableStreaming);
    }
    throw err;
  }
};

const didNothing = (parts: MetaOutputPart[]): boolean =>
  parts.length === 0 ||
  (parts.length === 1 &&
    parts[0].type === "text" &&
    !parts[0].text.replace(/[\s\u200B\u200C\u200D\uFEFF\u200E\u200F]/g, ""));

const storeMetaMetadata = (eventId: string, metadata: MetaMetadata) =>
  accessMetadataStore().set(eventId, metadata).catch((e) => {
    console.error("Failed to store Meta metadata:", e);
  });

const canHaveModelMetadata = (event: MetaHistoryEvent): boolean => {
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

const enrichMetaEventsWithMetadata = async (
  events: MetaHistoryEvent[],
): Promise<MetaHistoryEvent[]> => {
  const missingIds = [
    ...new Set(events.filter(canHaveModelMetadata).map((e) => e.id)),
  ];
  if (empty(missingIds)) return events;
  const metadataList = await accessMetadataStore().mget(missingIds);
  const metadataById = new Map<string, MetaMetadata | null>(
    missingIds.map((id, i) => {
      const candidate = metadataList[i];
      return [id, isMetaMetadataRecord(candidate) ? candidate : null];
    }),
  );
  return events.map((event) => {
    if ("modelMetadata" in event && event.modelMetadata) return event;
    const metadata = metadataById.get(event.id);
    return metadata ? { ...event, modelMetadata: metadata } : event;
  });
};

const isThoughtOnlyTextPart = (part: MetaOutputPart): boolean => {
  if (part.type !== "text") return false;
  const stripped = stripInternalSentTimestampSuffix(part.text || "");
  return internalThoughtRegex.test(stripped) ||
    systemNotificationRegex.test(stripped);
};

const metaPartToHistoryEvent = (
  responseId: string,
  reasoningItems: MetaReasoningItem[],
  firstReplayableIndex: number,
) =>
(part: MetaOutputPart, index: number): MetaHistoryEvent => {
  const baseMetadata: MetaMetadata = {
    type: "meta",
    responseId,
    ...(index === firstReplayableIndex && !empty(reasoningItems)
      ? { reasoningItems }
      : {}),
  };

  if (part.type === "text") {
    const stripped = stripInternalSentTimestampSuffix(part.text || "");
    const thoughtMatch = stripped.match(internalThoughtRegex);
    if (thoughtMatch) {
      const event = ownThoughtTurnWithMetadata(thoughtMatch[1], baseMetadata);
      storeMetaMetadata(event.id, baseMetadata);
      return event;
    }
    const notificationMatch = stripped.match(systemNotificationRegex);
    if (notificationMatch) {
      const event = ownThoughtTurnWithMetadata(
        notificationMatch[1],
        baseMetadata,
      );
      storeMetaMetadata(event.id, baseMetadata);
      return event;
    }
    const utteranceMetadata: MetaMetadata = {
      ...baseMetadata,
      ...(part.phase ? { phase: part.phase } : {}),
    };
    const event = ownUtteranceTurnWithMetadata(stripped, utteranceMetadata);
    storeMetaMetadata(event.id, utteranceMetadata);
    return event;
  }

  const event = toolUseTurnWithMetadata(
    { name: part.name, args: part.arguments, id: part.id },
    baseMetadata,
  );
  storeMetaMetadata(event.id, baseMetadata);
  return event;
};

export const metaAgentCaller = ({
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
  thinkingLevel,
}: AgentSpecWithThinking) =>
async (events: MetaHistoryEvent[]): Promise<MetaHistoryEvent[]> => {
  const enrichedEvents = await enrichMetaEventsWithMetadata(events);
  const enhancedPrompt = [
    `${prompt}\n\n${systemInstructionTail(toolOutputScratchPad)}`,
    ...(disableTools ? [] : [
      `If you have nothing to say, reply with exactly ${noResponseTag} and nothing else.`,
    ]),
  ].join("\n\n");

  const parsed = await callMetaWithFixHistory(
    buildMetaReq(
      enhancedPrompt,
      tools,
      allSkills ?? skills,
      timezoneIANA,
      maxOutputTokens,
      conversationContext,
      disableTools,
      thinkingLevel,
    ),
    disableStreaming,
  )(enrichedEvents);

  const responseId = generateId();

  if (didNothing(parsed.parts)) {
    const text = parsed.reasoningSummary ||
      parsed.parts.find((p) => p.type === "text")?.text;
    return [doNothingEventWithMetadata({ type: "meta", responseId }, text)];
  }

  const thoughtEvents: MetaHistoryEvent[] = parsed.reasoningSummary
    ? [(() => {
      const metadata: MetaMetadata = { type: "meta", responseId };
      const event = ownThoughtTurnWithMetadata(
        parsed.reasoningSummary,
        metadata,
      );
      storeMetaMetadata(event.id, metadata);
      return event;
    })()]
    : [];

  const firstReplayableIndex = parsed.parts.findIndex(
    (p) => !isThoughtOnlyTextPart(p),
  );

  return [
    ...thoughtEvents,
    ...parsed.parts.map(
      metaPartToHistoryEvent(
        responseId,
        parsed.reasoningItems,
        firstReplayableIndex === -1 ? 0 : firstReplayableIndex,
      ),
    ),
  ];
};
