import type { ThinkingLevel } from "@google/genai";
import { conditionalRetry, empty, map, nonempty, sum } from "gamla";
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
  type MediaAttachment,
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
import { inspectMediaUrlToolName } from "./inspectMediaTool.ts";
import {
  appendInternalSentTimestamp,
  emptyToolOutputPlaceholder,
  stripInternalSentTimestampSuffix,
} from "./internalMessageMetadata.ts";
import { internalThoughtRegex } from "./jsonThought.ts";
import {
  accessOpenRouterAutoCostTier,
  accessOpenRouterAutoExcludedModels,
  accessOpenRouterMaxPrice,
  accessOpenRouterModel,
  accessOpenRouterResponse,
  accessOpenRouterResponseStream,
  attachmentsToOpenRouterParts,
  autoRouterPluginsForModel,
  injectOpenRouterAutoCostTier,
  injectOpenRouterAutoExcludedModels,
  injectOpenRouterBaseUrl,
  injectOpenRouterMaxPrice,
  injectOpenRouterModel,
  injectOpenRouterToken,
  type OpenRouterAssistantPhase,
  type OpenRouterFunctionTool,
  type OpenRouterInputContentPart,
  type OpenRouterInputItem,
  openrouterProviderForMaxPrice,
  type OpenRouterReasoningEffort,
  type OpenRouterReasoningItem,
  type OpenRouterResponseError,
  type OpenRouterResponseObject,
  type OpenRouterResponseOutputItem,
  type OpenRouterResponseRequest,
  type OpenRouterResponseUsage,
} from "./openrouterJson.ts";
import { isRetryableError, normalizeError } from "./utils.ts";

export {
  injectOpenRouterAutoCostTier,
  injectOpenRouterAutoExcludedModels,
  injectOpenRouterBaseUrl,
  injectOpenRouterMaxPrice,
  injectOpenRouterModel,
  injectOpenRouterToken,
};

export type OpenRouterMetadata = {
  type: "openrouter";
  responseId: string;
  resolvedModel?: string;
  reasoningItems?: OpenRouterReasoningItem[];
  phase?: OpenRouterAssistantPhase;
};

type OpenRouterHistoryEvent = HistoryEvent;

type OpenRouterOutputPart =
  | {
    type: "text";
    text: string;
    phase?: OpenRouterAssistantPhase;
  }
  | {
    type: "function_call";
    id: string;
    name: string;
    arguments: Record<string, unknown>;
  };

type ParsedOpenRouterResponse = {
  parts: OpenRouterOutputPart[];
  reasoningItems: OpenRouterReasoningItem[];
  reasoningText?: string;
  resolvedModel?: string;
};

type AgentSpecWithThinking = AgentSpec & {
  thinkingLevel?: ThinkingLevel;
};

export const maxOpenRouterImagesPerRequest = 600;
export const maxOpenRouterCallIdLength = 64;
const pendingToolOutputText =
  "[Tool result pending - still processing in the background]";
const toolMediaNoticeText = "[Media attached from tool result]";
const omittedImagePlaceholder =
  "[Earlier image omitted due to 600-image limit]";

const isTokenLimitExceeded = (error: Error): boolean => {
  const status = "status" in error
    ? (error as { status?: number }).status
    : undefined;
  const msg = error.message.toLowerCase();
  return (status === 400 || status === undefined) && (
    msg.includes("context length") ||
    msg.includes("maximum context") ||
    msg.includes("maximum input length") ||
    msg.includes("token count exceeds")
  );
};

const isMediaProcessingError = (error: Error): boolean => {
  const status = "status" in error
    ? (error as { status?: number }).status
    : undefined;
  const msg = error.message.toLowerCase();
  if (
    status === 404 &&
    (msg.includes("no jev-router pool model") ||
      msg.includes("no endpoints found"))
  ) {
    return true;
  }
  if (status !== undefined && status !== 400 && status !== 422) return false;
  return (
    msg.includes("image") ||
    msg.includes("media") ||
    msg.includes("audio") ||
    msg.includes("video") ||
    msg.includes("pdf") ||
    msg.includes("input_file") ||
    msg.includes("input_audio") ||
    msg.includes("input_video") ||
    msg.includes("multimodal") ||
    msg.includes("modality")
  ) && (
    msg.includes("invalid") ||
    msg.includes("unsupported") ||
    msg.includes("corrupt") ||
    msg.includes("decode") ||
    msg.includes("malformed") ||
    msg.includes("could not") ||
    msg.includes("failed") ||
    msg.includes("unable") ||
    msg.includes("not support") ||
    msg.includes("cannot") ||
    msg.includes("too large")
  );
};

const getCorruptedMediaText = (attachments: MediaAttachment[]): string =>
  !empty(attachments)
    ? ` <media file corrupted or unsupported: ${
      attachments.map((a) => a.caption || a.mimeType).join(", ")
    }>`
    : "";

const stripAttachmentsFromEvents = (
  events: OpenRouterHistoryEvent[],
  keepEventIndex?: number,
): OpenRouterHistoryEvent[] =>
  events.map((event, idx) => {
    if (
      idx === keepEventIndex ||
      !("attachments" in event) ||
      !event.attachments ||
      empty(event.attachments)
    ) {
      return event;
    }
    const placeholder = getCorruptedMediaText(event.attachments);
    if ("text" in event) {
      return {
        ...event,
        text: `${event.text}${placeholder}`,
        attachments: undefined,
      };
    }
    if ("result" in event) {
      return {
        ...event,
        result: `${event.result}${placeholder}`,
        attachments: undefined,
      };
    }
    return event;
  });

const dropOldestHalf = <T extends { type: string }>(events: T[]): T[] => {
  if (events.length <= 2) return events;
  return events.slice(Math.floor(events.length / 2));
};

export const thinkingLevelToOpenRouterEffort = (
  level?: ThinkingLevel,
): OpenRouterReasoningEffort | undefined => {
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

export const normalizeOpenRouterCallId = (rawId: string): string => {
  const trimmed = rawId.trim();
  if (!trimmed) return "call_0";
  if (trimmed.length <= maxOpenRouterCallIdLength) return trimmed;
  return `${trimmed.slice(0, maxOpenRouterCallIdLength - 9)}_${
    fnv1aHex(trimmed)
  }`;
};

const isRecord = (val: unknown): val is Record<string, unknown> =>
  typeof val === "object" && val !== null;

const isValidReasoningItem = (val: unknown): val is OpenRouterReasoningItem => {
  if (!isRecord(val) || val.type !== "reasoning") return false;
  const hasContent = Array.isArray(val.content) && val.content.length > 0;
  const hasSummary = Array.isArray(val.summary) && val.summary.length > 0;
  const hasEncrypted = typeof val.encrypted_content === "string" &&
    val.encrypted_content.length > 0;
  return hasContent || hasSummary || hasEncrypted;
};

const isOpenRouterMetadataRecord = (
  val: unknown,
): val is OpenRouterMetadata => isRecord(val) && val.type === "openrouter";

const metadataResponseId = (metadata: unknown): string | undefined =>
  isOpenRouterMetadataRecord(metadata) &&
    typeof metadata.responseId === "string"
    ? metadata.responseId
    : undefined;

const metadataPhase = (
  metadata: unknown,
): OpenRouterAssistantPhase | undefined =>
  isOpenRouterMetadataRecord(metadata) &&
    (metadata.phase === "commentary" || metadata.phase === "final_answer")
    ? metadata.phase
    : undefined;

const metadataReasoningItems = (
  metadata: unknown,
): OpenRouterReasoningItem[] =>
  isOpenRouterMetadataRecord(metadata) && Array.isArray(metadata.reasoningItems)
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

const actionToOpenRouterTool = (
  // deno-lint-ignore no-explicit-any
  { name, description, parameters }: Tool<any>,
): OpenRouterFunctionTool => ({
  type: "function",
  name,
  description,
  parameters: zodToGeminiParameters(parameters as ZodType) as unknown as Record<
    string,
    unknown
  >,
  strict: false,
});

type TaggedOpenRouterItem = {
  item: OpenRouterInputItem;
  responseId?: string;
  reasoningItems?: OpenRouterReasoningItem[];
  toolResultMedia?: OpenRouterInputContentPart[];
};

const isInspectMediaToolResult = (
  eventById: (id: MessageId) => OpenRouterHistoryEvent | undefined,
  event: Extract<OpenRouterHistoryEvent, { type: "tool_result" }>,
): boolean => {
  const toolCall = event.toolCallId ? eventById(event.toolCallId) : undefined;
  return toolCall?.type === "tool_call" &&
    toolCall.name === inspectMediaUrlToolName;
};

const isRenderableToolAttachment =
  (isInspectMedia: boolean) => (att: MediaAttachment): boolean =>
    att.kind === "inline" ||
    (att.kind === "file" && (isInspectMedia || Boolean(att.renderInline)));

const isExternalToolAttachment =
  (isInspectMedia: boolean) =>
  (att: MediaAttachment): att is Extract<MediaAttachment, { kind: "file" }> =>
    att.kind === "file" && !isRenderableToolAttachment(isInspectMedia)(att);

const toolResultExternalMediaText = (
  isInspectMedia: boolean,
  attachments?: MediaAttachment[],
): string => {
  const external = (attachments ?? []).filter(
    isExternalToolAttachment(isInspectMedia),
  );
  return empty(external)
    ? ""
    : `\nTool returned media URLs. If you need to inspect them visually, call ${inspectMediaUrlToolName}:\n${
      external.map((att) => `- ${att.caption ?? att.mimeType}: ${att.fileUri}`)
        .join("\n")
    }`;
};

const historyEventToItems = (
  eventById: (id: string) => OpenRouterHistoryEvent | undefined,
  timezoneIANA: string,
) =>
async (e: OpenRouterHistoryEvent): Promise<TaggedOpenRouterItem[]> => {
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
    const mediaParts = await attachmentsToOpenRouterParts(
      sanitizeUntrustedAttachments(e.attachments),
    );
    const content: OpenRouterInputContentPart[] = [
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
    const attachmentDescriptions =
      (await attachmentsToOpenRouterParts(e.attachments))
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
        call_id: normalizeOpenRouterCallId(e.id),
        name: e.name,
        arguments: JSON.stringify(e.parameters ?? {}),
      },
    }];
  }

  if (e.type === "tool_result") {
    const isInspectMedia = isInspectMediaToolResult(eventById, e);
    const safeAttachments = sanitizeUntrustedAttachments(e.attachments);
    const renderableAttachments = (safeAttachments ?? []).filter(
      isRenderableToolAttachment(isInspectMedia),
    );
    const mediaParts = await attachmentsToOpenRouterParts(
      renderableAttachments,
    );
    const externalMediaNote = toolResultExternalMediaText(
      isInspectMedia,
      safeAttachments,
    );
    const rawOutput = `${e.result}${externalMediaNote}`;
    return [{
      item: {
        type: "function_call_output",
        call_id: normalizeOpenRouterCallId(e.toolCallId || e.id),
        output: stampText(
          rawOutput.trim() ? rawOutput : emptyToolOutputPlaceholder,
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
    const mediaParts = await attachmentsToOpenRouterParts(e.attachments);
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
    const mediaParts = await attachmentsToOpenRouterParts(e.attachments);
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

const isAssistantOutputItem = (item: OpenRouterInputItem): boolean =>
  (item.type === "message" && item.role === "assistant") ||
  item.type === "function_call";

const isUserOrInstructionMessage = (item: OpenRouterInputItem): boolean =>
  item.type === "message" && item.role !== "assistant";

const collectReasoningByResponseId = (
  items: TaggedOpenRouterItem[],
): Map<string, OpenRouterReasoningItem[]> =>
  items.reduce((acc, entry) => {
    if (!entry.responseId || !entry.reasoningItems?.length) return acc;
    if (!acc.has(entry.responseId)) {
      acc.set(entry.responseId, entry.reasoningItems);
    }
    return acc;
  }, new Map<string, OpenRouterReasoningItem[]>());

const pairFunctionCallsWithOutputs = (
  tagged: TaggedOpenRouterItem[],
): TaggedOpenRouterItem[] => {
  const validCallIds = new Set(
    tagged.flatMap(({ item }) =>
      item.type === "function_call" ? [item.call_id] : []
    ),
  );

  const outputByCallId = tagged.reduce((acc, entry) => {
    if (entry.item.type !== "function_call_output") return acc;
    if (!validCallIds.has(entry.item.call_id)) {
      console.warn(
        `Warning: Filtering out orphaned OpenRouter tool output (call_id: ${entry.item.call_id}).`,
      );
      return acc;
    }
    acc.set(entry.item.call_id, entry);
    return acc;
  }, new Map<string, TaggedOpenRouterItem>());

  const emittedOutputCallIds = new Set<string>();

  const flushCallBatch = (
    batch: Extract<OpenRouterInputItem, { type: "function_call" }>[],
  ): TaggedOpenRouterItem[] => {
    if (empty(batch)) return [];
    const outputs: TaggedOpenRouterItem[] = batch.map((call) => {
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
    const mediaMessage: TaggedOpenRouterItem[] = empty(mediaParts) ? [] : [{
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
    result: TaggedOpenRouterItem[];
    pendingCalls: Extract<OpenRouterInputItem, { type: "function_call" }>[];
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
  items: TaggedOpenRouterItem[],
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
  items: TaggedOpenRouterItem[],
): TaggedOpenRouterItem[] =>
  items.map((entry, idx) =>
    entry.item.type === "message" &&
      entry.item.role === "assistant" &&
      entry.item.phase !== "commentary" &&
      hasFunctionCallBeforeNextUser(items, idx)
      ? { ...entry, item: { ...entry.item, phase: "commentary" } }
      : entry
  );

const injectValidReasoningItems = (
  items: TaggedOpenRouterItem[],
): OpenRouterInputItem[] => {
  const reasoningByResponse = collectReasoningByResponseId(items);
  const emittedResponses = new Set<string>();
  const emittedReasoningIds = new Set<string>();

  return items.flatMap((entry): OpenRouterInputItem[] => {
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
        if (!isValidReasoningItem(r)) return false;
        if (r.id && emittedReasoningIds.has(r.id)) return false;
        if (r.id) emittedReasoningIds.add(r.id);
        return true;
      })
      .map((r): OpenRouterReasoningItem => ({
        type: "reasoning",
        ...(r.id ? { id: r.id } : {}),
        ...(r.content && !empty(r.content) ? { content: r.content } : {}),
        ...(r.encrypted_content
          ? { summary: r.summary ?? [], encrypted_content: r.encrypted_content }
          : r.summary && !empty(r.summary)
          ? { summary: r.summary }
          : {}),
      }));
    return [...reasoningItems, entry.item];
  });
};

const capOpenRouterImages = (
  items: OpenRouterInputItem[],
  maxImages = maxOpenRouterImagesPerRequest,
): OpenRouterInputItem[] => {
  const totalImages = items.reduce(
    (count, item) =>
      item.type === "message" && item.role !== "assistant"
        ? count + item.content.filter((p) => p.type === "input_image").length
        : count,
    0,
  );
  if (totalImages <= maxImages) return items;

  const toDrop = totalImages - maxImages;
  type State = { dropped: number; items: OpenRouterInputItem[] };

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
        { dropped: number; parts: OpenRouterInputContentPart[] }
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

type BuildOpenRouterReqFn = (
  events: OpenRouterHistoryEvent[],
) => Promise<OpenRouterResponseRequest>;

export const buildOpenRouterReq = (
  instructions: string,
  tools: AgentSpec["tools"],
  skills: AgentSpec["skills"],
  timezoneIANA: string,
  maxOutputTokens: number | undefined,
  conversationContext?: string,
  disableTools?: boolean,
  thinkingLevel?: ThinkingLevel,
): BuildOpenRouterReqFn =>
async (
  events: OpenRouterHistoryEvent[],
): Promise<OpenRouterResponseRequest> => {
  const eventById = (id: MessageId) => events.find((e) => e.id === id);
  const filteredEvents = events.filter((e) => e.type !== "do_nothing");

  const contextItems: TaggedOpenRouterItem[] = conversationContext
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

  const effort = thinkingLevelToOpenRouterEffort(thinkingLevel);

  const paired = pairFunctionCallsWithOutputs([...contextItems, ...converted]);
  const withCommentary = tagCommentaryBeforeFunctionCalls(paired);
  const withReasoning = injectValidReasoningItems(withCommentary);
  const cappedInput = capOpenRouterImages(withReasoning);

  const input: OpenRouterInputItem[] = empty(cappedInput)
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

  const model = accessOpenRouterModel();
  const plugins = autoRouterPluginsForModel(
    model,
    accessOpenRouterAutoCostTier(),
    accessOpenRouterAutoExcludedModels(),
  );
  const provider = openrouterProviderForMaxPrice(accessOpenRouterMaxPrice());

  return {
    model,
    instructions,
    input,
    store: false,
    ...(empty(plugins) ? {} : { plugins }),
    ...(provider ? { provider } : {}),
    ...(effort ? { reasoning: { effort } } : {}),
    ...(allTools.length > 0
      ? { tools: allTools.map(actionToOpenRouterTool) }
      : {}),
    ...(maxOutputTokens
      ? { max_output_tokens: Math.max(16, maxOutputTokens) }
      : {}),
    stream: false,
  };
};

const statusForOpenRouterErrorCode = (
  code?: string | null,
): number | undefined => {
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

const buildOpenRouterStreamError = (
  err?: OpenRouterResponseError | null,
): Error => {
  const error = new Error(
    err?.message ||
      `OpenRouter Responses stream failed (${err?.code || "unknown"})`,
  );
  const status = statusForOpenRouterErrorCode(err?.code);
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

const parseOpenRouterOutputItems = (
  items: OpenRouterResponseOutputItem[],
  fallbackReasoning?: string,
  resolvedModel?: string,
): ParsedOpenRouterResponse => {
  const reasoningItems: OpenRouterReasoningItem[] = items.flatMap((item) => {
    if (item.type !== "reasoning") return [];
    const content = (item.content ?? []).filter(
      (c) => c.type === "reasoning_text" && typeof c.text === "string",
    );
    const summary = (item.summary ?? []).filter(
      (s) => s.type === "summary_text" && typeof s.text === "string",
    );
    const hasEncrypted = typeof item.encrypted_content === "string" &&
      item.encrypted_content.length > 0;
    if (empty(content) && empty(summary) && !hasEncrypted) return [];
    return [{
      type: "reasoning" as const,
      ...(item.id ? { id: item.id } : {}),
      ...(empty(content) ? {} : { content }),
      ...(hasEncrypted
        ? { summary, encrypted_content: item.encrypted_content }
        : empty(summary)
        ? {}
        : { summary }),
    }];
  });

  const reasoningFromContent = items
    .flatMap((item) =>
      item.type === "reasoning"
        ? (item.content ?? []).map((c) => c.text).filter(Boolean)
        : []
    )
    .join("\n")
    .trim();

  const reasoningFromSummary = items
    .flatMap((item) =>
      item.type === "reasoning"
        ? (item.summary ?? []).map((s) => s.text).filter(Boolean)
        : []
    )
    .join("\n")
    .trim();

  const parts: OpenRouterOutputPart[] = items.flatMap(
    (item): OpenRouterOutputPart[] => {
      if (item.type === "message") {
        const text = (item.content ?? [])
          .flatMap((c) =>
            c.type === "output_text" && typeof c.text === "string"
              ? [c.text]
              : []
          )
          .join("");
        if (!text) return [];
        const phase: OpenRouterAssistantPhase | undefined =
          item.phase === "commentary" || item.phase === "final_answer"
            ? item.phase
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
    },
  );

  const reasoningText = reasoningFromContent || reasoningFromSummary ||
    fallbackReasoning?.trim() || undefined;

  return {
    parts,
    reasoningItems,
    reasoningText,
    ...(resolvedModel ? { resolvedModel } : {}),
  };
};

const openrouterUsageToTokenUsage = (
  usage?: OpenRouterResponseUsage,
): TokenUsage => {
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

const rawCallOpenRouter = async ({
  req,
  disableStreaming,
}: {
  req: OpenRouterResponseRequest;
  disableStreaming?: boolean;
}): Promise<ParsedOpenRouterResponse> => {
  const handleStreamChunk = getStreamChunk();
  const handleStreamThinkingChunk = getStreamThinkingChunk();

  if (disableStreaming) {
    const response = await accessOpenRouterResponse({ ...req, stream: false });
    if (response.status === "failed" || response.error) {
      throw buildOpenRouterStreamError(response.error);
    }
    await reportTokenUsage(
      openrouterUsageToTokenUsage(response.usage),
      req.model,
      response.model,
    );
    const parsed = parseOpenRouterOutputItems(
      response.output ?? [],
      undefined,
      response.model,
    );
    if (parsed.reasoningText) {
      await handleStreamThinkingChunk(parsed.reasoningText);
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

  const stream = await accessOpenRouterResponseStream({ ...req, stream: true });

  const streamedReasoning: string[] = [];
  const streamedText: string[] = [];
  const outputByIndex = new Map<number, OpenRouterResponseOutputItem>();
  const completedRef: { response?: OpenRouterResponseObject } = {};

  for await (const event of stream) {
    if (
      event.type === "response.reasoning_text.delta" ||
      event.type === "response.reasoning_summary_text.delta"
    ) {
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
        item: OpenRouterResponseOutputItem;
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
        item: OpenRouterResponseOutputItem;
      };
      outputByIndex.set(ev.output_index, ev.item);
    } else if (
      event.type === "response.completed" ||
      event.type === "response.incomplete"
    ) {
      completedRef.response = (event as { response: OpenRouterResponseObject })
        .response;
    } else if (event.type === "response.failed") {
      throw buildOpenRouterStreamError(
        (event as { response?: OpenRouterResponseObject }).response?.error,
      );
    } else if (event.type === "error") {
      const ev = event as { code?: string | null; message?: string };
      throw buildOpenRouterStreamError({ code: ev.code, message: ev.message });
    }
  }

  const fallbackReasoning = streamedReasoning.join("") || undefined;

  await reportTokenUsage(
    openrouterUsageToTokenUsage(completedRef.response?.usage),
    req.model,
    completedRef.response?.model,
  );

  if (completedRef.response) {
    return parseOpenRouterOutputItems(
      completedRef.response.output ?? [],
      fallbackReasoning,
      completedRef.response.model,
    );
  }

  const orderedItems = Array.from(outputByIndex.entries())
    .sort(([a], [b]) => a - b)
    .map(([, item]) => item);

  const parsed = parseOpenRouterOutputItems(orderedItems, fallbackReasoning);
  if (empty(parsed.parts) && streamedText.length > 0) {
    return {
      ...parsed,
      parts: [{ type: "text", text: streamedText.join("") }],
    };
  }
  return parsed;
};

const callOpenRouterWithRetry = conditionalRetry(isRetryableError)(
  1000,
  4,
  rawCallOpenRouter,
);

const callOpenRouter = async (
  req: OpenRouterResponseRequest,
  disableStreaming?: boolean,
): Promise<ParsedOpenRouterResponse> => {
  try {
    return await callOpenRouterWithRetry({ req, disableStreaming });
  } catch (error) {
    const err = normalizeError(error);
    if (isRetryableError(err)) {
      return rawCallOpenRouter({ req, disableStreaming });
    }
    throw err;
  }
};

const mediaEventIndices = (events: OpenRouterHistoryEvent[]): number[] =>
  events.flatMap((e, i) =>
    "attachments" in e && nonempty(e.attachments ?? []) ? [i] : []
  );

const callOpenRouterWithFixHistory = (
  eventsToRequest: BuildOpenRouterReqFn,
  disableStreaming?: boolean,
) =>
async (events: OpenRouterHistoryEvent[]): Promise<ParsedOpenRouterResponse> => {
  try {
    return await callOpenRouter(
      await eventsToRequest(events),
      disableStreaming,
    );
  } catch (error) {
    const err = normalizeError(error);
    const mediaIndices = mediaEventIndices(events);
    if (isMediaProcessingError(err) && nonempty(mediaIndices)) {
      if (mediaIndices.length > 1) {
        const newestIdx = mediaIndices[mediaIndices.length - 1];
        console.warn(
          "OpenRouter media error: stripping older media attachments while preserving newest media event.",
        );
        try {
          return await callOpenRouter(
            await eventsToRequest(
              stripAttachmentsFromEvents(events, newestIdx),
            ),
            disableStreaming,
          );
        } catch (retryErr) {
          const normRetryErr = normalizeError(retryErr);
          if (!isMediaProcessingError(normRetryErr)) throw normRetryErr;
        }
      }
      console.warn(
        "OpenRouter media error: stripping all media attachments and retrying.",
      );
      return await callOpenRouter(
        await eventsToRequest(stripAttachmentsFromEvents(events)),
        disableStreaming,
      );
    }
    if (isTokenLimitExceeded(err)) {
      const totalTokens = sum(await map(estimateTokens)(events));
      console.warn(
        `OpenRouter token limit exceeded (estimated ${totalTokens} tokens, ${events.length} events). Dropping oldest half.`,
      );
      const truncated = dropOldestHalf(events);
      if (truncated.length === events.length) throw err;
      return callOpenRouter(
        await eventsToRequest(truncated),
        disableStreaming,
      );
    }
    throw err;
  }
};

const didNothing = (parts: OpenRouterOutputPart[]): boolean =>
  parts.length === 0 ||
  (parts.length === 1 &&
    parts[0].type === "text" &&
    !parts[0].text.replace(/[\s\u200B\u200C\u200D\uFEFF\u200E\u200F]/g, ""));

const storeOpenRouterMetadata = (
  eventId: string,
  metadata: OpenRouterMetadata,
) =>
  accessMetadataStore().set(eventId, metadata).catch((e) => {
    console.error("Failed to store OpenRouter metadata:", e);
  });

const canHaveModelMetadata = (event: OpenRouterHistoryEvent): boolean => {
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

const enrichOpenRouterEventsWithMetadata = async (
  events: OpenRouterHistoryEvent[],
): Promise<OpenRouterHistoryEvent[]> => {
  const missingIds = [
    ...new Set(events.filter(canHaveModelMetadata).map((e) => e.id)),
  ];
  if (empty(missingIds)) return events;
  const metadataList = await accessMetadataStore().mget(missingIds);
  const metadataById = new Map<string, OpenRouterMetadata | null>(
    missingIds.map((id, i) => {
      const candidate = metadataList[i];
      return [id, isOpenRouterMetadataRecord(candidate) ? candidate : null];
    }),
  );
  return events.map((event) => {
    if ("modelMetadata" in event && event.modelMetadata) return event;
    const metadata = metadataById.get(event.id);
    return metadata ? { ...event, modelMetadata: metadata } : event;
  });
};

const isThoughtOnlyTextPart = (part: OpenRouterOutputPart): boolean => {
  if (part.type !== "text") return false;
  const stripped = stripInternalSentTimestampSuffix(part.text || "");
  return internalThoughtRegex.test(stripped) ||
    systemNotificationRegex.test(stripped);
};

const openrouterPartToHistoryEvent = (
  responseId: string,
  reasoningItems: OpenRouterReasoningItem[],
  firstReplayableIndex: number,
  resolvedModel?: string,
) =>
(part: OpenRouterOutputPart, index: number): OpenRouterHistoryEvent => {
  const baseMetadata: OpenRouterMetadata = {
    type: "openrouter",
    responseId,
    ...(resolvedModel ? { resolvedModel } : {}),
    ...(index === firstReplayableIndex && !empty(reasoningItems)
      ? { reasoningItems }
      : {}),
  };

  if (part.type === "text") {
    const stripped = stripInternalSentTimestampSuffix(part.text || "");
    const thoughtMatch = stripped.match(internalThoughtRegex);
    if (thoughtMatch) {
      const event = ownThoughtTurnWithMetadata(thoughtMatch[1], baseMetadata);
      storeOpenRouterMetadata(event.id, baseMetadata);
      return event;
    }
    const notificationMatch = stripped.match(systemNotificationRegex);
    if (notificationMatch) {
      const event = ownThoughtTurnWithMetadata(
        notificationMatch[1],
        baseMetadata,
      );
      storeOpenRouterMetadata(event.id, baseMetadata);
      return event;
    }
    const utteranceMetadata: OpenRouterMetadata = {
      ...baseMetadata,
      ...(part.phase ? { phase: part.phase } : {}),
    };
    const event = ownUtteranceTurnWithMetadata(stripped, utteranceMetadata);
    storeOpenRouterMetadata(event.id, utteranceMetadata);
    return event;
  }

  const event = toolUseTurnWithMetadata(
    { name: part.name, args: part.arguments, id: part.id },
    baseMetadata,
  );
  storeOpenRouterMetadata(event.id, baseMetadata);
  return event;
};

export const openrouterAgentCaller = ({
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
async (events: OpenRouterHistoryEvent[]): Promise<OpenRouterHistoryEvent[]> => {
  const enrichedEvents = await enrichOpenRouterEventsWithMetadata(events);
  const enhancedPrompt = [
    `${prompt}\n\n${systemInstructionTail(toolOutputScratchPad)}`,
    ...(disableTools ? [] : [
      `If you have nothing to say, reply with exactly ${noResponseTag} and nothing else.`,
    ]),
  ].join("\n\n");

  const parsed = await callOpenRouterWithFixHistory(
    buildOpenRouterReq(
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
    const text = parsed.reasoningText ||
      parsed.parts.find((p) => p.type === "text")?.text;
    return [
      doNothingEventWithMetadata(
        {
          type: "openrouter",
          responseId,
          ...(parsed.resolvedModel
            ? { resolvedModel: parsed.resolvedModel }
            : {}),
        },
        text,
      ),
    ];
  }

  const thoughtEvents: OpenRouterHistoryEvent[] = parsed.reasoningText
    ? [(() => {
      const metadata: OpenRouterMetadata = {
        type: "openrouter",
        responseId,
        ...(parsed.resolvedModel
          ? { resolvedModel: parsed.resolvedModel }
          : {}),
      };
      const event = ownThoughtTurnWithMetadata(
        parsed.reasoningText,
        metadata,
      );
      storeOpenRouterMetadata(event.id, metadata);
      return event;
    })()]
    : [];

  const firstReplayableIndex = parsed.parts.findIndex(
    (p) => !isThoughtOnlyTextPart(p),
  );

  return [
    ...thoughtEvents,
    ...parsed.parts.map(
      openrouterPartToHistoryEvent(
        responseId,
        parsed.reasoningItems,
        firstReplayableIndex,
        parsed.resolvedModel,
      ),
    ),
  ];
};
