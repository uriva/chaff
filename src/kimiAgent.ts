import { conditionalRetry, empty, map, sum } from "gamla";
import type { OpenAI } from "openai";
import type {
  ChatCompletionMessageParam,
  ChatCompletionTool,
} from "openai/resources/index.mjs";
import type { ZodType } from "zod/v4";
import { zodToGeminiParameters } from "./gemini.ts";
import { isCompactedSummaryText } from "./compaction.ts";
import {
  accessMetadataStore,
  type AgentSpec,
  createSkillTools,
  doNothingEventWithMetadata,
  estimateTokens,
  formatExternalEvent,
  formatSystemNotification,
  generateId,
  getStreamChunk,
  getStreamThinkingChunk,
  type HistoryEventWithMetadata,
  type MediaAttachment,
  type MessageId,
  noResponseTag,
  ownThoughtTurnWithMetadata,
  ownUtteranceTurnWithMetadata,
  systemInstructionTail,
  systemNotificationRegex,
  type Tool,
  toolUseTurnWithMetadata,
} from "./agent.ts";
import { internalThoughtRegex } from "./jsonThought.ts";
import {
  appendInternalSentTimestamp,
  emptyToolOutputPlaceholder,
  stripInternalSentTimestampSuffix,
} from "./internalMessageMetadata.ts";
import { isRetryableError, normalizeError } from "./utils.ts";
import {
  accessKimiChatCompletion,
  injectKimiToken,
  kimiClient,
  kimiModelVersion,
} from "./kimiJson.ts";

export { injectKimiToken };

import {
  defaultMaxMediaBytes,
  safeFetchAttachmentBase64,
  supportedMediaMimeTypes,
} from "./safeMediaFetch.ts";

const kimiSupportedMimeTypes: ReadonlySet<string> = new Set(
  [...supportedMediaMimeTypes].filter((mime) =>
    mime.startsWith("image/") || mime.startsWith("audio/")
  ),
);

const fetchFileAttachment = async (
  attachment: MediaAttachment,
): Promise<{ base64: string; mimeType: string } | null> => {
  const result = await safeFetchAttachmentBase64(attachment, {
    maxBytes: defaultMaxMediaBytes,
    allowTextLike: false,
    allowedMimeTypes: kimiSupportedMimeTypes,
  });
  return result.kind === "ok"
    ? { base64: result.base64, mimeType: result.mimeType }
    : null;
};

const isTokenLimitExceeded = (error: Error) =>
  "status" in error && (error as { status: number }).status === 400 &&
  error.message.includes("token count exceeds");

const dropOldestHalf = <T extends { type: string }>(events: T[]): T[] => {
  if (events.length <= 2) return events;
  const half = Math.floor(events.length / 2);
  return events.slice(half);
};

type KimiMetadata = {
  type: "kimi";
  responseId: string;
  reasoningContent?: string | null;
};

type KimiHistoryEvent = HistoryEventWithMetadata<KimiMetadata>;

type KimiOutputPart =
  | { type: "text"; text: string; reasoningContent?: string }
  | {
    type: "function_call";
    name: string;
    arguments: Record<string, unknown>;
    id?: string;
    reasoningContent?: string;
  };

type KimiRequestParams = {
  model: string;
  messages: ChatCompletionMessageParam[];
  tools?: ChatCompletionTool[];
  tool_choice?: "none";
  max_tokens?: number;
  temperature?: number;
  stream: boolean;
};

export const attachmentsToContentParts = async (
  attachments?: MediaAttachment[],
): Promise<OpenAI.Chat.Completions.ChatCompletionContentPart[] | undefined> => {
  if (!attachments || empty(attachments)) return undefined;

  const parts: OpenAI.Chat.Completions.ChatCompletionContentPart[] = [];

  for (const att of attachments) {
    if (att.kind === "inline") {
      if (att.mimeType.startsWith("image/")) {
        parts.push({
          type: "image_url",
          image_url: { url: `data:${att.mimeType};base64,${att.dataBase64}` },
        });
      } else if (att.mimeType.startsWith("audio/")) {
        // Send audio as base64 data URL for multimodal models
        parts.push({
          type: "text",
          text: `data:${att.mimeType};base64,${att.dataBase64}`,
        });
      } else {
        parts.push({
          type: "text",
          text: `[Attachment: ${att.caption || att.mimeType}]`,
        });
      }
    } else if (att.kind === "file" && att.fileUri) {
      const shouldFetch = att.mimeType.startsWith("image/") ||
        att.mimeType.startsWith("audio/");
      const fetched = shouldFetch ? await fetchFileAttachment(att) : null;
      if (fetched) {
        if (fetched.mimeType.startsWith("image/")) {
          parts.push({
            type: "image_url",
            image_url: {
              url: `data:${fetched.mimeType};base64,${fetched.base64}`,
            },
          });
        } else if (fetched.mimeType.startsWith("audio/")) {
          parts.push({
            type: "text",
            text: `data:${fetched.mimeType};base64,${fetched.base64}`,
          });
        } else {
          parts.push({
            type: "text",
            text: `[Attachment: ${att.caption || fetched.mimeType}]`,
          });
        }
      } else {
        parts.push({
          type: "text",
          text: `[File: ${att.caption || att.fileUri}]`,
        });
      }
    }
  }

  return parts;
};

const defaultReasoningPlaceholder = "[No reasoning content available]";

const metadataResponseId = (metadata: unknown): string | undefined =>
  typeof metadata === "object" &&
    metadata !== null &&
    "responseId" in metadata &&
    typeof (metadata as { responseId?: unknown }).responseId === "string"
    ? (metadata as { responseId: string }).responseId
    : undefined;

const metadataReasoningContent = (metadata: unknown): string | undefined =>
  typeof metadata === "object" &&
    metadata !== null &&
    "reasoningContent" in metadata &&
    typeof (metadata as { reasoningContent?: unknown }).reasoningContent ===
      "string"
    ? (metadata as { reasoningContent: string }).reasoningContent
    : undefined;

const buildThoughtTextByResponseId = (
  events: KimiHistoryEvent[],
): Map<string, string> =>
  events.reduce((acc, e) => {
    if (e.type !== "own_thought" || !e.modelMetadata) return acc;
    const responseId = metadataResponseId(e.modelMetadata);
    const trimmed = e.text.trim();
    if (!responseId || !trimmed) return acc;
    const existing = acc.get(responseId);
    acc.set(responseId, existing ? `${existing}\n${trimmed}` : trimmed);
    return acc;
  }, new Map<string, string>());

type TaggedMessage = {
  msg: ChatCompletionMessageParam;
  responseId?: string;
};

type AssistantToolCallMessage =
  & OpenAI.Chat.Completions.ChatCompletionAssistantMessageParam
  & { reasoning_content?: string };

const isAssistantToolCallMessage = (
  msg: ChatCompletionMessageParam,
): msg is AssistantToolCallMessage =>
  msg.role === "assistant" && Array.isArray(msg.tool_calls) &&
  msg.tool_calls.length > 0;

const canCoalesceToolCallMessages = (
  prev: TaggedMessage,
  next: TaggedMessage,
): boolean =>
  isAssistantToolCallMessage(prev.msg) &&
  isAssistantToolCallMessage(next.msg) &&
  Boolean(prev.responseId) &&
  prev.responseId === next.responseId;

const mergeReasoningContent = (
  a: string | undefined,
  b: string | undefined,
): string => {
  if (a && a !== defaultReasoningPlaceholder) return a;
  if (b && b !== defaultReasoningPlaceholder) return b;
  return defaultReasoningPlaceholder;
};

const coalesceParallelToolCallMessages = (
  items: TaggedMessage[],
): ChatCompletionMessageParam[] =>
  items
    .reduce<TaggedMessage[]>((acc, item) => {
      const prev = acc.at(-1);
      if (prev && canCoalesceToolCallMessages(prev, item)) {
        const prevMsg = prev.msg as AssistantToolCallMessage;
        const nextMsg = item.msg as AssistantToolCallMessage;
        const merged: AssistantToolCallMessage = {
          ...prevMsg,
          tool_calls: [
            ...(prevMsg.tool_calls ?? []),
            ...(nextMsg.tool_calls ?? []),
          ],
          reasoning_content: mergeReasoningContent(
            prevMsg.reasoning_content,
            nextMsg.reasoning_content,
          ),
        };
        return [...acc.slice(0, -1), { ...prev, msg: merged }];
      }
      return [...acc, item];
    }, [])
    .map(({ msg }) => msg);

const deduplicateToolsByName = (tools: Tool<ZodType>[]): Tool<ZodType>[] => {
  const seen = new Set<string>();
  return tools.filter((t) => {
    if (seen.has(t.name)) return false;
    seen.add(t.name);
    return true;
  });
};

const historyEventToMessage = (
  eventById: (id: string) => KimiHistoryEvent | undefined,
  thoughtTextByResponseId: Map<string, string>,
  timezoneIANA: string,
) =>
async (e: KimiHistoryEvent): Promise<TaggedMessage[]> => {
  const getRefText = (onMessage: MessageId): string => {
    const msg = eventById(onMessage);
    return typeof msg === "object" && "text" in msg &&
        typeof msg.text === "string"
      ? msg.text
      : "";
  };

  const stampText = (text: string) =>
    appendInternalSentTimestamp(text, e.timestamp, timezoneIANA);

  if (
    e.type === "participant_utterance" || e.type === "participant_edit_message"
  ) {
    const text = e.type === "participant_edit_message"
      ? `${e.name} edited message "${
        getRefText(e.onMessage).slice(0, 100)
      }" to: ${e.text}`
      : e.text
      ? `${e.name}: ${e.text}`
      : "";

    const contentParts = await attachmentsToContentParts(e.attachments);

    if (contentParts && contentParts.length > 0) {
      const textPart: OpenAI.Chat.Completions.ChatCompletionContentPart = {
        type: "text",
        text: stampText(text) || "<message with attachments>",
      };
      return [{ msg: { role: "user", content: [textPart, ...contentParts] } }];
    }

    return [{ msg: { role: "user", content: stampText(text) } }];
  }

  if (e.type === "own_utterance" || e.type === "own_edit_message") {
    const text = e.type === "own_edit_message"
      ? `You edited message "${
        getRefText(e.onMessage).slice(0, 100)
      }" to: ${e.text}`
      : e.text;

    // For assistant messages with attachments, include as text descriptions
    // (Kimi/OpenAI doesn't support images in assistant content parts)
    const contentParts = await attachmentsToContentParts(e.attachments);
    const attachmentDescriptions = contentParts
      ? contentParts
        .filter((
          p,
        ): p is OpenAI.Chat.Completions.ChatCompletionContentPartText =>
          p.type === "text"
        )
        .map((p) => p.text)
        .join("\n")
      : "";

    const fullContent = attachmentDescriptions
      ? `${text || ""}\n${attachmentDescriptions}`.trim()
      : (text || "");

    return [{ msg: { role: "assistant", content: fullContent || " " } }];
  }

  if (e.type === "tool_call") {
    const responseId = metadataResponseId(e.modelMetadata);
    const reasoning = metadataReasoningContent(e.modelMetadata) ||
      (responseId ? thoughtTextByResponseId.get(responseId) : undefined) ||
      defaultReasoningPlaceholder;
    return [{
      responseId,
      msg: {
        role: "assistant",
        content: null,
        tool_calls: [{
          id: e.id,
          type: "function",
          function: {
            name: e.name,
            arguments: JSON.stringify(e.parameters ?? {}),
          },
        }],
        // Kimi-specific: reasoning_content is required for tool call messages in thinking mode.
        reasoning_content: reasoning,
      } as ChatCompletionMessageParam,
    }];
  }

  if (e.type === "tool_result") {
    return [{
      msg: {
        role: "tool",
        tool_call_id: e.toolCallId || e.id,
        content: stampText(
          e.result.trim() ? e.result : emptyToolOutputPlaceholder,
        ),
      },
    }];
  }

  if (e.type === "own_thought") {
    if (e.modelMetadata) return [];
    const contentParts = await attachmentsToContentParts(e.attachments);
    const textPart: OpenAI.Chat.Completions.ChatCompletionContentPart = {
      type: "text",
      text: isCompactedSummaryText(e.text)
        ? e.text
        : formatSystemNotification(e.text),
    };
    return [{
      msg: {
        role: "user",
        content: contentParts && contentParts.length > 0
          ? [textPart, ...contentParts]
          : [textPart],
      },
    }];
  }

  if (e.type === "external_event") {
    const contentParts = await attachmentsToContentParts(e.attachments);
    const textPart: OpenAI.Chat.Completions.ChatCompletionContentPart = {
      type: "text",
      text: stampText(formatExternalEvent(e.text)),
    };
    return [{
      msg: {
        role: "user",
        content: contentParts && contentParts.length > 0
          ? [textPart, ...contentParts]
          : [textPart],
      },
    }];
  }

  if (e.type === "own_reaction") {
    return [{
      msg: {
        role: "assistant",
        content: `You reacted ${e.reaction}`,
      },
    }];
  }

  if (e.type === "participant_reaction") {
    return [{
      msg: {
        role: "user",
        content: `${e.name} reacted ${e.reaction}`,
      },
    }];
  }

  if (e.type === "do_nothing") {
    return [{
      msg: {
        role: "assistant",
        content: "",
      },
    }];
  }

  throw new Error(
    `Unknown history event type: ${JSON.stringify(e, null, 2)}`,
  );
};

const actionToTool = (
  { name, description, parameters }: Tool<ZodType>,
): ChatCompletionTool => {
  const schema = zodToGeminiParameters(parameters);
  return {
    type: "function",
    function: {
      name,
      description,
      parameters: schema as unknown as Record<string, unknown>,
    },
  };
};

type BuildReqFn = (events: KimiHistoryEvent[]) => Promise<KimiRequestParams>;

const buildReq = (
  prompt: string,
  tools: Tool<ZodType>[],
  skills: AgentSpec["skills"],
  timezoneIANA: string,
  maxOutputTokens: number | undefined,
  conversationContext?: string,
  disableTools?: boolean,
): BuildReqFn =>
async (events: KimiHistoryEvent[]): Promise<KimiRequestParams> => {
  const eventById = (id: MessageId) => events.find((e) => e.id === id);

  // Filter out do_nothing events as they create empty assistant messages
  const filteredEvents = events.filter((e) => e.type !== "do_nothing");
  const thoughtTextByResponseId = buildThoughtTextByResponseId(filteredEvents);

  const contextMessages: TaggedMessage[] = conversationContext
    ? [{
      msg: {
        role: "user",
        content: formatSystemNotification(conversationContext),
      },
    }]
    : [];

  const taggedMessages: TaggedMessage[] = [
    { msg: { role: "system", content: prompt } },
    ...contextMessages,
    ...(await Promise.all(
      filteredEvents.map(
        historyEventToMessage(
          eventById,
          thoughtTextByResponseId,
          timezoneIANA,
        ),
      ),
    )).flat(),
  ];

  const allToolCallIds = new Set(
    taggedMessages.flatMap(({ msg }) =>
      msg.role === "assistant" && msg.tool_calls
        ? msg.tool_calls.map((tc) => tc.id)
        : []
    ),
  );

  const withoutOrphanedResults = taggedMessages.filter(({ msg }) => {
    if (msg.role !== "tool") return true;
    if (allToolCallIds.has(msg.tool_call_id)) return true;
    console.warn(
      `Warning: Filtering out orphaned Kimi tool message (tool_call_id: ${msg.tool_call_id}).`,
    );
    return false;
  });

  // Index tool messages by tool_call_id before coalescing parallel calls from the same turn
  const toolMsgByCallId = new Map<string, ChatCompletionMessageParam>();
  for (const { msg } of withoutOrphanedResults) {
    if (msg.role === "tool") toolMsgByCallId.set(msg.tool_call_id, msg);
  }

  const nonToolMessages = withoutOrphanedResults.filter(
    ({ msg }) => msg.role !== "tool",
  );
  const coalescedMessages = coalesceParallelToolCallMessages(nonToolMessages);

  // Rebuild message list ensuring each assistant's tool responses
  // immediately follow it (required by OpenAI/Kimi API).
  // Tool messages placed out of order (e.g. after consecutive tool_call
  // events) are relocated; missing ones get placeholders.
  const finalMessages: ChatCompletionMessageParam[] = [];
  for (const msg of coalescedMessages) {
    finalMessages.push(msg);
    if (msg.role === "assistant" && msg.tool_calls) {
      for (const tc of msg.tool_calls) {
        const toolMsg = toolMsgByCallId.get(tc.id);
        finalMessages.push(
          toolMsg ?? {
            role: "tool",
            tool_call_id: tc.id,
            content:
              "[Tool result pending - still processing in the background]",
          },
        );
      }
    }
  }
  const messages = finalMessages;

  const firstNonSystem = messages.find((m) => m.role !== "system");
  if (firstNonSystem && firstNonSystem.role !== "user") {
    messages.splice(1, 0, { role: "user", content: "<conversation started>" });
  }

  const allTools = deduplicateToolsByName(
    skills && skills.length > 0
      ? [...tools, ...createSkillTools(skills)]
      : tools,
  );

  const req: KimiRequestParams = {
    model: kimiModelVersion,
    messages,
    stream: false,
    ...(allTools.length > 0 ? { tools: allTools.map(actionToTool) } : {}),
    ...(disableTools && allTools.length > 0
      ? { tool_choice: "none" as const }
      : {}),
    ...(maxOutputTokens ? { max_tokens: maxOutputTokens } : {}),
  };

  return req;
};

const rawCallKimi = async ({
  req,
  disableStreaming,
}: {
  req: KimiRequestParams;
  disableStreaming?: boolean;
}): Promise<KimiOutputPart[]> => {
  const handleStreamChunk = getStreamChunk();
  const handleStreamThinkingChunk = getStreamThinkingChunk();

  if (disableStreaming) {
    const response = await accessKimiChatCompletion({
      ...req,
      stream: false,
    });

    const choice = response.choices[0];
    if (!choice) return [];

    const reasoning = (choice.message as unknown as Record<string, unknown>)
      .reasoning_content as
        | string
        | undefined;

    if (reasoning) {
      await handleStreamThinkingChunk(reasoning);
    }

    if (choice.message.tool_calls && choice.message.tool_calls.length > 0) {
      return choice.message.tool_calls.map((tc, i): KimiOutputPart => ({
        type: "function_call",
        id: tc.id,
        name: tc.function.name,
        arguments: JSON.parse(tc.function.arguments || "{}"),
        ...(i === 0 && reasoning ? { reasoningContent: reasoning } : {}),
      }));
    }

    const content = choice.message.content || "";
    if (content) {
      await handleStreamChunk(content);
    }

    return [{
      type: "text",
      text: content,
      ...(reasoning ? { reasoningContent: reasoning } : {}),
    }];
  }

  // Streaming mode
  const stream = await kimiClient().chat.completions.create({
    ...req,
    stream: true,
  });

  const accumulatedContent: string[] = [];
  const accumulatedReasoning: string[] = [];
  const toolCalls = new Map<
    string,
    { id: string; name: string; args: string }
  >();

  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta;
    if (!delta) continue;

    const deltaRecord = delta as unknown as Record<string, unknown>;
    if (typeof deltaRecord.reasoning_content === "string") {
      accumulatedReasoning.push(deltaRecord.reasoning_content);
      await handleStreamThinkingChunk(deltaRecord.reasoning_content);
    }

    if (delta.content) {
      await handleStreamChunk(delta.content);
      accumulatedContent.push(delta.content);
    }

    if (delta.tool_calls && delta.tool_calls.length > 0) {
      for (const tc of delta.tool_calls) {
        const idx = tc.index?.toString() || "0";
        const existing = toolCalls.get(idx);
        if (existing) {
          existing.args += tc.function?.arguments || "";
        } else {
          toolCalls.set(idx, {
            id: tc.id || generateId(),
            name: tc.function?.name || "",
            args: tc.function?.arguments || "",
          });
        }
      }
    }
  }

  const reasoning = accumulatedReasoning.join("") || undefined;

  if (toolCalls.size > 0) {
    const parts = Array.from(toolCalls.values());
    return parts.map((tc, i): KimiOutputPart => ({
      type: "function_call",
      id: tc.id,
      name: tc.name,
      arguments: JSON.parse(tc.args || "{}"),
      ...(i === 0 && reasoning ? { reasoningContent: reasoning } : {}),
    }));
  }

  return [{
    type: "text",
    text: accumulatedContent.join(""),
    ...(reasoning ? { reasoningContent: reasoning } : {}),
  }];
};

const callKimiWithRetry = conditionalRetry(isRetryableError)(
  1000,
  4,
  rawCallKimi,
);

const callKimi = async (
  req: KimiRequestParams,
  disableStreaming?: boolean,
): Promise<KimiOutputPart[]> => {
  try {
    return await callKimiWithRetry({ req, disableStreaming });
  } catch (error) {
    const err = normalizeError(error);
    if (isRetryableError(err)) {
      return rawCallKimi({ req, disableStreaming });
    }
    throw err;
  }
};

const callKimiWithFixHistory = (
  eventsToRequest: BuildReqFn,
  disableStreaming?: boolean,
) =>
async (events: KimiHistoryEvent[]): Promise<KimiOutputPart[]> => {
  try {
    return await callKimi(await eventsToRequest(events), disableStreaming);
  } catch (error) {
    const err = normalizeError(error);

    if (isTokenLimitExceeded(err)) {
      const totalTokens = sum(await map(estimateTokens)(events));
      console.warn(
        `Token limit exceeded (estimated ${totalTokens} tokens, ${events.length} events). Dropping oldest half.`,
      );
      const truncated = dropOldestHalf(events);
      if (truncated.length === events.length) throw err;
      return callKimi(await eventsToRequest(truncated), disableStreaming);
    }

    throw err;
  }
};

const didNothing = (output: KimiOutputPart[]) =>
  output.length === 0 ||
  (output.length === 1 &&
    output[0].type === "text" &&
    !output[0].text.replace(/[\s\u200B\u200C\u200D\uFEFF\u200E\u200F]/g, ""));

const storeKimiMetadata = (eventId: string, metadata: KimiMetadata) =>
  accessMetadataStore().set(eventId, metadata).catch((e) => {
    console.error("Failed to store Kimi metadata:", e);
  });

const canHaveModelMetadata = (event: KimiHistoryEvent): boolean => {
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

const isModelMetadataRecord = (val: unknown): val is KimiMetadata =>
  typeof val === "object" && val !== null && "type" in val;

const enrichKimiEventsWithMetadata = async (
  events: KimiHistoryEvent[],
): Promise<KimiHistoryEvent[]> => {
  const missingIds = [
    ...new Set(events.filter(canHaveModelMetadata).map((e) => e.id)),
  ];
  if (empty(missingIds)) return events;
  const metadataList = await accessMetadataStore().mget(missingIds);
  const metadataById = new Map<string, KimiMetadata | null>(
    missingIds.map((id, i) => {
      const candidate = metadataList[i];
      return [id, isModelMetadataRecord(candidate) ? candidate : null];
    }),
  );
  return events.map((event) => {
    if ("modelMetadata" in event && event.modelMetadata) return event;
    const metadata = metadataById.get(event.id);
    return metadata ? { ...event, modelMetadata: metadata } : event;
  });
};

const kimiOutputPartToHistoryEvents =
  (responseId: string) => (p: KimiOutputPart): KimiHistoryEvent[] => {
    const metadata: KimiMetadata = {
      type: "kimi",
      responseId,
      reasoningContent: p.reasoningContent,
    };

    const events: KimiHistoryEvent[] = [];

    if (p.reasoningContent) {
      const event = ownThoughtTurnWithMetadata(p.reasoningContent, metadata);
      storeKimiMetadata(event.id, metadata);
      events.push(event);
    }

    if (p.type === "text") {
      const text = p.text || "";
      const stripped = stripInternalSentTimestampSuffix(text);

      const match = stripped.match(internalThoughtRegex);

      if (match) {
        const event = ownThoughtTurnWithMetadata(match[1], metadata);
        storeKimiMetadata(event.id, metadata);
        events.push(event);
        return events;
      }

      const notificationMatch = stripped.match(systemNotificationRegex);

      if (notificationMatch) {
        const event = ownThoughtTurnWithMetadata(
          notificationMatch[1],
          metadata,
        );
        storeKimiMetadata(event.id, metadata);
        events.push(event);
        return events;
      }

      const event = ownUtteranceTurnWithMetadata(stripped, metadata);
      storeKimiMetadata(event.id, metadata);
      events.push(event);
      return events;
    }

    if (p.type === "function_call") {
      const event = toolUseTurnWithMetadata(
        { name: p.name, args: p.arguments, id: p.id },
        metadata,
      );
      storeKimiMetadata(event.id, metadata);
      events.push(event);
      return events;
    }

    throw new Error(`Unknown Kimi output part type: ${JSON.stringify(p)}`);
  };

export const kimiAgentCaller = ({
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
}: AgentSpec) =>
async (events: KimiHistoryEvent[]): Promise<KimiHistoryEvent[]> => {
  const enrichedEvents = await enrichKimiEventsWithMetadata(events);
  const enhancedPrompt = [
    `${prompt}\n\n${systemInstructionTail(toolOutputScratchPad)}`,
    ...(disableTools ? [] : [
      `If you have nothing to say, reply with exactly ${noResponseTag} and nothing else.`,
    ]),
  ].join("\n\n");

  const kimiOutput = await callKimiWithFixHistory(
    buildReq(
      enhancedPrompt,
      tools,
      allSkills ?? skills,
      timezoneIANA,
      maxOutputTokens,
      conversationContext,
      disableTools,
    ),
    disableStreaming,
  )(enrichedEvents);

  const responseId = generateId();

  if (didNothing(kimiOutput)) {
    const text = kimiOutput.find((p) => p.reasoningContent)?.reasoningContent ||
      kimiOutput.find((p) => p.type === "text")?.text;
    return [doNothingEventWithMetadata({ type: "kimi", responseId }, text)];
  }

  return kimiOutput.flatMap(kimiOutputPartToHistoryEvents(responseId));
};
