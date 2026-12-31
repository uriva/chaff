import Anthropic from "@anthropic-ai/sdk";
import type { ThinkingLevel } from "@google/genai";
import { context, type Injection, type Injector } from "@uri/inject";
import { conditionalRetry, empty, map, pipe, sum } from "gamla";
import type { ZodType } from "zod/v4";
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
  type HistoryEvent,
  injectIsMockModel,
  isRecord,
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
import { isCompactedSummaryText } from "./compaction.ts";
import {
  isTextLikeGeminiMimeType,
  maxGeminiTextAttachmentBytes,
  normalizeMimeType,
  zodToGeminiParameters,
} from "./gemini.ts";
import { reportTokenUsage, type TokenUsage } from "./geminiAgent.ts";
import {
  appendInternalSentTimestamp,
  emptyToolOutputPlaceholder,
  stripInternalSentTimestampSuffix,
} from "./internalMessageMetadata.ts";
import { internalThoughtRegex } from "./jsonThought.ts";
import { decodeBase64, encodeBase64 } from "./runtime.ts";
import { isRetryableError, normalizeError } from "./utils.ts";

export const anthropicOpusModelVersion = "claude-opus-5-6";
export const anthropicSonnetModelVersion = "claude-sonnet-5-6";
export const anthropicHaikuModelVersion = "claude-haiku-5-5";
export const anthropicModelVersion = anthropicSonnetModelVersion;

export type AnthropicEffort = "low" | "medium" | "high" | "xhigh" | "max";

export type AnthropicUsage = {
  input_tokens?: number;
  output_tokens?: number;
  cache_creation_input_tokens?: number | null;
  cache_read_input_tokens?: number | null;
};

export type AnthropicResponseBlock =
  | { type: "thinking"; thinking: string }
  | { type: "text"; text: string }
  | { type: "tool_use"; id: string; name: string; input: unknown }
  | { type: string };

export type AnthropicResponseObject = {
  content: AnthropicResponseBlock[];
  usage?: AnthropicUsage;
};

export type AnthropicStreamEvent =
  | {
    type: "message_start";
    message?: { usage?: AnthropicUsage };
  }
  | {
    type: "message_delta";
    usage?: AnthropicUsage;
  }
  | {
    type: "content_block_start";
    index: number;
    content_block:
      | { type: "text"; text: string }
      | { type: "tool_use"; id: string; name: string }
      | { type: string };
  }
  | {
    type: "content_block_delta";
    index: number;
    delta:
      | { type: "text_delta"; text: string }
      | { type: "thinking_delta"; thinking: string }
      | { type: "input_json_delta"; partial_json: string }
      | { type: string };
  }
  | {
    type: "content_block_stop";
    index: number;
  }
  | { type: string };

export type AnthropicRequestParams = {
  model: string;
  system: Anthropic.Messages.TextBlockParam[];
  messages: Anthropic.Messages.MessageParam[];
  tools?: Anthropic.Messages.Tool[];
  tool_choice?: { type: "none" };
  max_tokens: number;
  thinking?: { type: "adaptive" };
  output_config?: { effort: AnthropicEffort };
};

const anthropicApiKeyInjection: Injection<() => string> = context(
  (): string => {
    throw new Error("no anthropic API key injected");
  },
);

export const injectAnthropicToken = (token: string): Injector =>
  anthropicApiKeyInjection.inject(() => token);

export const hasAnthropicToken = (): boolean => {
  try {
    return Boolean(String(anthropicApiKeyInjection.access() ?? "").trim());
  } catch {
    return false;
  }
};

const anthropicModelInjection: Injection<() => string> = context(
  (): string => anthropicModelVersion,
);

export const injectAnthropicModel = (model: string): Injector =>
  anthropicModelInjection.inject(() => model);

export const accessAnthropicModel = (): string =>
  anthropicModelInjection.access();

const anthropicClient = () =>
  new Anthropic({
    apiKey: anthropicApiKeyInjection.access(),
  });

const createAnthropicResponse = (
  req: AnthropicRequestParams,
): Promise<AnthropicResponseObject> =>
  anthropicClient().messages.create({
    ...req,
    stream: false,
  } as Anthropic.Messages.MessageCreateParamsNonStreaming) as unknown as Promise<
    AnthropicResponseObject
  >;

const createAnthropicResponseStream = (
  req: AnthropicRequestParams,
): Promise<AsyncIterable<AnthropicStreamEvent>> =>
  Promise.resolve(
    anthropicClient().messages.stream(
      req as Anthropic.Messages.MessageCreateParamsStreaming,
    ) as unknown as AsyncIterable<AnthropicStreamEvent>,
  );

const anthropicResponseInjection: Injection<typeof createAnthropicResponse> =
  context(createAnthropicResponse);

const anthropicResponseStreamInjection: Injection<
  typeof createAnthropicResponseStream
> = context(createAnthropicResponseStream);

export const injectAnthropicResponse = (
  fn: typeof createAnthropicResponse,
): Injector =>
  pipe(anthropicResponseInjection.inject(fn), injectIsMockModel(() => true));

export const accessAnthropicResponse = anthropicResponseInjection.access;

export const injectAnthropicResponseStream = (
  fn: typeof createAnthropicResponseStream,
): Injector =>
  pipe(
    anthropicResponseStreamInjection.inject(fn),
    injectIsMockModel(() => true),
  );

export const accessAnthropicResponseStream =
  anthropicResponseStreamInjection.access;

export const thinkingLevelToAnthropicEffort = (
  level?: ThinkingLevel,
): AnthropicEffort | undefined => {
  if (!level) return undefined;
  const normalized = String(level).toUpperCase();
  if (normalized === "MINIMAL" || normalized === "LOW") return "low";
  if (normalized === "MEDIUM") return "medium";
  if (normalized === "HIGH") return "high";
  return undefined;
};

const fetchFileAttachment = async (
  attachment: MediaAttachment,
): Promise<string | null> => {
  if (attachment.kind !== "file" || !attachment.fileUri) return null;

  try {
    const response = await fetch(attachment.fileUri);
    if (!response.ok) {
      console.error(`Failed to fetch attachment: ${response.status}`);
      await response.body?.cancel();
      return null;
    }
    const arrayBuffer = await response.arrayBuffer();
    return encodeBase64(new Uint8Array(arrayBuffer));
  } catch (e) {
    console.error("Error fetching file attachment:", e);
    return null;
  }
};

const isTokenLimitExceeded = (error: Error) =>
  "status" in error && (error as { status: number }).status === 400 &&
  (error.message.includes("too long") ||
    error.message.includes("token") ||
    error.message.includes("max_tokens"));

const dropOldestHalf = <T extends { type: string }>(events: T[]): T[] => {
  if (events.length <= 2) return events;
  const half = Math.floor(events.length / 2);
  return events.slice(half);
};

type AnthropicMetadata = {
  type: "anthropic";
  responseId: string;
  thinkingContent?: string | null;
};

type AnthropicHistoryEvent = HistoryEvent;

type AnthropicOutputPart =
  | { type: "text"; text: string; thinkingContent?: string }
  | {
    type: "function_call";
    name: string;
    arguments: Record<string, unknown>;
    id?: string;
    thinkingContent?: string;
  };

type StreamingOutputPart =
  | { type: "text"; text: string; index: number }
  | {
    type: "function_call";
    id: string;
    name: string;
    input: string;
    index: number;
  };

type AnthropicMediaType =
  | "image/jpeg"
  | "image/png"
  | "image/gif"
  | "image/webp";

const normalizeImageMimeType = (
  mimeType: string,
): AnthropicMediaType | undefined => {
  const normalized = normalizeMimeType(mimeType);
  if (normalized === "image/jpg" || normalized === "image/jpeg") {
    return "image/jpeg";
  }
  if (
    normalized === "image/png" ||
    normalized === "image/gif" ||
    normalized === "image/webp"
  ) {
    return normalized;
  }
  return undefined;
};

const sanitizeToolId = (id: string): string =>
  id.replace(/[^a-zA-Z0-9_-]/g, "_");

const decodeTextAttachment = (
  base64: string,
  mimeType: string,
  caption?: string,
): Anthropic.Messages.TextBlockParam => {
  const bytes = decodeBase64(base64);
  const sliced = bytes.byteLength > maxGeminiTextAttachmentBytes
    ? bytes.subarray(0, maxGeminiTextAttachmentBytes)
    : bytes;
  const decoded = new TextDecoder("utf-8", { fatal: false }).decode(sliced);
  const label = caption ? `${caption} (${mimeType})` : mimeType;
  return {
    type: "text",
    text: `[Attachment: ${label}]\n${decoded}`,
  };
};

const base64AttachmentToContentBlock = (
  mimeType: string,
  base64: string,
  caption?: string,
): Anthropic.Messages.ContentBlockParam => {
  const imageMediaType = normalizeImageMimeType(mimeType);
  if (imageMediaType) {
    return {
      type: "image",
      source: {
        type: "base64",
        media_type: imageMediaType,
        data: base64,
      },
    };
  }
  const normalized = normalizeMimeType(mimeType);
  if (normalized === "application/pdf") {
    return {
      type: "document",
      source: {
        type: "base64",
        media_type: "application/pdf",
        data: base64,
      },
      ...(caption ? { title: caption } : {}),
    };
  }
  if (isTextLikeGeminiMimeType(normalized)) {
    return decodeTextAttachment(base64, normalized, caption);
  }
  return {
    type: "text",
    text: `[Attachment: ${caption || mimeType}]`,
  };
};

const singleAttachmentToContentBlock = async (
  att: MediaAttachment,
): Promise<Anthropic.Messages.ContentBlockParam> => {
  if (att.kind === "inline") {
    return base64AttachmentToContentBlock(
      att.mimeType,
      att.dataBase64,
      att.caption,
    );
  }
  const base64 = await fetchFileAttachment(att);
  if (base64) {
    return base64AttachmentToContentBlock(att.mimeType, base64, att.caption);
  }
  return {
    type: "text",
    text: `[File: ${att.caption || att.fileUri}]`,
  };
};

const attachmentsToContentBlocks = async (
  attachments?: MediaAttachment[],
): Promise<Anthropic.Messages.ContentBlockParam[] | undefined> => {
  if (!attachments || empty(attachments)) return undefined;
  return await Promise.all(attachments.map(singleAttachmentToContentBlock));
};

const isToolResultInlineBlock = (
  block: Anthropic.Messages.ContentBlockParam,
): block is
  | Anthropic.Messages.TextBlockParam
  | Anthropic.Messages.ImageBlockParam =>
  block.type === "text" || block.type === "image";

const historyEventToMessage = (
  eventById: (id: string) => AnthropicHistoryEvent | undefined,
  timezoneIANA: string,
) =>
async (
  e: AnthropicHistoryEvent,
): Promise<Anthropic.Messages.MessageParam[]> => {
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

    const contentBlocks = await attachmentsToContentBlocks(e.attachments);

    if (contentBlocks && contentBlocks.length > 0) {
      const textBlock: Anthropic.Messages.TextBlockParam = {
        type: "text",
        text: stampText(text) || "<message with attachments>",
      };
      return [{
        role: "user",
        content: [textBlock, ...contentBlocks],
      }];
    }

    return [{ role: "user", content: stampText(text) }];
  }

  if (e.type === "own_utterance" || e.type === "own_edit_message") {
    const text = e.type === "own_edit_message"
      ? `You edited message "${
        getRefText(e.onMessage).slice(0, 100)
      }" to: ${e.text}`
      : e.text;

    const contentBlocks = await attachmentsToContentBlocks(e.attachments);
    const attachmentDescriptions = contentBlocks
      ? contentBlocks
        .filter((p): p is Anthropic.Messages.TextBlockParam =>
          p.type === "text"
        )
        .map((p) => p.text)
        .join("\n")
      : "";

    const fullContent = attachmentDescriptions
      ? `${text || ""}\n${attachmentDescriptions}`.trim()
      : (text || "");

    if (!fullContent.trim()) return [];
    return [{ role: "assistant", content: fullContent }];
  }

  if (e.type === "tool_call") {
    return [{
      role: "assistant",
      content: [{
        type: "tool_use",
        id: sanitizeToolId(e.id),
        name: e.name,
        input: e.parameters as Record<string, unknown>,
      }],
    }];
  }

  if (e.type === "tool_result") {
    const text = stampText(
      e.result.trim() ? e.result : emptyToolOutputPlaceholder,
    );
    const attachmentBlocks = await attachmentsToContentBlocks(e.attachments);
    const inlineBlocks = (attachmentBlocks ?? []).filter(
      isToolResultInlineBlock,
    );
    const trailingBlocks = (attachmentBlocks ?? []).filter(
      (b) => !isToolResultInlineBlock(b),
    );
    const toolResultBlock: Anthropic.Messages.ToolResultBlockParam = {
      type: "tool_result",
      tool_use_id: sanitizeToolId(e.toolCallId || e.id),
      content: empty(inlineBlocks)
        ? text
        : [{ type: "text", text }, ...inlineBlocks],
    };
    return [{
      role: "user",
      content: empty(trailingBlocks)
        ? [toolResultBlock]
        : [toolResultBlock, ...trailingBlocks],
    }];
  }

  if (e.type === "own_thought") {
    if (e.modelMetadata) return [];
    const contentBlocks = await attachmentsToContentBlocks(e.attachments);
    const textBlock: Anthropic.Messages.TextBlockParam = {
      type: "text",
      text: isCompactedSummaryText(e.text)
        ? e.text
        : formatSystemNotification(e.text),
    };
    return [{
      role: "user",
      content: contentBlocks && contentBlocks.length > 0
        ? [textBlock, ...contentBlocks]
        : [textBlock],
    }];
  }

  if (e.type === "external_event") {
    const contentBlocks = await attachmentsToContentBlocks(e.attachments);
    const textBlock: Anthropic.Messages.TextBlockParam = {
      type: "text",
      text: stampText(formatExternalEvent(e.text)),
    };
    return [{
      role: "user",
      content: contentBlocks && contentBlocks.length > 0
        ? [textBlock, ...contentBlocks]
        : [textBlock],
    }];
  }

  if (e.type === "own_reaction") {
    return [{
      role: "assistant",
      content: `You reacted ${e.reaction}`,
    }];
  }

  if (e.type === "participant_reaction") {
    return [{
      role: "user",
      content: `${e.name} reacted ${e.reaction}`,
    }];
  }

  if (e.type === "do_nothing") {
    return [{
      role: "assistant",
      content: " ",
    }];
  }

  throw new Error(
    `Unknown history event type: ${JSON.stringify(e, null, 2)}`,
  );
};

// deno-lint-ignore no-explicit-any
const deduplicateToolsByName = (tools: Tool<any>[]): Tool<any>[] => {
  const seen = new Set<string>();
  return tools.filter((t) => {
    if (seen.has(t.name)) return false;
    seen.add(t.name);
    return true;
  });
};

const actionToTool = (
  // deno-lint-ignore no-explicit-any
  { name, description, parameters }: Tool<any>,
): Anthropic.Messages.Tool => {
  const schema = zodToGeminiParameters(parameters as ZodType);
  return {
    name,
    description,
    input_schema: schema as unknown as Anthropic.Messages.Tool.InputSchema,
  };
};

const ephemeralCacheControl = { type: "ephemeral" as const };

const withToolCacheBreakpoint = (
  tools: Anthropic.Messages.Tool[],
): Anthropic.Messages.Tool[] =>
  empty(tools)
    ? tools
    : tools.map((tool, index) =>
      index === tools.length - 1
        ? { ...tool, cache_control: ephemeralCacheControl }
        : tool
    );

type CacheableContentBlock =
  | Anthropic.Messages.TextBlockParam
  | Anthropic.Messages.ImageBlockParam
  | Anthropic.Messages.DocumentBlockParam
  | Anthropic.Messages.ToolResultBlockParam;

const canAttachCacheControl = (
  block: Anthropic.Messages.ContentBlockParam,
): block is CacheableContentBlock =>
  block.type === "text" ? block.text.length > 0 : block.type === "image" ||
    block.type === "document" ||
    block.type === "tool_result";

const attachCacheControlToBlock = (
  block: Anthropic.Messages.ContentBlockParam,
): Anthropic.Messages.ContentBlockParam =>
  canAttachCacheControl(block)
    ? { ...block, cache_control: ephemeralCacheControl }
    : block;

const withLastUserCacheBreakpoint = (
  messages: Anthropic.Messages.MessageParam[],
): Anthropic.Messages.MessageParam[] => {
  const lastUserIndex = messages.reduce(
    (found, msg, idx) => msg.role === "user" ? idx : found,
    -1,
  );
  if (lastUserIndex === -1) return messages;
  return messages.map((msg, idx) => {
    if (idx !== lastUserIndex) return msg;
    const blocks = toContentBlocks(msg.content);
    const cacheableIdx = blocks.reduce(
      (found, block, bIdx) => canAttachCacheControl(block) ? bIdx : found,
      -1,
    );
    if (cacheableIdx === -1) return msg;
    return {
      ...msg,
      content: blocks.map((block, bIdx) =>
        bIdx === cacheableIdx ? attachCacheControlToBlock(block) : block
      ),
    };
  });
};

type BuildReqFn = (
  events: AnthropicHistoryEvent[],
) => Promise<AnthropicRequestParams>;

const mergeConsecutiveSameRole = (
  messages: Anthropic.Messages.MessageParam[],
): Anthropic.Messages.MessageParam[] => {
  if (messages.length === 0) return messages;

  const merged: Anthropic.Messages.MessageParam[] = [messages[0]];

  for (let i = 1; i < messages.length; i++) {
    const prev = merged[merged.length - 1];
    const curr = messages[i];

    if (prev.role === curr.role) {
      const prevContent = typeof prev.content === "string"
        ? [{ type: "text" as const, text: prev.content }]
        : prev.content;
      const currContent = typeof curr.content === "string"
        ? [{ type: "text" as const, text: curr.content }]
        : curr.content;
      merged[merged.length - 1] = {
        role: prev.role,
        content: [...prevContent, ...currContent],
      };
    } else {
      merged.push(curr);
    }
  }

  return merged;
};

const toolUseIdsInMessage = (
  msg: Anthropic.Messages.MessageParam,
): string[] =>
  msg.role === "assistant" && Array.isArray(msg.content)
    ? msg.content
      .filter((b): b is Anthropic.Messages.ToolUseBlockParam =>
        "type" in b && b.type === "tool_use"
      )
      .map((b) => b.id)
    : [];

const toolResultIdsInMessage = (
  msg: Anthropic.Messages.MessageParam,
): Set<string> =>
  new Set(
    msg.role === "user" && Array.isArray(msg.content)
      ? msg.content
        .filter((b): b is Anthropic.Messages.ToolResultBlockParam =>
          "type" in b && b.type === "tool_result"
        )
        .map((b) => b.tool_use_id)
      : [],
  );

const toContentBlocks = (
  content: Anthropic.Messages.MessageParam["content"],
): Anthropic.Messages.ContentBlockParam[] =>
  typeof content === "string"
    ? [{ type: "text" as const, text: content }]
    : content;

const isToolResultBlock = (
  block: Anthropic.Messages.ContentBlockParam,
): block is Anthropic.Messages.ToolResultBlockParam =>
  "type" in block && block.type === "tool_result";

const orderToolResultsFirst = (
  useIds: string[],
  content: Anthropic.Messages.MessageParam["content"],
): Anthropic.Messages.ContentBlockParam[] => {
  const blocks = toContentBlocks(content);
  const toolResults = blocks.filter(isToolResultBlock);
  const prioritized = useIds.flatMap((id) =>
    toolResults.filter((block) => block.tool_use_id === id)
  );
  const prioritizedIds = new Set(prioritized.map((block) => block.tool_use_id));
  return [
    ...prioritized,
    ...blocks.filter((block) =>
      !isToolResultBlock(block) || !prioritizedIds.has(block.tool_use_id)
    ),
  ];
};

const syntheticToolResult = (
  toolUseId: string,
): Anthropic.Messages.ToolResultBlockParam => ({
  type: "tool_result" as const,
  tool_use_id: toolUseId,
  content: "[Tool result pending - still processing in the background]",
});

const allToolUseIds = (
  messages: Anthropic.Messages.MessageParam[],
): Set<string> => new Set(messages.flatMap(toolUseIdsInMessage));

const stripOrphanedToolResults = (
  messages: Anthropic.Messages.MessageParam[],
): Anthropic.Messages.MessageParam[] => {
  const validIds = allToolUseIds(messages);
  return messages.flatMap((msg) => {
    if (msg.role !== "user" || !Array.isArray(msg.content)) return [msg];
    const filtered = msg.content.filter((b) =>
      !("type" in b && b.type === "tool_result") ||
      validIds.has(b.tool_use_id)
    );
    if (empty(filtered)) return [];
    return [{ role: "user" as const, content: filtered }];
  });
};

const ensureToolResultsForToolUses = (
  messages: Anthropic.Messages.MessageParam[],
): Anthropic.Messages.MessageParam[] => {
  const cleaned = stripOrphanedToolResults(messages);
  const result: Anthropic.Messages.MessageParam[] = [];
  for (let i = 0; i < cleaned.length; i++) {
    result.push(cleaned[i]);
    const useIds = toolUseIdsInMessage(cleaned[i]);
    if (empty(useIds)) continue;
    const next = cleaned[i + 1];
    const existingIds = next ? toolResultIdsInMessage(next) : new Set();
    const missingIds = useIds.filter((id) => !existingIds.has(id));
    if (next && next.role === "user") {
      const existing = orderToolResultsFirst(useIds, next.content);
      if (empty(missingIds)) {
        cleaned[i + 1] = {
          role: "user",
          content: existing,
        };
        continue;
      }
      cleaned[i + 1] = {
        role: "user",
        content: [
          ...missingIds.map(syntheticToolResult),
          ...existing,
        ],
      };
    } else {
      if (empty(missingIds)) continue;
      result.push({
        role: "user",
        content: missingIds.map(syntheticToolResult),
      });
    }
  }
  return result;
};

export const buildAnthropicReq = (
  systemPrompt: string,
  tools: AgentSpec["tools"],
  skills: AgentSpec["skills"],
  timezoneIANA: string,
  maxOutputTokens: number | undefined,
  conversationContext?: string,
  disableTools?: boolean,
  thinkingLevel?: ThinkingLevel,
): BuildReqFn =>
async (events: AnthropicHistoryEvent[]): Promise<AnthropicRequestParams> => {
  const eventById = (id: MessageId) => events.find((e) => e.id === id);

  const filteredEvents = events.filter((e) => e.type !== "do_nothing");

  const contextMessages: Anthropic.Messages.MessageParam[] = conversationContext
    ? [{
      role: "user" as const,
      content: formatSystemNotification(conversationContext),
    }]
    : [];

  const rawMessages: Anthropic.Messages.MessageParam[] = [
    ...contextMessages,
    ...(await Promise.all(
      filteredEvents.map(historyEventToMessage(eventById, timezoneIANA)),
    )).flat(),
  ];

  const merged = mergeConsecutiveSameRole(rawMessages);
  const withToolResults = ensureToolResultsForToolUses(merged);

  const withUserFirst =
    withToolResults.length > 0 && withToolResults[0].role !== "user"
      ? [{
        role: "user" as const,
        content: "<conversation started>",
      }, ...withToolResults]
      : withToolResults;

  const nonEmpty = empty(withUserFirst)
    ? [{ role: "user" as const, content: "<conversation started>" }]
    : withUserFirst;

  const effectiveMaxTokens = maxOutputTokens ?? 16000;
  const thinkingEnabled = effectiveMaxTokens > 1024;
  const effort = thinkingLevelToAnthropicEffort(thinkingLevel);

  const messagesWithoutPrefill = thinkingEnabled &&
      nonEmpty[nonEmpty.length - 1].role === "assistant"
    ? [...nonEmpty, { role: "user" as const, content: "<continue>" }]
    : nonEmpty;

  const messages = withLastUserCacheBreakpoint(messagesWithoutPrefill);

  const allTools = deduplicateToolsByName(
    skills && skills.length > 0
      ? [...tools, ...createSkillTools(skills)]
      : tools,
  );
  const anthropicTools = withToolCacheBreakpoint(allTools.map(actionToTool));

  const systemBlocks: Anthropic.Messages.TextBlockParam[] = systemPrompt.trim()
    ? [{
      type: "text",
      text: systemPrompt,
      cache_control: ephemeralCacheControl,
    }]
    : [{ type: "text", text: "You are a helpful assistant." }];

  return {
    model: accessAnthropicModel(),
    system: systemBlocks,
    messages,
    max_tokens: effectiveMaxTokens,
    ...(thinkingEnabled
      ? {
        thinking: { type: "adaptive" as const },
        ...(effort ? { output_config: { effort } } : {}),
      }
      : {}),
    ...(anthropicTools.length > 0 ? { tools: anthropicTools } : {}),
    ...(disableTools && anthropicTools.length > 0
      ? { tool_choice: { type: "none" as const } }
      : {}),
  };
};

export const anthropicUsageToTokenUsage = (
  usage?: AnthropicUsage,
): TokenUsage => {
  if (!usage) return {};
  const hasInput = usage.input_tokens !== undefined ||
    usage.cache_creation_input_tokens !== undefined ||
    usage.cache_read_input_tokens !== undefined;
  const cached = usage.cache_read_input_tokens ?? 0;
  const cacheCreation = usage.cache_creation_input_tokens ?? 0;
  const promptTokenCount = hasInput
    ? (usage.input_tokens ?? 0) + cacheCreation + cached
    : undefined;
  const candidatesTokenCount = usage.output_tokens;
  const totalTokenCount = promptTokenCount !== undefined ||
      candidatesTokenCount !== undefined
    ? (promptTokenCount ?? 0) + (candidatesTokenCount ?? 0)
    : undefined;
  return {
    ...(promptTokenCount !== undefined ? { promptTokenCount } : {}),
    ...(usage.cache_read_input_tokens !== undefined &&
        usage.cache_read_input_tokens !== null
      ? { cachedContentTokenCount: usage.cache_read_input_tokens }
      : {}),
    ...(candidatesTokenCount !== undefined ? { candidatesTokenCount } : {}),
    ...(totalTokenCount !== undefined ? { totalTokenCount } : {}),
  };
};

const mergeAnthropicUsage = (
  base: AnthropicUsage | undefined,
  delta: AnthropicUsage | undefined,
): AnthropicUsage | undefined => {
  if (!delta) return base;
  if (!base) return delta;
  return {
    input_tokens: delta.input_tokens ?? base.input_tokens,
    output_tokens: delta.output_tokens ?? base.output_tokens,
    cache_creation_input_tokens: delta.cache_creation_input_tokens ??
      base.cache_creation_input_tokens,
    cache_read_input_tokens: delta.cache_read_input_tokens ??
      base.cache_read_input_tokens,
  };
};

const parseToolArgs = (raw: string): Record<string, unknown> => {
  if (!raw.trim()) return {};
  const parsed: unknown = JSON.parse(raw);
  return isRecord(parsed) ? parsed : {};
};

const rawCallAnthropic = async ({
  req,
  disableStreaming,
}: {
  req: AnthropicRequestParams;
  disableStreaming?: boolean;
}): Promise<AnthropicOutputPart[]> => {
  const handleStreamChunk = getStreamChunk();
  const handleStreamThinkingChunk = getStreamThinkingChunk();

  if (disableStreaming) {
    const response = await accessAnthropicResponse(req);
    await reportTokenUsage(
      anthropicUsageToTokenUsage(response.usage),
      req.model,
    );

    const parts: AnthropicOutputPart[] = [];
    let lastThinkingContent: string | undefined;

    for (const block of response.content) {
      if (block.type === "thinking" && "thinking" in block) {
        lastThinkingContent = block.thinking;
        await handleStreamThinkingChunk(block.thinking);
      } else if (block.type === "text" && "text" in block) {
        if (block.text) {
          await handleStreamChunk(block.text);
        }
        parts.push({
          type: "text",
          text: block.text,
          thinkingContent: lastThinkingContent,
        });
        lastThinkingContent = undefined;
      } else if (
        block.type === "tool_use" &&
        "id" in block &&
        "name" in block &&
        "input" in block
      ) {
        parts.push({
          type: "function_call",
          id: block.id,
          name: block.name,
          arguments: isRecord(block.input) ? block.input : {},
          thinkingContent: lastThinkingContent,
        });
        lastThinkingContent = undefined;
      }
    }

    return parts.length > 0 ? parts : [{ type: "text", text: "" }];
  }

  const stream = await accessAnthropicResponseStream(req);

  const accumulatedThinking: string[] = [];
  const parts = new Map<number, StreamingOutputPart>();
  let currentToolId: string | null = null;
  let currentToolIndex: number | null = null;
  let currentTextIndex: number | null = null;
  let streamUsage: AnthropicUsage | undefined;

  for await (const event of stream) {
    if (event.type === "message_start" && "message" in event) {
      streamUsage = mergeAnthropicUsage(streamUsage, event.message?.usage);
    } else if (event.type === "message_delta" && "usage" in event) {
      streamUsage = mergeAnthropicUsage(streamUsage, event.usage);
    } else if (
      event.type === "content_block_start" && "content_block" in event
    ) {
      const block = event.content_block;
      if (block.type === "text" && "text" in block) {
        currentTextIndex = event.index;
        parts.set(event.index, {
          type: "text",
          text: block.text,
          index: event.index,
        });
      }
      if (block.type === "tool_use" && "id" in block && "name" in block) {
        currentToolId = block.id;
        currentToolIndex = event.index;
        parts.set(event.index, {
          type: "function_call",
          id: block.id,
          name: block.name,
          input: "",
          index: event.index,
        });
      }
    } else if (event.type === "content_block_delta" && "delta" in event) {
      const delta = event.delta;
      if (delta.type === "text_delta" && "text" in delta) {
        await handleStreamChunk(delta.text);
        if (currentTextIndex !== null) {
          const existing = parts.get(currentTextIndex);
          if (existing?.type === "text") {
            existing.text += delta.text;
          }
        }
      } else if (delta.type === "thinking_delta" && "thinking" in delta) {
        accumulatedThinking.push(delta.thinking);
        await handleStreamThinkingChunk(delta.thinking);
      } else if (
        delta.type === "input_json_delta" &&
        "partial_json" in delta &&
        currentToolId
      ) {
        const existing = currentToolIndex !== null
          ? parts.get(currentToolIndex)
          : undefined;
        if (
          existing?.type === "function_call" && existing.id === currentToolId
        ) {
          existing.input += delta.partial_json;
        }
      }
    } else if (event.type === "content_block_stop") {
      currentToolId = null;
      currentToolIndex = null;
      currentTextIndex = null;
    }
  }

  await reportTokenUsage(anthropicUsageToTokenUsage(streamUsage), req.model);

  const thinkingContent = accumulatedThinking.join("") || undefined;

  const output = Array.from(parts.values())
    .sort((a, b) => a.index - b.index)
    .map((part): AnthropicOutputPart =>
      part.type === "text"
        ? {
          type: "text",
          text: part.text,
          thinkingContent,
        }
        : {
          type: "function_call",
          id: part.id,
          name: part.name,
          arguments: parseToolArgs(part.input),
          thinkingContent,
        }
    )
    .filter((part) => part.type !== "text" || part.text);

  return output.length > 0 ? output : [{ type: "text", text: "" }];
};

const callAnthropicWithRetry = conditionalRetry(isRetryableError)(
  1000,
  4,
  rawCallAnthropic,
);

const callAnthropic = async (
  req: AnthropicRequestParams,
  disableStreaming?: boolean,
): Promise<AnthropicOutputPart[]> => {
  try {
    return await callAnthropicWithRetry({ req, disableStreaming });
  } catch (error) {
    const err = normalizeError(error);
    if (isRetryableError(err)) {
      return rawCallAnthropic({ req, disableStreaming });
    }
    throw err;
  }
};

const callAnthropicWithFixHistory = (
  eventsToRequest: BuildReqFn,
  disableStreaming?: boolean,
) =>
async (events: AnthropicHistoryEvent[]): Promise<AnthropicOutputPart[]> => {
  try {
    return await callAnthropic(
      await eventsToRequest(events),
      disableStreaming,
    );
  } catch (error) {
    const err = normalizeError(error);

    if (isTokenLimitExceeded(err)) {
      const totalTokens = sum(await map(estimateTokens)(events));
      console.warn(
        `Token limit exceeded (estimated ${totalTokens} tokens, ${events.length} events). Dropping oldest half.`,
      );
      const truncated = dropOldestHalf(events);
      if (truncated.length === events.length) throw err;
      return callAnthropic(
        await eventsToRequest(truncated),
        disableStreaming,
      );
    }

    throw err;
  }
};

const didNothing = (output: AnthropicOutputPart[]) =>
  output.length === 0 ||
  (output.length === 1 &&
    output[0].type === "text" &&
    !output[0].text.replace(/[\s\u200B\u200C\u200D\uFEFF\u200E\u200F]/g, ""));

const storeAnthropicMetadata = (eventId: string, metadata: AnthropicMetadata) =>
  accessMetadataStore().set(eventId, metadata).catch((e) => {
    console.error("Failed to store Anthropic metadata:", e);
  });

const anthropicOutputPartToHistoryEvents =
  (responseId: string) => (p: AnthropicOutputPart): AnthropicHistoryEvent[] => {
    const metadata: AnthropicMetadata = {
      type: "anthropic",
      responseId,
      thinkingContent: p.thinkingContent,
    };

    const events: AnthropicHistoryEvent[] = [];

    if (p.thinkingContent) {
      const event = ownThoughtTurnWithMetadata(p.thinkingContent, metadata);
      storeAnthropicMetadata(event.id, metadata);
      events.push(event);
    }

    if (p.type === "text") {
      const text = p.text || "";
      const stripped = stripInternalSentTimestampSuffix(text);

      const match = stripped.match(internalThoughtRegex);

      if (match) {
        const event = ownThoughtTurnWithMetadata(match[1], metadata);
        storeAnthropicMetadata(event.id, metadata);
        events.push(event);
        return events;
      }

      const notificationMatch = stripped.match(systemNotificationRegex);

      if (notificationMatch) {
        const event = ownThoughtTurnWithMetadata(
          notificationMatch[1],
          metadata,
        );
        storeAnthropicMetadata(event.id, metadata);
        events.push(event);
        return events;
      }

      const event = ownUtteranceTurnWithMetadata(stripped, metadata);
      storeAnthropicMetadata(event.id, metadata);
      events.push(event);
      return events;
    }

    if (p.type === "function_call") {
      const event = toolUseTurnWithMetadata(
        { name: p.name, args: p.arguments, id: p.id },
        metadata,
      );
      storeAnthropicMetadata(event.id, metadata);
      events.push(event);
      return events;
    }

    throw new Error(
      `Unknown Anthropic output part type: ${JSON.stringify(p)}`,
    );
  };

type AgentSpecWithThinking = AgentSpec & {
  thinkingLevel?: ThinkingLevel;
};

export const anthropicAgentCaller = ({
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
async (events: AnthropicHistoryEvent[]): Promise<AnthropicHistoryEvent[]> => {
  const enhancedPrompt = [
    `${prompt}\n\n${systemInstructionTail(toolOutputScratchPad)}`,
    ...(disableTools ? [] : [
      `If you have nothing to say, reply with exactly ${noResponseTag} and nothing else.`,
    ]),
  ].join("\n\n");

  const anthropicOutput = await callAnthropicWithFixHistory(
    buildAnthropicReq(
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
  )(events);

  const responseId = generateId();

  if (didNothing(anthropicOutput)) {
    const text = anthropicOutput.find((p) => p.type === "text")?.text;
    return [
      doNothingEventWithMetadata({ type: "anthropic", responseId }, text),
    ];
  }

  return anthropicOutput.flatMap(
    anthropicOutputPartToHistoryEvents(responseId),
  );
};
