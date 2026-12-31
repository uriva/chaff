import { context, type Injection, type Injector } from "@uri/inject";
import { empty, pipe } from "gamla";
import { OpenAI } from "openai";
import type { ChatCompletionMessageParam } from "openai/resources/index.mjs";
import { z, type ZodType } from "zod/v4";
import { injectIsMockModel, type MediaAttachment } from "./agent.ts";
import { makeCache } from "./cacher.ts";
import {
  isTextLikeGeminiMimeType,
  maxGeminiTextAttachmentBytes,
} from "./gemini.ts";
import { decodeBase64 } from "./runtime.ts";
import {
  defaultMaxMediaBytes,
  safeFetchAttachmentBase64,
} from "./safeMediaFetch.ts";
import { type ModelOpts, validateAgainstSchema } from "./utils.ts";

export const deepseekModelVersion = "deepseek-flash";
export const deepseekDefaultBaseUrl = "https://api.deepseek.com";
export const emptyDeepSeekCompletionMessage =
  "DeepSeek returned an empty completion";

export type DeepSeekReasoningEffort =
  | "none"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "max";

export type DeepSeekReasoningTextPart = {
  type: "reasoning_text";
  text: string;
};

export type DeepSeekReasoningSummary = {
  type: "summary_text";
  text: string;
};

export type DeepSeekReasoningItem = {
  type: "reasoning";
  id?: string;
  content?: DeepSeekReasoningTextPart[];
  summary?: DeepSeekReasoningSummary[];
  encrypted_content?: string | null;
};

export type DeepSeekInputContentPart =
  | { type: "input_text"; text: string }
  | { type: "input_image"; image_url: string };

export type DeepSeekOutputTextPart = {
  type: "output_text";
  text: string;
};

export type DeepSeekAssistantPhase = "commentary";

export type DeepSeekInputItem =
  | {
    type: "message";
    role: "user" | "developer" | "system";
    content: DeepSeekInputContentPart[];
  }
  | {
    type: "message";
    role: "assistant";
    phase?: DeepSeekAssistantPhase;
    content: DeepSeekOutputTextPart[];
  }
  | DeepSeekReasoningItem
  | {
    type: "function_call";
    call_id: string;
    name: string;
    arguments: string;
  }
  | {
    type: "function_call_output";
    call_id: string;
    output: string;
  };

export type DeepSeekFunctionTool = {
  type: "function";
  name: string;
  description?: string;
  parameters: Record<string, unknown>;
};

export type DeepSeekResponseRequest = {
  model: string;
  instructions?: string;
  input: DeepSeekInputItem[];
  store: false;
  reasoning?: {
    effort?: DeepSeekReasoningEffort;
  };
  tools?: DeepSeekFunctionTool[];
  max_output_tokens?: number;
  text?: {
    format: {
      type: "json_schema";
      name: string;
      schema: Record<string, unknown>;
      strict?: boolean;
    };
  };
  stream: boolean;
};

export type DeepSeekResponseOutputItem =
  | {
    type: "reasoning";
    id?: string;
    content?: DeepSeekReasoningTextPart[];
    summary?: DeepSeekReasoningSummary[];
    encrypted_content?: string | null;
  }
  | {
    type: "message";
    id?: string;
    role: "assistant";
    phase?: string;
    content?: { type: string; text?: string }[];
  }
  | {
    type: "function_call";
    id?: string;
    call_id: string;
    name: string;
    arguments: string;
  };

export type DeepSeekResponseError = {
  code?: string | null;
  message?: string;
};

export type DeepSeekResponseUsage = {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  input_tokens_details?: { cached_tokens?: number };
  output_tokens_details?: { reasoning_tokens?: number };
};

export type DeepSeekResponseObject = {
  id: string;
  status?: string;
  output?: DeepSeekResponseOutputItem[];
  output_text?: string;
  error?: DeepSeekResponseError | null;
  usage?: DeepSeekResponseUsage;
};

export type DeepSeekStreamEvent =
  | {
    type: "response.output_text.delta";
    delta: string;
    output_index?: number;
  }
  | { type: "response.reasoning_text.delta"; delta: string }
  | { type: "response.reasoning_summary_text.delta"; delta: string }
  | {
    type: "response.output_item.added";
    output_index: number;
    item: DeepSeekResponseOutputItem;
  }
  | {
    type: "response.function_call_arguments.delta";
    output_index: number;
    delta: string;
  }
  | {
    type: "response.output_item.done";
    output_index: number;
    item: DeepSeekResponseOutputItem;
  }
  | { type: "response.completed"; response: DeepSeekResponseObject }
  | { type: "response.incomplete"; response: DeepSeekResponseObject }
  | { type: "response.failed"; response?: DeepSeekResponseObject }
  | { type: "error"; code?: string | null; message?: string }
  | { type: string };

const deepseekApiKeyInjection: Injection<() => string> = context((): string => {
  throw new Error("no DeepSeek API key injected");
});

export const injectDeepSeekToken = (token: string): Injector =>
  deepseekApiKeyInjection.inject(() => token);

const deepseekBaseUrlInjection: Injection<() => string> = context(
  (): string => deepseekDefaultBaseUrl,
);

export const injectDeepSeekBaseUrl = (baseUrl: string): Injector =>
  deepseekBaseUrlInjection.inject(() => baseUrl);

const deepseekModelInjection: Injection<() => string> = context(
  (): string => deepseekModelVersion,
);

export const injectDeepSeekModel = (model: string): Injector =>
  deepseekModelInjection.inject(() => model);

export const accessDeepSeekModel = (): string =>
  deepseekModelInjection.access();

export const hasDeepSeekToken = (): boolean => {
  try {
    return Boolean(String(deepseekApiKeyInjection.access() ?? "").trim());
  } catch {
    return false;
  }
};

export const deepseekClient = () =>
  new OpenAI({
    apiKey: deepseekApiKeyInjection.access(),
    baseURL: deepseekBaseUrlInjection.access(),
  });

const createDeepSeekResponse = (
  req: DeepSeekResponseRequest,
): Promise<DeepSeekResponseObject> =>
  deepseekClient().responses.create(
    // deno-lint-ignore no-explicit-any
    { ...req, stream: false } as any,
  ) as unknown as Promise<DeepSeekResponseObject>;

const createDeepSeekResponseStream = (
  req: DeepSeekResponseRequest,
): Promise<AsyncIterable<DeepSeekStreamEvent>> =>
  deepseekClient().responses.create(
    // deno-lint-ignore no-explicit-any
    { ...req, stream: true } as any,
  ) as unknown as Promise<AsyncIterable<DeepSeekStreamEvent>>;

const deepseekResponseInjection: Injection<typeof createDeepSeekResponse> =
  context(createDeepSeekResponse);

const deepseekResponseStreamInjection: Injection<
  typeof createDeepSeekResponseStream
> = context(createDeepSeekResponseStream);

export const injectDeepSeekResponse = (
  fn: typeof createDeepSeekResponse,
): Injector =>
  pipe(deepseekResponseInjection.inject(fn), injectIsMockModel(() => true));

export const accessDeepSeekResponse = deepseekResponseInjection.access;

export const injectDeepSeekResponseStream = (
  fn: typeof createDeepSeekResponseStream,
): Injector =>
  pipe(
    deepseekResponseStreamInjection.inject(fn),
    injectIsMockModel(() => true),
  );

export const accessDeepSeekResponseStream =
  deepseekResponseStreamInjection.access;

const supportedImageMimeTypes = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/gif",
  "image/webp",
]);

const normalizeMimeType = (mimeType: string): string =>
  mimeType.split(";")[0].trim().toLowerCase();

const fetchFileAttachmentBase64 = async (
  attachment: MediaAttachment,
): Promise<{ base64: string; mimeType: string } | null> => {
  if (attachment.kind !== "file" || !attachment.fileUri) return null;
  const normalized = normalizeMimeType(attachment.mimeType);
  const isText = isTextLikeGeminiMimeType(normalized);
  if (!supportedImageMimeTypes.has(normalized) && !isText) return null;
  const result = await safeFetchAttachmentBase64(attachment, {
    maxBytes: isText ? maxGeminiTextAttachmentBytes : defaultMaxMediaBytes,
    allowTextLike: isText,
    allowedMimeTypes: isText ? undefined : supportedImageMimeTypes,
  });
  return result.kind === "ok"
    ? { base64: result.base64, mimeType: result.mimeType }
    : null;
};

const decodeTextAttachment = (
  base64: string,
  mimeType: string,
  caption?: string,
): DeepSeekInputContentPart => {
  const bytes = decodeBase64(base64);
  const sliced = bytes.byteLength > maxGeminiTextAttachmentBytes
    ? bytes.subarray(0, maxGeminiTextAttachmentBytes)
    : bytes;
  const decoded = new TextDecoder("utf-8", { fatal: false }).decode(sliced);
  const label = caption ? `${caption} (${mimeType})` : mimeType;
  return {
    type: "input_text",
    text: `[Attachment: ${label}]\n${decoded}`,
  };
};

const base64AttachmentToDeepSeekPart = (
  mimeType: string,
  base64: string,
  caption?: string,
): DeepSeekInputContentPart => {
  const normalized = normalizeMimeType(mimeType);
  if (supportedImageMimeTypes.has(normalized)) {
    const canonicalMime = normalized === "image/jpg"
      ? "image/jpeg"
      : normalized;
    return {
      type: "input_image",
      image_url: `data:${canonicalMime};base64,${base64}`,
    };
  }
  if (isTextLikeGeminiMimeType(normalized)) {
    return decodeTextAttachment(base64, normalized, caption);
  }
  return {
    type: "input_text",
    text: `[Attachment: ${caption || mimeType}]`,
  };
};

const singleAttachmentToDeepSeekPart = async (
  att: MediaAttachment,
): Promise<DeepSeekInputContentPart> => {
  if (att.kind === "inline") {
    return base64AttachmentToDeepSeekPart(
      att.mimeType,
      att.dataBase64,
      att.caption,
    );
  }
  const fetched = await fetchFileAttachmentBase64(att);
  if (fetched) {
    return base64AttachmentToDeepSeekPart(
      fetched.mimeType,
      fetched.base64,
      att.caption,
    );
  }
  return {
    type: "input_text",
    text: `[File: ${att.caption || att.fileUri}]`,
  };
};

export const attachmentsToDeepSeekParts = async (
  attachments?: MediaAttachment[],
): Promise<DeepSeekInputContentPart[]> => {
  if (!attachments || empty(attachments)) return [];
  return await Promise.all(attachments.map(singleAttachmentToDeepSeekPart));
};

const messageContentToText = (
  content: ChatCompletionMessageParam["content"],
): string => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .flatMap((part) =>
      "text" in part && typeof part.text === "string" ? [part.text] : []
    )
    .join("\n");
};

const extractResponseText = (response: DeepSeekResponseObject): string => {
  if (typeof response.output_text === "string" && response.output_text) {
    return response.output_text;
  }
  return (response.output ?? [])
    .flatMap((item) =>
      item.type === "message"
        ? (item.content ?? []).flatMap((c) =>
          c.type === "output_text" && typeof c.text === "string" ? [c.text] : []
        )
        : []
    )
    .join("");
};

const stripJsonSchemaMeta = (
  schema: Record<string, unknown>,
): Record<string, unknown> => {
  const { $schema: _ignored, ...rest } = schema;
  return rest;
};

export const deepseekGenJsonFromConvo = async <T extends ZodType>(
  opts: ModelOpts,
  messages: ChatCompletionMessageParam[],
  zodType: T,
  attachments?: MediaAttachment[],
): Promise<z.infer<T>> => {
  const systemTexts = messages
    .filter((m) => m.role === "system" || m.role === "developer")
    .map((m) => messageContentToText(m.content))
    .filter(Boolean);
  const nonSystemMessages = messages.filter(
    (m) => m.role !== "system" && m.role !== "developer",
  );
  const attachmentParts = await attachmentsToDeepSeekParts(attachments);

  const rawItems: DeepSeekInputItem[] = nonSystemMessages.map((m) => {
    const text = messageContentToText(m.content);
    if (m.role === "assistant") {
      return {
        type: "message" as const,
        role: "assistant" as const,
        content: [{ type: "output_text" as const, text: text || " " }],
      };
    }
    return {
      type: "message" as const,
      role: "user" as const,
      content: [{ type: "input_text" as const, text: text || " " }],
    };
  });

  const lastUserIndex = rawItems.reduce(
    (idx, item, i) => item.type === "message" && item.role === "user" ? i : idx,
    -1,
  );

  const input: DeepSeekInputItem[] = empty(attachmentParts)
    ? (empty(rawItems)
      ? [{
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: " " }],
      }]
      : rawItems)
    : lastUserIndex >= 0
    ? rawItems.map((item, i) =>
      i === lastUserIndex && item.type === "message" && item.role === "user"
        ? { ...item, content: [...item.content, ...attachmentParts] }
        : item
    )
    : [
      ...rawItems,
      { type: "message", role: "user", content: attachmentParts },
    ];

  const schema = stripJsonSchemaMeta(
    z.toJSONSchema(zodType) as Record<string, unknown>,
  );
  const effort: DeepSeekReasoningEffort = opts.disableThinking
    ? "none"
    : opts.tier === "lite"
    ? "low"
    : "high";

  const cachedCall = makeCache("deepseekTypedCompletion-v1")(
    (req: DeepSeekResponseRequest) => deepseekResponseInjection.access(req),
  );

  const systemInstructions = systemTexts.join("\n\n").trim();

  const response = await cachedCall({
    model: accessDeepSeekModel(),
    ...(systemInstructions ? { instructions: systemInstructions } : {}),
    input,
    store: false,
    reasoning: { effort },
    ...(opts.maxOutputTokens
      ? { max_output_tokens: Math.max(16, opts.maxOutputTokens) }
      : {}),
    text: {
      format: {
        type: "json_schema",
        name: "response",
        schema,
      },
    },
    stream: false,
  });

  const text = extractResponseText(response).trim();
  if (!text) {
    throw new Error(emptyDeepSeekCompletionMessage);
  }
  return validateAgainstSchema(zodType, JSON.parse(text));
};
