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

export const metaModelVersion = "muse-ember-1.1";
export const metaDefaultBaseUrl = "https://api.meta.ai/v1";
export const emptyMetaCompletionMessage = "Meta returned an empty completion";

export type MetaReasoningEffort =
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh"
  | "max";

export type MetaReasoningSummary = {
  type: "summary_text";
  text: string;
};

export type MetaReasoningItem = {
  type: "reasoning";
  id?: string;
  summary: MetaReasoningSummary[];
  encrypted_content: string;
};

export type MetaInputContentPart =
  | { type: "input_text"; text: string }
  | { type: "input_image"; image_url: string }
  | { type: "input_video"; video_url: string }
  | {
    type: "input_audio";
    input_audio: { data: string; format: "mp3" | "wav" };
  }
  | {
    type: "input_file";
    filename?: string;
    file_data?: string;
    file_url?: string;
  };

export type MetaOutputTextPart = {
  type: "output_text";
  text: string;
};

export type MetaAssistantPhase = "commentary";

export type MetaInputItem =
  | {
    type: "message";
    role: "user" | "developer" | "system";
    content: MetaInputContentPart[];
  }
  | {
    type: "message";
    role: "assistant";
    phase?: MetaAssistantPhase;
    content: MetaOutputTextPart[];
  }
  | MetaReasoningItem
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

export type MetaFunctionTool = {
  type: "function";
  name: string;
  description?: string;
  parameters: Record<string, unknown>;
};

export type MetaResponseRequest = {
  model: string;
  instructions?: string;
  input: MetaInputItem[];
  store: false;
  include?: ["reasoning.encrypted_content"];
  reasoning?: {
    effort?: MetaReasoningEffort;
    summary?: "auto" | "concise" | "detailed";
  };
  prompt_cache_retention?: "in_memory" | "24h";
  tools?: MetaFunctionTool[];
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

export type MetaResponseOutputItem =
  | {
    type: "reasoning";
    id?: string;
    summary?: MetaReasoningSummary[];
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

export type MetaResponseError = {
  code?: string | null;
  message?: string;
};

export type MetaResponseUsage = {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  input_tokens_details?: { cached_tokens?: number };
  output_tokens_details?: { reasoning_tokens?: number };
};

export type MetaResponseObject = {
  id: string;
  status?: string;
  output?: MetaResponseOutputItem[];
  output_text?: string;
  error?: MetaResponseError | null;
  usage?: MetaResponseUsage;
};

export type MetaStreamEvent =
  | {
    type: "response.output_text.delta";
    delta: string;
    output_index?: number;
  }
  | { type: "response.reasoning_summary_text.delta"; delta: string }
  | {
    type: "response.output_item.added";
    output_index: number;
    item: MetaResponseOutputItem;
  }
  | {
    type: "response.function_call_arguments.delta";
    output_index: number;
    delta: string;
  }
  | {
    type: "response.output_item.done";
    output_index: number;
    item: MetaResponseOutputItem;
  }
  | { type: "response.completed"; response: MetaResponseObject }
  | { type: "response.incomplete"; response: MetaResponseObject }
  | { type: "response.failed"; response?: MetaResponseObject }
  | { type: "error"; code?: string | null; message?: string }
  | { type: string };

const metaApiKeyInjection: Injection<() => string> = context((): string => {
  throw new Error("no meta API key injected");
});

export const injectMetaToken = (token: string): Injector =>
  metaApiKeyInjection.inject(() => token);

const metaBaseUrlInjection: Injection<() => string> = context(
  (): string => metaDefaultBaseUrl,
);

export const injectMetaBaseUrl = (baseUrl: string): Injector =>
  metaBaseUrlInjection.inject(() => baseUrl);

const metaModelInjection: Injection<() => string> = context(
  (): string => metaModelVersion,
);

export const injectMetaModel = (model: string): Injector =>
  metaModelInjection.inject(() => model);

export const accessMetaModel = (): string => metaModelInjection.access();

export const hasMetaToken = (): boolean => {
  try {
    return Boolean(String(metaApiKeyInjection.access() ?? "").trim());
  } catch {
    return false;
  }
};

export const metaClient = () =>
  new OpenAI({
    apiKey: metaApiKeyInjection.access(),
    baseURL: metaBaseUrlInjection.access(),
  });

const createMetaResponse = (
  req: MetaResponseRequest,
): Promise<MetaResponseObject> =>
  metaClient().responses.create(
    // deno-lint-ignore no-explicit-any
    { ...req, stream: false } as any,
  ) as unknown as Promise<MetaResponseObject>;

const createMetaResponseStream = (
  req: MetaResponseRequest,
): Promise<AsyncIterable<MetaStreamEvent>> =>
  metaClient().responses.create(
    // deno-lint-ignore no-explicit-any
    { ...req, stream: true } as any,
  ) as unknown as Promise<AsyncIterable<MetaStreamEvent>>;

const metaResponseInjection: Injection<typeof createMetaResponse> = context(
  createMetaResponse,
);

const metaResponseStreamInjection: Injection<
  typeof createMetaResponseStream
> = context(createMetaResponseStream);

export const injectMetaResponse = (fn: typeof createMetaResponse): Injector =>
  pipe(metaResponseInjection.inject(fn), injectIsMockModel(() => true));
export const accessMetaResponse = metaResponseInjection.access;
export const injectMetaResponseStream = (
  fn: typeof createMetaResponseStream,
): Injector =>
  pipe(metaResponseStreamInjection.inject(fn), injectIsMockModel(() => true));
export const accessMetaResponseStream = metaResponseStreamInjection.access;

const supportedImageMimeTypes = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/gif",
  "image/webp",
  "image/x-icon",
]);

const normalizeMimeType = (mimeType: string): string =>
  mimeType.split(";")[0].trim().toLowerCase();

const audioFormatForMime = (mimeType: string): "mp3" | "wav" | undefined => {
  const normalized = normalizeMimeType(mimeType);
  if (normalized === "audio/mpeg" || normalized === "audio/mp3") return "mp3";
  if (normalized === "audio/wav" || normalized === "audio/x-wav") return "wav";
  return undefined;
};

const metaSupportedMediaMimeTypes: ReadonlySet<string> = new Set([
  ...supportedImageMimeTypes,
  "video/mp4",
  "audio/mpeg",
  "audio/mp3",
  "audio/wav",
  "audio/x-wav",
  "application/pdf",
]);

const fetchFileAttachmentBase64 = async (
  attachment: MediaAttachment,
): Promise<{ base64: string; mimeType: string } | null> => {
  if (attachment.kind !== "file" || !attachment.fileUri) return null;
  const normalized = normalizeMimeType(attachment.mimeType);
  const isText = isTextLikeGeminiMimeType(normalized);
  if (!metaSupportedMediaMimeTypes.has(normalized) && !isText) return null;
  const result = await safeFetchAttachmentBase64(attachment, {
    maxBytes: isText ? maxGeminiTextAttachmentBytes : defaultMaxMediaBytes,
    allowTextLike: isText,
    allowedMimeTypes: isText ? undefined : metaSupportedMediaMimeTypes,
  });
  return result.kind === "ok"
    ? { base64: result.base64, mimeType: result.mimeType }
    : null;
};

const decodeTextAttachment = (
  base64: string,
  mimeType: string,
  caption?: string,
): MetaInputContentPart => {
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

const base64AttachmentToMetaPart = (
  mimeType: string,
  base64: string,
  caption?: string,
): MetaInputContentPart => {
  const normalized = normalizeMimeType(mimeType);
  if (supportedImageMimeTypes.has(normalized)) {
    return {
      type: "input_image",
      image_url: `data:${normalized};base64,${base64}`,
    };
  }
  if (normalized === "video/mp4") {
    return {
      type: "input_video",
      video_url: `data:video/mp4;base64,${base64}`,
    };
  }
  const audioFormat = audioFormatForMime(normalized);
  if (audioFormat) {
    return {
      type: "input_audio",
      input_audio: { data: base64, format: audioFormat },
    };
  }
  if (normalized === "application/pdf") {
    return {
      type: "input_file",
      filename: caption || "document.pdf",
      file_data: `data:application/pdf;base64,${base64}`,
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

const singleAttachmentToMetaPart = async (
  att: MediaAttachment,
): Promise<MetaInputContentPart> => {
  if (att.kind === "inline") {
    return base64AttachmentToMetaPart(
      att.mimeType,
      att.dataBase64,
      att.caption,
    );
  }
  const fetched = await fetchFileAttachmentBase64(att);
  if (fetched) {
    return base64AttachmentToMetaPart(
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

export const attachmentsToMetaParts = async (
  attachments?: MediaAttachment[],
): Promise<MetaInputContentPart[]> => {
  if (!attachments || empty(attachments)) return [];
  return await Promise.all(attachments.map(singleAttachmentToMetaPart));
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

const extractResponseText = (response: MetaResponseObject): string => {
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

export const metaGenJsonFromConvo = async <T extends ZodType>(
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
  const attachmentParts = await attachmentsToMetaParts(attachments);

  const rawItems: MetaInputItem[] = nonSystemMessages.map((m) => {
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

  const input: MetaInputItem[] = empty(attachmentParts)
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
  const effort: MetaReasoningEffort =
    opts.disableThinking || opts.tier === "lite" ? "minimal" : "medium";

  const cachedCall = makeCache("metaTypedCompletion-v1")(
    (req: MetaResponseRequest) => metaResponseInjection.access(req),
  );

  const systemInstructions = systemTexts.join("\n\n").trim();

  const response = await cachedCall({
    model: accessMetaModel(),
    ...(systemInstructions ? { instructions: systemInstructions } : {}),
    input,
    store: false,
    reasoning: { effort },
    text: {
      format: {
        type: "json_schema",
        name: "structured_response",
        schema,
        strict: false,
      },
    },
    ...(opts.maxOutputTokens
      ? { max_output_tokens: Math.max(16, opts.maxOutputTokens) }
      : {}),
    stream: false,
  });

  const content = extractResponseText(response);
  if (!content) throw new Error(emptyMetaCompletionMessage);
  return validateAgainstSchema(zodType, JSON.parse(content));
};
