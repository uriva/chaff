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
import { decodeBase64, encodeBase64 } from "./runtime.ts";
import { type ModelOpts, validateAgainstSchema } from "./utils.ts";

export const openrouterModelVersion = "openrouter/auto";
export const openrouterSttModelVersion = "openai/whisper-large-v3";
export const openrouterDefaultBaseUrl = "https://openrouter.ai/api/v1";
export const emptyOpenRouterCompletionMessage =
  "OpenRouter returned an empty completion";
export const maxOpenRouterMediaBytes = 20 * 1024 * 1024;

export type OpenRouterAutoCostTier = "low" | "medium" | "high";

export type OpenRouterProviderMaxPrice = {
  prompt?: number;
  completion?: number;
  image?: number;
  request?: number;
};

export type OpenRouterProviderPreferences = {
  max_price?: OpenRouterProviderMaxPrice;
};

export type OpenRouterAutoRouterPlugin = {
  id: "auto-router" | "auto-beta-router";
  cost_tier?: OpenRouterAutoCostTier;
  allowed_models?: string[];
  excluded_models?: string[];
};

export type OpenRouterReasoningEffort =
  | "none"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "max";

export type OpenRouterReasoningTextPart = {
  type: "reasoning_text";
  text: string;
};

export type OpenRouterReasoningSummary = {
  type: "summary_text";
  text: string;
};

export type OpenRouterReasoningItem = {
  type: "reasoning";
  id?: string;
  content?: OpenRouterReasoningTextPart[];
  summary?: OpenRouterReasoningSummary[];
  encrypted_content?: string | null;
};

export type OpenRouterAudioFormat = "wav" | "mp3";

export type OpenRouterSttAudioFormat =
  | "wav"
  | "mp3"
  | "ogg"
  | "webm"
  | "m4a"
  | "flac"
  | "aac";

export type OpenRouterTranscriptionRequest = {
  model: string;
  input_audio: {
    data: string;
    format: OpenRouterSttAudioFormat;
  };
};

export type OpenRouterTranscriptionResponse = {
  text?: string;
};

export type OpenRouterInputContentPart =
  | { type: "input_text"; text: string }
  | { type: "input_image"; image_url: string }
  | {
    type: "input_file";
    filename?: string;
    file_data?: string;
    file_url?: string;
  }
  | {
    type: "input_audio";
    input_audio: { data: string; format: OpenRouterAudioFormat };
  }
  | { type: "input_video"; video_url: string };

export type OpenRouterOutputTextPart = {
  type: "output_text";
  text: string;
};

export type OpenRouterAssistantPhase = "commentary" | "final_answer";

export type OpenRouterInputItem =
  | {
    type: "message";
    role: "user" | "developer" | "system";
    content: OpenRouterInputContentPart[];
  }
  | {
    type: "message";
    role: "assistant";
    phase?: OpenRouterAssistantPhase;
    content: OpenRouterOutputTextPart[];
  }
  | OpenRouterReasoningItem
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

export type OpenRouterFunctionTool = {
  type: "function";
  name: string;
  description?: string;
  parameters: Record<string, unknown>;
  strict?: boolean;
};

export type OpenRouterResponseRequest = {
  model: string;
  instructions?: string;
  input: OpenRouterInputItem[];
  store: false;
  plugins?: OpenRouterAutoRouterPlugin[];
  provider?: OpenRouterProviderPreferences;
  reasoning?: {
    effort?: OpenRouterReasoningEffort;
  };
  tools?: OpenRouterFunctionTool[];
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

export type OpenRouterResponseOutputItem =
  | {
    type: "reasoning";
    id?: string;
    content?: OpenRouterReasoningTextPart[];
    summary?: OpenRouterReasoningSummary[];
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

export type OpenRouterResponseError = {
  code?: string | null;
  message?: string;
};

export type OpenRouterResponseUsage = {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  input_tokens_details?: { cached_tokens?: number };
  output_tokens_details?: { reasoning_tokens?: number };
};

export type OpenRouterResponseObject = {
  id: string;
  model?: string;
  status?: string;
  output?: OpenRouterResponseOutputItem[];
  output_text?: string;
  error?: OpenRouterResponseError | null;
  usage?: OpenRouterResponseUsage;
};

export type OpenRouterStreamEvent =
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
    item: OpenRouterResponseOutputItem;
  }
  | {
    type: "response.function_call_arguments.delta";
    output_index: number;
    delta: string;
  }
  | {
    type: "response.output_item.done";
    output_index: number;
    item: OpenRouterResponseOutputItem;
  }
  | { type: "response.completed"; response: OpenRouterResponseObject }
  | { type: "response.incomplete"; response: OpenRouterResponseObject }
  | { type: "response.failed"; response?: OpenRouterResponseObject }
  | { type: "error"; code?: string | null; message?: string }
  | { type: string };

const openrouterApiKeyInjection: Injection<() => string> = context(
  (): string => {
    throw new Error("no OpenRouter API key injected");
  },
);

export const injectOpenRouterToken = (token: string): Injector =>
  openrouterApiKeyInjection.inject(() => token);

const openrouterBaseUrlInjection: Injection<() => string> = context(
  (): string => openrouterDefaultBaseUrl,
);

export const injectOpenRouterBaseUrl = (baseUrl: string): Injector =>
  openrouterBaseUrlInjection.inject(() => baseUrl);

const openrouterModelInjection: Injection<() => string> = context(
  (): string => openrouterModelVersion,
);

export const injectOpenRouterModel = (model: string): Injector =>
  openrouterModelInjection.inject(() => model);

export const accessOpenRouterModel = (): string =>
  openrouterModelInjection.access();

const openrouterSttModelInjection: Injection<() => string> = context(
  (): string => openrouterSttModelVersion,
);

export const injectOpenRouterSttModel = (model: string): Injector =>
  openrouterSttModelInjection.inject(() => model);

export const accessOpenRouterSttModel = (): string =>
  openrouterSttModelInjection.access();

const openrouterAutoCostTierInjection: Injection<
  () => OpenRouterAutoCostTier | undefined
> = context((): OpenRouterAutoCostTier | undefined => undefined);

export const injectOpenRouterAutoCostTier = (
  costTier: OpenRouterAutoCostTier | undefined,
): Injector => openrouterAutoCostTierInjection.inject(() => costTier);

export const accessOpenRouterAutoCostTier = ():
  | OpenRouterAutoCostTier
  | undefined => openrouterAutoCostTierInjection.access();

const openrouterAutoExcludedModelsInjection: Injection<
  () => readonly string[] | undefined
> = context((): readonly string[] | undefined => undefined);

export const injectOpenRouterAutoExcludedModels = (
  excludedModels: readonly string[] | undefined,
): Injector =>
  openrouterAutoExcludedModelsInjection.inject(() => excludedModels);

export const accessOpenRouterAutoExcludedModels = ():
  | readonly string[]
  | undefined => openrouterAutoExcludedModelsInjection.access();

const openrouterMaxPriceInjection: Injection<
  () => OpenRouterProviderMaxPrice | undefined
> = context((): OpenRouterProviderMaxPrice | undefined => undefined);

export const injectOpenRouterMaxPrice = (
  maxPrice: OpenRouterProviderMaxPrice | undefined,
): Injector => openrouterMaxPriceInjection.inject(() => maxPrice);

export const accessOpenRouterMaxPrice = ():
  | OpenRouterProviderMaxPrice
  | undefined => openrouterMaxPriceInjection.access();

export const openrouterProviderForMaxPrice = (
  maxPrice?: OpenRouterProviderMaxPrice,
): OpenRouterProviderPreferences | undefined => {
  if (!maxPrice) return undefined;
  const cleaned: OpenRouterProviderMaxPrice = {
    ...(typeof maxPrice.prompt === "number" ? { prompt: maxPrice.prompt } : {}),
    ...(typeof maxPrice.completion === "number"
      ? { completion: maxPrice.completion }
      : {}),
    ...(typeof maxPrice.image === "number" ? { image: maxPrice.image } : {}),
    ...(typeof maxPrice.request === "number"
      ? { request: maxPrice.request }
      : {}),
  };
  return Object.keys(cleaned).length > 0 ? { max_price: cleaned } : undefined;
};

export const defaultOpenRouterAutoExcludedModels: readonly string[] = [
  "openai/*luna*",
];

export const isForbiddenOpenRouterModel = (model: string): boolean => {
  const normalized = model.trim().toLowerCase();
  return normalized.startsWith("openai/") && normalized.includes("luna");
};

export const assertAllowedOpenRouterModel = (model: string): void => {
  if (isForbiddenOpenRouterModel(model)) {
    throw new Error(`OpenRouter model "${model}" is forbidden by chaff`);
  }
};

export const autoRouterPluginsForModel = (
  model: string,
  costTier?: OpenRouterAutoCostTier,
  excludedModels?: readonly string[],
): OpenRouterAutoRouterPlugin[] => {
  const id = model === "openrouter/auto"
    ? "auto-router"
    : model === "openrouter/auto-beta"
    ? "auto-beta-router"
    : undefined;
  if (!id) return [];
  const excluded = Array.from(
    new Set([
      ...defaultOpenRouterAutoExcludedModels,
      ...(excludedModels ?? []).map((m) => m.trim()).filter(Boolean),
    ]),
  );
  if (!costTier && empty(excluded)) return [];
  return [{
    id,
    ...(costTier ? { cost_tier: costTier } : {}),
    ...(empty(excluded) ? {} : { excluded_models: excluded }),
  }];
};

export const hasOpenRouterToken = (): boolean => {
  try {
    return Boolean(String(openrouterApiKeyInjection.access() ?? "").trim());
  } catch {
    return false;
  }
};

export const openrouterClient = () =>
  new OpenAI({
    apiKey: openrouterApiKeyInjection.access(),
    baseURL: openrouterBaseUrlInjection.access(),
  });

const createOpenRouterResponse = (
  req: OpenRouterResponseRequest,
): Promise<OpenRouterResponseObject> => {
  assertAllowedOpenRouterModel(req.model);
  return openrouterClient().responses.create(
    // deno-lint-ignore no-explicit-any
    { ...req, stream: false } as any,
  ) as unknown as Promise<OpenRouterResponseObject>;
};

const createOpenRouterResponseStream = (
  req: OpenRouterResponseRequest,
): Promise<AsyncIterable<OpenRouterStreamEvent>> => {
  assertAllowedOpenRouterModel(req.model);
  return openrouterClient().responses.create(
    // deno-lint-ignore no-explicit-any
    { ...req, stream: true } as any,
  ) as unknown as Promise<AsyncIterable<OpenRouterStreamEvent>>;
};

const openrouterResponseInjection: Injection<typeof createOpenRouterResponse> =
  context(createOpenRouterResponse);

const openrouterResponseStreamInjection: Injection<
  typeof createOpenRouterResponseStream
> = context(createOpenRouterResponseStream);

export const injectOpenRouterResponse = (
  fn: typeof createOpenRouterResponse,
): Injector =>
  pipe(openrouterResponseInjection.inject(fn), injectIsMockModel(() => true));

export const accessOpenRouterResponse = openrouterResponseInjection.access;

export const injectOpenRouterResponseStream = (
  fn: typeof createOpenRouterResponseStream,
): Injector =>
  pipe(
    openrouterResponseStreamInjection.inject(fn),
    injectIsMockModel(() => true),
  );

export const accessOpenRouterResponseStream =
  openrouterResponseStreamInjection.access;

const createOpenRouterTranscription = async (
  req: OpenRouterTranscriptionRequest,
): Promise<OpenRouterTranscriptionResponse> => {
  const baseUrl = openrouterBaseUrlInjection.access().replace(/\/+$/, "");
  const response = await fetch(`${baseUrl}/audio/transcriptions`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${openrouterApiKeyInjection.access()}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(req),
  });
  if (!response.ok) {
    const body = await response.text().catch(() => "");
    throw new Error(
      `OpenRouter audio transcription failed (${response.status}): ${body}`,
    );
  }
  return await response.json() as OpenRouterTranscriptionResponse;
};

const openrouterTranscriptionInjection: Injection<
  typeof createOpenRouterTranscription
> = context(createOpenRouterTranscription);

export const injectOpenRouterTranscription = (
  fn: typeof createOpenRouterTranscription,
): Injector =>
  pipe(
    openrouterTranscriptionInjection.inject(fn),
    injectIsMockModel(() => true),
  );

export const accessOpenRouterTranscription =
  openrouterTranscriptionInjection.access;

const supportedImageMimeTypes = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/gif",
  "image/webp",
]);

const audioMimeToOpenRouterFormat = (
  normalizedMime: string,
): OpenRouterAudioFormat | undefined => {
  if (
    normalizedMime === "audio/wav" ||
    normalizedMime === "audio/x-wav" ||
    normalizedMime === "audio/wave"
  ) {
    return "wav";
  }
  if (normalizedMime === "audio/mpeg" || normalizedMime === "audio/mp3") {
    return "mp3";
  }
  return undefined;
};

const audioMimeToSttFormat = (
  normalizedMime: string,
): OpenRouterSttAudioFormat | undefined => {
  const direct = audioMimeToOpenRouterFormat(normalizedMime);
  if (direct) return direct;
  if (
    normalizedMime === "audio/ogg" ||
    normalizedMime === "audio/opus" ||
    normalizedMime === "application/ogg"
  ) {
    return "ogg";
  }
  if (normalizedMime === "audio/webm") return "webm";
  if (
    normalizedMime === "audio/mp4" ||
    normalizedMime === "audio/m4a" ||
    normalizedMime === "audio/x-m4a"
  ) {
    return "m4a";
  }
  if (normalizedMime === "audio/flac" || normalizedMime === "audio/x-flac") {
    return "flac";
  }
  if (normalizedMime === "audio/aac" || normalizedMime === "audio/x-aac") {
    return "aac";
  }
  return undefined;
};

const transcribeAudioWithOpenRouter = async (
  base64: string,
  format: OpenRouterSttAudioFormat,
  mimeType: string,
  caption?: string,
): Promise<OpenRouterInputContentPart[]> => {
  const label = caption ? `${caption} (${mimeType})` : mimeType;
  try {
    const cachedTranscribe = makeCache("openrouterAudioTranscription-v1")(
      (req: OpenRouterTranscriptionRequest) =>
        openrouterTranscriptionInjection.access(req),
    );
    const result = await cachedTranscribe({
      model: accessOpenRouterSttModel(),
      input_audio: { data: base64, format },
    });
    const transcript = (result.text ?? "").trim();
    return [{
      type: "input_text",
      text: transcript
        ? `[Audio transcript (${label}): ${transcript}]`
        : `[Audio (${label}): no speech detected]`,
    }];
  } catch (e) {
    console.error("OpenRouter audio transcription failed:", e);
    return [{
      type: "input_text",
      text: `[Attachment: ${caption || mimeType}]`,
    }];
  }
};

const canonicalVideoMimeType = (normalizedMime: string): string | undefined => {
  if (
    normalizedMime === "video/mp4" ||
    normalizedMime === "video/mpeg" ||
    normalizedMime === "video/mov" ||
    normalizedMime === "video/webm"
  ) {
    return normalizedMime;
  }
  if (normalizedMime === "video/quicktime") return "video/mov";
  return undefined;
};

const normalizeMimeType = (mimeType: string): string =>
  mimeType.split(";")[0].trim().toLowerCase();

const isYouTubeUrl = (url: string): boolean => {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" && (
      parsed.hostname === "youtu.be" ||
      parsed.hostname === "youtube.com" ||
      parsed.hostname.endsWith(".youtube.com")
    );
  } catch {
    return false;
  }
};

const isPublicHttpsUrl = (url: string): boolean => {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" &&
      parsed.hostname !== "localhost" &&
      parsed.hostname !== "127.0.0.1";
  } catch {
    return false;
  }
};

const captionParts = (caption?: string): OpenRouterInputContentPart[] =>
  caption?.trim()
    ? [{ type: "input_text", text: `[Attachment caption: ${caption.trim()}]` }]
    : [];

const pdfFilename = (caption?: string): string => {
  const trimmed = caption?.trim();
  if (!trimmed) return "document.pdf";
  return trimmed.toLowerCase().endsWith(".pdf") ? trimmed : "document.pdf";
};

type FetchAttachmentResult =
  | { kind: "ok"; base64: string }
  | { kind: "oversized" }
  | { kind: "error" };

const fetchFileAttachmentBase64 = async (
  attachment: MediaAttachment,
): Promise<FetchAttachmentResult> => {
  if (attachment.kind !== "file" || !attachment.fileUri) {
    return { kind: "error" };
  }
  try {
    const response = await fetch(attachment.fileUri);
    if (!response.ok) {
      console.error(`Failed to fetch attachment: ${response.status}`);
      await response.body?.cancel();
      return { kind: "error" };
    }
    const contentLengthHeader = response.headers.get("content-length");
    if (
      contentLengthHeader &&
      Number(contentLengthHeader) > maxOpenRouterMediaBytes
    ) {
      await response.body?.cancel();
      return { kind: "oversized" };
    }
    const arrayBuffer = await response.arrayBuffer();
    if (arrayBuffer.byteLength > maxOpenRouterMediaBytes) {
      return { kind: "oversized" };
    }
    return { kind: "ok", base64: encodeBase64(new Uint8Array(arrayBuffer)) };
  } catch (e) {
    console.error("Error fetching file attachment:", e);
    return { kind: "error" };
  }
};

const decodeTextAttachment = (
  base64: string,
  mimeType: string,
  caption?: string,
): OpenRouterInputContentPart => {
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

const base64AttachmentToOpenRouterParts = async (
  mimeType: string,
  base64: string,
  caption?: string,
): Promise<OpenRouterInputContentPart[]> => {
  const normalized = normalizeMimeType(mimeType);
  if (supportedImageMimeTypes.has(normalized)) {
    const canonicalMime = normalized === "image/jpg"
      ? "image/jpeg"
      : normalized;
    return [
      ...captionParts(caption),
      {
        type: "input_image",
        image_url: `data:${canonicalMime};base64,${base64}`,
      },
    ];
  }
  if (normalized === "application/pdf") {
    return [
      ...captionParts(caption),
      {
        type: "input_file",
        filename: pdfFilename(caption),
        file_data: `data:application/pdf;base64,${base64}`,
      },
    ];
  }
  const audioFormat = audioMimeToOpenRouterFormat(normalized);
  if (audioFormat) {
    return [
      ...captionParts(caption),
      {
        type: "input_audio",
        input_audio: { data: base64, format: audioFormat },
      },
    ];
  }
  const sttFormat = audioMimeToSttFormat(normalized);
  if (sttFormat) {
    return await transcribeAudioWithOpenRouter(
      base64,
      sttFormat,
      normalized,
      caption,
    );
  }
  const videoMime = canonicalVideoMimeType(normalized);
  if (videoMime) {
    return [
      ...captionParts(caption),
      {
        type: "input_video",
        video_url: `data:${videoMime};base64,${base64}`,
      },
    ];
  }
  if (isTextLikeGeminiMimeType(normalized)) {
    return [decodeTextAttachment(base64, normalized, caption)];
  }
  return [{
    type: "input_text",
    text: `[Attachment: ${caption || mimeType}]`,
  }];
};

const fallbackUrlAttachmentToOpenRouterParts = (
  att: Extract<MediaAttachment, { kind: "file" }>,
  oversized: boolean,
): OpenRouterInputContentPart[] => {
  const normalized = normalizeMimeType(att.mimeType);
  if (isPublicHttpsUrl(att.fileUri)) {
    if (supportedImageMimeTypes.has(normalized)) {
      return [
        ...captionParts(att.caption),
        { type: "input_image", image_url: att.fileUri },
      ];
    }
    if (normalized === "application/pdf") {
      return [
        ...captionParts(att.caption),
        {
          type: "input_file",
          filename: pdfFilename(att.caption),
          file_url: att.fileUri,
        },
      ];
    }
  }
  return [{
    type: "input_text",
    text: oversized
      ? `[Attachment too large to inline: ${att.caption || att.mimeType}]`
      : `[File: ${att.caption || att.fileUri}]`,
  }];
};

const singleAttachmentToOpenRouterParts = async (
  att: MediaAttachment,
): Promise<OpenRouterInputContentPart[]> => {
  if (att.kind === "inline") {
    return await base64AttachmentToOpenRouterParts(
      att.mimeType,
      att.dataBase64,
      att.caption,
    );
  }
  const normalized = normalizeMimeType(att.mimeType);
  if (normalized.startsWith("video/") && isYouTubeUrl(att.fileUri)) {
    return [
      ...captionParts(att.caption),
      { type: "input_video", video_url: att.fileUri },
    ];
  }
  const fetched = await fetchFileAttachmentBase64(att);
  if (fetched.kind === "ok") {
    return await base64AttachmentToOpenRouterParts(
      att.mimeType,
      fetched.base64,
      att.caption,
    );
  }
  return fallbackUrlAttachmentToOpenRouterParts(
    att,
    fetched.kind === "oversized",
  );
};

export const attachmentsToOpenRouterParts = async (
  attachments?: MediaAttachment[],
): Promise<OpenRouterInputContentPart[]> => {
  if (!attachments || empty(attachments)) return [];
  return (await Promise.all(
    attachments.map(singleAttachmentToOpenRouterParts),
  )).flat();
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

const extractResponseText = (response: OpenRouterResponseObject): string => {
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

export const openrouterGenJsonFromConvo = async <T extends ZodType>(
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
  const attachmentParts = await attachmentsToOpenRouterParts(attachments);

  const rawItems: OpenRouterInputItem[] = nonSystemMessages.map((m) => {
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

  const input: OpenRouterInputItem[] = empty(attachmentParts)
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
  const effort: OpenRouterReasoningEffort = opts.disableThinking
    ? "none"
    : opts.tier === "lite"
    ? "low"
    : "high";

  const model = accessOpenRouterModel();
  const plugins = autoRouterPluginsForModel(
    model,
    accessOpenRouterAutoCostTier(),
    accessOpenRouterAutoExcludedModels(),
  );
  const provider = openrouterProviderForMaxPrice(accessOpenRouterMaxPrice());

  const cachedCall = makeCache("openrouterTypedCompletion-v1")(
    (req: OpenRouterResponseRequest) => openrouterResponseInjection.access(req),
  );

  const systemInstructions = systemTexts.join("\n\n").trim();

  const response = await cachedCall({
    model,
    ...(systemInstructions ? { instructions: systemInstructions } : {}),
    input,
    store: false,
    ...(empty(plugins) ? {} : { plugins }),
    ...(provider ? { provider } : {}),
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
    throw new Error(emptyOpenRouterCompletionMessage);
  }
  return validateAgainstSchema(zodType, JSON.parse(text));
};
