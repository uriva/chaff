import {
  type Content,
  type EmbedContentParameters,
  type EmbedContentResponse,
  type FunctionDeclaration,
  type GenerateContentParameters,
  type GenerateContentResponse,
  GoogleGenAI,
  HarmBlockThreshold,
  HarmCategory,
  type Part,
  RequestCacheControlMode,
  type ThinkingConfig,
  ThinkingLevel,
} from "@google/genai";
import { context, type Injection, type Injector } from "@uri/inject";
import { coerce, conditionalRetry, empty, map, pipe, remove } from "gamla";
import {
  baseMimeType,
  emptyGeminiCandidateMessage,
  geminiBlockedMessage,
  is403PermissionError,
  isFileSizeLimitExceededError,
  isInvalidArgumentError,
  isMaxTokensError,
  isRetryableError,
  isRetryableUploadError,
  isUnsupportedMimeTypeError,
  type ModelOpts,
  type ModelTier,
  normalizeError,
} from "./utils.ts";
import type { ChatCompletionMessageParam } from "openai/resources/index.mjs";
import { z, type ZodType } from "zod/v4";
import type { MediaAttachment } from "./agent.ts";
import { makeCache } from "./cacher.ts";
import { routeTask } from "./decisionModel.ts";
import {
  isMediaFetchError,
  maxGeminiMediaUploadBytes,
  safeFetchMediaBytes,
  safeFetchMediaStream,
} from "./safeMediaFetch.ts";

import { pruneDefaultsFromRequired } from "./toolTyping.ts";

export { zodToTypingString } from "./toolTyping.ts";

// deno-lint-ignore no-explicit-any
const isRedundantAnyMember = (x: any) =>
  Object.keys(x).length === 1 && typeof (x.not) === "object" &&
  Object.keys(x.not).length === 0;

// deno-lint-ignore no-explicit-any
const removeAdditionalProperties = <T>(obj: Record<string, any>) => {
  if (typeof obj === "object" && obj !== null) {
    let newObj = pruneDefaultsFromRequired({ ...obj });
    if (obj.anyOf) {
      // deno-lint-ignore no-explicit-any
      newObj.anyOf = obj.anyOf.filter((x: any) =>
        x.type !== "null" && !isRedundantAnyMember(x)
      ).map(removeAdditionalProperties);
    }
    if (newObj.anyOf?.length === 1) newObj = newObj.anyOf[0];
    if (Array.isArray(obj.type)) {
      if (obj.type.find((x: string) => x === "null")) {
        newObj.nullable = true;
      }
      newObj.type = obj.type.find((x) => x !== "null");
    }

    // Explicitly delete unsupported keys instead of setting to undefined
    delete newObj.additionalProperties;
    delete newObj.default;
    delete newObj.$schema;
    delete newObj.propertyNames;
    delete newObj.patternProperties;

    if (newObj.const !== undefined) {
      if (typeof newObj.const === "string") {
        newObj.enum = [newObj.const];
      } else {
        const constraintHint = `Must equal ${JSON.stringify(newObj.const)}.`;
        newObj.description = newObj.description
          ? `${newObj.description} (${constraintHint})`
          : constraintHint;
      }
      delete newObj.const;
    }

    if (
      Array.isArray(newObj.enum) &&
      !newObj.enum.every((v: unknown) => typeof v === "string")
    ) {
      const allowedHint = `Allowed values: ${
        newObj.enum.map((v: unknown) => JSON.stringify(v)).join(", ")
      }.`;
      newObj.description = newObj.description
        ? `${newObj.description} (${allowedHint})`
        : allowedHint;
      delete newObj.enum;
    }

    for (const key in newObj) {
      if (key in newObj) {
        if (Array.isArray(newObj[key])) {
          newObj[key] = newObj[key].map(removeAdditionalProperties);
        } else if (
          typeof newObj[key] === "object" && newObj[key] !== null
        ) {
          newObj[key] = removeAdditionalProperties(newObj[key]);
        }
      }
    }
    return newObj;
  }
  return obj;
};

export const zodToGeminiParameters = (zodObj: ZodType): FunctionDeclaration => {
  const jsonSchema = removeAdditionalProperties(z.toJSONSchema(zodObj));
  return jsonSchema as unknown as FunctionDeclaration;
};

// Walk the processed JSON schema to ensure Gemini/LLM providers support all of its features.
// It does not support nested anyOf/oneOf/allOf/const.
// deno-lint-ignore no-explicit-any
export const validateSchema = (schema: any, path: string = "root"): void => {
  if (typeof schema !== "object" || schema === null) return;

  if ("_def" in schema || "safeParse" in schema) {
    validateZodSchema(schema as ZodType, path);
    return;
  }

  if ("anyOf" in schema || "any_of" in schema) {
    throw new Error(
      `Unsupported schema construct 'anyOf' at ${path}. unions or anyOf are not supported.`,
    );
  }
  if ("oneOf" in schema || "one_of" in schema) {
    throw new Error(
      `Unsupported schema construct 'oneOf' at ${path}. oneOf is not supported.`,
    );
  }
  if ("allOf" in schema || "all_of" in schema) {
    throw new Error(
      `Unsupported schema construct 'allOf' at ${path}. allOf is not supported.`,
    );
  }
  if ("const" in schema) {
    throw new Error(
      `Unsupported schema construct 'const' at ${path}. const is not supported (use enum instead).`,
    );
  }
  if (
    Array.isArray(schema.enum) &&
    !schema.enum.every((v: unknown) => typeof v === "string")
  ) {
    throw new Error(
      `Unsupported non-string 'enum' value at ${path}. Gemini function declarations only support string enum values.`,
    );
  }

  // Check type if present
  if ("type" in schema) {
    const supportedTypes = [
      "string",
      "number",
      "integer",
      "boolean",
      "object",
      "array",
      "null",
    ];
    if (Array.isArray(schema.type)) {
      for (const t of schema.type) {
        if (!supportedTypes.includes(t)) {
          throw new Error(
            `Unsupported type '${t}' in union type at ${path}. Supported types: ${
              supportedTypes.join(", ")
            }`,
          );
        }
      }
    } else if (typeof schema.type === "string") {
      if (!supportedTypes.includes(schema.type)) {
        throw new Error(
          `Unsupported type '${schema.type}' at ${path}. Supported types: ${
            supportedTypes.join(", ")
          }`,
        );
      }
    }
  }

  // Recursively validate properties
  if (schema.properties && typeof schema.properties === "object") {
    for (const [key, prop] of Object.entries(schema.properties)) {
      validateSchema(prop, `${path}.properties.${key}`);
    }
  }

  // Recursively validate items
  if (schema.items) {
    if (Array.isArray(schema.items)) {
      // deno-lint-ignore no-explicit-any
      schema.items.forEach((item: any, index: number) => {
        validateSchema(item, `${path}.items[${index}]`);
      });
    } else {
      validateSchema(schema.items, `${path}.items`);
    }
  }

  // Recursively validate additionalProperties
  if (
    schema.additionalProperties &&
    typeof schema.additionalProperties === "object"
  ) {
    validateSchema(schema.additionalProperties, `${path}.additionalProperties`);
  }
};

export const validateZodSchema = (
  zodObj: ZodType,
  path: string = "root",
): void => {
  const jsonSchema = removeAdditionalProperties(z.toJSONSchema(zodObj));
  validateSchema(jsonSchema, path);
};

const optionalTokenInjection: Injection<() => string | undefined> = context(
  (): string | undefined => undefined,
);

export const accessOptionalGeminiToken = optionalTokenInjection.access;

export const accessGeminiToken = (): string => {
  const token = optionalTokenInjection.access();
  if (token === undefined) throw new Error("no gemini token injected");
  return token;
};

export const injectGeminiToken = (token: string): Injector =>
  optionalTokenInjection.inject(() => token);

const openAiToGeminiMessage = pipe(
  map(({ role, content }: ChatCompletionMessageParam): Content => ({
    role: role === "user" ? role : "model",
    parts: [{
      text: typeof content === "string" ? content : coerce(content?.toString()),
    }].filter((x) => x.text),
  })),
  remove(({ parts }: Content) => empty(parts ?? [])),
);

type GeminiModelVersions = {
  pro: string;
  flash: string;
  lite: string;
  fallback: string;
};

const defaultGeminiModelVersions: GeminiModelVersions = {
  pro: "gemini-4-neon",
  flash: "gemini-4-helium",
  lite: "gemini-3.5-flash-lite",
  fallback: "gemini-3.5-flash-lite",
};

const geminiModelVersions: Injection<() => GeminiModelVersions> = context(() =>
  defaultGeminiModelVersions
);

export const injectGeminiModelVersions = geminiModelVersions.inject;

export const geminiProVersion = defaultGeminiModelVersions.pro;
export const geminiFlashVersion = defaultGeminiModelVersions.flash;
export const geminiLiteVersion = defaultGeminiModelVersions.lite;
export const geminiFallbackVersion = defaultGeminiModelVersions.fallback;
export const geminiEmbeddingVersion = "gemini-embedding-2";

export const geminiModelVersion = (tier: ModelTier = "flash"): string => {
  const versions = geminiModelVersions.access();
  if (tier === "lite") return versions.lite;
  if (tier === "pro") return versions.pro;
  return versions.flash;
};

export const alternateGeminiModelVersion = (model: string) => {
  const versions = geminiModelVersions.access();
  return model === versions.pro || model === versions.flash
    ? versions.fallback
    : model;
};

export const geminiThinkingConfig = (
  thinkingLevel?: ThinkingLevel,
  includeThoughts = true,
): ThinkingConfig => ({
  includeThoughts,
  ...(thinkingLevel !== undefined ? { thinkingLevel } : {}),
});

// Parse (and validation-failure) errors must happen INSIDE the cached
// function: a malformed response body must never be written to the cache,
// or every later call for the same input replays the poisoned payload.
const parseGenJsonResponse = (response: GenerateContentResponse) => {
  const blockReason = response.promptFeedback?.blockReason;
  if (blockReason) {
    throw new Error(geminiBlockedMessage(blockReason));
  }
  if (response.candidates?.[0]?.finishReason === "MAX_TOKENS") {
    throw new Error(
      "Gemini response truncated due to MAX_TOKENS limit",
    );
  }
  const text = response.text;
  if (!text) throw new Error(emptyGeminiCandidateMessage);
  return JSON.parse(text);
};

const generateContentInjection: Injection<
  (req: GenerateContentParameters) => Promise<GenerateContentResponse>
> = context((req: GenerateContentParameters) =>
  new GoogleGenAI({ apiKey: accessGeminiToken() }).models.generateContent(
    req,
  )
);

export const injectGeminiGenerateContent = generateContentInjection.inject;

const textSafetyCategories = [
  HarmCategory.HARM_CATEGORY_HARASSMENT,
  HarmCategory.HARM_CATEGORY_HATE_SPEECH,
  HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
  HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
  HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
];

const oneShotCacheControl = (enablePromptCache?: boolean) =>
  enablePromptCache
    ? {}
    : { cacheControl: { mode: RequestCacheControlMode.OFF } };

export const geminiGenJsonFromConvo: <T extends ZodType>(
  opts: ModelOpts | undefined,
  messages: ChatCompletionMessageParam[],
  zodType: T,
  attachments?: MediaAttachment[],
) => Promise<z.infer<T>> = async <T extends ZodType>(
  { tier, maxOutputTokens, disableThinking, enablePromptCache }: ModelOpts = {},
  messages: ChatCompletionMessageParam[],
  zodType: T,
  attachments?: MediaAttachment[],
): Promise<z.infer<T>> => {
  const resolvedTier = tier ?? await routeTask(messages);
  const cacher = makeCache("geminiCompletionResponseText-v4");
  const execGenJson = (req: GenerateContentParameters) =>
    conditionalRetry(isRetryableError)(
      1000,
      3,
      (r: GenerateContentParameters) =>
        generateContentInjection.access(r).then(parseGenJsonResponse),
    )(req).catch((err: unknown) => {
      if (
        !isRetryableError(err) &&
        !isInvalidArgumentError(err) &&
        !isMaxTokensError(err)
      ) throw err;
      return conditionalRetry(isRetryableError)(
        1000,
        3,
        (r: GenerateContentParameters) =>
          generateContentInjection.access(r).then(parseGenJsonResponse),
      )({
        ...req,
        model: alternateGeminiModelVersion(req.model),
      });
    });
  const contents = pipe(openAiToGeminiMessage)(messages);
  if (empty(contents)) {
    throw new Error("Cannot call Gemini with empty contents");
  }
  const lastMsg = contents[contents.length - 1];
  const safeContents = lastMsg.role === "model"
    ? [...contents, { role: "user", parts: [{ text: "<continue>" }] }]
    : contents;
  const callWithReq = (c: Content[]) => {
    const req: GenerateContentParameters = {
      model: geminiModelVersion(resolvedTier),
      config: {
        responseMimeType: "application/json",
        responseSchema: zodToGeminiParameters(zodType),
        safetySettings: textSafetyCategories.map((category) => ({
          category,
          threshold: HarmBlockThreshold.OFF,
        })),
        thinkingConfig: geminiThinkingConfig(
          resolvedTier === "lite" || disableThinking
            ? ThinkingLevel.LOW
            : undefined,
          !disableThinking && resolvedTier !== "lite",
        ),
        ...oneShotCacheControl(enablePromptCache),
        ...(maxOutputTokens ? { maxOutputTokens } : {}),
      },
      contents: c,
    };
    return cacher((_key: GenerateContentParameters) => execGenJson(req))({
      ...req,
      model: resolvedTier,
    });
  };

  if (attachments && attachments.length > 0) {
    try {
      const withAttachments: Content[] = safeContents.map((c) => ({
        ...c,
        parts: [...(c.parts ?? [])],
      }));
      const lastUserMessage = [...withAttachments].reverse().find((c) =>
        c.role === "user"
      );
      if (lastUserMessage) {
        if (!lastUserMessage.parts) lastUserMessage.parts = [];
        const resolvedAttachments = (await Promise.all(
          attachments.map((att) =>
            ensureGeminiAttachmentIsLink(att).catch(() => null)
          ),
        )).filter((a): a is MediaAttachment => a !== null);
        if (!empty(resolvedAttachments)) {
          lastUserMessage.parts.push(
            ...attachmentsToParts(resolvedAttachments),
          );
          return await callWithReq(withAttachments);
        }
      }
    } catch (err) {
      const norm = normalizeError(err);
      if (
        !is403PermissionError(norm) &&
        !isUnsupportedMimeTypeError(norm) &&
        !isFileSizeLimitExceededError(norm)
      ) {
        throw err;
      }
    }
  }
  return await callWithReq(safeContents);
};

export const attachmentsToParts = (
  attachments: MediaAttachment[],
): Part[] =>
  attachments.flatMap((a): Part[] => {
    const mediaPart: Part = a.kind === "inline"
      ? { inlineData: { data: a.dataBase64, mimeType: a.mimeType } }
      : { fileData: { fileUri: a.fileUri, mimeType: a.mimeType } };
    const parts: Part[] = [mediaPart];
    if (a.caption?.trim()) parts.push({ text: a.caption });
    return parts;
  });

export const geminiGenText = async (
  { tier, maxOutputTokens, disableThinking, enablePromptCache }: ModelOpts = {},
  prompt: string,
  attachments: MediaAttachment[] = [],
): Promise<string> => {
  const resolvedTier = tier ?? await routeTask(prompt);
  const req = (model: string): GenerateContentParameters => ({
    model,
    config: {
      thinkingConfig: geminiThinkingConfig(
        resolvedTier === "lite" || disableThinking
          ? ThinkingLevel.LOW
          : undefined,
        !disableThinking && resolvedTier !== "lite",
      ),
      ...oneShotCacheControl(enablePromptCache),
      ...(maxOutputTokens ? { maxOutputTokens } : {}),
    },
    contents: [{
      role: "user",
      parts: [...attachmentsToParts(attachments), { text: prompt }],
    }],
  });
  const execGen = (model: string) =>
    conditionalRetry(isRetryableError)(
      1000,
      3,
      () => generateContentInjection.access(req(model)),
    )();

  const primaryModel = geminiModelVersion(resolvedTier);
  const result = await execGen(primaryModel).catch((err: unknown) => {
    if (
      !isRetryableError(err) &&
      !isInvalidArgumentError(err) &&
      !isMaxTokensError(err)
    ) throw err;
    return execGen(alternateGeminiModelVersion(primaryModel));
  });
  return result.text ?? "";
};

export type EmbedTextsOpts = {
  model?: string;
  outputDimensionality?: number;
  taskType?: string;
};

export const geminiEmbedBatchSize = 100;

const embedContentInjection: Injection<
  (req: EmbedContentParameters) => Promise<EmbedContentResponse>
> = context((req: EmbedContentParameters) =>
  new GoogleGenAI({ apiKey: accessGeminiToken() }).models.embedContent(req)
);

export const injectGeminiEmbedContent = embedContentInjection.inject;

const parseEmbedBatchResponse = (
  expectedCount: number,
  response: EmbedContentResponse,
): number[][] => {
  const embeddings = response.embeddings ?? [];
  if (embeddings.length !== expectedCount) {
    throw new Error(
      `Gemini embedContent returned ${embeddings.length} embeddings for ${expectedCount} inputs`,
    );
  }
  return embeddings.map((entry, index) => {
    const values = entry.values;
    if (!values || empty(values)) {
      throw new Error(
        `Gemini embedContent returned an empty vector at index ${index}`,
      );
    }
    return values;
  });
};

const embedChunk = (
  opts: EmbedTextsOpts,
) =>
async (chunk: string[]): Promise<number[][]> => {
  const req: EmbedContentParameters = {
    model: opts.model ?? geminiEmbeddingVersion,
    contents: chunk.map((text) => ({
      parts: [{ text: text.trim() ? text : " " }],
    })),
    config: {
      ...(opts.outputDimensionality !== undefined
        ? { outputDimensionality: opts.outputDimensionality }
        : {}),
      ...(opts.taskType !== undefined ? { taskType: opts.taskType } : {}),
    },
  };
  const response = await conditionalRetry(isRetryableError)(
    1000,
    3,
    (r: EmbedContentParameters) => embedContentInjection.access(r),
  )(req);
  return parseEmbedBatchResponse(chunk.length, response);
};

const chunkArray = <T>(size: number) => (items: T[]): T[][] =>
  Array.from(
    { length: Math.ceil(items.length / size) },
    (_, i) => items.slice(i * size, (i + 1) * size),
  );

export const geminiEmbedTexts = async (
  texts: string[],
  opts: EmbedTextsOpts = {},
): Promise<number[][]> => {
  if (empty(texts)) return [];
  const chunks = chunkArray<string>(geminiEmbedBatchSize)(texts);
  const results = await map(embedChunk(opts))(chunks);
  return results.flat();
};

export const embedTexts = geminiEmbedTexts;

export const embedText = async (
  text: string,
  opts: EmbedTextsOpts = {},
): Promise<number[]> => {
  const [embedding] = await geminiEmbedTexts([text], opts);
  return embedding;
};

type UploadResult = { geminiUri: string; mimeType: string };
type GeminiUploadSource = Blob | ReadableStream<Uint8Array>;

const rawUploadBlobToGemini = async (
  file: GeminiUploadSource,
  mimeType: string,
): Promise<UploadResult> => {
  const uploadUrl =
    `https://generativelanguage.googleapis.com/upload/v1beta/files?uploadType=media&key=${
      encodeURIComponent(accessGeminiToken())
    }`;
  const res = await fetch(uploadUrl, {
    method: "POST",
    headers: { "Content-Type": mimeType },
    body: file instanceof Blob ? file.stream() : file,
    // @ts-ignore: duplex is required by Node/undici fetch when body is a ReadableStream
    duplex: "half",
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(
      `Gemini file upload failed (${res.status}): ${errText}`,
    );
  }
  const data = await res.json();
  const uri = data?.file?.uri;
  const resolvedMime = data?.file?.mimeType || mimeType;
  if (typeof uri !== "string" || typeof resolvedMime !== "string") {
    throw new Error("Gemini file upload failed: missing uri or mimeType");
  }
  return { geminiUri: uri, mimeType: resolvedMime };
};

const {
  inject: injectRawUploadBlobToGemini,
  access: accessRawUploadBlobToGemini,
} = context(() => rawUploadBlobToGemini);

export { injectRawUploadBlobToGemini };

export const uploadBlobToGemini = conditionalRetry(isRetryableUploadError)(
  1000,
  4,
  (blob: Blob, mimeType: string) =>
    accessRawUploadBlobToGemini()(blob, mimeType),
);

export const maxGeminiTextAttachmentBytes = 200 * 1024;

const textLikeMimeTypes = new Set([
  "application/json",
  "application/xml",
  "application/javascript",
  "application/x-javascript",
  "application/typescript",
  "application/x-typescript",
]);

export const isTextLikeGeminiMimeType = (mimeType: string): boolean => {
  const baseMime = baseMimeType(mimeType);
  return baseMime.startsWith("text/") || textLikeMimeTypes.has(baseMime);
};

const fetchAndUploadToGemini = async (
  url: string,
  mimeType: string,
): Promise<UploadResult> => {
  if (isTextLikeGeminiMimeType(mimeType)) {
    const { bytes } = await safeFetchMediaBytes(url, {
      declaredMimeType: mimeType,
      maxBytes: maxGeminiTextAttachmentBytes,
      allowTextLike: true,
    }).catch((error: unknown) => {
      if (isMediaFetchError(error, "oversized")) {
        throw new Error(
          `Text attachment exceeds maximum size for direct Gemini upload (${error.message})`,
        );
      }
      throw error;
    });
    return accessRawUploadBlobToGemini()(
      new Blob([bytes], { type: mimeType }),
      mimeType,
    );
  }
  const { stream, mimeType: resolvedMime } = await safeFetchMediaStream(url, {
    declaredMimeType: mimeType,
    maxBytes: maxGeminiMediaUploadBytes,
    allowTextLike: false,
  });
  return accessRawUploadBlobToGemini()(stream, resolvedMime);
};

const fetchAndUploadToGeminiCached = (
  url: string,
  mimeType: string,
): Promise<UploadResult> =>
  makeCache("gemini-file-upload-v3")(
    conditionalRetry(isRetryableUploadError)(1000, 3, fetchAndUploadToGemini),
  )(url, mimeType);

const uploadToGeminiFromUrl = fetchAndUploadToGeminiCached;

const uploadToGeminiFromFileInner = (
  mimeType: string,
  dataBase64: string,
): Promise<UploadResult> => {
  const approxBytes = Math.floor(dataBase64.length * 0.75);
  if (
    isTextLikeGeminiMimeType(mimeType) &&
    approxBytes > maxGeminiTextAttachmentBytes
  ) {
    return Promise.reject(
      new Error(
        `Text attachment exceeds maximum size for direct Gemini upload (${approxBytes} bytes > ${maxGeminiTextAttachmentBytes} bytes)`,
      ),
    );
  }
  return uploadBlobToGemini(
    new Blob(
      [Uint8Array.from(atob(dataBase64), (c) => c.charCodeAt(0))],
      { type: mimeType },
    ),
    mimeType,
  );
};

const uploadToGeminiFromFile = (
  mimeType: string,
  dataBase64: string,
): Promise<UploadResult> =>
  makeCache("gemini-inline-upload-v3")(uploadToGeminiFromFileInner)(
    mimeType,
    dataBase64,
  );

export const isGeminiFileUri = (uri: string): boolean =>
  uri.startsWith("https://generativelanguage.googleapis.com/");

const textExtensions = [
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".json",
  ".css",
  ".html",
  ".md",
  ".py",
  ".rs",
  ".go",
  ".sh",
  ".yaml",
  ".yml",
  ".toml",
  ".xml",
  ".txt",
  ".csv",
];

export const geminiSupportedTextMimeTypes: ReadonlySet<string> = new Set([
  "text/plain",
  "text/html",
  "text/css",
  "text/javascript",
  "text/csv",
  "text/markdown",
  "text/xml",
]);

export const normalizeMimeType = (
  mimeType: string,
  fileUri?: string,
): string => {
  const baseMime = baseMimeType(mimeType);
  const uriPath = fileUri?.split(/[?#]/)[0]?.toLowerCase().trim();
  if (
    baseMime === "video/vnd.dlna.mpeg-tts" ||
    (uriPath && textExtensions.some((ext) => uriPath.endsWith(ext)))
  ) {
    return "text/plain";
  }
  if (baseMime.startsWith("text/")) {
    return geminiSupportedTextMimeTypes.has(baseMime) ? baseMime : "text/plain";
  }
  return mimeType;
};

const directGcsMimePrefixes = ["image/", "audio/", "video/"];

export const isDirectGcsMediaAttachment = (
  uri: string,
  mimeType: string,
): boolean => {
  const normalized = baseMimeType(mimeType);
  return uri.startsWith("https://storage.googleapis.com/") &&
    (directGcsMimePrefixes.some((p) => normalized.startsWith(p)) ||
      normalized === "application/pdf");
};

export const ensureGeminiAttachmentIsLink = async (
  attachment: MediaAttachment,
): Promise<MediaAttachment> => {
  if (attachment.kind === "file" && isGeminiFileUri(attachment.fileUri)) {
    return attachment;
  }
  if (attachment.kind === "file" && attachment.fileUri.trim()) {
    const normalizedMime = normalizeMimeType(
      attachment.mimeType,
      attachment.fileUri,
    );
    if (isDirectGcsMediaAttachment(attachment.fileUri, normalizedMime)) {
      return {
        kind: "file",
        fileUri: attachment.fileUri,
        mimeType: normalizedMime,
        caption: attachment.caption,
      };
    }
    const { geminiUri, mimeType } = await uploadToGeminiFromUrl(
      attachment.fileUri,
      normalizedMime,
    );
    return {
      kind: "file",
      fileUri: geminiUri,
      mimeType,
      caption: attachment.caption,
    };
  }
  if (attachment.kind === "inline") {
    const { geminiUri, mimeType } = await uploadToGeminiFromFile(
      normalizeMimeType(attachment.mimeType, attachment.caption),
      attachment.dataBase64,
    );
    return {
      kind: "file",
      fileUri: geminiUri,
      mimeType,
      caption: attachment.caption,
    };
  }
  throw new Error(
    "File attachment missing fileUri or unsupported attachment kind",
  );
};
