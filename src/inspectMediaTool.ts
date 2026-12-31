import { encodeBase64 } from "./runtime.ts";
import { context, type Injection } from "@uri/inject";
import { z } from "zod/v4";
import {
  accessActiveTurnContext,
  getAgentSpec,
  getHistory,
  type HistoryEvent,
  inspectMediaCallIds,
  isRenderedToolAttachment,
  type MediaAttachment,
  pruneOldParticipantMedia,
  pruneOldToolResultMedia,
  sanitizeWindowBoundary,
  type Tool,
  type ToolReturn,
} from "./agent.ts";
import {
  applyCleanActiveMemoryDirectives,
  dropCompactedSettledSegments,
  segmentHistoryEvents,
} from "./compaction.ts";
import {
  defaultMaxMediaBytes,
  isValidMedia,
  safeFetchMediaBytes,
} from "./safeMediaFetch.ts";
import { defaultSegmentGapMs, inspectMediaUrlToolName } from "./utils.ts";

export { inspectMediaUrlToolName, isValidMedia };

export const defaultInspectMediaTimeoutMs = 30_000;

const inspectMediaTimeoutMsInjection: Injection<() => number> = context(
  () => defaultInspectMediaTimeoutMs,
);

export const injectInspectMediaTimeoutMs =
  inspectMediaTimeoutMsInjection.inject;
export const accessInspectMediaTimeoutMs =
  inspectMediaTimeoutMsInjection.access;

const inspectMediaEnabledInjection: Injection<() => boolean> = context(
  (): boolean => true,
);

export const injectInspectMediaEnabled = inspectMediaEnabledInjection.inject;
export const accessInspectMediaEnabled = inspectMediaEnabledInjection.access;

export const alreadyVisibleMediaMessage = (url: string): string =>
  `Media from ${url} is already visible in your active conversation context — inspect it directly without calling ${inspectMediaUrlToolName} again.`;

const attachmentMatchesImageUrl = (url: string) => (att: MediaAttachment) =>
  att.mimeType.startsWith("image/") &&
  ((att.kind === "inline" && att.caption === url) ||
    (att.kind === "file" && (att.fileUri === url || att.caption === url)));

const isRenderedToolAttachmentForUrl = (
  url: string,
  isInspectCall: boolean,
) =>
(att: MediaAttachment): boolean =>
  isRenderedToolAttachment(isInspectCall)(att) &&
  ((att.kind === "inline" && att.caption === url) ||
    (att.kind === "file" && (att.fileUri === url || att.caption === url)));

export type MediaVisibilityOptions = {
  settledGapMs?: number;
  settledTokenThreshold?: number;
  onlyUseCachedSummaries?: boolean;
  activeTurnStartedAt?: number;
  priorEventIds?: ReadonlySet<string>;
};

export const isMediaUrlAlreadyVisibleInHistory = async (
  history: HistoryEvent[],
  url: string,
  options?: MediaVisibilityOptions,
): Promise<boolean> => {
  const settledGapMs = options?.settledGapMs ?? defaultSegmentGapMs;
  const turnCtx = accessActiveTurnContext();
  const activeTurnStartedAt = options?.activeTurnStartedAt ??
    turnCtx?.startedAt;
  const priorEventIds = options?.priorEventIds ?? turnCtx?.priorEventIds;
  const cleaned = applyCleanActiveMemoryDirectives(
    sanitizeWindowBoundary(history),
  );
  const segments = segmentHistoryEvents(cleaned, settledGapMs);
  const visibleBeforePruning = await dropCompactedSettledSegments(
    segments,
    options?.settledTokenThreshold,
    options?.onlyUseCachedSummaries,
  );
  const activeEvents = pruneOldParticipantMedia(
    pruneOldToolResultMedia(visibleBeforePruning, undefined, {
      activeTurnStartedAt,
      priorEventIds,
    }),
    undefined,
    { settledGapMs, activeTurnStartedAt, priorEventIds },
  );
  const inspectIds = inspectMediaCallIds(activeEvents);
  return activeEvents.some((e) => {
    if (e.type === "participant_utterance") {
      return (e.attachments ?? []).some(attachmentMatchesImageUrl(url));
    }
    if (e.type === "tool_result") {
      const isInspectCall = Boolean(
        e.toolCallId && inspectIds.has(e.toolCallId),
      );
      return (e.attachments ?? []).some(
        isRenderedToolAttachmentForUrl(url, isInspectCall),
      );
    }
    return false;
  });
};

const fetchMedia = async (url: string, mimeType: string | undefined) => {
  const { bytes, mimeType: resolvedMimeType } = await safeFetchMediaBytes(url, {
    declaredMimeType: mimeType,
    timeoutMs: accessInspectMediaTimeoutMs(),
    maxBytes: defaultMaxMediaBytes,
    allowTextLike: false,
  });
  return { dataBase64: encodeBase64(bytes), mimeType: resolvedMimeType };
};

export const inspectMediaUrlTool: Tool<
  z.ZodObject<{
    url: z.ZodString;
    mimeType: z.ZodOptional<z.ZodString>;
  }>
> = {
  name: inspectMediaUrlToolName,
  description:
    "Fetch an image or video URL and make its visual content available to the model for inspection. Use this when a previous tool returned a media URL and you need to look at it before responding.",
  parameters: z.object({
    url: z.string().url().describe("The image or video URL to inspect"),
    mimeType: z.string().optional().describe(
      "Optional MIME type, e.g. image/png or video/mp4",
    ),
  }),
  handler: async ({ url, mimeType }) => {
    const spec = getAgentSpec();
    const history = await getHistory().catch((): HistoryEvent[] => []);
    if (
      await isMediaUrlAlreadyVisibleInHistory(history, url, {
        settledTokenThreshold: spec?.historyCompactionTokenThreshold,
        onlyUseCachedSummaries: Boolean(spec?.compactHistory),
      })
    ) {
      return alreadyVisibleMediaMessage(url);
    }
    const media = await fetchMedia(url, mimeType).catch((error: unknown) =>
      error instanceof Error ? error.message : String(error)
    );
    if (typeof media === "string") return media;
    const result: ToolReturn = {
      result: `Fetched media from ${url} (${media.mimeType}).`,
      attachments: [{
        kind: "inline",
        mimeType: media.mimeType,
        dataBase64: media.dataBase64,
        caption: url,
      }],
    };
    return result;
  },
};
