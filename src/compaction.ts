import {
  empty,
  head,
  join,
  last,
  map,
  nonempty,
  pipe,
  reverse,
  sortCompare,
  sum,
} from "gamla";
import { z } from "zod/v4";
import {
  accessTokenCounter,
  estimateHistoryTokensUpperBound,
  type HistoryEvent,
} from "./agent.ts";
import { makeCache } from "./cacher.ts";
import { genJson } from "./genJson.ts";
import { formatInternalSentTimestamp } from "./internalMessageMetadata.ts";
import {
  cleanActiveMemoryToolName,
  defaultSegmentGapMs,
  isContentBlockedError,
  setThinkingLevelToolName,
  summaryIdEndTimestamp,
} from "./utils.ts";

export type HistorySegment = {
  events: HistoryEvent[];
  start: number;
  end: number;
};

const sortEventsChronologically = sortCompare(
  (a: HistoryEvent, b: HistoryEvent) => a.timestamp - b.timestamp,
);

const isToolCall = (
  e: HistoryEvent,
): e is Extract<HistoryEvent, { type: "tool_call" }> => e.type === "tool_call";

const isToolResult = (
  e: HistoryEvent,
): e is Extract<HistoryEvent, { type: "tool_result" }> =>
  e.type === "tool_result";

const isConversationTurnEvent = (e: HistoryEvent): boolean =>
  e.type === "participant_utterance" ||
  e.type === "participant_edit_message" ||
  e.type === "own_utterance" ||
  e.type === "own_edit_message" ||
  e.type === "external_event" ||
  (e.type === "own_thought" && !e.modelMetadata);

export const hasInterveningConversationTurn = (
  events: HistoryEvent[],
  fromIndex: number,
  toIndex: number,
): boolean =>
  toIndex > fromIndex + 1 &&
  events.slice(fromIndex + 1, toIndex).some(isConversationTurnEvent);

export const groupToolCallPairs = (
  events: HistoryEvent[],
): HistoryEvent[][] => {
  const callIdToResults = new Map<string, HistoryEvent[]>();
  const firstResultIndexByCallId = new Map<string, number>();
  events.forEach((e, i) => {
    if (!isToolResult(e) || !e.toolCallId) return;
    const existing = callIdToResults.get(e.toolCallId);
    if (existing) {
      existing.push(e);
    } else {
      callIdToResults.set(e.toolCallId, [e]);
      firstResultIndexByCallId.set(e.toolCallId, i);
    }
  });
  const deferredGroupByResultId = new Map<string, HistoryEvent[]>();
  const matchedResultIds = new Set<string>();
  const deferredCallIds = new Set<string>();
  events.forEach((e, i) => {
    if (!isToolCall(e)) return;
    const results = callIdToResults.get(e.id);
    const firstResultIdx = firstResultIndexByCallId.get(e.id);
    if (
      results &&
      nonempty(results) &&
      firstResultIdx !== undefined &&
      hasInterveningConversationTurn(events, i, firstResultIdx)
    ) {
      deferredCallIds.add(e.id);
      deferredGroupByResultId.set(results[0].id, [e, ...results]);
      results.slice(1).forEach((r) => matchedResultIds.add(r.id));
    }
  });
  return events.reduce<HistoryEvent[][]>((result, e) => {
    if (matchedResultIds.has(e.id) || deferredCallIds.has(e.id)) return result;
    const deferredGroup = deferredGroupByResultId.get(e.id);
    if (deferredGroup) return [...result, deferredGroup];
    if (isToolCall(e)) {
      const results = callIdToResults.get(e.id);
      if (results && nonempty(results)) {
        results.forEach((r) => matchedResultIds.add(r.id));
        return [...result, [e, ...results]];
      }
      return [...result, [e]];
    }
    return [...result, [e]];
  }, []);
};

export const isCompactedSummaryText = (text: string): boolean =>
  text.startsWith("[This summary covers") ||
  text.startsWith("Past conversation history was compacted") ||
  text.startsWith("History compacted:") ||
  text.startsWith("[SYSTEM SUMMARY");

const isOwnUtterance = (e: HistoryEvent): boolean =>
  e.type === "own_utterance" || e.type === "own_edit_message";

const isParticipantUtterance = (e: HistoryEvent): boolean =>
  e.type === "participant_utterance" || e.type === "participant_edit_message";

const unansweredParticipantEventIds = (events: HistoryEvent[]): Set<string> => {
  const lastOwnIndex = events.findLastIndex(isOwnUtterance);
  return new Set(
    events.slice(lastOwnIndex + 1).filter(isParticipantUtterance).map((e) =>
      e.id
    ),
  );
};

// Segmentation results are cached per input-array identity (+gap): within one
// agent iteration several consumers segment the exact same history reference.
const segmentationCache = new WeakMap<
  HistoryEvent[],
  Map<number, HistorySegment[]>
>();

export const segmentHistoryEvents = (
  events: HistoryEvent[],
  gap: number,
): HistorySegment[] => {
  let perGap = segmentationCache.get(events);
  if (!perGap) {
    perGap = new Map();
    segmentationCache.set(events, perGap);
  }
  const cached = perGap.get(gap);
  if (cached) return cached;
  const segments = segmentHistoryEventsUncached(events, gap);
  perGap.set(gap, segments);
  return segments;
};

// O(n): each group is folded into the accumulating segment's unanswered-set
// only once, instead of recomputing the whole prefix's unanswered participants
// on every iteration.
const segmentHistoryEventsUncached = (
  events: HistoryEvent[],
  gap: number,
): HistorySegment[] => {
  if (empty(events)) return [];
  const sorted = sortEventsChronologically(events);
  const groups = groupToolCallPairs(sorted);
  const segments: HistorySegment[] = [];
  const unansweredIds = new Set<string>();
  const foldIntoUnanswered = (g: HistoryEvent[]) => {
    for (const e of g) {
      if (isOwnUtterance(e)) unansweredIds.clear();
      else if (isParticipantUtterance(e)) unansweredIds.add(e.id);
    }
  };
  let currentEvents = [...groups[0]];
  foldIntoUnanswered(groups[0]);
  for (let i = 1; i < groups.length; i++) {
    const group = groups[i];
    const gapOk = head(group).timestamp - last(currentEvents).timestamp >= gap;
    const prevIsSummary = currentEvents.every(isSummaryThought);
    const nextIsSummary = group.every(isSummaryThought);
    if (
      prevIsSummary ||
      nextIsSummary ||
      (gapOk && unansweredIds.size === 0 && currentEvents.length >= 2)
    ) {
      segments.push({
        events: currentEvents,
        start: head(currentEvents).timestamp,
        end: last(currentEvents).timestamp,
      });
      currentEvents = [];
      unansweredIds.clear();
    }
    currentEvents.push(...group);
    foldIntoUnanswered(group);
  }
  if (nonempty(currentEvents)) {
    segments.push({
      events: currentEvents,
      start: head(currentEvents).timestamp,
      end: last(currentEvents).timestamp,
    });
  }
  return segments;
};

export const eventToPlainText = (e: HistoryEvent): string =>
  e.type === "participant_utterance" || e.type === "own_utterance"
    ? e.text
    : e.type === "participant_edit_message" || e.type === "own_edit_message"
    ? `${
      e.type === "own_edit_message" ? "You" : e.name
    } edited a message: ${e.text}`
    : e.type === "tool_call"
    ? `TOOL CALL ${e.name} ${JSON.stringify(e.parameters)}`
    : e.type === "tool_result"
    ? `TOOL RESULT ${JSON.stringify(e.result)}`
    : e.type === "external_event"
    ? `EXTERNAL EVENT ${e.text}`
    : e.type === "own_thought"
    ? `OWN THOUGHT ${e.text}`
    : JSON.stringify(e);

const estimateSegmentTokens = async (
  { events }: HistorySegment,
): Promise<number> => await accessTokenCounter(events);

const makeSegmentFromEvents = (events: HistoryEvent[]): HistorySegment => ({
  events,
  start: head(events).timestamp,
  end: last(events).timestamp,
});

const trimSegmentToTokenBudget = async (
  maxTokens: number,
  { events }: HistorySegment,
) => {
  const sorted = sortEventsChronologically(events);
  const groups = groupToolCallPairs(sorted);
  const unansweredIds = unansweredParticipantEventIds(sorted);
  const isUnansweredGroup = (g: HistoryEvent[]) =>
    g.some((e) => unansweredIds.has(e.id));
  const mandatoryGroups = groups.filter(isUnansweredGroup);
  const mandatoryTokensList = await Promise.all(
    mandatoryGroups.map((group) => accessTokenCounter(group)),
  );
  const mandatoryTokens = sum(mandatoryTokensList);

  const reversedGroups = [...groups].reverse();
  const groupTokensList = await Promise.all(
    reversedGroups.map((group) => accessTokenCounter(group)),
  );
  const keptGroups = new Set<HistoryEvent[]>(mandatoryGroups);
  let tokens = mandatoryTokens;
  for (let i = 0; i < reversedGroups.length; i++) {
    const group = reversedGroups[i];
    if (keptGroups.has(group)) continue;
    const groupTokens = groupTokensList[i];
    if (
      tokens + groupTokens > maxTokens &&
      keptGroups.size > mandatoryGroups.length
    ) {
      break;
    }
    keptGroups.add(group);
    tokens += groupTokens;
  }
  const kept = groups.filter((g) => keptGroups.has(g));
  const keptEvents = kept.flatMap((g) => g);
  const keptIds = new Set(keptEvents.map((e) => e.id));
  return {
    kept: keptEvents,
    overflow: sorted.filter((e) => !keptIds.has(e.id)),
    keptTokens: tokens,
  };
};

// Fraction of the compaction TRIGGER threshold that history is compacted DOWN
// to when compaction fires. Using the trigger value itself as the retention
// budget pins history permanently at the ceiling: it grows a little, trips the
// trigger, gets trimmed right back to the ceiling, and every subsequent model
// call re-sends a near-ceiling history. Retaining a small fraction gives real
// headroom so compaction is infrequent and the per-call input stays small.
export const compactionRetentionRatio = 0.1;

export { defaultSegmentGapMs };
export const defaultSettledHistoryTokenThreshold = 6_000;
export const defaultSummaryRollupTokenThreshold = 4_000;
export const maxRetainedSummaryCount = 5;

const isSkillLifecycleCall = (e: HistoryEvent): boolean =>
  e.type === "tool_call" &&
  (e.name === "learn_skill" ||
    e.name === "unlearn_skill" ||
    e.name === setThinkingLevelToolName);

const isSkillLifecycleEventIn =
  (allEvents: HistoryEvent[]) => (e: HistoryEvent): boolean =>
    isSkillLifecycleCall(e) ||
    (e.type === "tool_result" &&
      Boolean(
        e.toolCallId &&
          allEvents.some((x) =>
            x.id === e.toolCallId && isSkillLifecycleCall(x)
          ),
      ));

export const isSummaryThought = (e: HistoryEvent): boolean =>
  e.type === "own_thought" &&
  (e.id.startsWith("summary-") || isCompactedSummaryText(e.text));

export const selectSummariesForRollup = async (
  summaries: HistoryEvent[],
  tokenThreshold: number = defaultSummaryRollupTokenThreshold,
  maxCount: number = maxRetainedSummaryCount,
): Promise<HistoryEvent[]> => {
  if (summaries.length < 2) return [];
  const totalTokens = await accessTokenCounter(summaries);
  if (summaries.length <= maxCount && totalTokens <= tokenThreshold) return [];
  if (summaries.length >= 3) {
    const newestTokens = await accessTokenCounter([
      summaries[summaries.length - 1],
    ]);
    if (newestTokens < Math.floor(tokenThreshold * 0.75)) {
      return summaries.slice(0, -1);
    }
  }
  return summaries;
};

export const shouldRollUpSummaries = async (
  history: HistoryEvent[],
  tokenThreshold: number = defaultSummaryRollupTokenThreshold,
  maxCount: number = maxRetainedSummaryCount,
): Promise<boolean> => {
  const summaries = history.filter(isSummaryThought);
  if (summaries.length < 2) return false;
  if (summaries.length > maxCount) return true;
  return (await accessTokenCounter(summaries)) > tokenThreshold;
};

const segmentNeedsCompaction = (events: HistoryEvent[]): boolean => {
  const nonSkill = events.filter((e) => !isSkillLifecycleEventIn(events)(e));
  return nonempty(nonSkill) && !nonSkill.every(isSummaryThought);
};

export const shouldCompactHistory = async (
  threshold: number,
  history: HistoryEvent[],
  totalTokens: number,
  segmentGapMs: number = defaultSegmentGapMs,
  settledThreshold: number = defaultSettledHistoryTokenThreshold,
  summaryRollupTokenThreshold?: number,
): Promise<boolean> => {
  if (summaryRollupTokenThreshold !== undefined) {
    if (await shouldRollUpSummaries(history, summaryRollupTokenThreshold)) {
      return true;
    }
    const uncompacted = history.filter((e) => !isSummaryThought(e));
    if ((await accessTokenCounter(uncompacted)) > threshold) return true;
  } else if (totalTokens > threshold) {
    return true;
  }
  const segments = segmentHistoryEvents(history, segmentGapMs);
  if (segments.length <= 1) return false;
  const uncompactedPastSegments = segments
    .slice(0, -1)
    .filter((s) => segmentNeedsCompaction(s.events));
  if (empty(uncompactedPastSegments)) return false;
  const pastTokensList = await Promise.all(
    uncompactedPastSegments.map((s) => accessTokenCounter(s.events)),
  );
  return sum(pastTokensList) > settledThreshold;
};

export const compactionRetentionTokens = (triggerTokens: number): number =>
  Math.floor(triggerTokens * compactionRetentionRatio);

export const partitionSegments = async (
  maxTokens: number,
  segments: HistorySegment[],
): Promise<{ kept: HistorySegment[]; toSummarize: HistorySegment[] }> => {
  const segmentsNewestFirst = reverse(segments);
  const kept: HistorySegment[] = [];
  let used = 0;
  let newestOverflow: HistorySegment | null = null;

  for (let i = 0; i < segmentsNewestFirst.length; i++) {
    const seg = segmentsNewestFirst[i];
    const tks = await estimateSegmentTokens(seg);
    if (i === 0) {
      if (tks <= maxTokens) {
        kept.push(seg);
        used = tks;
      } else {
        const trimmed = await trimSegmentToTokenBudget(maxTokens, seg);
        kept.push(makeSegmentFromEvents(trimmed.kept));
        used = trimmed.keptTokens;
        if (!empty(trimmed.overflow)) {
          newestOverflow = makeSegmentFromEvents(trimmed.overflow);
        }
      }
    } else {
      if (used + tks > maxTokens) {
        break;
      } else {
        kept.push(seg);
        used += tks;
      }
    }
  }

  const keptChronological = reverse(kept);
  const keptIds = new Set(
    keptChronological.flatMap((s) => s.events.map((e) => e.id)),
  );
  const toSummarize = [
    ...segments.filter((s) => !s.events.some((e) => keptIds.has(e.id))),
    ...(newestOverflow ? [newestOverflow] : []),
  ];
  return { kept: keptChronological, toSummarize };
};

export const eventsToPlainText: (events: HistoryEvent[]) => string = pipe(
  map(eventToPlainText),
  join("\n\n"),
);

const structuredSummarySchema = z.object({
  entities: z.string().describe(
    "Key people, organizations, or named things mentioned. One line per entity. Max 50 words.",
  ),
  decisions: z.string().describe(
    "Agreements, choices, or conclusions reached during the conversation. Max 150 words.",
  ),
  actions: z.string().describe(
    "Actions taken via tools or by the assistant, with outcomes. Max 150 words.",
  ),
  pendingItems: z.string().describe(
    "Open questions, unresolved requests, or next steps the user expects. Max 150 words.",
  ),
  abandonedItems: z.string().describe(
    "Proposals, suggestions, or options that were raised but the user moved on from without confirming or rejecting. Include the specific name of the abandoned item and why it was not pursued. Max 150 words.",
  ),
  context: z.string().describe(
    "Any other important context needed to continue the conversation coherently, including cumulative user progress (places/items already visited, completed, tried, or recommended) and standing preferences or exclusions so the assistant never repeats already-completed suggestions. CRITICAL: Do NOT declare the dates/times of this historical segment as the 'current' simulated date, 'today', or 'now', as this summary will be read in the future where those dates are in the past. If you must describe dates, refer to them explicitly as the dates of the segment (e.g., 'The segment took place on May 5, 2026'). Max 150 words.",
  ),
});

const formatStructuredSummary = ({
  entities,
  decisions,
  actions,
  pendingItems,
  abandonedItems,
  context,
}: z.infer<typeof structuredSummarySchema>): string =>
  [
    "Past conversation history was compacted into a structured summary.",
    "",
    "## Key Entities",
    entities,
    "",
    "## Decisions & Agreements",
    decisions,
    "",
    "## Actions Taken",
    actions,
    "",
    "## Pending Items",
    pendingItems,
    "",
    "## Abandoned Items",
    abandonedItems,
    "",
    "## Context",
    context,
  ].join("\n");

const summarizePrompt =
  `Summarize the following conversation into structured sections. Write from the assistant's perspective. Be concise but preserve all important details, especially names, numbers, and specific facts that would be needed to continue the conversation.

Critical length constraints to prevent response truncation:
- Every section must be brief, dense, and highly compacted.
- Maximum 50 words for Key Entities.
- Maximum 150 words per section for Decisions, Actions, Pending Items, Abandoned Items, and Context.

Critical anti-fabrication rules:
- Use ONLY information that is explicitly present in the source events. Never introduce specific proper-noun entities (hotel names, person names, document titles, restaurant or landmark names, brand names, etc.) that the source did not state.
- If the source refers to something generically (e.g. "the user's hotel", "the document she sent", "the second hotel near X", "the photography museum"), preserve that generic phrasing verbatim. Do NOT upgrade a generic reference into a specific name even if you can guess what it might be.
- Any section may be empty or contain only generic descriptions. Empty/generic is strictly better than invented specifics. An empty section is a correct answer when the source contained no concrete items for it.
- When in doubt about whether a name appeared in the source, leave it out.

Important rules for Pending Items vs Abandoned Items:
- If the user explicitly confirmed or rejected a proposal, note that in Decisions.
- If the user moved on to a different topic or chose an alternative WITHOUT explicitly confirming or rejecting a proposal, treat the original proposal as ABANDONED (put it in Abandoned Items, not Pending Items).
- Only put something in Pending Items if there is a clear open question, unresolved request, or next step the user still expects.
- Never keep a specific proposal as pending just because the user did not explicitly say no to it.
- If a "[Subsequent Retained Events]" section is provided after the segment, use it ONLY to verify which steps were already completed later in the conversation. Do NOT summarize those subsequent events, and NEVER list any action, tool call, notification, or reply under Pending Items if it was already completed in those subsequent events.

Important rules for Cumulative Progress & Avoiding Repeated Recommendations:
- Explicitly preserve any places, activities, media, or items the user stated they already visited, completed, tried, or ruled out, as well as specific recommendations already given, under Decisions or Context so future turns do not recommend them again.

Critical Date and Time Grounding Rules:
- NEVER refer to the timestamps, dates, or days of this conversation segment as "the current simulated date", "the current date", "today", or "now" under Decisions, Context, or any other section.
- Because this summary is saved as a historical record and will be read in future conversation turns where this segment is in the past, absolute dates from the segment must always be described as past historical events (e.g., "The user inquired about events on Tuesday, May 5, 2026", instead of "Today is Tuesday, May 5, 2026").
- The assistant runs in real-time in the future, so framing a historical date as "today" or "now" will severely confuse the agent's temporal grounding on its subsequent turns.`;

const summarizePlainText = async (text: string): Promise<string> =>
  formatStructuredSummary(
    await genJson(
      { provider: "google", tier: "pro", disableThinking: true },
      summarizePrompt,
      structuredSummarySchema,
    )(text),
  );

export const contentPolicyFilteredNotice =
  "Omitted due to content safety policy";
export const contentPolicyFilteredContext =
  "This conversation segment was omitted from detailed summarization due to content safety policy restrictions.";

export const fallbackContentFilteredSummary = (): string =>
  formatStructuredSummary({
    entities: contentPolicyFilteredNotice,
    decisions: contentPolicyFilteredNotice,
    actions: contentPolicyFilteredNotice,
    pendingItems: "",
    abandonedItems: "",
    context: contentPolicyFilteredContext,
  });

const isToolEvent = (e: HistoryEvent): boolean =>
  e.type === "tool_call" || e.type === "tool_result";

const inMemorySummaryCache = new Map<string, Promise<string>>();

const maxSubsequentCondensedEvents = 20;
const maxSubsequentToolParamChars = 300;
const maxSubsequentResultChars = 300;
const maxSubsequentUtteranceChars = 400;
const maxSubsequentContextChars = 4_000;

const condenseSubsequentEvent = (e: HistoryEvent): string | null => {
  if (e.type === "tool_call") {
    if (
      e.name === setThinkingLevelToolName ||
      e.name === cleanActiveMemoryToolName ||
      e.name === "learn_skill" ||
      e.name === "unlearn_skill"
    ) {
      return null;
    }
    const args = JSON.stringify(e.parameters ?? {}).slice(
      0,
      maxSubsequentToolParamChars,
    );
    return `TOOL CALL ${e.name} ${args}`;
  }
  if (e.type === "tool_result") {
    const res = e.result.trim();
    return res ? `TOOL RESULT ${res.slice(0, maxSubsequentResultChars)}` : null;
  }
  if (e.type === "own_utterance" || e.type === "own_edit_message") {
    const text = e.text.trim();
    return text
      ? `ASSISTANT REPLY ${text.slice(0, maxSubsequentUtteranceChars)}`
      : null;
  }
  if (e.type === "own_reaction") {
    return `ASSISTANT REACTION ${e.reaction}`;
  }
  return null;
};

const formatSubsequentEventsContext = (
  subsequentEvents?: HistoryEvent[],
): string => {
  if (!subsequentEvents || empty(subsequentEvents)) return "";
  const lines = subsequentEvents
    .map(condenseSubsequentEvent)
    .filter((line): line is string => line !== null)
    .slice(-maxSubsequentCondensedEvents);
  if (empty(lines)) return "";
  const body = lines.join("\n").slice(0, maxSubsequentContextChars);
  return `\n\n[Subsequent Retained Events — already kept verbatim after this segment; do NOT summarize these, and NEVER list any action, tool call, notification, or reply already completed here under Pending Items]\n${body}`;
};

const buildSummaryInputText = (
  events: HistoryEvent[],
  subsequentEvents?: HistoryEvent[],
): string =>
  `${eventsToPlainText(events)}${
    formatSubsequentEventsContext(subsequentEvents)
  }`;

export const summarizeEvents = async (
  events: HistoryEvent[],
  subsequentEvents?: HistoryEvent[],
): Promise<string> => {
  const plainText = buildSummaryInputText(events, subsequentEvents);
  const existing = inMemorySummaryCache.get(plainText);
  if (existing) return existing;

  const cachedSummarize = makeCache("settled-session-summaries-v2")(
    (text: string) => summarizePlainText(text),
  );
  try {
    const promise = cachedSummarize(plainText);
    inMemorySummaryCache.set(plainText, promise);
    return await promise;
  } catch (error) {
    inMemorySummaryCache.delete(plainText);
    if (!isContentBlockedError(error)) throw error;
    const nonToolEvents = events.filter((e) => !isToolEvent(e));
    const nonToolSubsequent = subsequentEvents?.filter((e) => !isToolEvent(e));
    if (nonempty(nonToolEvents) && nonToolEvents.length < events.length) {
      try {
        const recovered = await summarizeEvents(
          nonToolEvents,
          nonToolSubsequent,
        );
        inMemorySummaryCache.set(plainText, Promise.resolve(recovered));
        return recovered;
      } catch (innerError) {
        if (!isContentBlockedError(innerError)) throw innerError;
      }
    }
    const fallback = fallbackContentFilteredSummary();
    inMemorySummaryCache.set(plainText, Promise.resolve(fallback));
    return fallback;
  }
};

const formatSegmentRange = (start: number, end: number, timezone: string) => {
  const startStr = formatInternalSentTimestamp(start, timezone);
  const endStr = formatInternalSentTimestamp(end, timezone);
  return `[This summary covers the period from ${startStr} to ${endStr}]`;
};

export const summarizeSegmentToHistoryEvent = (
  timezone: string,
  subsequentEvents?: HistoryEvent[],
) =>
async (
  segment: HistorySegment,
): Promise<HistoryEvent & { type: "own_thought"; text: string }> => {
  const summaryText = await summarizeEvents(segment.events, subsequentEvents);
  const rangeHeader = formatSegmentRange(segment.start, segment.end, timezone);
  return {
    id: `summary-${segment.start}-${segment.end}`,
    type: "own_thought",
    text: `${rangeHeader}\n\n${summaryText}`,
    timestamp: segment.start,
    isOwn: true,
  };
};

export const rollUpSummaryEvents = (timezone: string) =>
(
  summaryEvents: HistoryEvent[],
): Promise<HistoryEvent & { type: "own_thought"; text: string }> => {
  const sorted = [...summaryEvents].sort((a, b) => a.timestamp - b.timestamp);
  const start = sorted[0].timestamp;
  const end = sorted.reduce(
    (max, e) => Math.max(max, summaryIdEndTimestamp(e.id) ?? e.timestamp),
    start,
  );
  return summarizeSegmentToHistoryEvent(timezone)({
    start,
    end,
    events: sorted,
  });
};

const hasCachedSegmentSummary = (segment: HistorySegment): boolean =>
  inMemorySummaryCache.has(eventsToPlainText(segment.events));

const getCachedSegmentSummaryEvent = (
  timezone: string,
  segment: HistorySegment,
):
  | Promise<HistoryEvent & { type: "own_thought"; text: string }>
  | undefined => {
  const plainText = eventsToPlainText(segment.events);
  const cachedPromise = inMemorySummaryCache.get(plainText);
  if (!cachedPromise) return undefined;
  return cachedPromise.then((summaryText) => ({
    id: `summary-${segment.start}-${segment.end}`,
    type: "own_thought" as const,
    text: `${
      formatSegmentRange(segment.start, segment.end, timezone)
    }\n\n${summaryText}`,
    timestamp: segment.start,
    isOwn: true,
  }));
};

export const dropCompactedSettledSegments = async (
  segments: HistorySegment[],
  settledTokenThreshold: number = defaultSettledHistoryTokenThreshold,
  onlyUseCachedSummaries: boolean = false,
): Promise<HistoryEvent[]> => {
  if (empty(segments)) return [];
  if (segments.length === 1) return segments[0].events;

  const settledSegments = segments.slice(0, -1);
  const activeSegment = segments[segments.length - 1];

  const settledUpperBound = sum(
    settledSegments.map((s) => estimateHistoryTokensUpperBound(s.events)),
  );
  if (
    settledUpperBound < settledTokenThreshold ||
    (onlyUseCachedSummaries && !settledSegments.some(hasCachedSegmentSummary))
  ) {
    return [
      ...settledSegments.flatMap((s) => s.events),
      ...activeSegment.events,
    ];
  }

  const pastTokensList = await Promise.all(
    settledSegments.map((s) => accessTokenCounter(s.events)),
  );
  const shouldCompactSettled = sum(pastTokensList) >= settledTokenThreshold;

  const visibleSettled = settledSegments.flatMap((seg, idx) =>
    shouldCompactSettled &&
      pastTokensList[idx] >= 500 &&
      segmentNeedsCompaction(seg.events) &&
      (!onlyUseCachedSummaries || hasCachedSegmentSummary(seg))
      ? seg.events.filter(isSkillLifecycleEventIn(seg.events))
      : seg.events
  );

  return [...visibleSettled, ...activeSegment.events];
};

export const projectSettledSessions = async (
  segments: HistorySegment[],
  settledTokenThreshold: number = defaultSettledHistoryTokenThreshold,
  timezone: string = "UTC",
  onlyUseCachedSummaries: boolean = false,
): Promise<HistoryEvent[]> => {
  if (empty(segments)) return [];
  if (segments.length === 1) return segments[0].events;

  const settledSegments = segments.slice(0, -1);
  const activeSegment = segments[segments.length - 1];

  const settledUpperBound = sum(
    settledSegments.map((s) => estimateHistoryTokensUpperBound(s.events)),
  );
  if (
    settledUpperBound < settledTokenThreshold ||
    (onlyUseCachedSummaries &&
      !settledSegments.some((seg) =>
        Boolean(getCachedSegmentSummaryEvent(timezone, seg))
      ))
  ) {
    return [
      ...settledSegments.flatMap((s) => s.events),
      ...activeSegment.events,
    ];
  }

  const pastTokensList = await Promise.all(
    settledSegments.map((s) => accessTokenCounter(s.events)),
  );
  const totalSettledTokens = sum(pastTokensList);
  const shouldCompactSettled = totalSettledTokens >= settledTokenThreshold;

  const processedSettled = await Promise.all(
    settledSegments.map(async (seg, idx) => {
      const segTokens = pastTokensList[idx];
      if (
        shouldCompactSettled &&
        segTokens >= 500 &&
        segmentNeedsCompaction(seg.events)
      ) {
        if (onlyUseCachedSummaries) {
          const cachedSummary = getCachedSegmentSummaryEvent(timezone, seg);
          if (!cachedSummary) return seg.events;
          const summary = await cachedSummary;
          const skillEvents = seg.events.filter(
            isSkillLifecycleEventIn(seg.events),
          );
          return [summary, ...skillEvents];
        }
        const summary = await summarizeSegmentToHistoryEvent(timezone)(seg);
        const skillEvents = seg.events.filter(
          isSkillLifecycleEventIn(seg.events),
        );
        return [summary, ...skillEvents];
      }
      return seg.events;
    }),
  );

  return [...processedSettled.flat(), ...activeSegment.events];
};

export type CleanMemoryDirective = {
  toolCallId: string;
  start: number;
  end: number;
  startTimeStr: string;
  endTimeStr: string;
  summary?: string;
  toolCallTimestamp: number;
};

export const parseCleanMemoryDirectives = (
  events: HistoryEvent[],
): CleanMemoryDirective[] => {
  const directives: CleanMemoryDirective[] = [];
  for (const event of events) {
    if (
      event.type !== "tool_call" || event.name !== cleanActiveMemoryToolName
    ) {
      continue;
    }
    const resultEvent = events.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === event.id,
    );
    if (!resultEvent || typeof resultEvent.result !== "string") continue;
    const isSuccess =
      resultEvent.result.startsWith("Successfully summarized") ||
      resultEvent.result.startsWith("Successfully deleted");
    if (!isSuccess) continue;

    // deno-lint-ignore no-explicit-any
    const params = event.parameters as any;
    const startStr = typeof params?.start_time === "string"
      ? params.start_time
      : "";
    const endStr = typeof params?.end_time === "string" ? params.end_time : "";
    const summary = typeof params?.summary === "string" && params.summary.trim()
      ? params.summary.trim()
      : undefined;

    const start = Date.parse(startStr);
    const end = Date.parse(endStr);
    if (Number.isNaN(start) || Number.isNaN(end) || start > end) continue;

    directives.push({
      toolCallId: event.id,
      start,
      end,
      startTimeStr: startStr,
      endTimeStr: endStr,
      summary,
      toolCallTimestamp: event.timestamp,
    });
  }
  return directives.sort((a, b) => a.toolCallTimestamp - b.toolCallTimestamp);
};

const isDirectCleanCandidate = (
  directive: {
    start: number;
    end: number;
    toolCallTimestamp?: number;
    toolCallId?: string;
  },
  event: HistoryEvent,
): boolean =>
  event.type !== "participant_utterance" &&
  !(event.type === "tool_call" && event.name === setThinkingLevelToolName) &&
  !(event.type === "tool_result" &&
    typeof event.toolCallId === "string" &&
    event.toolCallId.startsWith("auto-thinking-")) &&
  event.timestamp >= directive.start &&
  event.timestamp <= directive.end &&
  (directive.toolCallTimestamp === undefined ||
    event.timestamp < directive.toolCallTimestamp) &&
  event.id !== directive.toolCallId &&
  !(event.type === "tool_result" && event.toolCallId === directive.toolCallId);

const isSameTurnToolPair = (
  events: HistoryEvent[],
  callId: string,
): boolean => {
  const callIdx = events.findIndex(
    (e) => e.type === "tool_call" && e.id === callId,
  );
  const resIdx = events.findIndex(
    (e) => e.type === "tool_result" && e.toolCallId === callId,
  );
  if (callIdx === -1 || resIdx === -1) return true;
  return !hasInterveningConversationTurn(
    events,
    Math.min(callIdx, resIdx),
    Math.max(callIdx, resIdx),
  );
};

const collectCleanTargetCallIds = (
  events: HistoryEvent[],
  directive: {
    start: number;
    end: number;
    toolCallTimestamp?: number;
    toolCallId?: string;
  },
): Set<string> =>
  new Set(
    events
      .filter((event) => isDirectCleanCandidate(directive, event))
      .flatMap((event) =>
        event.type === "tool_call" && isSameTurnToolPair(events, event.id)
          ? [event.id]
          : event.type === "tool_result" &&
              event.toolCallId &&
              event.toolCallId !== directive.toolCallId &&
              isSameTurnToolPair(events, event.toolCallId)
          ? [event.toolCallId]
          : []
      ),
  );

const isCleanTargetEvent = (
  events: HistoryEvent[],
  directive: {
    start: number;
    end: number;
    toolCallTimestamp?: number;
    toolCallId?: string;
  },
  targetCallIds: Set<string>,
  event: HistoryEvent,
): boolean => {
  if (
    event.type === "tool_call" &&
    !targetCallIds.has(event.id) &&
    !isSameTurnToolPair(events, event.id)
  ) {
    return false;
  }
  if (
    event.type === "tool_result" &&
    event.toolCallId &&
    !targetCallIds.has(event.toolCallId) &&
    !isSameTurnToolPair(events, event.toolCallId)
  ) {
    return false;
  }
  return (
    isDirectCleanCandidate(directive, event) ||
    (event.type === "tool_call" && targetCallIds.has(event.id)) ||
    (event.type === "tool_result" &&
      Boolean(event.toolCallId && targetCallIds.has(event.toolCallId)))
  );
};

const applyOneCleanDirective = (
  events: HistoryEvent[],
  directive: CleanMemoryDirective,
): HistoryEvent[] => {
  const targetCallIds = collectCleanTargetCallIds(events, directive);
  let placedSummary = false;
  const result: HistoryEvent[] = [];
  for (const event of events) {
    if (isCleanTargetEvent(events, directive, targetCallIds, event)) {
      if (directive.summary && !placedSummary) {
        result.push({
          id: `clean-summary-${directive.toolCallId}`,
          type: "own_thought",
          isOwn: true,
          text:
            `[SYSTEM SUMMARY of events from ${directive.startTimeStr} to ${directive.endTimeStr}]: ${directive.summary}`,
          timestamp: directive.start,
        });
        placedSummary = true;
      }
      continue;
    }
    result.push(event);
  }
  return result;
};

export const applyCleanActiveMemoryDirectives = (
  events: HistoryEvent[],
): HistoryEvent[] => {
  const directives = parseCleanMemoryDirectives(events);
  if (empty(directives)) return events;
  return directives.reduce(applyOneCleanDirective, events);
};

export const cleanActiveMemoryToolRaw = (
  getHistory: () => Promise<HistoryEvent[]>,
) => ({
  name: cleanActiveMemoryToolName,
  description:
    "Clean up your active conversation history by deleting or summarizing a specific time span. Excellent for compressing a series of failed trials or redundant logs into a single summary line. User messages (participant_utterance) within the span are automatically preserved.",
  parameters: z.object({
    start_time: z.string().describe(
      "The exact timestamp of the first event in the span to clean, e.g. 'Jun 21, 2026, 1:10 AM' or '2026-06-21T01:10:00Z'. User utterances in the span are automatically excluded and preserved.",
    ),
    end_time: z.string().describe(
      "The exact timestamp of the last event in the span to clean, e.g. 'Jun 21, 2026, 1:15 AM' or '2026-06-21T01:15:00Z'. User utterances in the span are automatically excluded and preserved.",
    ),
    summary: z.string().optional().describe(
      "Optional. A short 1-line description of what transpired during that time span to replace the verbose logs. If omitted, the entire time span is permanently deleted.",
    ),
  }),
  handler: async ({ start_time, end_time, summary }: {
    start_time: string;
    end_time: string;
    summary?: string;
  }) => {
    const start = Date.parse(start_time);
    const end = Date.parse(end_time);
    if (Number.isNaN(start) || Number.isNaN(end)) {
      return "Invalid date format provided for start_time or end_time.";
    }
    if (start > end) {
      return "start_time cannot be greater than end_time.";
    }

    const history = await getHistory();
    const inSpan = history.filter(
      (e) => e.timestamp >= start && e.timestamp <= end,
    );
    if (empty(inSpan)) {
      return "No events found within the specified time range. Check your timestamps and try again.";
    }

    const spanBounds = { start, end };
    const targetCallIds = collectCleanTargetCallIds(history, spanBounds);
    const match = history.filter((e) =>
      isCleanTargetEvent(history, spanBounds, targetCallIds, e)
    );
    if (empty(match)) {
      return "Memory cleanup aborted: You cannot delete or summarize user messages (participant_utterance). Only select time spans containing tool results, tool calls, or thoughts.";
    }

    const removedSkillNames: string[] = [];
    for (const e of match) {
      if (e.type === "tool_call" && e.name === "learn_skill") {
        // deno-lint-ignore no-explicit-any
        const skillName = (e.parameters as any)?.skillName;
        if (skillName) {
          removedSkillNames.push(skillName);
        }
      }
    }

    let resultMsg = "";
    if (summary) {
      resultMsg =
        `Successfully summarized ${match.length} events from ${start_time} to ${end_time} with summary: "${summary}"`;
    } else {
      resultMsg =
        `Successfully deleted ${match.length} events from ${start_time} to ${end_time}.`;
    }

    if (removedSkillNames.length > 0) {
      const uniqueNames = [...new Set(removedSkillNames)];
      resultMsg +=
        `\n\n⚠️ NOTE: This memory cleanup has permanently removed the following active skills from your system prompt: ${
          uniqueNames.join(", ")
        }. If you still need to use any of these skills, you must call "learn_skill" on them again to reload their tools and instructions.`;
    }

    return resultMsg;
  },
});
