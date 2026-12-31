import { AsyncLocalStorage } from "node:async_hooks";
import { empty, nonempty } from "gamla";
import { z } from "zod/v4";
import {
  accessHistory,
  accessOutputEvent,
  accessRunAbortSignal,
  type AgentSpec,
  callToResult,
  createSkillTools,
  deduplicateSkills,
  doNothingEvent,
  doNothingTool,
  doNothingToolName,
  formatParticipantUtterance,
  generateId,
  getSpecForTurn,
  getStreamChunk,
  getStreamThinkingChunk,
  type HistoryEvent,
  isRecord,
  learnSkillToolName,
  type MediaAttachment,
  neutralizeControlPrefixes,
  noResponseTag,
  ownUtteranceTurn,
  participantMessagePrefix,
  qualifiedToolName,
  referenceToolName,
  sanitizeParticipantName,
  type Skill,
  type Tool,
  toolResultTurn,
  toolUseTurn,
} from "./agent.ts";
import {
  type HarnessClientMessage,
  type HarnessEndpoint,
  type HarnessErrorKind,
  type HarnessToolDefinition,
  stableHash,
} from "./harnessProtocol.ts";
import { zodToCompactTypingString } from "./toolTyping.ts";

export type HarnessTransportConfig = {
  kind: "harness";
  endpoint: HarnessEndpoint;
  conversationKey: string;
  model?: string;
  effort?: string;
  allowLocalTools?: boolean;
  turnTimeoutMs?: number;
};

export type HarnessTurnError = Error & {
  harnessErrorKind: HarnessErrorKind;
};

const createHarnessTurnError = (
  message: string,
  kind: HarnessErrorKind,
): HarnessTurnError =>
  Object.assign(new Error(message), { harnessErrorKind: kind });

export const isHarnessTurnError = (
  error: unknown,
): error is HarnessTurnError =>
  error instanceof Error &&
  "harnessErrorKind" in error &&
  typeof error.harnessErrorKind === "string";

const formatTimestamp = (timestampMs: number, timezoneIANA: string): string => {
  try {
    return new Intl.DateTimeFormat("en-CA", {
      timeZone: timezoneIANA,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(new Date(timestampMs));
  } catch {
    return new Date(timestampMs).toISOString();
  }
};

const sanitizeInlineTranscriptText = (text: string): string =>
  neutralizeControlPrefixes(text).replace(/\n+/g, " ");

const formatAttachments = (attachments?: MediaAttachment[]): string =>
  !attachments || empty(attachments) ? "" : " " +
    attachments
      .map((a) => {
        const caption = a.caption
          ? sanitizeInlineTranscriptText(a.caption)
          : "";
        return a.kind === "file"
          ? `[Attachment (${a.mimeType}): ${
            sanitizeInlineTranscriptText(a.fileUri)
          }${caption ? ` — ${caption}` : ""}]`
          : `[Attachment (${a.mimeType})${caption ? `: ${caption}` : ""}]`;
      })
      .join(" ");

const serializeToolResultForTranscript = (result: unknown): string => {
  const raw = typeof result === "string" ? result : JSON.stringify(result);
  return raw.length > 4000 ? `${raw.slice(0, 4000)}… [truncated]` : raw;
};

export const formatHistoryEventForHarness = (
  timezoneIANA: string,
) =>
(event: HistoryEvent): string | null => {
  const ts = formatTimestamp(event.timestamp, timezoneIANA);
  if (event.type === "participant_utterance") {
    const framed = formatParticipantUtterance(event.name, event.text) ||
      `${participantMessagePrefix} ${sanitizeParticipantName(event.name)}]:`;
    return `[${ts}] ${framed}${formatAttachments(event.attachments)}`;
  }
  if (event.type === "participant_edit_message") {
    return `[${ts}] ${participantMessagePrefix} ${
      sanitizeParticipantName(event.name)
    }] (edited): ${neutralizeControlPrefixes(event.text)}${
      formatAttachments(event.attachments)
    }`;
  }
  if (event.type === "own_utterance") {
    return `[${ts}] Assistant: ${event.text}`;
  }
  if (event.type === "own_edit_message") {
    return `[${ts}] Assistant (edited): ${event.text}`;
  }
  if (event.type === "do_nothing") {
    return `[${ts}] Assistant: [stayed silent${
      event.text ? `: ${event.text}` : ""
    }]`;
  }
  if (event.type === "external_event") {
    return `[${ts}] External event: ${event.text}${
      formatAttachments(event.attachments)
    }`;
  }
  if (event.type === "tool_call") {
    return `[${ts}] Tool call ${event.name}(${
      JSON.stringify(event.parameters)
    })`;
  }
  if (event.type === "tool_result") {
    return `[${ts}] Tool result (${event.toolCallId ?? event.id}): ${
      neutralizeControlPrefixes(serializeToolResultForTranscript(event.result))
    }`;
  }
  if (event.type === "own_thought") {
    return event.text.startsWith("Summary of earlier")
      ? `[${ts}] Conversation summary: ${event.text}`
      : null;
  }
  return null;
};

export const formatHistoryForHarness = (
  events: HistoryEvent[],
  timezoneIANA: string,
): string =>
  events
    .map(formatHistoryEventForHarness(timezoneIANA))
    .filter((line): line is string => line !== null)
    .join("\n");

const isAssistantTurnBoundary = (event: HistoryEvent): boolean =>
  event.type === "own_utterance" || event.type === "do_nothing";

export const splitHistoryPrefixAndDelta = (
  events: HistoryEvent[],
): { prefix: HistoryEvent[]; delta: HistoryEvent[] } => {
  const lastBoundaryIdx = events.reduce(
    (lastIdx, event, idx) => (isAssistantTurnBoundary(event) ? idx : lastIdx),
    -1,
  );
  if (lastBoundaryIdx === -1) {
    return { prefix: [], delta: events };
  }
  return {
    prefix: events.slice(0, lastBoundaryIdx + 1),
    delta: events.slice(lastBoundaryIdx + 1),
  };
};

const eventFingerprint = (event: HistoryEvent): string => {
  if (event.type === "participant_utterance") {
    return `pu:${event.id}:${event.name}:${event.text}`;
  }
  if (event.type === "own_utterance") {
    return `ou:${event.id}:${event.text}`;
  }
  if (event.type === "do_nothing") {
    return `dn:${event.id}:${event.text ?? ""}`;
  }
  if (event.type === "external_event") {
    return `ee:${event.id}:${event.text}`;
  }
  if (event.type === "tool_call") {
    return `tc:${event.id}:${event.name}:${JSON.stringify(event.parameters)}`;
  }
  if (event.type === "tool_result") {
    return `tr:${event.id}:${event.toolCallId ?? ""}:${
      typeof event.result === "string"
        ? event.result.slice(0, 200)
        : JSON.stringify(event.result).slice(0, 200)
    }`;
  }
  return `${event.type}:${event.id}`;
};

export const computeHarnessPrefixHash = (
  basePrompt: string,
  conversationContext: string | undefined,
  events: HistoryEvent[],
): string =>
  empty(events) ? "" : stableHash(
    [
      basePrompt,
      conversationContext ?? "",
      ...events.map(eventFingerprint),
    ].join("\n"),
  );

const sanitizeJsonSchemaForMcp = (
  schema: unknown,
): Record<string, unknown> => {
  if (!isRecord(schema)) {
    return { type: "object", properties: {} };
  }
  const rest = Object.fromEntries(
    Object.entries(schema).filter(([key]) => key !== "$schema"),
  );
  return rest.type === "object"
    ? rest
    : { type: "object", properties: {}, ...rest };
};

// deno-lint-ignore no-explicit-any
const toHarnessToolDefinition = (t: Tool<any>): HarnessToolDefinition => ({
  name: t.name,
  description: t.description,
  inputSchema: sanitizeJsonSchemaForMcp(
    z.toJSONSchema(t.parameters, { unrepresentable: "any" }),
  ),
});

const formatSkillDetailsForHarness = (skill: Skill): string => {
  const toolLines = skill.tools.map(
    (t) =>
      `- ${qualifiedToolName(skill.name, t.name)}(params: ${
        zodToCompactTypingString(t.parameters)
      }): ${t.description.trim()}`,
  );
  const refLines = (skill.references ?? []).map(
    (r) => `- ${skill.name}/${referenceToolName(r.name)}`,
  );
  return [
    `### Skill Loaded: ${skill.name}`,
    skill.instructions.trim(),
    ...(nonempty(toolLines) ? ["Tools:", ...toolLines] : []),
    ...(nonempty(refLines) ? ["References:", ...refLines] : []),
  ].join("\n");
};

const isNoResponseUtterance = (text: string): boolean => {
  const trimmed = text.trim();
  if (!trimmed) return true;
  const normalized = trimmed
    .toLowerCase()
    .replace(/^[\[<]+|[\]>.,!?]+$/g, "")
    .trim();
  return (
    trimmed === noResponseTag ||
    normalized === "no response" ||
    normalized === "do_nothing"
  );
};

const formatToolResultText = (
  toolName: string,
  args: Record<string, unknown>,
  rawResult: unknown,
  allSkills: Skill[],
): string => {
  const baseText = typeof rawResult === "string"
    ? rawResult
    : JSON.stringify(rawResult);
  if (toolName !== learnSkillToolName) return baseText;
  const requestedName = typeof args.skillName === "string"
    ? args.skillName.toLowerCase()
    : "";
  const skill = allSkills.find((s) => s.name.toLowerCase() === requestedName);
  return skill
    ? `${baseText}\n\n${formatSkillDetailsForHarness(skill)}`
    : baseText;
};

export const runHarnessTransportAgent = async (
  spec: AgentSpec,
  customOutputEvent?: (event: HistoryEvent) => Promise<void>,
): Promise<void> => {
  if (!spec.transport || spec.transport.kind !== "harness") {
    throw new Error("harness transport required");
  }
  const runInContext = AsyncLocalStorage.snapshot();
  const transport = spec.transport;
  const outputEvent = customOutputEvent ?? spec.onOutputEvent ??
    accessOutputEvent;
  const streamChunk = spec.onStreamChunk ?? getStreamChunk();
  const streamThinking = spec.onStreamThinkingChunk ??
    getStreamThinkingChunk();

  const initialHistory = await accessHistory();
  spec.onModelInputHistory?.(initialHistory);
  const specForTurn = getSpecForTurn(spec, initialHistory);
  const allSkills = deduplicateSkills(
    specForTurn.allSkills ?? specForTurn.skills ?? [],
  );
  const priorEventIds = new Set(initialHistory.map((e) => e.id));
  const skillTools = nonempty(allSkills)
    ? createSkillTools(allSkills, specForTurn.tools, priorEventIds)
    : [];
  const baseNames = new Set(specForTurn.tools.map((t) => t.name));
  // deno-lint-ignore no-explicit-any
  const allTools: Tool<any>[] = [
    ...specForTurn.tools,
    ...skillTools.filter((t) => !baseNames.has(t.name)),
    ...(baseNames.has(doNothingToolName) ? [] : [doNothingTool]),
  ];

  const basePrompt = specForTurn.staticPrompt ?? specForTurn.prompt;
  const { prefix, delta } = splitHistoryPrefixAndDelta(initialHistory);
  const prefixHash = computeHarnessPrefixHash(
    basePrompt,
    specForTurn.conversationContext,
    prefix,
  );
  const fullHistoryText = formatHistoryForHarness(
    initialHistory,
    specForTurn.timezoneIANA,
  );
  const deltaHistoryText = formatHistoryForHarness(
    nonempty(delta) ? delta : initialHistory,
    specForTurn.timezoneIANA,
  );

  const turnId = generateId();
  const state = {
    calledDoNothing: false,
    hadDeferred: false,
    streamedText: "",
    emittedEvents: [] as HistoryEvent[],
  };

  const emitAndTrack = async (event: HistoryEvent): Promise<void> => {
    state.emittedEvents.push(event);
    await outputEvent(event);
  };

  const handleToolCall = async (
    callId: string,
    name: string,
    args: Record<string, unknown>,
  ): Promise<void> => {
    try {
      const callEvent = toolUseTurn({ name, args, id: callId });
      await emitAndTrack(callEvent);

      if (name === doNothingToolName) {
        const reason = typeof args.reason === "string"
          ? args.reason
          : undefined;
        state.calledDoNothing = true;
        await emitAndTrack(doNothingEvent(reason));
        await transport.endpoint.send({
          type: "tool.result",
          turnId,
          callId,
          result:
            "OK. Staying silent. Do not output any visible reply text for this turn.",
        });
        return;
      }

      const callResult = await callToResult(
        allTools,
        allSkills,
        spec.toolOutputScratchPad,
      )({ name, args, id: callId });
      if (callResult === undefined) {
        state.hadDeferred = true;
        await transport.endpoint.send({
          type: "tool.result",
          turnId,
          callId,
          result:
            "Deferred tool initiated asynchronously. Do not send a final reply yet unless instructed; stop and wait for the callback.",
        });
        return;
      }
      const resultEvent = toolResultTurn(callResult);
      await emitAndTrack(resultEvent);
      const formatted = formatToolResultText(
        name,
        args,
        callResult.result,
        allSkills,
      );
      await transport.endpoint.send({
        type: "tool.result",
        turnId,
        callId,
        result: formatted,
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      await transport.endpoint.send({
        type: "tool.result",
        turnId,
        callId,
        error: message,
        isError: true,
      });
    }
  };

  const abortSignal = accessRunAbortSignal();

  await new Promise<void>((resolve, reject) => {
    const settled = { value: false };
    const finish = (fn: () => void) => {
      if (settled.value) return;
      settled.value = true;
      cleanup();
      fn();
    };

    const onAbort = () => {
      void transport.endpoint
        .send({ type: "turn.abort", turnId, reason: "run_aborted" })
        .catch(() => {});
      finish(() =>
        reject(createHarnessTurnError("Harness turn aborted", "aborted"))
      );
    };

    const timeoutHandle = transport.turnTimeoutMs && transport.turnTimeoutMs > 0
      ? setTimeout(() => {
        void transport.endpoint
          .send({ type: "turn.abort", turnId, reason: "timeout" })
          .catch(() => {});
        finish(() =>
          reject(
            createHarnessTurnError(
              `Harness turn timed out after ${transport.turnTimeoutMs}ms`,
              "timeout",
            ),
          )
        );
      }, transport.turnTimeoutMs)
      : undefined;

    const unsubscribe = transport.endpoint.onMessage(
      (message: HarnessClientMessage) =>
        runInContext(async () => {
          if (settled.value || message.turnId !== turnId) return;
          if (message.type === "stream.chunk") {
            state.streamedText += message.text;
            await streamChunk(message.text);
            return;
          }
          if (message.type === "stream.thinking") {
            await streamThinking(message.text);
            return;
          }
          if (message.type === "tool.call") {
            await handleToolCall(message.callId, message.name, message.args);
            return;
          }
          if (message.type === "turn.error") {
            finish(() =>
              reject(
                createHarnessTurnError(
                  message.message,
                  message.kind ?? "error",
                ),
              )
            );
            return;
          }
          if (message.type === "turn.done") {
            try {
              const cleanedText = (
                message.text.trim() || state.streamedText.trim()
              ).trim();
              const shouldStaySilent = state.calledDoNothing ||
                state.hadDeferred ||
                Boolean(message.doNothing) ||
                isNoResponseUtterance(cleanedText);
              if (!shouldStaySilent) {
                await emitAndTrack(ownUtteranceTurn(cleanedText));
              } else if (
                !state.calledDoNothing &&
                !state.hadDeferred &&
                Boolean(message.doNothing)
              ) {
                await emitAndTrack(doNothingEvent());
              }
              const nextHistory = [...initialHistory, ...state.emittedEvents];
              const checkpointHash = computeHarnessPrefixHash(
                basePrompt,
                specForTurn.conversationContext,
                nextHistory,
              );
              if (checkpointHash) {
                await transport.endpoint
                  .send({
                    type: "turn.commit",
                    turnId,
                    conversationKey: transport.conversationKey,
                    checkpointHash,
                  })
                  .catch(() => {});
              }
              finish(resolve);
            } catch (error) {
              finish(() => reject(error));
            }
          }
        }),
    );

    const cleanup = () => {
      unsubscribe();
      if (timeoutHandle !== undefined) clearTimeout(timeoutHandle);
      abortSignal?.removeEventListener("abort", onAbort);
    };

    if (abortSignal?.aborted) {
      onAbort();
      return;
    }
    abortSignal?.addEventListener("abort", onAbort, { once: true });

    void transport.endpoint
      .send({
        type: "turn.start",
        payload: {
          turnId,
          conversationKey: transport.conversationKey,
          systemPrompt: specForTurn.prompt,
          ...(specForTurn.conversationContext
            ? { conversationContext: specForTurn.conversationContext }
            : {}),
          ...(specForTurn.turnContext
            ? { turnContext: specForTurn.turnContext }
            : {}),
          timezoneIANA: specForTurn.timezoneIANA,
          fullHistoryText,
          deltaHistoryText,
          prefixHash,
          tools: allTools.map(toHarnessToolDefinition),
          ...(transport.model ? { model: transport.model } : {}),
          ...(transport.effort ? { effort: transport.effort } : {}),
          ...(transport.allowLocalTools !== undefined
            ? { allowLocalTools: transport.allowLocalTools }
            : {}),
        },
      })
      .catch((error) => {
        finish(() => reject(error));
      });
  });
};
