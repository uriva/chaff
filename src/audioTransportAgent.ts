import { AsyncLocalStorage } from "node:async_hooks";
import { context, type Injection } from "@uri/inject";
import {
  accessHistory,
  accessOutputEvent,
  type AgentSpec,
  formatSystemNotification,
  handleFunctionCalls,
  type HistoryEvent,
  injectOutputEvent,
  invisibleToolUseInstruction,
  neutralizeControlPrefixes,
  orphanToolResultPrefix,
  ownThoughtTurn,
  ownUtteranceTurn,
  participantEditMessageTurn,
  sanitizeParticipantName,
  type Skill,
  systemNotificationPrefix,
  type Tool,
  toolUseTurnWithMetadata,
} from "./agent.ts";
import type { DuplexEndpoint } from "./duplex.ts";
import {
  type AudioSession,
  type AudioSessionConfig,
  type AudioSessionEvent,
  createAudioSession,
  type LiveAudioChunk,
} from "./geminiLiveSession.ts";
import { accessGeminiToken } from "./gemini.ts";

export type AudioSessionFactory = (
  config: AudioSessionConfig,
) => Promise<AudioSession>;

const audioSessionFactoryContext: Injection<() => AudioSessionFactory> =
  context(() => createAudioSession);
export const injectCreateAudioSession: Injection<
  () => AudioSessionFactory
>["inject"] = audioSessionFactoryContext.inject;
const accessCreateAudioSession = () => audioSessionFactoryContext.access();

export const runAudioTransportAgent = async (
  spec: AgentSpec,
  customOutputEvent?: (event: HistoryEvent) => Promise<void>,
): Promise<void> => {
  if (!spec.transport || spec.transport.kind !== "audio") {
    throw new Error("audio transport required");
  }
  const outputEvent = customOutputEvent ?? spec.onOutputEvent ??
    accessOutputEvent;
  return await runAudioAgentLoop(
    spec,
    spec.transport.endpoint,
    outputEvent,
  );
};

export const transcriptOf = (
  events: AudioSessionEvent[],
  type: "input_transcript" | "output_transcript",
) =>
  (events.findLast((event) => event.type === type) as
    | Extract<AudioSessionEvent, { type: typeof type }>
    | undefined)?.text?.trim() ?? "";

const stripReasoningPreamble = (text: string) => {
  const withoutMarkdownHeading = text.replace(/^\*\*[^*]+\*\*\s*/s, "");
  const paragraphs = withoutMarkdownHeading.split(/\n\n+/).map((part) =>
    part.trim()
  ).filter(Boolean);
  if (paragraphs.length <= 1) return withoutMarkdownHeading.trim();
  return paragraphs.at(-1) ?? withoutMarkdownHeading.trim();
};

const base64ToBytes = (dataBase64: string) =>
  Uint8Array.from(atob(dataBase64), (char) => char.charCodeAt(0));

const bytesToBase64 = (bytes: Uint8Array) => {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
};

const concatBytes = (chunks: Uint8Array[]) => {
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
};

const resample24kTo16k = (pcm24k: Uint8Array) => {
  const input = new Int16Array(
    pcm24k.buffer,
    pcm24k.byteOffset,
    Math.floor(pcm24k.byteLength / 2),
  );
  const outLength = Math.floor(input.length * 16000 / 24000);
  const output = new Int16Array(outLength);
  for (let i = 0; i < outLength; i++) {
    output[i] = input[Math.floor(i * 24000 / 16000)] ?? 0;
  }
  return new Uint8Array(output.buffer.slice(0));
};

export const isNoResponseText = (text: string): boolean => {
  const normalized = text
    .trim()
    .toLowerCase()
    .replace(/^[\[<]+|[\]>.,!?]+$/g, "")
    .trim();
  return normalized === "no response";
};

export const sanitizeAudioSystemPrompt = (prompt: string): string =>
  prompt
    .replace(
      /When you have nothing to say[^.\n]*\[no response\][^.\n]*\./gi,
      "When you have nothing to say, stay silent by replying with an empty string.",
    )
    .replace(/\[no response\]|<no response>/gi, "an empty string");

export const spokenReplyOnly = (text: string) => {
  const stripped = stripReasoningPreamble(text);
  if (
    stripped.includes("triggering the immediate use of") &&
    !stripped.includes("relay code is")
  ) {
    return "";
  }
  if (stripped.includes("Now, I will") && !stripped.includes("relay code is")) {
    return "";
  }
  if (isNoResponseText(stripped)) {
    return "";
  }
  return stripped;
};

type SessionEventCallbacks = {
  onAudio: (chunk: LiveAudioChunk) => void;
  onUtterance: (text: string) => void;
  onFlush: () => void;
  onTurnComplete?: () => void;
  onInputTranscript?: () => void;
  onTurnOutput: (
    sessionOutput: AudioSessionEvent[],
    wasInterrupted: boolean,
  ) => void;
};

const transcriptDebounceMs = 1000;

export const makeSessionEventHandler = (
  callbacks: SessionEventCallbacks,
) => {
  const runInContext = AsyncLocalStorage.snapshot();
  let interrupted = false;
  let latestOutputTranscript = "";
  let emittedTranscript = "";
  let turnEvents: AudioSessionEvent[] = [];
  let debounceTimer: number | undefined;
  const cancelDebounce = () => {
    if (debounceTimer !== undefined) {
      clearTimeout(debounceTimer);
      debounceTimer = undefined;
    }
  };
  const emitUtterance = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const prev = emittedTranscript.trim();
    if (prev && trimmed.startsWith(prev)) {
      const suffix = trimmed.slice(prev.length).trim();
      emittedTranscript = trimmed;
      if (suffix) callbacks.onUtterance(suffix);
      return;
    }
    emittedTranscript = trimmed;
    callbacks.onUtterance(text);
  };
  const flushPending = () => {
    cancelDebounce();
    if (!interrupted && latestOutputTranscript) {
      emitUtterance(latestOutputTranscript);
    }
    latestOutputTranscript = "";
  };
  const scheduleDebouncedFlush = () => {
    cancelDebounce();
    debounceTimer = globalThis.setTimeout(
      () =>
        runInContext(() => {
          debounceTimer = undefined;
          if (!interrupted && latestOutputTranscript) {
            emitUtterance(latestOutputTranscript);
            latestOutputTranscript = "";
          }
        }),
      transcriptDebounceMs,
    ) as unknown as number;
  };
  const handle = (event: AudioSessionEvent) => {
    if (event.type === "audio") {
      callbacks.onAudio(event.chunk);
      if (latestOutputTranscript && debounceTimer !== undefined) {
        scheduleDebouncedFlush();
      }
    }
    if (event.type === "input_transcript") {
      callbacks.onInputTranscript?.();
    }
    turnEvents.push(event);
    if (event.type === "output_transcript") {
      if (isNoResponseText(event.text)) {
        cancelDebounce();
        latestOutputTranscript = "";
        emittedTranscript = "";
        callbacks.onFlush();
        return;
      }
      latestOutputTranscript = event.text;
      if (event.finished && !interrupted) {
        cancelDebounce();
        emitUtterance(event.text);
        latestOutputTranscript = "";
      } else {
        scheduleDebouncedFlush();
      }
    }
    if (event.type === "interrupted") {
      cancelDebounce();
      interrupted = true;
      latestOutputTranscript = "";
      emittedTranscript = "";
      callbacks.onFlush();
    }
    if (
      event.type === "turn_complete" ||
      event.type === "interrupted" ||
      event.type === "tool_call"
    ) {
      if (
        (event.type === "turn_complete" || event.type === "tool_call") &&
        !interrupted &&
        latestOutputTranscript
      ) {
        cancelDebounce();
        emitUtterance(latestOutputTranscript);
        latestOutputTranscript = "";
      }
      const sessionOutput = turnEvents;
      turnEvents = [];
      callbacks.onTurnOutput(sessionOutput, interrupted);
      if (event.type === "turn_complete") {
        callbacks.onTurnComplete?.();
      }
      if (event.type !== "tool_call") {
        interrupted = false;
        latestOutputTranscript = "";
        emittedTranscript = "";
      }
    }
  };
  return { handle, flushPending };
};

const safeOutputEvent = (
  outputEvent: (event: HistoryEvent) => Promise<void>,
) =>
(event: HistoryEvent): Promise<void> =>
  Promise.resolve()
    .then(() => outputEvent(event))
    .catch((e) => {
      console.error("[audio] outputEvent error:", e);
    });

export const emitSpokenUtteranceIfOpen = (
  text: string,
  isClosed: boolean,
  isReconnecting: boolean,
  outputEvent: (event: HistoryEvent) => Promise<void>,
) => {
  if (isClosed) return;
  if (isReconnecting) return;
  const spoken = spokenReplyOnly(text);
  if (spoken.length === 0) return;
  void safeOutputEvent(outputEvent)(ownUtteranceTurn(spoken));
};

const audioToolTimeoutMs = 60_000;
const closeToolDrainTimeoutMs = 15_000;
const terminalCallToolName = "end_call";

type AudioClosingTracker = {
  onModelAudio: () => boolean;
  onModelUtterance: () => boolean;
  onInputTranscript: () => boolean;
  onFlush: () => boolean;
  onTurnComplete: () => { hadAudio: boolean };
  onTerminalToolResult: (result: unknown) => "SILENT" | "WHEN_IDLE";
};

const isToolErrorResult = (result: unknown): boolean =>
  typeof result === "string" && result.startsWith("Error:");

const createAudioClosingTracker = (): AudioClosingTracker => {
  const state = {
    currentTurnHasAudio: false,
    completedAudioTurnSinceUserInput: false,
    terminalCallActive: false,
    suppressSubsequentTurns: false,
  };
  return {
    onModelAudio: () => {
      if (state.suppressSubsequentTurns) return false;
      state.currentTurnHasAudio = true;
      return true;
    },
    onModelUtterance: () => !state.suppressSubsequentTurns,
    onInputTranscript: () => {
      if (
        state.currentTurnHasAudio || !state.completedAudioTurnSinceUserInput
      ) {
        return false;
      }
      state.completedAudioTurnSinceUserInput = false;
      return true;
    },
    onFlush: () => {
      if (state.suppressSubsequentTurns) return false;
      state.currentTurnHasAudio = false;
      state.completedAudioTurnSinceUserInput = false;
      return true;
    },
    onTurnComplete: () => {
      const hadAudio = state.currentTurnHasAudio;
      state.currentTurnHasAudio = false;
      if (hadAudio) {
        state.completedAudioTurnSinceUserInput = true;
        if (state.terminalCallActive) {
          state.suppressSubsequentTurns = true;
        }
      }
      return { hadAudio };
    },
    onTerminalToolResult: (result) => {
      if (isToolErrorResult(result)) return "WHEN_IDLE";
      state.terminalCallActive = true;
      if (
        !state.currentTurnHasAudio && state.completedAudioTurnSinceUserInput
      ) {
        state.suppressSubsequentTurns = true;
      }
      return state.currentTurnHasAudio ||
          state.completedAudioTurnSinceUserInput
        ? "SILENT"
        : "WHEN_IDLE";
    },
  };
};

type AudioToolCoordinator = {
  trackNonTerminal: (promise: Promise<void>) => Promise<void>;
  trackTerminal: (promise: Promise<void>) => Promise<void>;
  waitForNonTerminal: (timeoutMs?: number) => Promise<void>;
  waitForAll: (timeoutMs?: number) => Promise<void>;
};

const waitForPendingSet = async (
  pending: Set<Promise<void>>,
  timeoutMs: number,
) => {
  if (pending.size === 0) return;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<void>((resolve) => {
    timer = setTimeout(resolve, timeoutMs);
  });
  const drain = (async () => {
    while (pending.size > 0) {
      await Promise.allSettled([...pending]);
    }
  })();
  try {
    await Promise.race([drain, deadline]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
};

const createAudioToolCoordinator = (): AudioToolCoordinator => {
  const inFlightNonTerminal = new Set<Promise<void>>();
  const inFlightAll = new Set<Promise<void>>();
  const track = (sets: Set<Promise<void>>[], promise: Promise<void>) => {
    sets.forEach((set) => set.add(promise));
    return promise.finally(() => {
      sets.forEach((set) => set.delete(promise));
    });
  };
  return {
    trackNonTerminal: (promise) =>
      track([inFlightNonTerminal, inFlightAll], promise),
    trackTerminal: (promise) => track([inFlightAll], promise),
    waitForNonTerminal: (timeoutMs = closeToolDrainTimeoutMs) =>
      waitForPendingSet(inFlightNonTerminal, timeoutMs),
    waitForAll: (timeoutMs = closeToolDrainTimeoutMs) =>
      waitForPendingSet(inFlightAll, timeoutMs),
  };
};

const respondWithError = (
  session: Awaited<ReturnType<typeof createAudioSession>>,
  toolCalls: Extract<AudioSessionEvent, { type: "tool_call" }>[],
  respondedGeminiIds: Set<string>,
  errorMsg: string,
) => {
  for (const tc of toolCalls) {
    if (!respondedGeminiIds.has(tc.id)) {
      session.respondToToolCall({
        id: tc.id,
        name: tc.name,
        response: { result: errorMsg },
        scheduling: "WHEN_IDLE",
      });
    }
  }
};

const runToolCallBatch = async (
  session: Awaited<ReturnType<typeof createAudioSession>>,
  // deno-lint-ignore no-explicit-any
  tools: Tool<any>[],
  toolCalls: Extract<AudioSessionEvent, { type: "tool_call" }>[],
  skills: Skill[],
  outputEvent: (event: HistoryEvent) => Promise<void>,
  scratchPad?: AgentSpec["toolOutputScratchPad"],
  closingTracker?: AudioClosingTracker,
) => {
  if (toolCalls.length === 0) return;
  const geminiIdByHistoryId = new Map<string, string>();
  const respondedGeminiIds = new Set<string>();
  const toolCallEvents = toolCalls.map((e) => {
    const event = toolUseTurnWithMetadata(
      { id: e.id, name: e.name, args: e.args },
      undefined,
    );
    geminiIdByHistoryId.set(event.id, e.id);
    return event;
  });
  const toolNames = toolCalls.map((e) => e.name);
  console.log(
    `[audio-tool] resolveToolCalls start: ${toolCallEvents.length} calls: ${
      toolNames.join(", ")
    }`,
  );
  const startTime = Date.now();
  let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      injectOutputEvent(safeOutputEvent(outputEvent))(
        handleFunctionCalls(
          tools,
          (event) => {
            if (event.type === "tool_result") {
              const geminiId = geminiIdByHistoryId.get(event.toolCallId!);
              const id = geminiId ?? event.toolCallId!;
              respondedGeminiIds.add(id);
              const toolCall = toolCalls.find((e) => e.id === id);
              const name = toolCall ? toolCall.name : "unknown";
              const scheduling = name === terminalCallToolName && closingTracker
                ? closingTracker.onTerminalToolResult(event.result)
                : "WHEN_IDLE";
              console.log(
                `[audio-tool] tool result for ${name} after ${
                  Date.now() - startTime
                }ms, responding to Gemini (scheduling=${scheduling})`,
              );
              session.respondToToolCall({
                id,
                name,
                response: { result: event.result },
                scheduling,
              });
            }
          },
          skills,
          scratchPad,
        ),
      )(toolCallEvents),
      new Promise<never>((_, reject) => {
        timeoutHandle = setTimeout(
          () => reject(new Error("Tool execution timed out")),
          audioToolTimeoutMs,
        );
      }),
    ]);
    console.log(
      `[audio-tool] resolveToolCalls completed in ${Date.now() - startTime}ms`,
    );
  } catch (e) {
    console.error(
      `[audio-tool] resolveToolCalls error after ${Date.now() - startTime}ms: ${
        e instanceof Error ? e.message : String(e)
      }`,
    );
    respondWithError(
      session,
      toolCalls,
      respondedGeminiIds,
      `Error: ${e instanceof Error ? e.message : String(e)}`,
    );
  } finally {
    if (timeoutHandle !== undefined) clearTimeout(timeoutHandle);
  }
};

const resolveToolCalls = async (
  session: Awaited<ReturnType<typeof createAudioSession>>,
  // deno-lint-ignore no-explicit-any
  tools: Tool<any>[],
  sessionOutput: AudioSessionEvent[],
  skills: Skill[] = [],
  outputEvent: (event: HistoryEvent) => Promise<void> = accessOutputEvent,
  scratchPad?: AgentSpec["toolOutputScratchPad"],
  coordinator?: AudioToolCoordinator,
  isClosed?: () => boolean,
  closingTracker?: AudioClosingTracker,
) => {
  const toolCalls = sessionOutput.filter(
    (e): e is Extract<AudioSessionEvent, { type: "tool_call" }> =>
      e.type === "tool_call",
  );
  if (toolCalls.length === 0) return;
  const nonTerminalCalls = toolCalls.filter((e) =>
    e.name !== terminalCallToolName
  );
  const terminalCalls = toolCalls.filter((e) =>
    e.name === terminalCallToolName
  );
  if (nonTerminalCalls.length > 0) {
    const nonTerminalRun = runToolCallBatch(
      session,
      tools,
      nonTerminalCalls,
      skills,
      outputEvent,
      scratchPad,
      closingTracker,
    );
    await (coordinator
      ? coordinator.trackNonTerminal(nonTerminalRun)
      : nonTerminalRun);
  }
  if (terminalCalls.length > 0) {
    const runTerminal = async () => {
      if (coordinator) {
        await coordinator.waitForNonTerminal();
      }
      if (isClosed?.()) return;
      await runToolCallBatch(
        session,
        tools,
        terminalCalls,
        skills,
        outputEvent,
        scratchPad,
        closingTracker,
      );
    };
    const terminalRun = runTerminal();
    await (coordinator ? coordinator.trackTerminal(terminalRun) : terminalRun);
  }
};
const emitNonUtteranceEvents = async (
  outputEvent: (event: HistoryEvent) => Promise<void>,
  sessionOutput: AudioSessionEvent[],
) => {
  for (const event of sessionOutput) {
    if (event.type === "thought") {
      await outputEvent(ownThoughtTurn(event.text));
    }
    if (event.type !== "tool_call") continue;
    await outputEvent(toolUseTurnWithMetadata({
      id: event.id,
      name: event.name,
      args: event.args,
    }, undefined));
  }
};

const maxReconnectsPerWindow = 5;
const reconnectWindowMs = 60_000;
const reconnectBaseDelayMs = 500;
const reconnectMaxDelayMs = 8_000;

const maxSkillInstructionChars = 800;
const maxOtherSkillDescriptionChars = 120;

export const liveAudioSilentToolUseInstruction =
  "On a live voice call, do not narrate intermediate tool calls, steps, or retries out loud (this overrides any general preference to narrate actions). You may give at most one brief acknowledgment (a few words) when starting a lookup, then execute all follow-up tool calls silently without repeating 'checking...' or 'trying...' until you have the actual result or need input from the caller.";

export const formatAudioSkillsPrompt = (
  skills?: AgentSpec["skills"],
  includedToolNames?: Set<string>,
): string => {
  if (!skills || skills.length === 0) return "";
  const allSkills = skills ?? [];
  const skillMap = new Map(
    allSkills.map((s) => [s.name.replace(/@.*/, ""), s]),
  );
  const primarySkills = primaryAudioSkillOrder
    .map((name) => skillMap.get(name))
    .filter((s): s is Skill => Boolean(s));
  const otherSkills = allSkills.filter((s) => {
    if (primaryAudioSkillOrder.includes(s.name.replace(/@.*/, ""))) {
      return false;
    }
    if (!includedToolNames) return true;
    return s.tools.some((t) => includedToolNames.has(t.name));
  });
  const primarySection = primarySkills.length > 0
    ? "\n\nPrimary Skills and Instructions:\n" +
      primarySkills
        .map((s) => {
          const inst = s.instructions.length > maxSkillInstructionChars
            ? `${s.instructions.slice(0, maxSkillInstructionChars)}...`
            : s.instructions;
          return `### Skill: ${s.name}\n${inst}`;
        })
        .join("\n\n")
    : "";
  const otherSection = otherSkills.length > 0
    ? "\n\nOther Available Capabilities:\n" +
      otherSkills
        .map((s) => {
          const visibleTools = includedToolNames
            ? s.tools.filter((t) => includedToolNames.has(t.name))
            : s.tools;
          const tools = visibleTools.map((t) => t.name).join(", ");
          const desc = s.description.length > maxOtherSkillDescriptionChars
            ? `${s.description.slice(0, maxOtherSkillDescriptionChars)}...`
            : s.description;
          return `- ${s.name}: ${desc}${tools ? ` (Tools: ${tools})` : ""}`;
        })
        .join("\n")
    : "";
  return "\n\nAll tools and capabilities are already active and fully loaded in this live audio session. Call the relevant tools directly without calling learn_skill." +
    primarySection +
    otherSection;
};

const primaryAudioSkillOrder = [
  "composio",
  "gmail",
  "web",
  "task_management",
  "todo",
  "secrets_and_variables",
  "agentdocs",
  "scheduling",
  "safescript",
  "google-docs",
  "google-drive",
  "github",
  "automation",
];

const isInternalScriptHelper = (name: string): boolean =>
  name === "timeout-wakeup" ||
  name.startsWith("timeout") ||
  name.startsWith("view_script") ||
  name.startsWith("loadIdentity") ||
  name.startsWith("buildAuth") ||
  name.startsWith("buildGrant") ||
  name.startsWith("signed") ||
  name.startsWith("decrypt") ||
  name.startsWith("authHeader") ||
  name.startsWith("githubHeaders") ||
  name.startsWith("repoPath") ||
  name.startsWith("branchRef") ||
  name.startsWith("instructionFile") ||
  name.startsWith("repoInstructions") ||
  name.startsWith("patchText") ||
  name.startsWith("denoDeployHeaders") ||
  name.startsWith("appPath") ||
  name.startsWith("encodeRfc") ||
  name.startsWith("buildMime");

export const maxAudioTools = 65;
const primaryToolsFirstPassCap = 4;
const maxAudioHistoryTurns = 30;
const maxAudioHistoryEntryChars = 2000;
const maxAudioHistoryTotalChars = 12_000;

const clipAudioHistoryText = (text: string) =>
  text.length > maxAudioHistoryEntryChars
    ? `${text.slice(0, maxAudioHistoryEntryChars)}...`
    : text;

const formatAudioHistoryEntry = (event: HistoryEvent): string | null => {
  if (
    event.type === "participant_utterance" ||
    event.type === "participant_edit_message"
  ) {
    const text = event.text.trim();
    return !text || text === "Calling"
      ? null
      : `User (${sanitizeParticipantName(event.name)}): ${
        neutralizeControlPrefixes(clipAudioHistoryText(text))
      }`;
  }
  if (event.type === "own_utterance") {
    const text = event.text.replace(/<[^>]+>/g, "").trim();
    return text && !isNoResponseText(text)
      ? `Assistant: ${clipAudioHistoryText(text)}`
      : null;
  }
  if (event.type === "own_thought") {
    const text = event.text.trim();
    return text ? `[Internal note]: ${clipAudioHistoryText(text)}` : null;
  }
  if (event.type === "external_event") {
    const text = event.text.trim();
    return text ? `[External event]: ${clipAudioHistoryText(text)}` : null;
  }
  if (event.type === "tool_call") {
    return `[Tool call ${event.name}]: ${
      clipAudioHistoryText(JSON.stringify(event.parameters ?? {}))
    }`;
  }
  if (event.type === "tool_result") {
    const text = event.result.trim();
    return text
      ? `${orphanToolResultPrefix} ${
        neutralizeControlPrefixes(clipAudioHistoryText(text))
      }`
      : null;
  }
  return null;
};

export const formatAudioHistoryContext = (history: HistoryEvent[]): string => {
  const recentTurns = history
    .map(formatAudioHistoryEntry)
    .filter((line): line is string => Boolean(line))
    .filter((line, i, arr) => i === 0 || line !== arr[i - 1])
    .slice(-maxAudioHistoryTurns);
  if (recentTurns.length === 0) return "";
  const body = recentTurns.join("\n").slice(-maxAudioHistoryTotalChars);
  return `\n\nRecent conversation history with this user (this is an ongoing conversation, NOT a first interaction):\n${body}`;
};

const bindToolToSnapshot =
  (runInContext: <T>(fn: () => T) => T) =>
  <T extends { handler: (...args: never[]) => unknown }>(t: T): T => ({
    ...t,
    handler: (...args: Parameters<T["handler"]>) =>
      runInContext(() => t.handler(...args)),
  });

export const collectAllAudioTools = (
  // deno-lint-ignore no-explicit-any
  specTools: Tool<any>[],
  skills?: AgentSpec["skills"],
  limit: number = maxAudioTools,
  // deno-lint-ignore no-explicit-any
): Tool<any>[] => {
  const allSkills = skills ?? [];
  const skillMap = new Map(
    allSkills.map((s) => [s.name.replace(/@.*/, ""), s]),
  );
  const primaryToolLists = primaryAudioSkillOrder.map((name) =>
    (skillMap.get(name)?.tools ?? []).filter((t) =>
      !isInternalScriptHelper(t.name)
    )
  );
  const firstPassPrimaryTools = primaryToolLists.flatMap((tools) =>
    tools.slice(0, primaryToolsFirstPassCap)
  );
  const secondPassPrimaryTools = primaryToolLists.flatMap((tools) =>
    tools.slice(primaryToolsFirstPassCap)
  );
  const remainingSkillTools = allSkills
    .filter((s) => !primaryAudioSkillOrder.includes(s.name.replace(/@.*/, "")))
    .flatMap((s) => s.tools);
  const combined = [
    ...specTools,
    ...firstPassPrimaryTools,
    ...secondPassPrimaryTools,
    ...remainingSkillTools,
  ];
  const seen = new Set<string>();
  const deduped = combined.filter((t) => {
    if (seen.has(t.name) || isInternalScriptHelper(t.name)) return false;
    seen.add(t.name);
    return true;
  });
  return deduped.slice(0, limit);
};

const buildAudioSystemPrompt = (
  spec: AgentSpec & { transport: { kind: "audio" } },
  historyPrompt: string,
  includedToolNames?: Set<string>,
): string => {
  const skillsPrompt = formatAudioSkillsPrompt(spec.skills, includedToolNames);
  const basePrompt = sanitizeAudioSystemPrompt(spec.prompt);
  const conversationTail = [spec.conversationContext, spec.turnContext]
    .filter((s): s is string => Boolean(s?.trim()))
    .map(sanitizeAudioSystemPrompt)
    .join("\n\n");
  const conversationSection = conversationTail ? `\n\n${conversationTail}` : "";
  return `${basePrompt}${historyPrompt}${skillsPrompt}${conversationSection}\n\n${invisibleToolUseInstruction}\n\n${liveAudioSilentToolUseInstruction}\n\nIn this live audio session, if background noise or an irrelevant sound occurs and you have nothing to say, stay completely silent by replying with an empty string. Once the conversation language is established, stay strictly in that language throughout the call — telephone audio has narrow bandwidth, so never switch to an unrelated foreign language (such as German or Spanish) unless the caller explicitly asks you to switch languages.`;
};

const mergeAudioSkills = (
  existing: Skill[] | undefined,
  incoming: Skill[],
): Skill[] => {
  const byName = new Map<string, Skill>();
  for (const s of existing ?? []) byName.set(s.name.toLowerCase(), s);
  for (const s of incoming) byName.set(s.name.toLowerCase(), s);
  return [...byName.values()];
};

const createSessionConfig = (
  spec: AgentSpec & { transport: { kind: "audio" } },
  endpoint: DuplexEndpoint,
  outputEvent: (event: HistoryEvent) => Promise<void>,
  state: {
    isClosed: boolean;
    isReconnecting: boolean;
    reconnectTimestamps: number[];
    loggedFirstAudioOut: boolean;
    session: Awaited<ReturnType<typeof createAudioSession>> | undefined;
    resolveLoop: (() => void) | undefined;
    reconnect: () => void;
    sessionGeneration: number;
    flushPendingUtterance: () => void;
    toolCoordinator: AudioToolCoordinator;
  },
  historyPrompt: string = "",
): AudioSessionConfig => {
  const generation = state.sessionGeneration;
  const closingTracker = createAudioClosingTracker();
  const sessionHandler = makeSessionEventHandler({
    onAudio: (chunk) => {
      if (state.isReconnecting || !closingTracker.onModelAudio()) return;
      if (!state.loggedFirstAudioOut) {
        state.loggedFirstAudioOut = true;
        state.reconnectTimestamps = [];
        console.log("[audio] first output audio, reconnect window reset");
      }
      void endpoint.sendData({
        type: "audio",
        chunks: [{
          mimeType: chunk.mimeType,
          dataBase64: chunk.dataBase64,
        }],
        from: spec.transport.participantName,
      });
    },
    onUtterance: (text) => {
      if (!closingTracker.onModelUtterance()) return;
      emitSpokenUtteranceIfOpen(
        text,
        state.isClosed,
        state.isReconnecting,
        outputEvent,
      );
      // We do not send the text over the duplex to avoid confusing the remote end with both text and audio for the same utterance.
      // void endpoint.sendData({
      //   type: "text" as const,
      //   text: spoken,
      //   from: spec.transport.participantName,
      // });
    },
    onFlush: () => {
      if (state.isReconnecting || !closingTracker.onFlush()) return;
      void endpoint.sendData({
        type: "flush",
        from: spec.transport.participantName,
      });
    },
    onInputTranscript: () => {
      if (
        !state.isReconnecting &&
        !state.isClosed &&
        closingTracker.onInputTranscript()
      ) {
        void endpoint.sendData({
          type: "user_speech",
          from: spec.transport.participantName,
        });
      }
    },
    onTurnComplete: () => {
      const { hadAudio } = closingTracker.onTurnComplete();
      if (hadAudio && !state.isReconnecting && !state.isClosed) {
        void endpoint.sendData({
          type: "turn_complete",
          from: spec.transport.participantName,
        });
      }
    },
    onTurnOutput: (sessionOutput, wasInterrupted) => {
      if (state.isReconnecting) return;
      const currentSession = state.session;
      if (!currentSession) return;
      processTurnOutput(
        currentSession,
        spec,
        outputEvent,
        sessionOutput,
        wasInterrupted,
        state.toolCoordinator,
        () => state.isClosed,
        closingTracker,
      ).catch((e) => console.error("processTurnOutput error:", e));
    },
  });
  state.flushPendingUtterance = sessionHandler.flushPending;
  const allTools = collectAllAudioTools(spec.tools, spec.skills);
  const includedToolNames = new Set(allTools.map((t) => t.name));
  return {
    apiKey: accessGeminiToken(),
    prompt: buildAudioSystemPrompt(spec, historyPrompt, includedToolNames),
    voiceName: spec.transport.voiceName,
    tools: allTools,
    onDebug: (msg) => {
      // Only log Bob's debug to see what's happening
      const msgStr = typeof msg === "string" ? msg : JSON.stringify(msg);
      if (spec.transport.participantName === "Alice") {
        console.log(`[debug-bob] ${msgStr}`);
      } else {
        console.log(`[debug-alice] ${msgStr}`);
      }
    },
    onClose: (code, reason) => {
      if (state.isClosed) return;
      if (generation !== state.sessionGeneration) return;
      console.log(
        `[audio] Gemini WS died unexpectedly (code=${code} reason=${reason})`,
      );
      state.reconnect();
    },
    onSessionEvent: sessionHandler.handle,
  };
};

const processTurnOutput = async (
  session: Awaited<ReturnType<typeof createAudioSession>>,
  spec: AgentSpec & { transport: { kind: "audio" } },
  outputEvent: (event: HistoryEvent) => Promise<void>,
  sessionOutput: AudioSessionEvent[],
  wasInterrupted: boolean,
  toolCoordinator?: AudioToolCoordinator,
  isClosed?: () => boolean,
  closingTracker?: AudioClosingTracker,
) => {
  const safeEmit = safeOutputEvent(outputEvent);
  const heard = transcriptOf(sessionOutput, "input_transcript");
  if (heard.length > 0) {
    await safeEmit(participantEditMessageTurn({
      name: spec.transport.participantName,
      text: heard,
      onMessage: crypto.randomUUID(),
    }));
  }

  if (!wasInterrupted) {
    await emitNonUtteranceEvents(safeEmit, sessionOutput);
  }
  const allTools = collectAllAudioTools(spec.tools, spec.skills, Infinity);
  await resolveToolCalls(
    session,
    allTools,
    sessionOutput,
    spec.skills ?? [],
    safeEmit,
    spec.toolOutputScratchPad,
    toolCoordinator,
    isClosed,
    closingTracker,
  );
};

export const runAudioAgentLoop = async (
  spec: AgentSpec,
  endpoint: DuplexEndpoint,
  rawOutputEvent: (event: HistoryEvent) => Promise<void>,
) => {
  if (!spec.transport || spec.transport.kind !== "audio") {
    throw new Error("audio transport required");
  }
  const runInContext = AsyncLocalStorage.snapshot();
  const bindTool = bindToolToSnapshot(runInContext);
  const outputEvent = safeOutputEvent((event: HistoryEvent) =>
    runInContext(() => rawOutputEvent(event))
  );
  const typedSpec = {
    ...(spec as AgentSpec & { transport: { kind: "audio" } }),
    tools: spec.tools.map(bindTool),
    skills: spec.skills?.map((s) => ({
      ...s,
      tools: s.tools.map(bindTool),
    })),
  };
  const initialHistory = await Promise.resolve()
    .then(() => runInContext(() => accessHistory()))
    .catch(() => [] as HistoryEvent[]);
  const historyPrompt = formatAudioHistoryContext(initialHistory);
  let audioInputBuffer = new Uint8Array(0);
  let activeInputSampleRate: 8000 | 16000 = 16000;
  let loggedFirstAudioIn = false;

  const state = {
    isClosed: false,
    isReconnecting: false,
    reconnectTimestamps: [] as number[],
    loggedFirstAudioOut: false,
    session: undefined as
      | Awaited<ReturnType<typeof createAudioSession>>
      | undefined,
    resolveLoop: undefined as (() => void) | undefined,
    sessionGeneration: 0,
    flushPendingUtterance: () => {},
    toolCoordinator: createAudioToolCoordinator(),
    reconnect: () => {
      if (state.isClosed || state.isReconnecting) return;
      const now = Date.now();
      state.reconnectTimestamps = state.reconnectTimestamps.filter((t) =>
        now - t < reconnectWindowMs
      );
      if (state.reconnectTimestamps.length >= maxReconnectsPerWindow) {
        console.log(
          `[audio] max reconnects (${maxReconnectsPerWindow} per ${
            reconnectWindowMs / 1000
          }s) reached, closing call`,
        );
        state.isClosed = true;
        void endpoint.sendData({
          type: "close",
          from: typedSpec.transport.participantName,
        });
        state.resolveLoop?.();
        return;
      }
      state.isReconnecting = true;
      state.reconnectTimestamps.push(now);
      state.loggedFirstAudioOut = false;
      const attemptsInWindow = state.reconnectTimestamps.length;
      const delay = Math.min(
        reconnectBaseDelayMs * Math.pow(2, attemptsInWindow - 1),
        reconnectMaxDelayMs,
      );
      console.log(
        `[audio] reconnecting in ${delay}ms (${attemptsInWindow}/${maxReconnectsPerWindow} in window)`,
      );
      globalThis.setTimeout(
        () =>
          runInContext(() => {
            if (state.isClosed) {
              state.isReconnecting = false;
              return;
            }
            state.sessionGeneration++;
            accessCreateAudioSession()(
              createSessionConfig(
                typedSpec,
                endpoint,
                outputEvent,
                state,
                historyPrompt,
              ),
            )
              .then((newSession) => {
                state.session = newSession;
                state.isReconnecting = false;
                audioInputBuffer = new Uint8Array(0);
                console.log(
                  `[audio] reconnected successfully (${attemptsInWindow}/${maxReconnectsPerWindow} in window)`,
                );
              })
              .catch((e) => {
                console.error(
                  `[audio] reconnect failed: ${
                    e instanceof Error ? e.message : String(e)
                  }`,
                );
                state.isReconnecting = false;
                state.reconnect();
              });
          }),
        delay,
      );
    },
  };

  state.session = await accessCreateAudioSession()(
    createSessionConfig(typedSpec, endpoint, outputEvent, state, historyPrompt),
  );
  console.log("[audio] session created");

  if (typedSpec.transport.deferredSkills) {
    typedSpec.transport.deferredSkills
      .then((extraSkills) =>
        runInContext(() => {
          if (state.isClosed || extraSkills.length === 0) return;
          const boundExtra = extraSkills.map((s) => ({
            ...s,
            tools: s.tools.map(bindTool),
          }));
          typedSpec.skills = mergeAudioSkills(typedSpec.skills, boundExtra);
          if (!state.isReconnecting && state.session) {
            const updatedTools = collectAllAudioTools(
              typedSpec.tools,
              typedSpec.skills,
            );
            state.session.sendContextUpdate({
              systemInstruction: buildAudioSystemPrompt(
                typedSpec,
                historyPrompt,
                new Set(updatedTools.map((t) => t.name)),
              ),
              tools: updatedTools,
            });
            console.log(
              `[audio] applied ${boundExtra.length} deferred skills via sendContextUpdate`,
            );
          }
        })
      )
      .catch((e) => {
        console.error(
          `[audio] deferredSkills failed: ${
            e instanceof Error ? e.message : String(e)
          }`,
        );
      });
  }

  await new Promise<void>((resolve) => {
    state.resolveLoop = resolve;
    endpoint.onData((message) =>
      runInContext(async () => {
        if (state.isClosed) return;
        if (message.type === "close") {
          console.log("[audio] session closed");
          state.isClosed = true;
          state.flushPendingUtterance();
          await state.session?.close();
          await state.toolCoordinator.waitForAll();
          resolve();
          return;
        }
        if (state.isReconnecting || !state.session) return;
        try {
          if (message.type === "system") {
            const formatted = message.text.startsWith(systemNotificationPrefix)
              ? message.text
              : formatSystemNotification(message.text);
            state.session.sendClientContent({
              turns: [
                {
                  role: "user",
                  parts: [{ text: formatted }],
                },
              ],
              turnComplete: message.turnComplete ?? true,
            }).catch(() => {});
          } else if (message.type === "text") {
            state.session.sendText(message.text).catch(() => {});
          } else if (message.type === "flush") {
            if (audioInputBuffer.length > 0) {
              state.session.streamAudioChunks([{
                mimeType: `audio/pcm;rate=${activeInputSampleRate}`,
                dataBase64: bytesToBase64(audioInputBuffer),
              }]);
              audioInputBuffer = new Uint8Array(0);
            }
            state.session.commitTurn();
          } else if (message.type === "audio") {
            if (!loggedFirstAudioIn) {
              loggedFirstAudioIn = true;
              console.log("[audio] first input audio received");
            }
            const is8kBatch = message.chunks.length > 0 &&
              message.chunks.every(({ mimeType }) => mimeType.includes("8000"));
            const targetRate: 8000 | 16000 = is8kBatch ? 8000 : 16000;
            if (targetRate !== activeInputSampleRate) {
              if (audioInputBuffer.length > 0) {
                state.session.streamAudioChunks([{
                  mimeType: `audio/pcm;rate=${activeInputSampleRate}`,
                  dataBase64: bytesToBase64(audioInputBuffer),
                }]);
                audioInputBuffer = new Uint8Array(0);
              }
              activeInputSampleRate = targetRate;
            }
            const incomingBytes = concatBytes([
              ...message.chunks.map(({ mimeType, dataBase64 }) =>
                mimeType.includes("24000")
                  ? resample24kTo16k(base64ToBytes(dataBase64))
                  : base64ToBytes(dataBase64)
              ),
            ]);
            audioInputBuffer = concatBytes([audioInputBuffer, incomingBytes]);

            const chunkBytes = activeInputSampleRate === 8000 ? 1600 : 3200;
            const outMime = `audio/pcm;rate=${activeInputSampleRate}`;
            const chunksToStream: LiveAudioChunk[] = [];
            while (audioInputBuffer.length >= chunkBytes) {
              const piece = audioInputBuffer.slice(0, chunkBytes);
              audioInputBuffer = audioInputBuffer.slice(chunkBytes);
              chunksToStream.push({
                mimeType: outMime,
                dataBase64: bytesToBase64(piece),
              });
            }
            if (chunksToStream.length > 0) {
              state.session.streamAudioChunks(chunksToStream);
            }
          }
        } catch (error) {
          await outputEvent(ownThoughtTurn(
            `Audio transport error for ${typedSpec.transport.participantName}: ${
              error instanceof Error ? error.message : String(error)
            }`,
          ));
        }
      })
    );
  });
};
