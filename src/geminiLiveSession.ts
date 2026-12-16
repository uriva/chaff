import { AsyncLocalStorage } from "node:async_hooks";
import { zodToGeminiParameters } from "./gemini.ts";
import type { Tool } from "./agent.ts";

export type LiveAudioChunk = {
  mimeType: string;
  dataBase64: string;
};

export type AudioSessionEvent =
  | { type: "input_transcript"; text: string; finished: boolean }
  | { type: "output_transcript"; text: string; finished: boolean }
  | { type: "thought"; text: string }
  | { type: "audio"; chunk: LiveAudioChunk }
  | {
    type: "tool_call";
    id: string;
    name: string;
    args: Record<string, unknown>;
  }
  | { type: "turn_complete" }
  | { type: "interrupted" };

export type AudioSessionDebugEvent = {
  type: "debug";
  message: string;
};

export type LiveAutomaticActivityDetection = {
  disabled?: boolean;
  startOfSpeechSensitivity?: "START_SENSITIVITY_HIGH" | "START_SENSITIVITY_LOW";
  endOfSpeechSensitivity?: "END_SENSITIVITY_HIGH" | "END_SENSITIVITY_LOW";
  prefixPaddingMs?: number;
  silenceDurationMs?: number;
};

export const defaultLiveAutomaticActivityDetection:
  LiveAutomaticActivityDetection = {
    disabled: false,
    endOfSpeechSensitivity: "END_SENSITIVITY_LOW",
    prefixPaddingMs: 100,
    silenceDurationMs: 800,
  };

export type AudioSessionConfig = {
  apiKey: string;
  prompt: string;
  voiceName: string;
  model?: string;
  turnTimeoutMs?: number;
  automaticActivityDetection?: LiveAutomaticActivityDetection;
  // deno-lint-ignore no-explicit-any
  tools?: Tool<any>[];
  onDebug?: (event: AudioSessionDebugEvent) => void;
  onSessionEvent?: (event: AudioSessionEvent) => void;
  onClose?: (code: number, reason: string) => void;
};

export type LiveFunctionDeclaration = {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  behavior?: "BLOCKING" | "NON_BLOCKING";
};

type PendingTurn = {
  resolve: (events: AudioSessionEvent[]) => void;
  reject: (error: Error) => void;
  timeout: number;
};

export const defaultLiveModel = "models/gemini-live-1";
export const defaultModel = defaultLiveModel;
export const geminiLiveVersion = defaultLiveModel;
const defaultTurnTimeoutMs = 45_000;

const decodeWsData = async (data: string | Blob): Promise<string> =>
  data instanceof Blob ? await data.text() : data;

const mergeTranscript = (current: string, incoming: string) => {
  if (!incoming) return current;
  if (!current) return incoming;
  if (incoming.startsWith(current)) return incoming;
  if (current.startsWith(incoming)) return current;
  if (current.includes(incoming)) return current;
  return `${current}${incoming}`;
};

const schemalessObjectJsonHint = "JSON object string";
const schemalessObjectFullHint =
  '(Pass as a JSON-encoded object string, e.g. \'{"key":"value"}\')';

const rewriteSchemalessObjectProperty = (
  prop: Record<string, unknown>,
): Record<string, unknown> => {
  const props = prop.properties as Record<string, unknown> | undefined;
  if (
    prop.type === "object" &&
    (!props || Object.keys(props).length === 0)
  ) {
    const desc = typeof prop.description === "string" && prop.description
      ? `${prop.description} `
      : "";
    return {
      type: "string",
      description: `${desc}${schemalessObjectFullHint}`,
    };
  }
  if (props && typeof props === "object") {
    return {
      ...prop,
      properties: Object.fromEntries(
        Object.entries(props).map(([k, v]) => [
          k,
          v && typeof v === "object" && !Array.isArray(v)
            ? rewriteSchemalessObjectProperty(v as Record<string, unknown>)
            : v,
        ]),
      ),
    };
  }
  return prop;
};

const prepareLiveParametersSchema = (
  raw: Record<string, unknown>,
): Record<string, unknown> => {
  const props = raw.properties as Record<string, unknown> | undefined;
  if (!props || typeof props !== "object") return raw;
  return {
    ...raw,
    properties: Object.fromEntries(
      Object.entries(props).map(([k, v]) => [
        k,
        v && typeof v === "object" && !Array.isArray(v)
          ? rewriteSchemalessObjectProperty(v as Record<string, unknown>)
          : v,
      ]),
    ),
  };
};

export const toolsToDeclarations = (
  // deno-lint-ignore no-explicit-any
  tools: Tool<any>[] | undefined,
): Array<{ functionDeclarations: LiveFunctionDeclaration[] }> =>
  !tools || tools.length === 0 ? [] : [{
    functionDeclarations: tools.map((
      { name, description, parameters },
    ): LiveFunctionDeclaration => ({
      name,
      description,
      parameters: prepareLiveParametersSchema(
        zodToGeminiParameters(parameters) as unknown as Record<
          string,
          unknown
        >,
      ),
      behavior: "NON_BLOCKING",
    })),
  }];

export const consumeTranscriptEvent = (
  events: AudioSessionEvent[],
  type: "input_transcript" | "output_transcript",
  text: string,
  finished: boolean,
  onSessionEvent?: (event: AudioSessionEvent) => void,
) => {
  const existing = [...events].reverse().find((event) => event.type === type);
  if (!existing || existing.type !== type) {
    const event: AudioSessionEvent = { type, text, finished };
    events.push(event);
    onSessionEvent?.(event);
    return;
  }
  existing.text = mergeTranscript(existing.text, text);
  existing.finished = finished;
  onSessionEvent?.({ type, text: existing.text, finished });
};

export type ClientContentPart =
  | { text: string }
  | { inlineData: { mimeType: string; data: string } };

export type ClientContentTurn = {
  role: "user" | "model";
  parts: ClientContentPart[];
};

export type ClientContentParams = {
  turns?: ClientContentTurn[];
  turnComplete?: boolean;
};

export type AudioSession = {
  sendText: (text: string) => Promise<AudioSessionEvent[]>;
  sendClientContent: (
    params: ClientContentParams,
  ) => Promise<AudioSessionEvent[]>;
  sendContextUpdate: (params: {
    systemInstruction?: string;
    // deno-lint-ignore no-explicit-any
    tools?: Tool<any>[];
  }) => void;
  sendAudio: (chunk: LiveAudioChunk) => Promise<AudioSessionEvent[]>;
  sendAudioChunks: (chunks: LiveAudioChunk[]) => Promise<AudioSessionEvent[]>;
  streamAudioChunks: (chunks: LiveAudioChunk[]) => void;
  commitTurn: () => void;
  continueTurn: () => Promise<AudioSessionEvent[]>;
  respondToToolCall: (params: {
    id: string;
    name: string;
    response: Record<string, unknown>;
    scheduling?: "WHEN_IDLE" | "SILENT" | "INTERRUPT";
  }) => void;
  close: () => Promise<void>;
};

export const maxLiveSetupBytes = 65_000;
const maxCompactToolDescriptionChars = 200;
const maxUltraCompactToolDescriptionChars = 90;
const minDeclarationsBeforeTrimmingPrompt = 36;
const minPromptCharsBeforePoppingTools = 16_000;
const maxPreservedPromptTailChars = 22_000;

const stripSchemaDescriptions = (value: unknown): unknown => {
  if (Array.isArray(value)) return value.map(stripSchemaDescriptions);
  if (!value || typeof value !== "object") return value;
  return Object.fromEntries(
    Object.entries(value)
      .filter(([key, val]) =>
        !(
          key === "description" &&
          typeof val === "string" &&
          !val.includes(schemalessObjectFullHint) &&
          val !== schemalessObjectJsonHint
        )
      )
      .map(([key, val]) => [
        key,
        key === "description" &&
          typeof val === "string" &&
          (val.includes(schemalessObjectFullHint) ||
            val === schemalessObjectJsonHint)
          ? schemalessObjectJsonHint
          : stripSchemaDescriptions(val),
      ]),
  );
};

const compactDeclarationWithLimit =
  (maxDescriptionChars: number) =>
  (decl: LiveFunctionDeclaration): LiveFunctionDeclaration => ({
    ...decl,
    description: decl.description.slice(0, maxDescriptionChars),
    parameters: stripSchemaDescriptions(decl.parameters) as Record<
      string,
      unknown
    >,
  });

const compactDeclaration = compactDeclarationWithLimit(
  maxCompactToolDescriptionChars,
);
const ultraCompactDeclaration = compactDeclarationWithLimit(
  maxUltraCompactToolDescriptionChars,
);

const trimPromptPreservingTail = (
  text: string,
  targetChars: number,
): string => {
  if (text.length <= targetChars) return text;
  const tailChars = Math.min(
    maxPreservedPromptTailChars,
    Math.floor(targetChars * 0.4),
  );
  const headChars = Math.max(250, targetChars - tailChars - 5);
  return `${text.slice(0, headChars)}\n...\n${
    text.slice(text.length - tailChars)
  }`;
};

const utf8ByteLength = (text: string) => new TextEncoder().encode(text).length;

const buildLiveVoiceConfig = (voiceName: string) =>
  voiceName.startsWith("voice_") || voiceName.startsWith("voicekey_")
    ? { voice: voiceName }
    : { prebuiltVoiceConfig: { voiceName } };

const fitPromptAndDeclarationsToBudget = (
  buildJson: (p?: string, decls?: LiveFunctionDeclaration[]) => string,
  prompt?: string,
  declarations?: LiveFunctionDeclaration[],
  maxBytes: number = maxLiveSetupBytes,
): string => {
  let currentDecls = declarations ? [...declarations] : [];
  let currentPrompt = prompt;
  let serialized = buildJson(currentPrompt, currentDecls);
  let byteLength = utf8ByteLength(serialized);

  if (byteLength > maxBytes && currentDecls.length > 0) {
    currentDecls = currentDecls.map(compactDeclaration);
    serialized = buildJson(currentPrompt, currentDecls);
    byteLength = utf8ByteLength(serialized);
  }

  if (byteLength > maxBytes && currentDecls.length > 0) {
    currentDecls = currentDecls.map(ultraCompactDeclaration);
    serialized = buildJson(currentPrompt, currentDecls);
    byteLength = utf8ByteLength(serialized);
  }

  while (
    byteLength > maxBytes &&
    currentDecls.length > minDeclarationsBeforeTrimmingPrompt
  ) {
    currentDecls.pop();
    serialized = buildJson(currentPrompt, currentDecls);
    byteLength = utf8ByteLength(serialized);
  }

  if (
    byteLength > maxBytes &&
    currentPrompt &&
    currentPrompt.length > minPromptCharsBeforePoppingTools
  ) {
    const excess = byteLength - maxBytes + 100;
    currentPrompt = trimPromptPreservingTail(
      currentPrompt,
      Math.max(
        minPromptCharsBeforePoppingTools,
        currentPrompt.length - excess,
      ),
    );
    serialized = buildJson(currentPrompt, currentDecls);
    byteLength = utf8ByteLength(serialized);
  }

  while (byteLength > maxBytes && currentDecls.length > 5) {
    currentDecls.pop();
    serialized = buildJson(currentPrompt, currentDecls);
    byteLength = utf8ByteLength(serialized);
  }

  if (byteLength > maxBytes && currentPrompt) {
    const excess = byteLength - maxBytes + 100;
    currentPrompt = trimPromptPreservingTail(
      currentPrompt,
      Math.max(500, currentPrompt.length - excess),
    );
    serialized = buildJson(currentPrompt, currentDecls);
    byteLength = utf8ByteLength(serialized);
  }

  while (byteLength > maxBytes && currentDecls.length > 0) {
    currentDecls.pop();
    serialized = buildJson(currentPrompt, currentDecls);
    byteLength = utf8ByteLength(serialized);
  }

  return serialized;
};

export const buildLiveSetupMessage = ({
  model = defaultLiveModel,
  voiceName,
  prompt,
  declarations,
  automaticActivityDetection = defaultLiveAutomaticActivityDetection,
  maxBytes = maxLiveSetupBytes,
}: {
  model?: string;
  voiceName: string;
  prompt?: string;
  declarations?: LiveFunctionDeclaration[];
  automaticActivityDetection?: LiveAutomaticActivityDetection;
  maxBytes?: number;
}): string =>
  fitPromptAndDeclarationsToBudget(
    (p, decls) =>
      JSON.stringify({
        setup: {
          model,
          generationConfig: {
            responseModalities: ["AUDIO"],
            speechConfig: {
              voiceConfig: buildLiveVoiceConfig(voiceName),
            },
          },
          realtimeInputConfig: {
            automaticActivityDetection,
          },
          inputAudioTranscription: {},
          outputAudioTranscription: {},
          ...(p ? { systemInstruction: { parts: [{ text: p }] } } : {}),
          ...(decls && decls.length > 0
            ? { tools: [{ functionDeclarations: decls }] }
            : {}),
        },
      }),
    prompt,
    declarations,
    maxBytes,
  );

export const buildLiveContextUpdateMessage = ({
  systemInstruction,
  declarations,
  includeTools = false,
  maxBytes = maxLiveSetupBytes,
}: {
  systemInstruction?: string;
  declarations?: LiveFunctionDeclaration[];
  includeTools?: boolean;
  maxBytes?: number;
}): string =>
  fitPromptAndDeclarationsToBudget(
    (p, decls) =>
      JSON.stringify({
        contextUpdate: {
          ...(p !== undefined
            ? { systemInstruction: { parts: [{ text: p }] } }
            : {}),
          ...(includeTools
            ? {
              tools: {
                tools: decls && decls.length > 0
                  ? [{ functionDeclarations: decls }]
                  : [],
              },
            }
            : {}),
        },
      }),
    systemInstruction,
    declarations,
    maxBytes,
  );

export const createAudioSession = async ({
  apiKey,
  prompt,
  voiceName,
  model = defaultModel,
  turnTimeoutMs = defaultTurnTimeoutMs,
  automaticActivityDetection,
  tools,
  onDebug,
  onSessionEvent,
  onClose,
}: AudioSessionConfig): Promise<AudioSession> => {
  const runInContext = AsyncLocalStorage.snapshot();
  const ws = new WebSocket(
    `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${apiKey}`,
  );
  let pendingTurn: PendingTurn | undefined;
  let activeTurn = false;
  let bufferedEvents: AudioSessionEvent[] = [];
  let pendingToolCount = 0;
  const debug = (message: string) => {
    onDebug?.({ type: "debug", message });
  };

  const addEvent = (event: AudioSessionEvent) => {
    bufferedEvents.push(event);
    onSessionEvent?.(event);
  };

  await new Promise<void>((resolve, reject) => {
    const timeout = setTimeout(
      () =>
        runInContext(() =>
          reject(
            new Error(`Gemini Live setup timed out after ${turnTimeoutMs}ms`),
          )
        ),
      turnTimeoutMs,
    );
    ws.onopen = () =>
      runInContext(() => {
        debug("websocket open");
        const declarations = tools && tools.length > 0
          ? toolsToDeclarations(tools)[0]?.functionDeclarations
          : undefined;
        const setupMsg = buildLiveSetupMessage({
          model,
          voiceName,
          prompt,
          declarations,
          ...(automaticActivityDetection ? { automaticActivityDetection } : {}),
        });
        ws.send(setupMsg);
      });
    ws.onerror = (error) =>
      runInContext(() => {
        clearTimeout(timeout);
        reject(error instanceof Error ? error : new Error(String(error)));
      });
    ws.onclose = (e) =>
      runInContext(() => {
        debug(`close: code=${e.code} reason=${e.reason}`);
        clearTimeout(timeout);
        reject(
          new Error(
            `Gemini Live closed before setupComplete: code=${e.code} reason=${e.reason}`,
          ),
        );
      });
    ws.onmessage = (event) =>
      runInContext(async () => {
        const msg = JSON.parse(await decodeWsData(event.data));
        if (msg.error) {
          debug(`setup error: ${JSON.stringify(msg.error)}`);
          clearTimeout(timeout);
          reject(new Error(JSON.stringify(msg.error)));
          return;
        }
        if (msg.setupComplete) {
          debug("setup complete");
          clearTimeout(timeout);
          resolve();
        }
      });
  });

  const flushEvents = () => {
    if (bufferedEvents.length === 0) return;
    const events = bufferedEvents;
    bufferedEvents = [];
    if (pendingTurn) {
      clearTimeout(pendingTurn.timeout);
      pendingTurn.resolve(events);
      pendingTurn = undefined;
    }
  };

  const rejectPendingTurn = (error: Error) => {
    if (!pendingTurn) return;
    clearTimeout(pendingTurn.timeout);
    pendingTurn.reject(error);
    pendingTurn = undefined;
  };

  ws.onclose = (e) =>
    runInContext(() => {
      console.log(
        `[audio-tool] Gemini WS closed: code=${e.code} reason=${e.reason}`,
      );
      rejectPendingTurn(
        new Error(`Gemini WS closed: code=${e.code} reason=${e.reason}`),
      );
      onClose?.(e.code, e.reason);
    });

  ws.onerror = (e) =>
    runInContext(() => {
      console.error(
        `[audio-tool] Gemini WS error: ${
          e instanceof Error ? e.message : "unknown"
        }`,
      );
    });

  ws.onmessage = (event) =>
    runInContext(async () => {
      const msg = JSON.parse(await decodeWsData(event.data));
      if (msg.error) {
        debug(`message error: ${JSON.stringify(msg.error)}`);
        rejectPendingTurn(new Error(JSON.stringify(msg.error)));
        activeTurn = false;
        bufferedEvents = [];
        return;
      }
      const content = msg.serverContent;
      if (content?.inputTranscription?.text) {
        debug(`input transcription: ${content.inputTranscription.text}`);
        consumeTranscriptEvent(
          bufferedEvents,
          "input_transcript",
          content.inputTranscription.text,
          !!content.inputTranscription.finished,
          onSessionEvent,
        );
      }
      if (content?.outputTranscription?.text) {
        debug(`output transcription: ${content.outputTranscription.text}`);
        consumeTranscriptEvent(
          bufferedEvents,
          "output_transcript",
          content.outputTranscription.text,
          !!content.outputTranscription.finished,
          onSessionEvent,
        );
      }
      const parts = content?.modelTurn?.parts ?? [];
      for (const part of parts) {
        if (part.inlineData?.data) {
          debug(
            `audio chunk from model: ${
              part.inlineData.mimeType ?? "audio/pcm"
            }`,
          );
          addEvent({
            type: "audio",
            chunk: {
              mimeType: part.inlineData.mimeType ?? "audio/pcm;rate=24000",
              dataBase64: part.inlineData.data,
            },
          });
        }
        if (part.text) {
          if (part.thought) {
            addEvent({ type: "thought", text: part.text });
          } else {
            consumeTranscriptEvent(
              bufferedEvents,
              "output_transcript",
              part.text,
              false,
              onSessionEvent,
            );
          }
        }
      }
      const functionCalls = msg.toolCall?.functionCalls ?? [];
      for (const functionCall of functionCalls) {
        if (!functionCall.id || !functionCall.name) continue;
        debug(`tool call: ${functionCall.name}`);
        addEvent({
          type: "tool_call",
          id: functionCall.id,
          name: functionCall.name,
          args: functionCall.args ?? {},
        });
      }
      if (functionCalls.length > 0) {
        pendingToolCount += functionCalls.length;
        flushEvents();
        return;
      }
      if (content?.interrupted) {
        debug("turn interrupted");
        addEvent({ type: "interrupted" });
        flushEvents();
        return;
      }
      if (content?.turnComplete) {
        debug("turn complete");
        activeTurn = false;
        addEvent({ type: "turn_complete" });
        flushEvents();
      }
    });

  const waitForEvents = () => {
    if (
      ws.readyState === WebSocket.CLOSED || ws.readyState === WebSocket.CLOSING
    ) {
      return Promise.reject(new Error("WebSocket is closed"));
    }
    return new Promise<AudioSessionEvent[]>((resolve, reject) => {
      if (pendingTurn) {
        clearTimeout(pendingTurn.timeout);
        pendingTurn.reject(new Error("Overwritten by new turn"));
      }
      const timeout = setTimeout(() => {
        debug("turn timed out");
        reject(new Error("Gemini Live turn timed out"));
      }, turnTimeoutMs) as unknown as number;
      pendingTurn = { resolve, reject, timeout };
      flushEvents();
    });
  };

  const sendClientContent = async ({
    turns,
    turnComplete = true,
  }: ClientContentParams): Promise<AudioSessionEvent[]> => {
    debug(
      `sendClientContent: turns=${
        turns?.length ?? 0
      } turnComplete=${turnComplete}`,
    );
    if (
      ws.readyState === WebSocket.CLOSED || ws.readyState === WebSocket.CLOSING
    ) {
      return Promise.reject(new Error("WebSocket is closed"));
    }
    if (turnComplete) {
      activeTurn = true;
      const wait = waitForEvents();
      ws.send(JSON.stringify({
        clientContent: {
          ...(turns ? { turns } : {}),
          turnComplete: true,
        },
      }));
      return await wait;
    }
    ws.send(JSON.stringify({
      clientContent: {
        ...(turns ? { turns } : {}),
        turnComplete: false,
      },
    }));
    return [];
  };

  return {
    sendClientContent,
    sendContextUpdate: ({
      systemInstruction,
      tools: nextTools,
    }: {
      systemInstruction?: string;
      // deno-lint-ignore no-explicit-any
      tools?: Tool<any>[];
    }) => {
      if (ws.readyState !== WebSocket.OPEN) return;
      if (systemInstruction === undefined && nextTools === undefined) return;
      const declarations = nextTools && nextTools.length > 0
        ? toolsToDeclarations(nextTools)[0]?.functionDeclarations
        : [];
      ws.send(
        buildLiveContextUpdateMessage({
          systemInstruction,
          declarations,
          includeTools: nextTools !== undefined,
        }),
      );
    },
    sendText: (text: string) =>
      sendClientContent({
        turns: [
          {
            role: "user",
            parts: [{ text }],
          },
        ],
        turnComplete: true,
      }),
    sendAudio: async ({ mimeType, dataBase64 }: LiveAudioChunk) => {
      debug(`sendAudio: ${mimeType} bytes=${dataBase64.length}`);
      activeTurn = true;
      const wait = waitForEvents();
      ws.send(JSON.stringify({
        realtimeInput: {
          audio: { mimeType, data: dataBase64 },
        },
      }));
      return await wait;
    },
    sendAudioChunks: async (chunks: LiveAudioChunk[]) => {
      debug(
        `sendAudioChunks: count=${chunks.length} firstMime=${
          chunks[0]?.mimeType ?? "none"
        }`,
      );
      activeTurn = true;
      const wait = waitForEvents();
      for (const chunk of chunks) {
        ws.send(JSON.stringify({
          realtimeInput: {
            audio: { mimeType: chunk.mimeType, data: chunk.dataBase64 },
          },
        }));
        await new Promise((resolve) => setTimeout(resolve, 40));
      }
      ws.send(JSON.stringify({
        clientContent: { turnComplete: true },
      }));
      return await wait;
    },
    streamAudioChunks: (chunks: LiveAudioChunk[]) => {
      activeTurn = true;
      for (const chunk of chunks) {
        const payload = {
          realtimeInput: {
            audio: { mimeType: chunk.mimeType, data: chunk.dataBase64 },
          },
        };
        ws.send(JSON.stringify(payload));
      }
    },
    commitTurn: () => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
          clientContent: { turnComplete: true },
        }));
      }
    },
    continueTurn: async () => {
      if (!activeTurn) return [];
      return await waitForEvents();
    },
    respondToToolCall: ({
      id,
      name,
      response,
      scheduling = "WHEN_IDLE",
    }: {
      id: string;
      name: string;
      response: Record<string, unknown>;
      scheduling?: "WHEN_IDLE" | "SILENT" | "INTERRUPT";
    }) => {
      if (ws.readyState !== WebSocket.OPEN) {
        console.error(
          `[audio-tool] respondToToolCall(${name}): WebSocket not open (readyState=${ws.readyState})`,
        );
        return;
      }
      ws.send(JSON.stringify({
        toolResponse: {
          functionResponses: [{
            id,
            name,
            response,
            scheduling,
          }],
        },
      }));
      pendingToolCount = Math.max(0, pendingToolCount - 1);
    },
    close: async () => {
      if (ws.readyState === WebSocket.CLOSED) return;
      if (pendingTurn) {
        clearTimeout(pendingTurn.timeout);
        pendingTurn.resolve(bufferedEvents);
        pendingTurn = undefined;
      }
      await new Promise<void>((resolve) => {
        ws.onclose = () => resolve();
        ws.close();
      });
    },
  };
};
