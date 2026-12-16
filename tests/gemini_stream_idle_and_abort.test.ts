import { assert, assertEquals } from "@std/assert";
import type {
  GenerateContentParameters,
  GenerateContentResponse,
} from "@google/genai";
import { pipe } from "gamla";
import {
  clearGeminiModelTimeoutCooldowns,
  geminiFallbackVersion,
  geminiFlashVersion,
  type HistoryEvent,
  injectAccessHistory,
  injectCallModel,
  injectGeminiModelCallTimeoutMs,
  injectGeminiSdkStream,
  injectGeminiStreamIdleTimeoutMs,
  injectGeminiStreamOpenPerFileMs,
  injectGeminiToken,
  injectOutputEvent,
  injectRunAbortSignal,
  injectStreamChunk,
  injectStreamThinkingChunk,
  ownUtteranceTurn,
  participantUtteranceTurn,
  runAgent,
} from "../mod.ts";

const makeChunk = (
  parts: NonNullable<
    NonNullable<GenerateContentResponse["candidates"]>[number]["content"]
  >["parts"],
  finishReason?: string,
): GenerateContentResponse =>
  ({
    candidates: [
      {
        content: {
          role: "model",
          parts,
        },
        ...(finishReason ? { finishReason } : {}),
      },
    ],
  }) as unknown as GenerateContentResponse;

const singleTurnIterable = (
  response: GenerateContentResponse,
): AsyncIterable<GenerateContentResponse> => ({
  async *[Symbol.asyncIterator]() {
    await Promise.resolve();
    yield response;
  },
});

const abortableWait = (ms: number, signal?: AbortSignal): Promise<void> => {
  if (signal?.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const cleanup = () => signal?.removeEventListener("abort", onAbort);
    const onAbort = () => {
      clearTimeout(timer);
      cleanup();
      resolve();
    };
    const timer = setTimeout(() => {
      cleanup();
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
};

const hangUntilAbort = (signal?: AbortSignal): Promise<never> =>
  new Promise((_resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error("aborted"));
      return;
    }
    signal?.addEventListener("abort", () => reject(new Error("aborted")), {
      once: true,
    });
  });

const runMinimalGeminiAgent = (
  history: HistoryEvent[],
  disableStreaming = true,
) =>
  pipe(
    injectGeminiToken("test-token"),
    injectAccessHistory(() => Promise.resolve([...history])),
    injectOutputEvent((ev) => {
      history.push(ev);
      return Promise.resolve();
    }),
  )(() =>
    runAgent({
      maxIterations: 5,
      disableStreaming,
      tools: [],
      prompt: "You are a helpful assistant. Reply concisely.",
      timezoneIANA: "UTC",
    })
  )();

Deno.test("disableStreaming call that hangs before first chunk fails over via idle timeout without waiting for overall timeout and activates cooldown", async () => {
  clearGeminiModelTimeoutCooldowns();
  const attemptedModels: string[] = [];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "Say hello" }),
  ];

  const startedAt = Date.now();
  await pipe(
    injectGeminiModelCallTimeoutMs(() => 400),
    injectGeminiStreamIdleTimeoutMs(() => 50),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      const model = req.model ?? "";
      attemptedModels.push(model);
      const signal = req.config?.abortSignal;
      if (model === geminiFlashVersion) {
        return hangUntilAbort(signal);
      }
      return Promise.resolve(
        singleTurnIterable(
          makeChunk([{ text: "Recovered via fallback." }], "STOP"),
        ),
      );
    }),
  )(() => runMinimalGeminiAgent(history, true))();

  const elapsedMs = Date.now() - startedAt;
  assert(
    elapsedMs < 250,
    `Expected fast idle failover (<250ms), took ${elapsedMs}ms`,
  );
  assertEquals(attemptedModels, [geminiFlashVersion, geminiFallbackVersion]);
  assert(
    history.some(
      (e) =>
        e.type === "own_utterance" &&
        e.text.includes("Recovered via fallback."),
    ),
  );

  // Confirm primary model entered timeout cooldown by issuing a follow-up turn.
  const followUpAttempted: string[] = [];
  const followUpHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "Still cooled down?" }),
  ];
  await pipe(
    injectGeminiModelCallTimeoutMs(() => 400),
    injectGeminiStreamIdleTimeoutMs(() => 50),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      followUpAttempted.push(req.model ?? "");
      return Promise.resolve(
        singleTurnIterable(makeChunk([{ text: "Cooldown active." }], "STOP")),
      );
    }),
  )(() => runMinimalGeminiAgent(followUpHistory, true))();

  assertEquals(followUpAttempted, [geminiFallbackVersion]);
});

Deno.test("disableStreaming call that stalls mid-stream after chunk #1 fails over via idle timeout before overall timeout", async () => {
  clearGeminiModelTimeoutCooldowns();
  const attemptedModels: string[] = [];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "Think and reply" }),
  ];

  const startedAt = Date.now();
  await pipe(
    injectGeminiModelCallTimeoutMs(() => 400),
    injectGeminiStreamIdleTimeoutMs(() => 50),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      const model = req.model ?? "";
      attemptedModels.push(model);
      const signal = req.config?.abortSignal;
      if (model === geminiFlashVersion) {
        const stalledAfterChunkOne: AsyncIterable<GenerateContentResponse> = {
          async *[Symbol.asyncIterator]() {
            await abortableWait(10, signal);
            yield makeChunk([{ thought: true, text: "Partial thought..." }]);
            await hangUntilAbort(signal);
          },
        };
        return Promise.resolve(stalledAfterChunkOne);
      }
      return Promise.resolve(
        singleTurnIterable(
          makeChunk([{ text: "Fallback after mid-stream stall." }], "STOP"),
        ),
      );
    }),
  )(() => runMinimalGeminiAgent(history, true))();

  const elapsedMs = Date.now() - startedAt;
  assert(
    elapsedMs < 250,
    `Expected fast failover after mid-stream stall (<250ms), took ${elapsedMs}ms`,
  );
  assertEquals(attemptedModels, [geminiFlashVersion, geminiFallbackVersion]);
  assert(
    history.some(
      (e) =>
        e.type === "own_utterance" &&
        e.text.includes("Fallback after mid-stream stall."),
    ),
  );
});

Deno.test("active slow stream longer than idle timeout but under overall timeout succeeds on primary and preserves disableStreaming buffered callback behavior", async () => {
  clearGeminiModelTimeoutCooldowns();
  const attemptedModels: string[] = [];
  const streamChunksSeen: string[] = [];
  const thinkingChunksSeen: string[] = [];
  const timingLog: string[] = [];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "Think deeply" }),
  ];

  await pipe(
    injectGeminiModelCallTimeoutMs(() => 400),
    injectGeminiStreamIdleTimeoutMs(() => 60),
    injectStreamChunk((chunk) => {
      timingLog.push(`text:${chunk}`);
      streamChunksSeen.push(chunk);
    }),
    injectStreamThinkingChunk((chunk) => {
      timingLog.push(`thought:${chunk}`);
      thinkingChunksSeen.push(chunk);
    }),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      attemptedModels.push(req.model ?? "");
      const signal = req.config?.abortSignal;
      const activeSlowStream: AsyncIterable<GenerateContentResponse> = {
        async *[Symbol.asyncIterator]() {
          await abortableWait(30, signal);
          yield makeChunk([{ thought: true, text: "Step 1. " }]);
          timingLog.push("yielded-1");
          assertEquals(
            streamChunksSeen.length + thinkingChunksSeen.length,
            0,
            "disableStreaming=true must not invoke stream callbacks mid-stream",
          );
          await abortableWait(30, signal);
          yield makeChunk([{ thought: true, text: "Step 2." }]);
          await abortableWait(30, signal);
          yield makeChunk([{ text: "Final " }]);
          await abortableWait(30, signal);
          yield makeChunk([{ text: "answer." }]);
          await abortableWait(10, signal);
          yield makeChunk([{ text: "", thoughtSignature: "sig-1" }], "STOP");
          timingLog.push("yielded-final");
        },
      };
      return Promise.resolve(activeSlowStream);
    }),
  )(() => runMinimalGeminiAgent(history, true))();

  assertEquals(attemptedModels, [geminiFlashVersion]);
  assertEquals(thinkingChunksSeen.join(""), "Step 1. Step 2.");
  assertEquals(streamChunksSeen.join(""), "Final answer.");
  assert(
    timingLog.indexOf("yielded-final") <
      timingLog.indexOf("thought:Step 1. Step 2."),
    `Expected buffered callbacks only after stream finished, got: ${
      JSON.stringify(timingLog)
    }`,
  );
  assert(
    history.some(
      (e) => e.type === "own_thought" && e.text.includes("Step 1. Step 2."),
    ),
  );
  assertEquals(
    history
      .filter((e) => e.type === "own_utterance")
      .map((e) => e.text)
      .join(""),
    "Final answer.",
  );
});

Deno.test("injectRunAbortSignal immediately aborts in-flight callModel and hung Gemini stream without retries, fallback, or timeout cooldown", async () => {
  clearGeminiModelTimeoutCooldowns();

  // Case A: fake injected callModel hanging 500ms interrupted at 30ms
  const fakeHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "First message" }),
  ];
  const fakeAbort = new AbortController();
  const fakeTimer = setTimeout(() => fakeAbort.abort(), 30);
  const startedA = Date.now();
  await pipe(
    injectRunAbortSignal(() => fakeAbort.signal),
    injectAccessHistory(() => Promise.resolve([...fakeHistory])),
    injectOutputEvent((ev) => {
      fakeHistory.push(ev);
      return Promise.resolve();
    }),
    injectCallModel(() =>
      new Promise((resolve) => {
        const t = setTimeout(
          () => resolve([ownUtteranceTurn("Too late")]),
          500,
        );
        fakeAbort.signal.addEventListener("abort", () => {
          clearTimeout(t);
          resolve([ownUtteranceTurn("Too late")]);
        }, { once: true });
      })
    ),
  )(() =>
    runAgent({
      maxIterations: 5,
      disableStreaming: true,
      tools: [],
      prompt: "Reply briefly.",
      timezoneIANA: "UTC",
    })
  )();
  clearTimeout(fakeTimer);
  const elapsedA = Date.now() - startedA;
  assert(
    elapsedA < 200,
    `Expected aborted fake callModel to exit quickly (<200ms), took ${elapsedA}ms`,
  );
  assertEquals(fakeHistory.length, 1);

  // Case B: hung geminiSdkStream interrupted at 30ms (no retry, no fallback, no cooldown)
  const attemptedModels: string[] = [];
  const geminiHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "First Gemini call" }),
  ];
  const geminiAbort = new AbortController();
  const geminiTimer = setTimeout(() => geminiAbort.abort(), 30);
  const startedB = Date.now();
  await pipe(
    injectRunAbortSignal(() => geminiAbort.signal),
    injectGeminiModelCallTimeoutMs(() => 500),
    injectGeminiStreamIdleTimeoutMs(() => 500),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      attemptedModels.push(req.model ?? "");
      return hangUntilAbort(req.config?.abortSignal);
    }),
  )(() => runMinimalGeminiAgent(geminiHistory, true))();
  clearTimeout(geminiTimer);
  const elapsedB = Date.now() - startedB;
  assert(
    elapsedB < 200,
    `Expected aborted hung Gemini stream to exit quickly (<200ms), took ${elapsedB}ms`,
  );
  assertEquals(attemptedModels, [geminiFlashVersion]);
  assertEquals(geminiHistory.length, 1);

  // Verify primary model was NOT placed in timeout cooldown by external abort.
  const nextModels: string[] = [];
  const nextHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "Superseding message" }),
  ];
  await pipe(
    injectGeminiModelCallTimeoutMs(() => 500),
    injectGeminiStreamIdleTimeoutMs(() => 500),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      nextModels.push(req.model ?? "");
      return Promise.resolve(
        singleTurnIterable(
          makeChunk([{ text: "Primary still enabled." }], "STOP"),
        ),
      );
    }),
  )(() => runMinimalGeminiAgent(nextHistory, true))();
  assertEquals(nextModels, [geminiFlashVersion]);
});

const gcsImageHistory = (count: number): HistoryEvent[] =>
  Array.from({ length: count }, (_, idx) =>
    participantUtteranceTurn({
      name: "user",
      text: `Document ${idx + 1}`,
      attachments: [{
        kind: "file",
        mimeType: "image/jpeg",
        fileUri: `https://storage.googleapis.com/example-bucket/doc-${
          idx + 1
        }.jpg`,
      }],
    }));

Deno.test("multimodal stream-open exceeding base idle timeout succeeds on primary using per-file budget without cooldown", async () => {
  clearGeminiModelTimeoutCooldowns();
  const attemptedModels: string[] = [];
  const history = gcsImageHistory(3);

  await pipe(
    injectGeminiModelCallTimeoutMs(() => 1000),
    injectGeminiStreamIdleTimeoutMs(() => 50),
    injectGeminiStreamOpenPerFileMs(() => 40),
    injectGeminiSdkStream(async (req: GenerateContentParameters) => {
      attemptedModels.push(req.model ?? "");
      await abortableWait(90, req.config?.abortSignal);
      return singleTurnIterable(
        makeChunk([{ text: "Processed all 3 images." }], "STOP"),
      );
    }),
  )(() => runMinimalGeminiAgent(history, true))();

  assertEquals(attemptedModels, [geminiFlashVersion]);
  assert(
    history.some(
      (e) =>
        e.type === "own_utterance" &&
        e.text.includes("Processed all 3 images."),
    ),
  );
});

Deno.test("multimodal stream that stalls mid-stream after chunk #1 still fails over at base idle timeout", async () => {
  clearGeminiModelTimeoutCooldowns();
  const attemptedModels: string[] = [];
  const history = gcsImageHistory(3);

  const startedAt = Date.now();
  await pipe(
    injectGeminiModelCallTimeoutMs(() => 1000),
    injectGeminiStreamIdleTimeoutMs(() => 50),
    injectGeminiStreamOpenPerFileMs(() => 80),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      const model = req.model ?? "";
      attemptedModels.push(model);
      const signal = req.config?.abortSignal;
      if (model === geminiFlashVersion) {
        const stalledAfterFirstChunk: AsyncIterable<GenerateContentResponse> = {
          async *[Symbol.asyncIterator]() {
            await abortableWait(10, signal);
            yield makeChunk([{ thought: true, text: "Inspecting images..." }]);
            await hangUntilAbort(signal);
          },
        };
        return Promise.resolve(stalledAfterFirstChunk);
      }
      return Promise.resolve(
        singleTurnIterable(
          makeChunk(
            [{ text: "Fallback succeeded after chunk stall." }],
            "STOP",
          ),
        ),
      );
    }),
  )(() => runMinimalGeminiAgent(history, true))();

  const elapsedMs = Date.now() - startedAt;
  assert(
    elapsedMs < 220,
    `Expected mid-stream stall on multimodal call to fail over at base idle timeout (<220ms), took ${elapsedMs}ms`,
  );
  assertEquals(attemptedModels, [geminiFlashVersion, geminiFallbackVersion]);
});

Deno.test("multimodal first-chunk stream-open budget is capped at modelCallTimeoutMs", async () => {
  clearGeminiModelTimeoutCooldowns();
  const attemptedModels: string[] = [];
  const history = gcsImageHistory(3);

  const startedAt = Date.now();
  await pipe(
    injectGeminiModelCallTimeoutMs(() => 90),
    injectGeminiStreamIdleTimeoutMs(() => 40),
    injectGeminiStreamOpenPerFileMs(() => 100),
    injectGeminiSdkStream((req: GenerateContentParameters) => {
      const model = req.model ?? "";
      attemptedModels.push(model);
      const signal = req.config?.abortSignal;
      if (model === geminiFlashVersion) {
        return hangUntilAbort(signal);
      }
      return Promise.resolve(
        singleTurnIterable(
          makeChunk(
            [{ text: "Fallback after capped stream-open timeout." }],
            "STOP",
          ),
        ),
      );
    }),
  )(() => runMinimalGeminiAgent(history, true))();

  const elapsedMs = Date.now() - startedAt;
  assert(
    elapsedMs < 240,
    `Expected capped stream-open timeout (~90ms, not uncapped 340ms), took ${elapsedMs}ms`,
  );
  assertEquals(attemptedModels, [geminiFlashVersion, geminiFallbackVersion]);
});
