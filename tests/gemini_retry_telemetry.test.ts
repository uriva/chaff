import { assert, assertEquals } from "@std/assert";
import { pipe } from "gamla";
import {
  clearGeminiModelTimeoutCooldowns,
  type GeminiRetryEvent,
  injectGeminiModelCallTimeoutMs,
  injectGeminiRetryLogger,
  injectGeminiSdkExchange,
  injectTimerMs,
  type ModelCallMeta,
  overrideTime,
  runAgent,
} from "../mod.ts";
import {
  type HistoryEvent,
  injectAccessHistory,
  injectOutputEvent,
  participantUtteranceTurn,
} from "../src/agent.ts";
import { geminiFallbackVersion, geminiFlashVersion } from "../src/gemini.ts";

// Gemini-specific: verifies retry/fallback telemetry and ModelCallMeta reported
// through injectGeminiRetryLogger and injectTimerMs.

Deno.test("Gemini telemetry reports single-attempt metadata with zero retries on happy path", async () => {
  clearGeminiModelTimeoutCooldowns();
  const now = 1_770_100_000_000;
  const history: HistoryEvent[] = [
    {
      ...participantUtteranceTurn({ name: "user", text: "Hello" }),
      timestamp: now - 1000,
    },
  ];
  const retries: GeminiRetryEvent[] = [];
  const timings: Array<{ elapsedMs: number; meta?: ModelCallMeta }> = [];

  await pipe(
    overrideTime(() => now),
    injectGeminiRetryLogger((event) => {
      retries.push(event);
    }),
    injectTimerMs((elapsedMs, meta) => {
      timings.push({ elapsedMs, meta });
    }),
    injectGeminiSdkExchange(() =>
      Promise.resolve({
        parts: [{ text: "Hi there." }],
        finishReason: "STOP",
      })
    ),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
  )(runAgent)({
    maxIterations: 3,
    tools: [],
    prompt: "Reply briefly.",
    timezoneIANA: "UTC",
  });

  assertEquals(retries, []);
  assertEquals(timings.length, 1);
  assertEquals(timings[0].meta?.model, geminiFlashVersion);
  assertEquals(timings[0].meta?.attempts, 1);
  assertEquals(timings[0].meta?.retryCount, 0);
  assertEquals(timings[0].meta?.fallbackUsed, false);
  assert(typeof timings[0].meta?.lastAttemptMs === "number");
});

Deno.test("Gemini telemetry logs transient 503 retry and reports retryCount in ModelCallMeta", async () => {
  clearGeminiModelTimeoutCooldowns();
  const now = 1_770_200_000_000;
  const history: HistoryEvent[] = [
    {
      ...participantUtteranceTurn({ name: "user", text: "Check status" }),
      timestamp: now - 1000,
    },
  ];
  const retries: GeminiRetryEvent[] = [];
  const timings: Array<{ elapsedMs: number; meta?: ModelCallMeta }> = [];
  const calls = { count: 0 };

  await pipe(
    overrideTime(() => now),
    injectGeminiRetryLogger((event) => {
      retries.push(event);
    }),
    injectTimerMs((elapsedMs, meta) => {
      timings.push({ elapsedMs, meta });
    }),
    injectGeminiSdkExchange(() => {
      calls.count += 1;
      if (calls.count === 1) {
        const err = new Error("Service Unavailable");
        Object.assign(err, { status: 503 });
        return Promise.reject(err);
      }
      return Promise.resolve({
        parts: [{ text: "All good." }],
        finishReason: "STOP",
      });
    }),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
  )(runAgent)({
    maxIterations: 3,
    tools: [],
    prompt: "Reply briefly.",
    timezoneIANA: "UTC",
  });

  assertEquals(retries.length, 1);
  assertEquals(retries[0].model, geminiFlashVersion);
  assertEquals(retries[0].attempt, 1);
  assertEquals(retries[0].status, 503);
  assertEquals(retries[0].isFallback, false);
  assertEquals(retries[0].isTimeout, false);
  assertEquals(timings.length, 1);
  assertEquals(timings[0].meta?.model, geminiFlashVersion);
  assertEquals(timings[0].meta?.attempts, 2);
  assertEquals(timings[0].meta?.retryCount, 1);
  assertEquals(timings[0].meta?.fallbackUsed, false);
});

Deno.test("Gemini telemetry logs timeout and reports fallbackUsed when primary times out", async () => {
  clearGeminiModelTimeoutCooldowns();
  const now = 1_770_300_000_000;
  const history: HistoryEvent[] = [
    {
      ...participantUtteranceTurn({ name: "user", text: "Quick reply" }),
      timestamp: now - 1000,
    },
  ];
  const retries: GeminiRetryEvent[] = [];
  const timings: Array<{ elapsedMs: number; meta?: ModelCallMeta }> = [];

  await pipe(
    overrideTime(() => now),
    injectGeminiModelCallTimeoutMs(() => 30),
    injectGeminiRetryLogger((event) => {
      retries.push(event);
    }),
    injectTimerMs((elapsedMs, meta) => {
      timings.push({ elapsedMs, meta });
    }),
    injectGeminiSdkExchange((signal, args) => {
      if (args.req.model === geminiFlashVersion) {
        return new Promise<never>((_resolve, reject) => {
          signal.addEventListener("abort", () => reject(new Error("aborted")), {
            once: true,
          });
        });
      }
      return Promise.resolve({
        parts: [{ text: "Recovered via fallback." }],
        finishReason: "STOP",
      });
    }),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
  )(runAgent)({
    maxIterations: 3,
    tools: [],
    prompt: "Reply briefly.",
    timezoneIANA: "UTC",
  });

  assertEquals(retries.length, 1);
  assertEquals(retries[0].model, geminiFlashVersion);
  assertEquals(retries[0].isTimeout, true);
  assertEquals(retries[0].isFallback, false);
  assertEquals(timings.length, 1);
  assertEquals(timings[0].meta?.model, geminiFallbackVersion);
  assertEquals(timings[0].meta?.attempts, 2);
  assertEquals(timings[0].meta?.retryCount, 1);
  assertEquals(timings[0].meta?.fallbackUsed, true);
  clearGeminiModelTimeoutCooldowns();
});
