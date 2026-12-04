import { assertEquals } from "@std/assert";
import { pipe } from "gamla";
import { z } from "zod/v4";
import { overrideTime, runAgent } from "../mod.ts";
import {
  type HistoryEvent,
  injectAccessHistory,
  injectOutputEvent,
  participantUtteranceTurn,
  tool,
} from "../src/agent.ts";
import {
  injectGeminiModelCallTimeoutMs,
  injectGeminiSdkExchange,
} from "../src/geminiAgent.ts";
import { geminiFallbackVersion, geminiFlashVersion } from "../src/gemini.ts";

// Gemini-specific: tests per-model timeout cooldown in geminiAgent.ts so a
// hanging primary model does not burn full call timeouts on every subsequent
// iteration within the same run or shortly afterward.

const echoTool = tool({
  name: "echo_tool",
  description: "Returns a short confirmation.",
  parameters: z.object({ value: z.string() }),
  handler: ({ value }) => Promise.resolve(`echo:${value}`),
});

Deno.test("Gemini primary model timeout activates cooldown so subsequent iterations route straight to fallback", async () => {
  let now = 1_770_000_000_000;
  const history: HistoryEvent[] = [
    {
      ...participantUtteranceTurn({ name: "user", text: "Run echo and reply" }),
      timestamp: now - 1000,
    },
  ];
  const attemptedModels: string[] = [];
  let fallbackCalls = 0;

  const scriptedExchange = (
    signal: AbortSignal,
    args: { req: { model?: string } },
  ) => {
    const model = args.req.model ?? "";
    attemptedModels.push(model);
    if (model === geminiFlashVersion) {
      return new Promise<never>((_resolve, reject) => {
        signal.addEventListener("abort", () => reject(new Error("aborted")), {
          once: true,
        });
      });
    }
    fallbackCalls++;
    if (fallbackCalls === 1) {
      return Promise.resolve({
        parts: [{
          functionCall: {
            id: "call-1",
            name: "echo_tool",
            args: { value: "ok" },
          },
        }],
        finishReason: "STOP",
      });
    }
    return Promise.resolve({
      parts: [{ text: "Done via fallback." }],
      finishReason: "STOP",
    });
  };

  await pipe(
    overrideTime(() => now),
    injectGeminiModelCallTimeoutMs(() => 40),
    injectGeminiSdkExchange(scriptedExchange),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
  )(runAgent)({
    maxIterations: 5,
    tools: [echoTool],
    prompt: "Call echo_tool then reply.",
    timezoneIANA: "UTC",
  });

  assertEquals(
    attemptedModels,
    [geminiFlashVersion, geminiFallbackVersion, geminiFallbackVersion],
    "Second iteration must route straight to fallback during timeout cooldown instead of hanging on the primary model again",
  );

  // Advance past cooldown and verify primary model is probed again.
  now += 5 * 60 * 1000;
  const probeModels: string[] = [];
  const history2: HistoryEvent[] = [
    {
      ...participantUtteranceTurn({ name: "user", text: "Hello again" }),
      timestamp: now - 1000,
    },
  ];
  await pipe(
    overrideTime(() => now),
    injectGeminiModelCallTimeoutMs(() => 40),
    injectGeminiSdkExchange((_signal, args) => {
      probeModels.push(args.req.model ?? "");
      return Promise.resolve({
        parts: [{ text: "Primary recovered." }],
        finishReason: "STOP",
      });
    }),
    injectAccessHistory(() => Promise.resolve(history2)),
    injectOutputEvent((event) => {
      history2.push(event);
      return Promise.resolve();
    }),
  )(runAgent)({
    maxIterations: 3,
    tools: [],
    prompt: "Reply briefly.",
    timezoneIANA: "UTC",
  });

  assertEquals(
    probeModels,
    [geminiFlashVersion],
    "Primary model must be retried once timeout cooldown expires",
  );
});
