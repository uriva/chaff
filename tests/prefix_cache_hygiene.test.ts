import { assert, assertEquals } from "@std/assert";
import type {
  GenerateContentParameters,
  GenerateContentResponse,
} from "@google/genai";
import { RequestCacheControlMode, ThinkingLevel } from "@google/genai";
import { pipe } from "gamla";
import { z } from "zod/v4";
import {
  compactToolResultsInMemory,
  type DecisionAnswer,
  geminiGenText,
  type HistoryEvent,
  injectCallModel,
  injectDecisionModel,
  injectGeminiSdkExchange,
  injectGeminiToken,
  ownUtteranceTurn,
  runAgent,
  type Skill,
  tool,
} from "../mod.ts";
import {
  geminiGenJsonFromConvo,
  injectGeminiGenerateContent,
} from "../src/gemini.ts";
import { buildReq } from "../src/geminiAgent.ts";
import {
  injectCallModelWrapper,
  learnSkillToolName,
  overrideTime,
  projectHistoryToModelContext,
  setThinkingLevelToolName,
  stalePlainThoughtRetentionMs,
  waitAllPreModelDecisions,
} from "../src/agent.ts";
import { agentDeps } from "../test_helpers.ts";

Deno.test(
  "continuousCompaction keeps active-turn large/spilled tool results intact and freezes prior-turn clock during active turn",
  async () => {
    const turnStart = 1_700_000_000_000;
    const scratch = new Map<string, string>();
    const setScratch = (id: string, content: string): Promise<void> => {
      scratch.set(id, content);
      return Promise.resolve();
    };

    const priorResult = "prior-log-line\n".repeat(450); // ~6,750 chars
    const spilledResult = "output-line\n".repeat(1_550) +
      '\n\n[Tool output was truncated (30000 chars, 2500 lines total). If you need more of the content or want to search through it, you can call read_scratch_file({id: "call-big", startLine: 1551})]';
    const largeInlineResult = "detail-row\n".repeat(1_500); // ~16,500 chars (>15k, <=20k)

    const history: HistoryEvent[] = [
      // Prior turn: 9 minutes before active turn start
      {
        id: "call-prior",
        type: "tool_call",
        isOwn: true,
        name: "fetch_logs",
        parameters: { service: "api" },
        timestamp: turnStart - 9 * 60_000,
      },
      {
        id: "res-prior",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-prior",
        result: priorResult,
        timestamp: turnStart - 9 * 60_000 + 500,
      },
      {
        id: "utt-prior",
        type: "own_utterance",
        isOwn: true,
        text: "Checked logs.",
        timestamp: turnStart - 9 * 60_000 + 1_000,
      },
      // Active turn starts here
      {
        id: "user-now",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Inspect full state and run follow-up checks.",
        timestamp: turnStart,
      },
      {
        id: "call-big",
        type: "tool_call",
        isOwn: true,
        name: "read_state",
        parameters: {},
        timestamp: turnStart + 1_000,
      },
      {
        id: "res-big",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-big",
        result: spilledResult,
        timestamp: turnStart + 2_000,
      },
      {
        id: "call-inline",
        type: "tool_call",
        isOwn: true,
        name: "query_metrics",
        parameters: {},
        timestamp: turnStart + 10_000,
      },
      {
        id: "res-inline",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-inline",
        result: largeInlineResult,
        timestamp: turnStart + 11_000,
      },
      // 3 additional tool steps within the same active turn
      ...[1, 2, 3].flatMap((n): HistoryEvent[] => [
        {
          id: `call-step-${n}`,
          type: "tool_call",
          isOwn: true,
          name: "check_item",
          parameters: { n },
          timestamp: turnStart + (20 + n * 10) * 1_000,
        },
        {
          id: `res-step-${n}`,
          type: "tool_result",
          isOwn: true,
          toolCallId: `call-step-${n}`,
          result: `ok-${n}`,
          timestamp: turnStart + (21 + n * 10) * 1_000,
        },
      ]),
    ];

    // Evaluate 3 minutes into the active turn (prior event is now 12m old vs 9m at turnStart)
    const compactedAtStart = await overrideTime(() => turnStart + 60_000)(() =>
      compactToolResultsInMemory(history, {
        setScratch,
        activeTurnStartedAt: turnStart,
      })
    )();
    const compactedLaterInTurn = await overrideTime(() =>
      turnStart + 3 * 60_000
    )(() =>
      compactToolResultsInMemory(history, {
        setScratch,
        activeTurnStartedAt: turnStart,
      })
    )();

    const getRes = (events: HistoryEvent[], id: string) =>
      events.find((e) => e.id === id && e.type === "tool_result");

    assertEquals(
      (getRes(compactedLaterInTurn, "res-big") as { result: string }).result,
      spilledResult,
      "Spilled tool result from active turn must NOT be rewritten mid-turn",
    );
    assertEquals(
      (getRes(compactedLaterInTurn, "res-inline") as { result: string }).result,
      largeInlineResult,
      "15k-20k tool result from active turn must NOT be rewritten mid-turn",
    );
    assertEquals(
      (getRes(compactedLaterInTurn, "res-prior") as { result: string }).result,
      (getRes(compactedAtStart, "res-prior") as { result: string }).result,
      "Prior-turn compaction decision must stay frozen to activeTurnStartedAt throughout the turn",
    );
  },
);

Deno.test(
  "continuousCompaction counts consecutive multi-bubble own_utterances as one completed turn",
  async () => {
    const now = 1_700_000_000_000;
    const scratch = new Map<string, string>();
    const setScratch = (id: string, content: string): Promise<void> => {
      scratch.set(id, content);
      return Promise.resolve();
    };
    const fileSlice = "const line = 1;\n".repeat(320); // ~5,120 chars

    const history: HistoryEvent[] = [
      {
        id: "read-1",
        type: "tool_call",
        isOwn: true,
        name: "read_file",
        parameters: { path: "app.ts" },
        timestamp: now - 90_000,
      },
      {
        id: "read-1-res",
        type: "tool_result",
        isOwn: true,
        toolCallId: "read-1",
        result: fileSlice,
        timestamp: now - 89_000,
      },
      // A single assistant reply split into 4 bubbles
      ...[1, 2, 3, 4].map((i): HistoryEvent => ({
        id: `bubble-${i}`,
        type: "own_utterance",
        isOwn: true,
        text: `Part ${i} of the diagnosis.`,
        timestamp: now - 10_000 + i * 10,
      })),
      {
        id: "user-follow",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Continue.",
        timestamp: now,
      },
    ];

    const compacted = await overrideTime(() => now)(() =>
      compactToolResultsInMemory(history, {
        setScratch,
        activeTurnStartedAt: now,
      })
    )();
    const res = compacted.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.id === "read-1-res" && e.type === "tool_result",
    );
    assertEquals(
      res?.result,
      fileSlice,
      "A 4-bubble reply is 1 turn, not 4 — must not prematurely compact a 90s-old tool result",
    );
  },
);

Deno.test(
  "turnContext sits ephemerally at turn tail so volatile notices never bust history prefix cache",
  async () => {
    const t0 = 1_700_000_000_000;
    const history: HistoryEvent[] = [
      {
        id: "u1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Kick off the analysis.",
        timestamp: t0,
      },
      {
        id: "a1",
        type: "own_utterance",
        isOwn: true,
        text: "Analysis started.",
        timestamp: t0 + 1_000,
      },
      {
        id: "u2",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Check status now.",
        timestamp: t0 + 5_000,
      },
    ];

    const pingTool = tool({
      name: "ping_status",
      description: "Check status.",
      parameters: z.object({}),
      handler: () => Promise.resolve("all green"),
    });

    const turn1Reqs: GenerateContentParameters[] = [];
    await overrideTime(() => t0 + 5_000)(() =>
      injectGeminiToken("test-token")(
        injectGeminiSdkExchange((_signal, { req }) => {
          turn1Reqs.push(req);
          return Promise.resolve({
            parts: turn1Reqs.length === 1
              ? [{
                functionCall: {
                  id: "call-ping-1",
                  name: "ping_status",
                  args: {},
                },
                thoughtSignature: "c2lnLTE=",
              }]
              : [{ text: "Status is all green." }],
            finishReason: undefined,
            usageMetadata: undefined,
            promptBlockReason: undefined,
          });
        })(() =>
          agentDeps(history)(runAgent)({
            maxIterations: 4,
            disableStreaming: true,
            tools: [pingTool],
            prompt: "You are a coordinator.",
            conversationContext: "Stable thread metadata.",
            turnContext: "Active background worker: job-42 (running).",
            timezoneIANA: "UTC",
          })
        ),
      )()
    )();

    assertEquals(turn1Reqs.length, 2);
    assertEquals(
      turn1Reqs[0].config?.systemInstruction,
      turn1Reqs[1].config?.systemInstruction,
    );
    const c0 = turn1Reqs[0].contents as unknown[];
    const c1 = turn1Reqs[1].contents as unknown[];
    // Iter 1 prefix (including turnContext) must be byte-identical in Iter 2
    assertEquals(
      JSON.stringify(c0),
      JSON.stringify(c1.slice(0, c0.length)),
      "Iter 1 contents (including turnContext) must stay byte-identical in Iter 2",
    );
    assert(
      JSON.stringify(c0).includes("Active background worker: job-42"),
      "turnContext must be delivered to the model",
    );
    // turnContext must NOT appear before the first user utterance
    const c0Str = JSON.stringify(c0);
    assert(
      c0Str.indexOf("Kick off the analysis.") <
        c0Str.indexOf("Active background worker: job-42"),
      "turnContext must appear AFTER prior history, not before it",
    );
    // turnContext must NOT be persisted in history
    assertEquals(
      history.some((e) =>
        "text" in e && typeof e.text === "string" &&
        e.text.includes("Active background worker: job-42")
      ),
      false,
      "turnContext must be ephemeral and never persisted to history",
    );

    // Next turn with DIFFERENT turnContext must keep prior prefix byte-identical up to u2!
    history.push({
      id: "u3",
      type: "participant_utterance",
      isOwn: false,
      name: "user",
      text: "Anything else?",
      timestamp: t0 + 15_000,
    });
    const turn2Reqs: GenerateContentParameters[] = [];
    await overrideTime(() => t0 + 15_000)(() =>
      injectGeminiToken("test-token")(
        injectGeminiSdkExchange((_signal, { req }) => {
          turn2Reqs.push(req);
          return Promise.resolve({
            parts: [{ text: "All done." }],
            finishReason: undefined,
            usageMetadata: undefined,
            promptBlockReason: undefined,
          });
        })(() =>
          agentDeps(history)(runAgent)({
            maxIterations: 2,
            disableStreaming: true,
            tools: [pingTool],
            prompt: "You are a coordinator.",
            conversationContext: "Stable thread metadata.",
            turnContext: "Active background worker: job-99 (running).",
            timezoneIANA: "UTC",
          })
        ),
      )()
    )();

    const t2c = turn2Reqs[0].contents as unknown[];
    // Every content block before u2's trailing turnContext must match Turn 1 byte-for-byte
    assertEquals(
      JSON.stringify(t2c.slice(0, c0.length - 1)),
      JSON.stringify(c0.slice(0, c0.length - 1)),
      "Changing turnContext between turns must NOT invalidate prior history prefix",
    );
  },
);

Deno.test(
  "warm-cache thinkingLevel guard suppresses HIGH->LOW downgrades within 5m on large prefixes, allows upgrades and cold downgrades",
  async () => {
    const now = 1_700_000_000_000;
    const largePrompt = "You are an assistant.\n" +
      "Detailed reference guideline for operations.\n".repeat(450); // ~20k chars (~5k tokens)

    const makeWarmHighHistory = (lastTurnAgeMs: number): HistoryEvent[] => [
      {
        id: "u-1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Design the architecture.",
        timestamp: now - lastTurnAgeMs - 5_000,
      },
      {
        id: "auto-thinking-1",
        type: "tool_call",
        isOwn: true,
        name: setThinkingLevelToolName,
        parameters: { thinkingLevel: ThinkingLevel.HIGH },
        timestamp: now - lastTurnAgeMs - 4_000,
      },
      {
        id: "auto-thinking-1-res",
        type: "tool_result",
        isOwn: true,
        toolCallId: "auto-thinking-1",
        result: "Thinking level set to HIGH.",
        timestamp: now - lastTurnAgeMs - 3_900,
      },
      {
        id: "a-1",
        type: "own_utterance",
        isOwn: true,
        text: "Here is the architecture.",
        timestamp: now - lastTurnAgeMs,
      },
      {
        id: "u-2",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Thanks!",
        timestamp: now,
      },
    ];

    // 1. Warm cache (60s ago): prefetched LOW must stay HIGH to avoid busting cache bucket
    const warmLevels: (ThinkingLevel | undefined)[] = [];
    await overrideTime(() => now)(() =>
      pipe(
        injectCallModel(() =>
          Promise.resolve([ownUtteranceTurn("You're welcome!")])
        ),
        injectCallModelWrapper(({ thinkingLevel, inner }) => {
          warmLevels.push(thinkingLevel);
          return inner;
        }),
        agentDeps(makeWarmHighHistory(60_000)),
      )(() =>
        runAgent({
          maxIterations: 2,
          tools: [],
          prompt: largePrompt,
          thinkingLevel: ThinkingLevel.LOW,
          timezoneIANA: "UTC",
        })
      )()
    )();
    assertEquals(
      warmLevels,
      [ThinkingLevel.HIGH],
      "Must suppress HIGH->LOW downgrade while prefix cache is warm (<5m) on a large prefix",
    );

    // 2. Cold cache (10m ago): prefetched LOW must downgrade normally
    const coldLevels: (ThinkingLevel | undefined)[] = [];
    await overrideTime(() => now)(() =>
      pipe(
        injectCallModel(() =>
          Promise.resolve([ownUtteranceTurn("You're welcome!")])
        ),
        injectCallModelWrapper(({ thinkingLevel, inner }) => {
          coldLevels.push(thinkingLevel);
          return inner;
        }),
        agentDeps(makeWarmHighHistory(10 * 60_000)),
      )(() =>
        runAgent({
          maxIterations: 2,
          tools: [],
          prompt: largePrompt,
          thinkingLevel: ThinkingLevel.LOW,
          timezoneIANA: "UTC",
        })
      )()
    )();
    assertEquals(
      coldLevels,
      [ThinkingLevel.LOW],
      "Must allow HIGH->LOW downgrade once cache window (>=5m) has expired",
    );

    // 3. Warm cache upgrade (LOW -> HIGH): must ALWAYS upgrade immediately
    const warmLowHistory = makeWarmHighHistory(60_000).map((e) =>
      e.id === "auto-thinking-1" && e.type === "tool_call"
        ? { ...e, parameters: { thinkingLevel: ThinkingLevel.LOW } }
        : e
    );
    const upgradeLevels: (ThinkingLevel | undefined)[] = [];
    await overrideTime(() => now)(() =>
      pipe(
        injectCallModel(() =>
          Promise.resolve([ownUtteranceTurn("Deep analysis.")])
        ),
        injectCallModelWrapper(({ thinkingLevel, inner }) => {
          upgradeLevels.push(thinkingLevel);
          return inner;
        }),
        agentDeps(warmLowHistory),
      )(() =>
        runAgent({
          maxIterations: 2,
          tools: [],
          prompt: largePrompt,
          thinkingLevel: ThinkingLevel.HIGH,
          timezoneIANA: "UTC",
        })
      )()
    )();
    assertEquals(
      upgradeLevels,
      [ThinkingLevel.HIGH],
      "Must always allow LOW->HIGH upgrade even when cache is warm",
    );

    // 4. Warm cache LOW -> MEDIUM: must stay LOW to avoid busting cache bucket
    const warmLowToMedLevels: (ThinkingLevel | undefined)[] = [];
    await overrideTime(() => now)(() =>
      pipe(
        injectCallModel(() => Promise.resolve([ownUtteranceTurn("Handled.")])),
        injectCallModelWrapper(({ thinkingLevel, inner }) => {
          warmLowToMedLevels.push(thinkingLevel);
          return inner;
        }),
        agentDeps(warmLowHistory),
      )(() =>
        runAgent({
          maxIterations: 2,
          tools: [],
          prompt: largePrompt,
          thinkingLevel: ThinkingLevel.MEDIUM,
          timezoneIANA: "UTC",
        })
      )()
    )();
    assertEquals(
      warmLowToMedLevels,
      [ThinkingLevel.LOW],
      "Must suppress LOW->MEDIUM switch while prefix cache is warm (<5m) on a large prefix",
    );

    // 5. Cold cache LOW -> MEDIUM: must switch to MEDIUM normally
    const coldLowHistory = makeWarmHighHistory(10 * 60_000).map((e) =>
      e.id === "auto-thinking-1" && e.type === "tool_call"
        ? { ...e, parameters: { thinkingLevel: ThinkingLevel.LOW } }
        : e
    );
    const coldLowToMedLevels: (ThinkingLevel | undefined)[] = [];
    await overrideTime(() => now)(() =>
      pipe(
        injectCallModel(() => Promise.resolve([ownUtteranceTurn("Handled.")])),
        injectCallModelWrapper(({ thinkingLevel, inner }) => {
          coldLowToMedLevels.push(thinkingLevel);
          return inner;
        }),
        agentDeps(coldLowHistory),
      )(() =>
        runAgent({
          maxIterations: 2,
          tools: [],
          prompt: largePrompt,
          thinkingLevel: ThinkingLevel.MEDIUM,
          timezoneIANA: "UTC",
        })
      )()
    )();
    assertEquals(
      coldLowToMedLevels,
      [ThinkingLevel.MEDIUM],
      "Must allow LOW->MEDIUM switch once cache window (>=5m) has expired",
    );
  },
);

Deno.test(
  "cold-turn HIGH->LOW downgrade stays LOW on iteration 2 even when iteration 1 executes a fast tool before background decision persists",
  async () => {
    const now = 1_700_000_000_000;
    const largePrompt = "You are an assistant.\n" +
      "Detailed reference guideline for operations.\n".repeat(450);
    const history: HistoryEvent[] = [
      {
        id: "u-1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Design the architecture.",
        timestamp: now - 10 * 60_000 - 5_000,
      },
      {
        id: "auto-thinking-1",
        type: "tool_call",
        isOwn: true,
        name: setThinkingLevelToolName,
        parameters: { thinkingLevel: ThinkingLevel.HIGH },
        timestamp: now - 10 * 60_000 - 4_000,
      },
      {
        id: "auto-thinking-1-res",
        type: "tool_result",
        isOwn: true,
        toolCallId: "auto-thinking-1",
        result: "Thinking level set to HIGH.",
        timestamp: now - 10 * 60_000 - 3_900,
      },
      {
        id: "a-1",
        type: "own_utterance",
        isOwn: true,
        text: "Here is the architecture.",
        timestamp: now - 10 * 60_000,
      },
      {
        id: "u-2",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Check status.",
        timestamp: now,
      },
    ];
    const pingTool = tool({
      name: "ping",
      description: "Ping service.",
      parameters: z.object({}),
      handler: () => Promise.resolve("ok"),
    });
    const dummySkill: Skill = {
      name: "notes",
      description: "Manage notes.",
      instructions: "Use save_note.",
      tools: [],
    };
    const observedLevels: (ThinkingLevel | undefined)[] = [];
    let iter = 0;

    await overrideTime(() => now)(() =>
      pipe(
        injectDecisionModel(() =>
          new Promise<Record<string, DecisionAnswer>>((resolve) =>
            setTimeout(() => resolve({}), 80)
          )
        ),
        injectCallModel(() => {
          iter++;
          if (iter === 1) {
            return Promise.resolve([
              {
                id: "call-ping-cold",
                type: "tool_call",
                isOwn: true,
                name: "ping",
                parameters: {},
                timestamp: now,
              },
            ]);
          }
          return Promise.resolve([ownUtteranceTurn("Status is ok.")]);
        }),
        injectCallModelWrapper(({ thinkingLevel, inner }) => {
          observedLevels.push(thinkingLevel);
          return inner;
        }),
        agentDeps(history),
      )(() =>
        runAgent({
          maxIterations: 4,
          tools: [pingTool],
          skills: [dummySkill],
          prompt: largePrompt,
          thinkingLevel: ThinkingLevel.LOW,
          timezoneIANA: "UTC",
        })
      )()
    )();
    await waitAllPreModelDecisions();

    assertEquals(
      observedLevels,
      [ThinkingLevel.LOW, ThinkingLevel.LOW],
      "Iter 1 tool_call must not make Iter 2 misclassify a cold turn's prior HIGH as warm",
    );
  },
);

Deno.test(
  "background auto-clean is deferred until turn end on multi-iteration turns and persisted once turn finishes",
  async () => {
    const now = 1_700_000_000_000;
    const filler = "verbose log entry detail ".repeat(650);
    const history: HistoryEvent[] = [
      ...[1, 2, 3].flatMap((n): HistoryEvent[] => [
        {
          id: `u-${n}`,
          type: "participant_utterance",
          isOwn: false,
          name: "user",
          text: `Step ${n}`,
          timestamp: now - (20 - n) * 60_000,
        },
        {
          id: `c-${n}`,
          type: "tool_call",
          isOwn: true,
          name: "fetch_data",
          parameters: { n },
          timestamp: now - (20 - n) * 60_000 + 1_000,
        },
        {
          id: `r-${n}`,
          type: "tool_result",
          isOwn: true,
          toolCallId: `c-${n}`,
          result: filler,
          timestamp: now - (20 - n) * 60_000 + 2_000,
        },
        {
          id: `a-${n}`,
          type: "own_utterance",
          isOwn: true,
          text: `Done step ${n}.`,
          timestamp: now - (20 - n) * 60_000 + 3_000,
        },
      ]),
      {
        id: "u-now",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Run final check.",
        timestamp: now,
      },
    ];
    const checkTool = tool({
      name: "check_now",
      description: "Check now.",
      parameters: z.object({}),
      handler: async () => {
        await new Promise((r) => setTimeout(r, 80));
        return "all ok";
      },
    });
    let autoCleanPresentOnIter2 = false;
    let iter = 0;

    await overrideTime(() => now)(() =>
      pipe(
        injectDecisionModel((_state, questions) =>
          Promise.resolve(
            Object.fromEntries(
              Object.keys(questions).map((k) => [
                k,
                k === "thinking_level"
                  ? { type: "choice" as const, choice: "high" }
                  : { type: "noul" as const, noul: 0.95 },
              ]),
            ),
          )
        ),
        injectCallModel(() => {
          iter++;
          if (iter === 1) {
            return Promise.resolve([
              {
                id: "call-check-now",
                type: "tool_call",
                isOwn: true,
                name: "check_now",
                parameters: {},
                timestamp: now,
              },
            ]);
          }
          autoCleanPresentOnIter2 = history.some((e) =>
            e.type === "tool_call" && e.id.startsWith("auto-clean-")
          );
          return Promise.resolve([ownUtteranceTurn("Final check passed.")]);
        }),
        agentDeps(history),
      )(() =>
        runAgent({
          maxIterations: 4,
          tools: [checkTool],
          prompt: "You are a helpful assistant.",
          timezoneIANA: "UTC",
        })
      )()
    )();
    await waitAllPreModelDecisions();

    assertEquals(
      autoCleanPresentOnIter2,
      false,
      "auto-clean must not mutate history mid-turn before Iter 2",
    );
    assertEquals(
      history.some((e) =>
        e.type === "tool_call" && e.id.startsWith("auto-clean-")
      ),
      true,
      "Deferred auto-clean must be persisted once the turn ends",
    );
  },
);

Deno.test(
  "digestStalePlainThought freezes to activeTurnStartedAt so thoughts crossing 30m mid-turn never mutate",
  async () => {
    const turnStart = 1_700_000_000_000;
    const thoughtTs = turnStart - stalePlainThoughtRetentionMs + 5_000;
    const fullNote = "Important platform context. ".repeat(15);
    const history: HistoryEvent[] = [
      {
        id: "u-old",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Start task",
        timestamp: thoughtTs - 1_000,
      },
      {
        id: "note-1",
        type: "own_thought",
        isOwn: true,
        text: fullNote,
        timestamp: thoughtTs,
      },
    ];

    const atStart = await overrideTime(() => turnStart)(() =>
      projectHistoryToModelContext({
        rawHistory: history,
        timezoneIANA: "UTC",
        activeTurnStartedAt: turnStart,
      })
    )();
    const laterInTurn = await overrideTime(() => turnStart + 60_000)(() =>
      projectHistoryToModelContext({
        rawHistory: history,
        timezoneIANA: "UTC",
        activeTurnStartedAt: turnStart,
      })
    )();

    const getNote = (events: HistoryEvent[]) => {
      const ev = events.find((e) => e.id === "note-1");
      return ev && ev.type === "own_thought" ? ev.text : undefined;
    };

    assertEquals(getNote(atStart), fullNote);
    assertEquals(
      getNote(laterInTurn),
      fullNote,
      "Plain own_thought crossing 30m mid-turn must stay frozen to activeTurnStartedAt",
    );
  },
);

Deno.test(
  "warm-cache guard skips premature clean_active_memory and small-skill auto-unlearn on active chats",
  async () => {
    const now = 1_700_000_000_000;
    const filler = "status entry detail ".repeat(350); // ~7,000 chars (~1,750 tok)
    const smallSkill: Skill = {
      name: "notes",
      description: "Save and list short notes.",
      instructions: "Use save_note to persist notes.",
      tools: [
        tool({
          name: "save_note",
          description: "Save a short note.",
          parameters: z.object({ text: z.string() }),
          handler: () => Promise.resolve("saved"),
        }),
      ],
    };

    const history: HistoryEvent[] = [
      {
        id: "u1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Check report 1",
        timestamp: now - 120_000,
      },
      {
        id: "learn-notes",
        type: "tool_call",
        isOwn: true,
        name: learnSkillToolName,
        parameters: { skillName: "notes" },
        timestamp: now - 119_000,
      },
      {
        id: "learn-notes-res",
        type: "tool_result",
        isOwn: true,
        toolCallId: "learn-notes",
        result: "Skill learned.",
        timestamp: now - 118_900,
      },
      {
        id: "c1",
        type: "tool_call",
        isOwn: true,
        name: "fetch_report",
        parameters: { id: 1 },
        timestamp: now - 118_000,
      },
      {
        id: "r1",
        type: "tool_result",
        isOwn: true,
        toolCallId: "c1",
        result: filler,
        timestamp: now - 117_000,
      },
      {
        id: "a1",
        type: "own_utterance",
        isOwn: true,
        text: "Report 1 looks good.",
        timestamp: now - 116_000,
      },
      {
        id: "u2",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Check report 2",
        timestamp: now - 60_000,
      },
      {
        id: "c2",
        type: "tool_call",
        isOwn: true,
        name: "fetch_report",
        parameters: { id: 2 },
        timestamp: now - 59_000,
      },
      {
        id: "r2",
        type: "tool_result",
        isOwn: true,
        toolCallId: "c2",
        result: filler,
        timestamp: now - 58_000,
      },
      {
        id: "a2",
        type: "own_utterance",
        isOwn: true,
        text: "Report 2 looks good.",
        timestamp: now - 57_000,
      },
      {
        id: "u3",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Check report 3",
        timestamp: now - 30_000,
      },
      {
        id: "c3",
        type: "tool_call",
        isOwn: true,
        name: "fetch_report",
        parameters: { id: 3 },
        timestamp: now - 29_000,
      },
      {
        id: "r3",
        type: "tool_result",
        isOwn: true,
        toolCallId: "c3",
        result: filler,
        timestamp: now - 28_000,
      },
      {
        id: "a3",
        type: "own_utterance",
        isOwn: true,
        text: "Report 3 looks good.",
        timestamp: now - 27_000,
      },
      {
        id: "u4",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Sounds great!",
        timestamp: now,
      },
    ];

    const aggressiveDecisionModel = (
      _state: unknown,
      questions: Record<string, unknown>,
    ): Promise<Record<string, DecisionAnswer>> =>
      Promise.resolve(
        Object.fromEntries(
          Object.keys(questions).map((k) => [
            k,
            k === "thinking_level"
              ? { type: "choice" as const, choice: "low" }
              : k === "notes"
              ? { type: "noul" as const, noul: 0.05 } // aggressive unlearn
              : { type: "noul" as const, noul: 0.95 }, // aggressive cleanup
          ]),
        ),
      );

    await overrideTime(() => now)(() =>
      pipe(
        injectDecisionModel(aggressiveDecisionModel),
        injectCallModel(() =>
          Promise.resolve([ownUtteranceTurn("Happy to help!")])
        ),
        agentDeps(history),
      )(() =>
        runAgent({
          maxIterations: 2,
          tools: [],
          skills: [smallSkill],
          prompt: "You are a helpful assistant.",
          timezoneIANA: "UTC",
        })
      )()
    )();

    // Wait briefly for background decision promise to settle
    await new Promise((r) => setTimeout(r, 30));

    assertEquals(
      history.some((e) =>
        e.type === "tool_call" && e.id.startsWith("auto-clean-")
      ),
      false,
      "Must not emit auto-clean on a warm <20k-token chat",
    );
    assertEquals(
      history.some((e) =>
        e.type === "tool_call" && e.id.startsWith("auto-unlearn-")
      ),
      false,
      "Must not speculatively unlearn a small skill when warm history cache is much larger",
    );
  },
);

Deno.test(
  "continuousCompaction freezes prior-turn spilled toolStepDistance across active-turn tool steps so prefix stays byte-identical",
  async () => {
    const turnStart = 1_700_000_000_000;
    const scratch = new Map<string, string>();
    const setScratch = (id: string, content: string): Promise<void> => {
      scratch.set(id, content);
      return Promise.resolve();
    };
    const priorSpilledResult = "log-entry-row\n".repeat(450) +
      '\n\n[Tool output was truncated (30000 chars, 2500 lines total). If you need more of the content or want to search through it, you can call read_scratch_file({id: "prior-spill-call", startLine: 451})]';

    const baseHistory: HistoryEvent[] = [
      {
        id: "prior-spill-call",
        type: "tool_call",
        isOwn: true,
        name: "read_logs",
        parameters: { service: "worker" },
        timestamp: turnStart - 30_000,
      },
      {
        id: "prior-spill-res",
        type: "tool_result",
        isOwn: true,
        toolCallId: "prior-spill-call",
        result: priorSpilledResult,
        timestamp: turnStart - 29_000,
      },
      {
        id: "slice-2-prompt",
        type: "participant_utterance",
        isOwn: false,
        name: "system",
        text: "Continue directly from latest progress.",
        timestamp: turnStart,
      },
    ];

    const historyAfterActiveSteps: HistoryEvent[] = [
      ...baseHistory,
      ...[1, 2, 3, 4].flatMap((n): HistoryEvent[] => [
        {
          id: `active-call-${n}`,
          type: "tool_call",
          isOwn: true,
          name: "check_step",
          parameters: { n },
          timestamp: turnStart + n * 2_000,
        },
        {
          id: `active-res-${n}`,
          type: "tool_result",
          isOwn: true,
          toolCallId: `active-call-${n}`,
          result: `step-${n}-ok`,
          timestamp: turnStart + n * 2_000 + 500,
        },
      ]),
    ];

    const atStart = await overrideTime(() => turnStart + 1_000)(() =>
      compactToolResultsInMemory(baseHistory, {
        setScratch,
        activeTurnStartedAt: turnStart,
      })
    )();
    const after4Steps = await overrideTime(() => turnStart + 12_000)(() =>
      compactToolResultsInMemory(historyAfterActiveSteps, {
        setScratch,
        activeTurnStartedAt: turnStart,
      })
    )();

    const extractPrior = (events: HistoryEvent[]) => {
      const found = events.find((e) =>
        e.id === "prior-spill-res" && e.type === "tool_result"
      );
      return found && found.type === "tool_result" ? found.result : undefined;
    };

    assertEquals(
      extractPrior(after4Steps),
      extractPrior(atStart),
      "Prior-turn spilled tool result must NOT be compacted mid-turn as active-turn tool steps accumulate",
    );
  },
);

Deno.test(
  "one-shot Gemini helpers opt out of paid cache writes by default unless enablePromptCache is set, while agent buildReq keeps caching on",
  async () => {
    const captured: GenerateContentParameters[] = [];
    const fakeGenerate = (req: GenerateContentParameters) => {
      captured.push(req);
      return Promise.resolve(
        { text: JSON.stringify({ ok: true }) } as GenerateContentResponse,
      );
    };

    const schema = z.object({ ok: z.boolean() });
    await injectGeminiGenerateContent(fakeGenerate)(async () => {
      await geminiGenJsonFromConvo(
        { tier: "pro" },
        [{ role: "user", content: "summarize this segment" }],
        schema,
      );
      await geminiGenJsonFromConvo(
        { tier: "pro", enablePromptCache: true },
        [{ role: "user", content: "shared prefix query" }],
        schema,
      );
      await geminiGenText({ tier: "flash" }, "write a one-shot summary");
      await geminiGenText(
        { tier: "flash", enablePromptCache: true },
        "shared prefix text query",
      );
    })();

    assertEquals(captured.length, 4);
    assertEquals(captured[0].model, "gemini-4-neon");
    assertEquals(captured[0].config?.cacheControl, {
      mode: RequestCacheControlMode.OFF,
    });
    assertEquals(captured[1].config?.cacheControl, undefined);
    assertEquals(captured[2].model, "gemini-4-helium");
    assertEquals(captured[2].config?.cacheControl, {
      mode: RequestCacheControlMode.OFF,
    });
    assertEquals(captured[3].config?.cacheControl, undefined);

    const agentReq = buildReq(
      ThinkingLevel.HIGH,
      "You are a helpful assistant.",
      [],
      "UTC",
      undefined,
    )([
      {
        id: "u1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "hello",
        timestamp: 1_700_000_000_000,
      },
    ]);
    assertEquals(agentReq.config?.cacheControl, undefined);
  },
);
