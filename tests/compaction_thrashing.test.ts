import { assert, assertEquals } from "@std/assert";
import { pipe } from "gamla";
import { z } from "zod/v4";
import {
  type HistoryEvent,
  injectCallModel,
  ownThoughtTurn,
  ownUtteranceTurn,
  participantUtteranceTurn,
  runAgent,
  tool,
} from "../mod.ts";
import { agentDeps } from "../test_helpers.ts";

const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

Deno.test(
  "runAgent does not trigger compactHistory when static prompt and skills exceed threshold while history is small",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "Hi, quick question?" }),
    ];
    let compactCalls = 0;

    const largePrompt = "Detailed agent policy guideline sentence. ".repeat(
      4_500,
    );

    const fakeCallModel = (): Promise<HistoryEvent[]> =>
      Promise.resolve([ownUtteranceTurn("Sure, happy to help!")]);

    await pipe(
      injectCallModel(fakeCallModel),
      agentDeps(history),
    )(() =>
      runAgent({
        maxIterations: 5,
        tools: [],
        prompt: largePrompt,
        timezoneIANA: "UTC",
        historyCompactionTokenThreshold: 25_000,
        compactHistory: () => {
          compactCalls++;
          return Promise.resolve();
        },
      })
    )();

    await delay(50);
    assertEquals(
      compactCalls,
      0,
      `Expected 0 compactHistory calls for a 2-message history despite large static prompt, got ${compactCalls}`,
    );
  },
);

Deno.test(
  "runAgent does not thrash compactHistory mid-loop during multi-step tool execution and preserves append-only prefix",
  async () => {
    const chunkPayload = "unique detail alpha beta gamma delta epsilon zeta "
      .repeat(360);
    const history: HistoryEvent[] = [
      {
        id: "prior-u-1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: `Prior context A: ${chunkPayload}`,
        timestamp: Date.now() - 120_000,
      },
      {
        id: "prior-a-1",
        type: "own_utterance",
        isOwn: true,
        text: `Prior response A: ${chunkPayload}`,
        timestamp: Date.now() - 110_000,
      },
      {
        id: "prior-u-2",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: `Prior context B: ${chunkPayload}`,
        timestamp: Date.now() - 100_000,
      },
      {
        id: "prior-a-2",
        type: "own_utterance",
        isOwn: true,
        text: `Prior response B: ${chunkPayload}`,
        timestamp: Date.now() - 90_000,
      },
      participantUtteranceTurn({
        name: "user",
        text: "Research all five topics and summarize them.",
      }),
    ];
    const searchTool = tool({
      name: "fetch_research",
      description: "Fetch research data for a step",
      parameters: z.object({ step: z.number() }),
      handler: ({ step }) =>
        Promise.resolve(`Step ${step} findings: ${chunkPayload}`),
    });

    const totalToolSteps = 5;
    let modelStep = 0;
    let midLoopCompactions = 0;
    let totalCompactions = 0;
    const seenHistoryIdsPerStep: string[][] = [];

    const fakeCallModel = async (
      passedHistory: HistoryEvent[],
    ): Promise<HistoryEvent[]> => {
      const currentStep = modelStep++;
      seenHistoryIdsPerStep.push(passedHistory.map((e) => e.id));
      await delay(15);
      if (currentStep < totalToolSteps) {
        return [
          {
            id: `call-step-${currentStep}`,
            type: "tool_call",
            isOwn: true,
            name: "fetch_research",
            parameters: { step: currentStep },
            timestamp: Date.now(),
          },
        ];
      }
      return [ownUtteranceTurn("All five topics have been summarized.")];
    };

    await pipe(
      injectCallModel(fakeCallModel),
      agentDeps(history),
    )(() =>
      runAgent({
        maxIterations: 10,
        tools: [searchTool],
        prompt: "You are a research assistant.",
        timezoneIANA: "UTC",
        historyCompactionTokenThreshold: 25_000,
        compactHistory: () => {
          totalCompactions++;
          if (modelStep <= totalToolSteps) {
            midLoopCompactions++;
            // Simulate DO rewrite replacing prefix with a summary
            const summary = ownThoughtTurn("Compacted mid-loop summary");
            summary.id = `summary-mid-${totalCompactions}`;
            history.splice(0, Math.max(0, history.length - 2), summary);
          }
          return Promise.resolve();
        },
      })
    )();

    await delay(60);

    assertEquals(
      midLoopCompactions,
      0,
      `Expected 0 mid-loop compactions during a 5-step tool run (~30k history), got ${midLoopCompactions}`,
    );
    assertEquals(
      totalCompactions,
      1,
      `Expected exactly 1 end-of-turn compaction after turn completed, got ${totalCompactions}`,
    );

    // Every consecutive step must preserve the exact prefix of the previous step (prefix cache intact)
    for (let i = 1; i < seenHistoryIdsPerStep.length; i++) {
      const prev = seenHistoryIdsPerStep[i - 1];
      const curr = seenHistoryIdsPerStep[i];
      const prefixPreserved = prev.every((id, idx) => curr[idx] === id);
      assert(
        prefixPreserved,
        `Step ${i} broke the append-only history prefix (prompt cache invalidated mid-loop)`,
      );
    }
  },
);

Deno.test(
  "runAgent triggers compactHistory when accumulated summaries exceed summaryRollupTokenThreshold even when raw history is small",
  async () => {
    const baseTime = Date.now() - 24 * 60 * 60 * 1000;
    const twoHours = 2 * 60 * 60 * 1000;
    const summaryBody =
      "Past conversation history was compacted into a structured summary.\n\n" +
      "Detailed historical note from an earlier session. ".repeat(150);

    const history: HistoryEvent[] = [
      ...Array.from({ length: 8 }, (_, i) => {
        const start = baseTime + i * twoHours;
        return {
          id: `summary-${start}-${start + 60_000}`,
          type: "own_thought" as const,
          isOwn: true as const,
          text: `[This summary covers the period from Jan ${i + 1} to Jan ${
            i + 1
          }]\n\n${summaryBody}`,
          timestamp: start,
        };
      }),
      participantUtteranceTurn({ name: "user", text: "Hello!" }),
    ];

    let compactCalls = 0;

    await pipe(
      injectCallModel(() => Promise.resolve([ownUtteranceTurn("Hi!")])),
      agentDeps(history),
    )(() =>
      runAgent({
        maxIterations: 5,
        tools: [],
        prompt: "You are a helpful assistant.",
        timezoneIANA: "UTC",
        historyCompactionTokenThreshold: 25_000,
        summaryRollupTokenThreshold: 4_000,
        compactHistory: () => {
          compactCalls++;
          return Promise.resolve();
        },
      })
    )();

    await delay(50);
    assertEquals(
      compactCalls,
      1,
      `Expected 1 compactHistory call to roll up accumulated summaries, got ${compactCalls}`,
    );
  },
);

Deno.test(
  "runAgent triggers emergency mid-run compaction once when history exceeds emergency ceiling without thrashing",
  async () => {
    const hugeChunk = "emergency runaway payload token block ".repeat(4_500);
    const history: HistoryEvent[] = [
      ...Array.from({ length: 5 }, (_, i) => ({
        id: `huge-prior-${i}`,
        type: "own_utterance" as const,
        isOwn: true as const,
        text: `Block ${i}: ${hugeChunk}`,
        timestamp: Date.now() - (10 - i) * 10_000,
      })),
      participantUtteranceTurn({ name: "user", text: "Continue task" }),
    ];

    const stepTool = tool({
      name: "small_step",
      description: "Run a small step",
      parameters: z.object({ n: z.number() }),
      handler: ({ n }) => Promise.resolve(`small step ${n} ok`),
    });

    let step = 0;
    let midLoopCompactions = 0;

    await pipe(
      injectCallModel(async () => {
        const curr = step++;
        await delay(15);
        if (curr < 3) {
          return [
            {
              id: `small-call-${curr}`,
              type: "tool_call" as const,
              isOwn: true as const,
              name: "small_step",
              parameters: { n: curr },
              timestamp: Date.now(),
            },
          ];
        }
        return [ownUtteranceTurn("Done.")];
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        maxIterations: 10,
        tools: [stepTool],
        prompt: "You are an assistant.",
        timezoneIANA: "UTC",
        historyCompactionTokenThreshold: 25_000,
        compactHistory: () => {
          if (step <= 3) midLoopCompactions++;
          return Promise.resolve();
        },
      })
    )();

    await delay(60);
    assertEquals(
      midLoopCompactions,
      1,
      `Expected exactly 1 emergency mid-run compaction (not thrashing on all 3 steps), got ${midLoopCompactions}`,
    );
  },
);

Deno.test(
  "runAgent evaluates emergency mid-run compaction on projected history and respects emergencyMidRunCompactionTokenThreshold",
  async () => {
    const now = Date.now();
    const hugeToolOutput = "verbose raw command output line with details\n"
      .repeat(5_000);
    // 4 prior-turn tool results (>120k raw tokens) from 35m ago that continuousCompaction
    // folds down to tiny TLDR placeholders (~1k tokens) in projected model context.
    const foldedHistory: HistoryEvent[] = [
      ...[0, 1, 2, 3].flatMap((i): HistoryEvent[] => [
        {
          id: `old-call-${i}`,
          type: "tool_call",
          isOwn: true,
          name: "run_query",
          parameters: { i },
          timestamp: now - (40 - i) * 60_000,
        },
        {
          id: `old-res-${i}`,
          type: "tool_result",
          isOwn: true,
          toolCallId: `old-call-${i}`,
          result: hugeToolOutput,
          timestamp: now - (40 - i) * 60_000 + 1_000,
        },
      ]),
      {
        id: "old-reply",
        type: "own_utterance",
        isOwn: true,
        text: "Finished prior batch.",
        timestamp: now - 30 * 60_000,
      },
      {
        id: "current-user",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Run one quick follow-up check.",
        timestamp: now,
      },
    ];

    const stepTool = tool({
      name: "small_check",
      description: "Run a quick check",
      parameters: z.object({ n: z.number() }),
      handler: ({ n }) => Promise.resolve(`check ${n} ok`),
    });

    const scratch = new Map<string, string>();
    let step = 0;
    let midLoopCompactions = 0;

    await pipe(
      injectCallModel(async () => {
        const curr = step++;
        await delay(15);
        if (curr < 2) {
          return [{
            id: `check-call-${curr}`,
            type: "tool_call" as const,
            isOwn: true,
            name: "small_check",
            parameters: { n: curr },
            timestamp: Date.now(),
          }];
        }
        return [ownUtteranceTurn("All checks passed.")];
      }),
      agentDeps(foldedHistory),
    )(() =>
      runAgent({
        maxIterations: 6,
        tools: [stepTool],
        prompt: "You are an assistant.",
        timezoneIANA: "UTC",
        historyCompactionTokenThreshold: 25_000,
        toolOutputScratchPad: {
          get: (id) => Promise.resolve(scratch.get(id)),
          set: (id, content) => {
            scratch.set(id, content);
            return Promise.resolve();
          },
        },
        compactHistory: () => {
          if (step <= 2) midLoopCompactions++;
          return Promise.resolve();
        },
      })
    )();

    await delay(60);
    assertEquals(
      midLoopCompactions,
      0,
      `Expected 0 mid-loop emergency compactions when projected history is already folded small, got ${midLoopCompactions}`,
    );

    // Also verify emergencyMidRunCompactionTokenThreshold overrides the 100k default
    const hugeChunk = "emergency runaway payload token block ".repeat(4_500);
    const largeUnfoldedHistory: HistoryEvent[] = [
      ...Array.from({ length: 5 }, (_, i) => ({
        id: `large-u-${i}`,
        type: "own_utterance" as const,
        isOwn: true as const,
        text: `Block ${i}: ${hugeChunk}`,
        timestamp: now - (10 - i) * 10_000,
      })),
      participantUtteranceTurn({ name: "user", text: "Continue task" }),
    ];

    let step2 = 0;
    let midLoopCompactions2 = 0;
    await pipe(
      injectCallModel(async () => {
        const curr = step2++;
        await delay(15);
        if (curr < 2) {
          return [{
            id: `check2-call-${curr}`,
            type: "tool_call" as const,
            isOwn: true,
            name: "small_check",
            parameters: { n: curr },
            timestamp: Date.now(),
          }];
        }
        return [ownUtteranceTurn("Done.")];
      }),
      agentDeps(largeUnfoldedHistory),
    )(() =>
      runAgent({
        maxIterations: 6,
        tools: [stepTool],
        prompt: "You are an assistant.",
        timezoneIANA: "UTC",
        historyCompactionTokenThreshold: 25_000,
        emergencyMidRunCompactionTokenThreshold: 250_000,
        compactHistory: () => {
          if (step2 <= 2) midLoopCompactions2++;
          return Promise.resolve();
        },
      })
    )();

    await delay(60);
    assertEquals(
      midLoopCompactions2,
      0,
      `Expected 0 mid-loop compactions when projected history (~135k) is below emergencyMidRunCompactionTokenThreshold (250k), got ${midLoopCompactions2}`,
    );
  },
);

Deno.test(
  "runAgent skips compaction on hardMaxIterations force-stop when skipCompactionOnForcedStop is true",
  async () => {
    const chunkPayload = "detailed context entry ".repeat(2_000);
    const history: HistoryEvent[] = [
      {
        id: "prior-u-force",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: `Background: ${chunkPayload}`,
        timestamp: Date.now() - 60_000,
      },
      {
        id: "prior-a-force",
        type: "own_utterance",
        isOwn: true,
        text: `Acknowledged: ${chunkPayload}`,
        timestamp: Date.now() - 50_000,
      },
      participantUtteranceTurn({ name: "user", text: "Keep working." }),
    ];

    const workTool = tool({
      name: "do_work",
      description: "Perform one unit of work",
      parameters: z.object({ step: z.number() }),
      handler: ({ step }) => Promise.resolve(`completed step ${step}`),
    });

    let callIdx = 0;
    let compactCalls = 0;

    await pipe(
      injectCallModel(() => {
        const curr = callIdx++;
        return Promise.resolve([{
          id: `work-call-${curr}`,
          type: "tool_call" as const,
          isOwn: true,
          name: "do_work",
          parameters: { step: curr },
          timestamp: Date.now(),
        }]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        maxIterations: 2,
        hardMaxIterations: 2,
        suppressForcedStopUtterance: true,
        skipCompactionOnForcedStop: true,
        tools: [workTool],
        prompt: "You are a background worker.",
        timezoneIANA: "UTC",
        historyCompactionTokenThreshold: 5_000,
        compactHistory: () => {
          compactCalls++;
          return Promise.resolve();
        },
      })
    )();

    await delay(60);
    assertEquals(
      compactCalls,
      0,
      `Expected 0 compactHistory calls when force-stopped with skipCompactionOnForcedStop=true, got ${compactCalls}`,
    );
  },
);
