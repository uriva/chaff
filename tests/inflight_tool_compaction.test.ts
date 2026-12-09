import { assertEquals } from "@std/assert";
import { runAgent } from "../mod.ts";
import { agentDeps } from "../test_helpers.ts";
import { pipe } from "gamla";
import { z } from "zod/v4";
import {
  type HistoryEvent,
  injectCallModel,
  ownUtteranceTurn,
  type Tool,
  type ToolOutputScratchPad,
} from "../src/agent.ts";

Deno.test(
  "runAgent - active-turn tool results stay intact for prefix-cache stability, then compact to Memory TLDR on later turns",
  async () => {
    const baseTime = Date.now() - 20 * 60 * 1000;
    const history: HistoryEvent[] = [
      {
        id: "p-1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Please inspect these 4 modules and generate a summary report.",
        timestamp: baseTime,
      },
    ];

    const scratchStorage = new Map<string, string>();
    const scratchPad: ToolOutputScratchPad = {
      get: (id: string) => Promise.resolve(scratchStorage.get(id)),
      set: (id: string, content: string) => {
        scratchStorage.set(id, content);
        return Promise.resolve();
      },
    };

    let step = 0;
    const modelReceivedHistories: HistoryEvent[][] = [];

    const largeFileContent = (moduleName: string) =>
      `=== MODULE ${moduleName} SOURCE CODE ===\n` +
      `function process${moduleName}() {\n  // implementation details\n}\n`
        .repeat(300); // ~16,000 chars

    const inspectTool: Tool<z.ZodObject<{ module: z.ZodString }>> = {
      name: "inspect_module",
      description: "Inspect source code of a module",
      parameters: z.object({
        module: z.string().describe("Module name to inspect"),
      }),
      handler: ({ module }) => {
        return Promise.resolve(largeFileContent(module));
      },
    };

    const fakeCallModel = (
      receivedHistory: HistoryEvent[],
    ): Promise<HistoryEvent[]> => {
      modelReceivedHistories.push(JSON.parse(JSON.stringify(receivedHistory)));
      step++;
      if (step <= 4) {
        return Promise.resolve([
          {
            id: `call-${step}`,
            type: "tool_call",
            isOwn: true,
            name: "inspect_module",
            parameters: {
              module: ["Auth", "Database", "Payment", "Billing"][step - 1],
            },
            timestamp: Date.now(),
          },
        ]);
      }
      return Promise.resolve([
        ownUtteranceTurn("All 4 modules inspected successfully."),
      ]);
    };

    await pipe(
      injectCallModel(fakeCallModel),
      agentDeps(history),
    )(async () => {
      await runAgent({
        provider: "moonshot",
        maxIterations: 10,
        tools: [inspectTool],
        prompt: "You are a code inspection agent.",
        toolOutputScratchPad: scratchPad,
        timezoneIANA: "UTC",
      });
    })();

    // Within the active turn, all 4 tool results stay intact (no mid-turn cache bust)
    const lastActiveReceived =
      modelReceivedHistories[modelReceivedHistories.length - 1];
    const activeToolResults = lastActiveReceived.filter((e) =>
      e.type === "tool_result"
    ) as Extract<
      HistoryEvent,
      { type: "tool_result" }
    >[];
    assertEquals(
      activeToolResults.length,
      4,
      "Expected 4 tool results in model context",
    );
    assertEquals(
      activeToolResults[0].result?.includes("=== MODULE Auth SOURCE CODE ==="),
      true,
      "Active-turn tool results must stay full fidelity within the same turn",
    );

    // On a subsequent turn after the results have aged past the warm window,
    // projected context folds the old tool result to Memory TLDR without mutating raw history.
    for (const e of history) {
      e.timestamp = baseTime + 1_000;
    }
    history.push({
      id: "p-2",
      type: "participant_utterance",
      isOwn: false,
      name: "user",
      text: "Follow-up question.",
      timestamp: Date.now(),
    });
    await pipe(
      injectCallModel(fakeCallModel),
      agentDeps(history),
    )(async () => {
      await runAgent({
        provider: "moonshot",
        maxIterations: 4,
        tools: [inspectTool],
        prompt: "You are a code inspection agent.",
        toolOutputScratchPad: scratchPad,
        timezoneIANA: "UTC",
      });
    })();

    const followUpReceived =
      modelReceivedHistories[modelReceivedHistories.length - 1];
    const followUpToolResults = followUpReceived.filter((e) =>
      e.type === "tool_result"
    ) as Extract<
      HistoryEvent,
      { type: "tool_result" }
    >[];
    const isFirstCompacted = followUpToolResults[0].result?.includes(
      "Because time has passed, this tool result has been compacted",
    ) || followUpToolResults[0].result?.includes("Memory TLDR:");
    assertEquals(
      isFirstCompacted,
      true,
      "Expected aged prior-turn tool result to compact to Memory TLDR on later turn, but found:\n" +
        followUpToolResults[0].result?.slice(0, 200),
    );

    // Raw history preserves full fidelity for all results
    const rawToolResults = history.filter((e) =>
      e.type === "tool_result"
    ) as Extract<
      HistoryEvent,
      { type: "tool_result" }
    >[];
    assertEquals(
      rawToolResults[0].result?.includes("=== MODULE Auth SOURCE CODE ==="),
      true,
    );
  },
);

Deno.test(
  "runAgent - freshly spilled tool preview stays within threshold and does not self-compact on the immediate next step",
  async () => {
    const history: HistoryEvent[] = [
      {
        id: "p-1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Run the solver and inspect the rest of the output.",
        timestamp: Date.now() - 5_000,
      },
    ];

    const scratchStorage = new Map<string, string>();
    const scratchPad: ToolOutputScratchPad = {
      get: (id) => Promise.resolve(scratchStorage.get(id)),
      set: (id, content) => {
        scratchStorage.set(id, content);
        return Promise.resolve();
      },
    };

    const bigOutput = JSON.stringify({
      exit_code: 0,
      output: Array.from(
        { length: 400 },
        (_, i) =>
          `line ${
            i + 1
          }: solver iteration metrics and diagnostic details value=${i}`,
      ).join("\n"),
    }); // ~28,000 chars JSON (> 15,000 default spill threshold, no raw newlines)

    const runSolverTool: Tool<z.ZodObject<Record<string, never>>> = {
      name: "run_solver",
      description: "Run solver",
      parameters: z.object({}),
      handler: () => Promise.resolve(bigOutput),
    };

    const state = { step: 0 };
    const receivedByStep: HistoryEvent[][] = [];

    await pipe(
      injectCallModel((received) => {
        receivedByStep.push(JSON.parse(JSON.stringify(received)));
        state.step++;
        if (state.step === 1) {
          return Promise.resolve([
            {
              id: "call-solver-1",
              type: "tool_call",
              isOwn: true,
              name: "run_solver",
              parameters: {},
              timestamp: Date.now(),
            },
          ]);
        }
        if (state.step === 2) {
          return Promise.resolve([
            {
              id: "call-read-scratch",
              type: "tool_call",
              isOwn: true,
              name: "read_scratch_file",
              parameters: { id: "call-solver-1", startLine: 220, numLines: 50 },
              timestamp: Date.now(),
            },
          ]);
        }
        return Promise.resolve([ownUtteranceTurn("Solver output inspected.")]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        provider: "moonshot",
        maxIterations: 6,
        tools: [runSolverTool],
        prompt: "You are a systems engineer.",
        toolOutputScratchPad: scratchPad,
        timezoneIANA: "UTC",
      })
    )();

    // On step 2 (immediately after spill), the spilled preview + notice must already fit within 15,000 chars.
    const step2SolverRes = (receivedByStep[1] ?? []).find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "call-solver-1",
    );
    assertEquals(step2SolverRes !== undefined, true);
    assertEquals(
      step2SolverRes!.result.length <= 15_000,
      true,
      `Expected freshly spilled preview + notice <= 15,000 chars, got ${
        step2SolverRes!.result.length
      }`,
    );

    // On step 3 (immediately after read_scratch_file), the spilled preview from call-solver-1
    // must still be intact (not self-compacted into a Memory TLDR on turn +1).
    const step3History = receivedByStep[2] ?? [];
    const solverRes = step3History.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "call-solver-1",
    );
    assertEquals(solverRes !== undefined, true);
    assertEquals(
      solverRes!.result.includes("Memory TLDR:"),
      false,
      `Expected freshly spilled preview not to self-compact on step 3, got: ${
        solverRes!.result.slice(0, 250)
      }`,
    );
    assertEquals(
      solverRes!.result.includes("line 100: solver iteration metrics"),
      true,
      "Expected full spilled preview body to remain intact on step 3",
    );
  },
);
