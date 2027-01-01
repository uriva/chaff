import { assert, assertEquals } from "@std/assert";
import { pipe } from "gamla";
import { z } from "zod/v4";
import {
  compactToolResultsInMemory,
  type HistoryEvent,
  injectCallModel,
  injectCallModelWrapper,
  ownUtteranceTurn,
  participantUtteranceTurn,
  projectHistoryToModelContext,
  runAgent,
  type Skill,
  tool,
  type ToolOutputScratchPad,
  toolUseTurn,
  turnIterationBudgetWrapUpThought,
} from "../mod.ts";
import { injectGeminiToken } from "../src/gemini.ts";
import { genJsonOverride } from "../src/genJson.ts";
import {
  compactedToolCallArgsMarker,
  containsCompactedToolCallArgsPlaceholder,
  findCompactedToolCallArgsPlaceholderPaths,
  isPlaceholderRejectionToolResult,
  sanitizeRejectedPlaceholderToolCalls,
} from "../src/continuousCompaction.ts";
import { agentDeps } from "../test_helpers.ts";

Deno.test(
  "runAgent compacts oversized completed tool_call arguments while preserving scalar keys, scratchpad backup, and modelMetadata",
  async () => {
    const history: HistoryEvent[] = [
      {
        id: "u-1",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Write four large modules and confirm when finished.",
        timestamp: Date.now() - 10_000,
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

    const bigBody = (idx: number) =>
      `// Module ${idx}\n` +
      `export const line = "large generated source payload block";\n`.repeat(
        350,
      ); // ~21KB per call

    const codeSkill: Skill = {
      name: "code_writer",
      description: "Write source files",
      instructions: "Use write_module to save source files.",
      tools: [
        tool({
          name: "write_module",
          description: "Write a source module to disk.",
          parameters: z.object({
            path: z.string(),
            content: z.string(),
          }),
          handler: ({ path }) => Promise.resolve(`Wrote ${path}`),
        }),
      ],
    };

    const seenHistories: HistoryEvent[][] = [];
    const state = { step: 0 };

    await pipe(
      injectCallModel((receivedHistory) => {
        seenHistories.push(JSON.parse(JSON.stringify(receivedHistory)));
        state.step++;
        if (state.step <= 4) {
          return Promise.resolve([
            {
              id: `write-call-${state.step}`,
              type: "tool_call",
              isOwn: true,
              name: "run_command",
              parameters: {
                command: "code_writer/write_module",
                params: {
                  path: `src/mod_${state.step}.ts`,
                  content: bigBody(state.step),
                },
              },
              modelMetadata: { thoughtSignature: `sig-${state.step}` },
              timestamp: Date.now(),
            },
          ]);
        }
        return Promise.resolve([ownUtteranceTurn("All 4 modules written.")]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        provider: "moonshot",
        maxIterations: 10,
        tools: [],
        skills: [codeSkill],
        prompt: "You are a coding assistant.",
        toolOutputScratchPad: scratchPad,
        timezoneIANA: "UTC",
      })
    )();

    const finalModelHistory = seenHistories[seenHistories.length - 1] ?? [];
    const firstCall = finalModelHistory.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "write-call-1",
    );
    assert(firstCall, "First tool_call must remain present in history");

    const serializedFirstArgs = JSON.stringify(firstCall.parameters);
    assert(
      serializedFirstArgs.length < 1_500,
      `Expected old completed tool_call parameters to be compacted (< 1,500 chars), got ${serializedFirstArgs.length} chars`,
    );
    assert(
      serializedFirstArgs.includes("code_writer/write_module"),
      "Compacted run_command tool_call must retain its command name",
    );
    assert(
      serializedFirstArgs.includes("src/mod_1.ts"),
      "Compacted tool_call must retain small scalar parameters like path",
    );
    assertEquals(
      firstCall.modelMetadata,
      { thoughtSignature: "sig-1" },
      "Compacted tool_call must preserve modelMetadata/thoughtSignature",
    );

    const scratchValues = [...scratchStorage.values()];
    assert(
      scratchValues.some((v) => v.includes("// Module 1")),
      "Original oversized tool_call arguments must be saved to scratchpad",
    );
  },
);

Deno.test(
  "runAgent rejects new tool calls that imitate a compacted-argument placeholder before invoking the handler",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Delegate the build task to a worker.",
      }),
    ];

    const invokedPrompts: string[] = [];
    const delegateTool = tool({
      name: "run_in_new_thread",
      description: "Delegate a task to a child thread",
      parameters: z.object({ prompt: z.string() }),
      handler: ({ prompt }) => {
        invokedPrompts.push(prompt);
        return Promise.resolve(
          `Spawned child thread with ${prompt.length} chars`,
        );
      },
    });

    const seenToolResults: string[] = [];
    const state = { step: 0 };

    await pipe(
      injectCallModel((receivedHistory) => {
        for (const e of receivedHistory) {
          if (e.type === "tool_result") {
            seenToolResults.push(e.result);
          }
        }
        state.step++;
        if (state.step === 1) {
          return Promise.resolve([
            toolUseTurn({
              id: "call-bad-placeholder",
              name: "run_in_new_thread",
              args: {
                prompt:
                  '[Compacted argument (3848 chars) — read full args via read_scratch_file("args-call_17607119070720092229")]',
              },
            }),
          ]);
        }
        if (state.step === 2) {
          return Promise.resolve([
            toolUseTurn({
              id: "call-good-prompt",
              name: "run_in_new_thread",
              args: {
                prompt: "Build and verify both PDFs cleanly.",
              },
            }),
          ]);
        }
        return Promise.resolve([
          ownUtteranceTurn("Delegated with full prompt."),
        ]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        provider: "moonshot",
        maxIterations: 6,
        tools: [delegateTool],
        skills: [],
        prompt: "You are a helpful coordinator.",
        timezoneIANA: "UTC",
      })
    )();

    assertEquals(
      invokedPrompts,
      ["Build and verify both PDFs cleanly."],
      "Tool handler must never be invoked with a compacted-argument placeholder",
    );
    assert(
      seenToolResults.some((r) => r.includes("placeholder")),
      `Expected explicit validation error guiding the model to pass real content, got: ${
        JSON.stringify(seenToolResults)
      }`,
    );
  },
);

Deno.test(
  "hardMaxIterations injects wrap-up thought with tools disabled even when progress auditor keeps approving",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Search everything endlessly.",
      }),
    ];

    const searchTool = tool({
      name: "search_page",
      description: "Search a page",
      parameters: z.object({ page: z.number() }),
      handler: ({ page }) => Promise.resolve(`page ${page} results`),
    });

    const state = { calls: 0 };
    const seenDisableTools: Array<boolean | undefined> = [];

    await pipe(
      injectGeminiToken("fake-token"),
      genJsonOverride.inject(
        () =>
        (_opts: unknown, _sys: string, _zod: unknown) =>
        (): Promise<{ shouldContinue: boolean }> =>
          Promise.resolve({ shouldContinue: true }),
      ),
      injectCallModelWrapper(({ disableTools, inner }) => {
        seenDisableTools.push(disableTools);
        return inner;
      }),
      injectCallModel((events) => {
        state.calls++;
        const sawWrapUp = events.some(
          (e) =>
            e.type === "own_thought" &&
            e.text === turnIterationBudgetWrapUpThought,
        );
        if (sawWrapUp) {
          return Promise.resolve([
            ownUtteranceTurn("Wrapping up with findings so far."),
          ]);
        }
        return Promise.resolve([
          toolUseTurn({ name: "search_page", args: { page: state.calls } }),
        ]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        maxIterations: 2,
        hardMaxIterations: 4,
        tools: [searchTool],
        prompt: "You are a researcher.",
        timezoneIANA: "UTC",
      })
    )();

    assertEquals(
      state.calls,
      4,
      `Expected runAgent to stop on wrap-up at hardMaxIterations=4, got ${state.calls} calls`,
    );
    assertEquals(
      seenDisableTools[seenDisableTools.length - 1],
      true,
      "Wrap-up call at hardMaxIterations must disable tools so model concludes",
    );
  },
);

Deno.test(
  "hardMaxIterations force-stops runaway loop if model ignores wrap-up thought",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Keep looping forever.",
      }),
    ];

    const searchTool = tool({
      name: "search_page",
      description: "Search a page",
      parameters: z.object({ page: z.number() }),
      handler: ({ page }) => Promise.resolve(`page ${page} results`),
    });

    const state = { calls: 0 };

    await pipe(
      injectGeminiToken("fake-token"),
      genJsonOverride.inject(
        () =>
        (_opts: unknown, _sys: string, _zod: unknown) =>
        (): Promise<{ shouldContinue: boolean }> =>
          Promise.resolve({ shouldContinue: true }),
      ),
      injectCallModel(() => {
        state.calls++;
        return Promise.resolve([
          toolUseTurn({ name: "search_page", args: { page: state.calls } }),
        ]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        maxIterations: 2,
        hardMaxIterations: 4,
        tools: [searchTool],
        prompt: "You are a researcher.",
        timezoneIANA: "UTC",
      })
    )();

    assertEquals(
      state.calls,
      4,
      `Expected force-stop after wrap-up attempt at hardMaxIterations=4, got ${state.calls} calls`,
    );
  },
);

Deno.test(
  "mid-sized completed tool_call args stay immutable within the same turn to preserve prompt cache, then compact after 3 completed turns",
  async () => {
    const now = Date.now();
    const scratchStorage = new Map<string, string>();
    const scratchPad: ToolOutputScratchPad = {
      get: (id) => Promise.resolve(scratchStorage.get(id)),
      set: (id, content) => {
        scratchStorage.set(id, content);
        return Promise.resolve();
      },
    };
    const midSizedContent = "export const value = 42;\n".repeat(160); // ~4,000 chars (< 15k maxThreshold, > 1.5k minThreshold)
    const activeTurnHistory: HistoryEvent[] = [
      {
        id: "u-start",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Edit the file and verify with a few checks.",
        timestamp: now - 30_000,
      },
      {
        id: "write-mid-1",
        type: "tool_call",
        isOwn: true,
        name: "write_file",
        parameters: { path: "src/app.ts", content: midSizedContent },
        timestamp: now - 25_000,
      },
      {
        id: "write-mid-1-res",
        type: "tool_result",
        isOwn: true,
        toolCallId: "write-mid-1",
        result: "Wrote src/app.ts",
        timestamp: now - 24_000,
      },
      ...[1, 2, 3, 4].flatMap((n): HistoryEvent[] => [
        {
          id: `check-${n}`,
          type: "tool_call",
          isOwn: true,
          name: "run_check",
          parameters: { step: n },
          timestamp: now - 20_000 + n * 2_000,
        },
        {
          id: `check-${n}-res`,
          type: "tool_result",
          isOwn: true,
          toolCallId: `check-${n}`,
          result: `Check ${n} passed`,
          timestamp: now - 19_000 + n * 2_000,
        },
      ]),
    ];

    const projectedSameTurn = await projectHistoryToModelContext({
      rawHistory: activeTurnHistory,
      scratchPad,
    });
    const sameTurnCall = projectedSameTurn.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "write-mid-1",
    );
    assert(sameTurnCall, "Expected write-mid-1 to remain in projected history");
    assertEquals(
      sameTurnCall.parameters,
      { path: "src/app.ts", content: midSizedContent },
      "Mid-sized tool_call args must not mutate mid-turn after 3+ tool steps (would bust prompt cache)",
    );

    const historyAfterThreeTurns: HistoryEvent[] = [
      ...activeTurnHistory,
      ...[1, 2, 3].flatMap((n): HistoryEvent[] => [
        {
          id: `reply-${n}`,
          type: "own_utterance",
          isOwn: true,
          text: `Done step ${n}.`,
          timestamp: now - 5_000 + n * 1_000,
        },
        {
          id: `followup-${n}`,
          type: "participant_utterance",
          isOwn: false,
          name: "user",
          text: `Thanks ${n}`,
          timestamp: now - 4_500 + n * 1_000,
        },
      ]),
    ];

    const projectedLater = await projectHistoryToModelContext({
      rawHistory: historyAfterThreeTurns,
      scratchPad,
    });
    const laterCall = projectedLater.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "write-mid-1",
    );
    assert(laterCall, "Expected write-mid-1 to remain in later history");
    assert(
      JSON.stringify(laterCall.parameters).length < 1_500,
      "Expected mid-sized tool_call args to compact after 3 completed conversational turns",
    );
  },
);

Deno.test(
  "compactToolResultsInMemory skips wall-clock decay for events created during the active turn",
  async () => {
    const now = Date.now();
    const tenMinutesAgo = now - 10 * 60 * 1000;
    const scratchStorage = new Map<string, string>();
    const setScratch = (id: string, content: string): Promise<void> => {
      scratchStorage.set(id, content);
      return Promise.resolve();
    };
    const body = "a".repeat(8_000);
    const events: HistoryEvent[] = [
      {
        id: "call-long-turn",
        type: "tool_call",
        isOwn: true,
        name: "write_file",
        parameters: { path: "src/long.ts", content: body },
        timestamp: tenMinutesAgo + 1_000,
      },
      {
        id: "res-long-turn",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-long-turn",
        result: body,
        timestamp: tenMinutesAgo + 2_000,
      },
      {
        id: "call-next",
        type: "tool_call",
        isOwn: true,
        name: "bash",
        parameters: { command: "echo ok" },
        timestamp: now - 1_000,
      },
      {
        id: "res-next",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-next",
        result: "ok",
        timestamp: now - 500,
      },
    ];

    const compacted = await compactToolResultsInMemory(events, {
      setScratch,
      activeTurnStartedAt: tenMinutesAgo,
    });
    const callEvent = compacted.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "call-long-turn",
    );
    const resEvent = compacted.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.id === "res-long-turn",
    );
    assertEquals(callEvent?.parameters, { path: "src/long.ts", content: body });
    assertEquals(resEvent?.result, body);
  },
);

Deno.test(
  "runAgent allows prose tool arguments that quote a compacted placeholder snippet while still rejecting raw placeholder args",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Delegate a debugging investigation to a child thread.",
      }),
    ];

    const invokedPrompts: string[] = [];
    const delegateTool = tool({
      name: "run_in_new_thread",
      description: "Delegate a task to a child thread",
      parameters: z.object({ prompt: z.string() }),
      handler: ({ prompt }) => {
        invokedPrompts.push(prompt);
        return Promise.resolve(`Spawned child thread (${prompt.length} chars)`);
      },
    });

    const proseQuotingPlaceholder =
      'Please inspect why the prior history entry displayed [Compacted argument (3848 chars) — read full args via read_scratch_file("args-call_999")] and re-run the report build cleanly.';

    const state = { step: 0 };
    await pipe(
      injectCallModel(() => {
        state.step++;
        if (state.step === 1) {
          return Promise.resolve([
            toolUseTurn({
              id: "call-prose-quote",
              name: "run_in_new_thread",
              args: { prompt: proseQuotingPlaceholder },
            }),
          ]);
        }
        return Promise.resolve([ownUtteranceTurn("Delegated investigation.")]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        provider: "moonshot",
        maxIterations: 4,
        tools: [delegateTool],
        skills: [],
        prompt: "You are a helpful coordinator.",
        timezoneIANA: "UTC",
      })
    )();

    assertEquals(
      invokedPrompts,
      [proseQuotingPlaceholder],
      "Multi-sentence prompt quoting a compacted placeholder in prose must not be blocked",
    );
  },
);

Deno.test(
  "containsCompactedToolCallArgsPlaceholder blocks compacted tool results, shortened arg placeholders, and standalone embedded placeholder lines while allowing prose",
  () => {
    assert(
      containsCompactedToolCallArgsPlaceholder({
        content:
          "[Because time has passed, this tool result has been compacted to save space. This is what you remember from this execution: summary]",
      }),
    );
    assert(
      containsCompactedToolCallArgsPlaceholder({
        content: "[Compacted argument (3848 chars — omitted from history)]",
      }),
    );
    assert(
      containsCompactedToolCallArgsPlaceholder({
        command:
          'cat <<EOF > out.txt\n[Compacted argument (3848 chars — omitted from history; do NOT pass this placeholder into new tool calls; inspect original via read_scratch_file("args-call_1"))]\nEOF',
      }),
    );
    assert(
      !containsCompactedToolCallArgsPlaceholder({
        prompt:
          'Please inspect why [Compacted argument (3848 chars) — read full args via read_scratch_file("args-call_999")] appeared in history.',
      }),
    );
  },
);

Deno.test(
  "run_command with a long raw shell string truncates preview and surfaces the command-taking skill tool up front",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Check the server logs.",
      }),
    ];
    const bashSkill: Skill = {
      name: "code_execution",
      description: "Run shell commands",
      instructions: "Use code_execution/bash to execute shell commands.",
      tools: [
        tool({
          name: "bash",
          description: "Run a bash command",
          parameters: z.object({ command: z.string() }),
          handler: ({ command }) => Promise.resolve(`ran: ${command}`),
        }),
      ],
    };
    const longShellCommand = `node -e "console.log('${
      "x".repeat(220)
    }')" && ls -la`;
    const seenToolResults: string[] = [];
    const state = { step: 0 };
    await pipe(
      injectCallModel((receivedHistory) => {
        receivedHistory.forEach((e) => {
          if (e.type === "tool_result") seenToolResults.push(e.result);
        });
        state.step++;
        if (state.step === 1) {
          return Promise.resolve([
            toolUseTurn({
              id: "call-raw-shell",
              name: "run_command",
              args: { command: longShellCommand, params: {} },
            }),
          ]);
        }
        return Promise.resolve([ownUtteranceTurn("Checked.")]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        provider: "moonshot",
        maxIterations: 4,
        tools: [],
        skills: [bashSkill],
        prompt: "You are a helpful assistant.",
        timezoneIANA: "UTC",
      })
    )();

    const errResult = seenToolResults.find((r) =>
      r.includes("Invalid command format.")
    );
    assert(errResult, "Expected Invalid command format tool result");
    assert(
      errResult.includes(
        'Use command="code_execution/bash" with params={"command": "..."}.',
      ),
      `Expected code_execution/bash hint, got: ${errResult}`,
    );
    assert(
      errResult.includes("...") && !errResult.includes("&& ls -la"),
      `Expected long shell command preview to be truncated, got: ${errResult}`,
    );
  },
);

Deno.test(
  "compactToolResultsInMemory keeps real opening prefix in tool_call parameters, attaches scratch note to paired tool_result, merges when both compact, and is idempotent",
  async () => {
    const now = Date.now();
    const fortyMinsAgo = now - 40 * 60 * 1000;
    const scratchStorage = new Map<string, string>();
    const setScratch = (id: string, content: string): Promise<void> => {
      scratchStorage.set(id, content);
      return Promise.resolve();
    };

    const longPrompt =
      "Build the quarterly summary report using verified ledger entries and export both tables cleanly. " +
      "Detailed section instructions follow here. ".repeat(60);
    const largeObject = Object.fromEntries(
      Array.from({ length: 30 }, (_, i) => [`field_${i}`, `value_${i}_data`]),
    );
    const largeArray = Array.from(
      { length: 40 },
      (_, i) => `item-entry-number-${i}`,
    );
    const largeResult = "output line with verification status ok\n".repeat(120);

    const events: HistoryEvent[] = [
      {
        id: "call-short-res",
        type: "tool_call",
        isOwn: true,
        name: "run_in_new_thread",
        parameters: {
          mode: "strict",
          prompt: longPrompt,
          config: largeObject,
          tags: largeArray,
        },
        timestamp: fortyMinsAgo,
      },
      {
        id: "res-short-res",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-short-res",
        result: "Spawned child thread ok.",
        timestamp: fortyMinsAgo + 1_000,
      },
      {
        id: "call-both-large",
        type: "tool_call",
        isOwn: true,
        name: "run_in_new_thread",
        parameters: {
          prompt: longPrompt,
        },
        timestamp: fortyMinsAgo + 2_000,
      },
      {
        id: "res-both-large",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-both-large",
        result: largeResult,
        timestamp: fortyMinsAgo + 3_000,
      },
      {
        id: "reply-1",
        type: "own_utterance",
        isOwn: true,
        text: "Finished both calls.",
        timestamp: fortyMinsAgo + 4_000,
      },
    ];

    const compacted = await compactToolResultsInMemory(events, { setScratch });

    const shortCall = compacted.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "call-short-res",
    );
    const shortRes = compacted.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.id === "res-short-res",
    );
    assert(shortCall && shortRes);

    const shortParams = shortCall.parameters as Record<string, unknown>;
    assertEquals(shortParams.mode, "strict");
    assert(typeof shortParams.prompt === "string");
    assert(
      shortParams.prompt.startsWith("Build the quarterly summary report"),
      "Compacted string parameter must preserve its real opening prefix",
    );
    assert(shortParams.prompt.endsWith("…"));
    assert(
      !JSON.stringify(shortParams).includes(compactedToolCallArgsMarker),
      "Compacted tool_call parameters must never contain [Compacted argument",
    );
    assertEquals(shortParams.config, {
      _truncatedChars: JSON.stringify(largeObject).length,
    });
    assert(
      Array.isArray(shortParams.tags) &&
        shortParams.tags.length === 1 &&
        typeof shortParams.tags[0] === "string" &&
        shortParams.tags[0].endsWith("…"),
      "Oversized array parameter must compact cleanly without placeholder marker",
    );
    assert(
      shortRes.result.includes("Spawned child thread ok.") &&
        shortRes.result.includes('read_scratch_file("args-call-short-res")'),
      `Expected paired short tool_result to include scratch retrieval note, got: ${shortRes.result}`,
    );
    assert(
      scratchStorage.get("args-call-short-res")?.includes(longPrompt),
      "Full original arguments must be saved to scratchpad under args-<id>",
    );

    const bothCall = compacted.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "call-both-large",
    );
    const bothRes = compacted.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.id === "res-both-large",
    );
    assert(bothCall && bothRes);
    assert(
      !JSON.stringify(bothCall.parameters).includes(
        compactedToolCallArgsMarker,
      ),
    );
    assert(
      bothRes.result.includes(
        "Because time has passed, this tool result has been compacted",
      ) &&
        bothRes.result.includes('read_scratch_file("args-call-both-large")'),
      `Expected merged compacted tool_result to contain both result compaction summary and args scratch note, got: ${bothRes.result}`,
    );

    const compactedTwice = await compactToolResultsInMemory(compacted, {
      setScratch,
    });
    assertEquals(
      compactedTwice,
      compacted,
      "compactToolResultsInMemory must be idempotent on already-compacted events",
    );
  },
);

Deno.test(
  "projectHistoryToModelContext drops prior-turn rejected placeholder pairs and sanitizes active-turn rejected placeholder arguments",
  async () => {
    const base = Date.now() - 120_000;
    const activeTurnStartedAt = base + 60_000;

    const rawHistory: HistoryEvent[] = [
      {
        id: "u-prior",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Run the prior batch job.",
        timestamp: base,
      },
      {
        id: "call-prior-bad",
        type: "tool_call",
        isOwn: true,
        name: "run_in_new_thread",
        parameters: {
          prompt:
            '[Compacted argument (3729 chars — omitted from history; inspect original via read_scratch_file("args-call_old"))]',
        },
        timestamp: base + 1_000,
      },
      {
        id: "res-prior-bad",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-prior-bad",
        result:
          'Error: Tool arguments contain a history-compaction placeholder ("[Compacted argument ...]"). Re-emit the tool call.',
        timestamp: base + 2_000,
      },
      {
        id: "reply-prior",
        type: "own_utterance",
        isOwn: true,
        text: "Prior turn finished.",
        timestamp: base + 3_000,
      },
      {
        id: "u-active",
        type: "participant_utterance",
        isOwn: false,
        name: "user",
        text: "Now delegate the follow-up job.",
        timestamp: activeTurnStartedAt,
      },
      {
        id: "call-active-bad",
        type: "tool_call",
        isOwn: true,
        name: "run_in_new_thread",
        parameters: {
          target: "worker-b",
          prompt:
            '[Compacted argument (3729 chars — omitted from history; inspect original via read_scratch_file("args-call_cur"))]',
        },
        modelMetadata: { thoughtSignature: "sig-active-retry" },
        timestamp: activeTurnStartedAt + 1_000,
      },
      {
        id: "res-active-bad",
        type: "tool_result",
        isOwn: true,
        toolCallId: "call-active-bad",
        result:
          'Error: Tool call rejected because YOUR call literally passed a history-compaction placeholder in "prompt". The runtime did NOT compact your new call.',
        timestamp: activeTurnStartedAt + 2_000,
      },
    ];

    const projected = await projectHistoryToModelContext({
      rawHistory,
      activeTurnStartedAt,
    });

    assertEquals(
      projected.find((e) => e.id === "call-prior-bad"),
      undefined,
      "Prior-turn rejected placeholder tool_call must be dropped from projected history",
    );
    assertEquals(
      projected.find((e) => e.id === "res-prior-bad"),
      undefined,
      "Prior-turn rejected placeholder tool_result must be dropped from projected history",
    );

    const activeCall = projected.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "call-active-bad",
    );
    const activeRes = projected.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.id === "res-active-bad",
    );
    assert(activeCall && activeRes);
    assertEquals(activeCall.parameters, {
      target: "worker-b",
      prompt: "(invalid placeholder omitted — rejected by validator)",
    });
    assertEquals(activeCall.modelMetadata, {
      thoughtSignature: "sig-active-retry",
    });
    assert(
      activeRes.result.includes(
        "YOUR call literally passed a history-compaction placeholder",
      ),
      "Active-turn rejection tool_result must remain visible so the model knows why it was rejected",
    );

    assertEquals(
      sanitizeRejectedPlaceholderToolCalls(projected, activeTurnStartedAt),
      projected,
      "sanitizeRejectedPlaceholderToolCalls must be idempotent",
    );
  },
);

Deno.test(
  "runAgent placeholder rejection names offending parameter, omits literal marker, and sanitizes rejected call args before step 2 succeeds",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Delegate the release check to a worker thread.",
      }),
    ];

    const invokedPrompts: string[] = [];
    const delegateTool = tool({
      name: "run_in_new_thread",
      description: "Delegate a task to a child thread",
      parameters: z.object({
        target: z.string(),
        prompt: z.string(),
      }),
      handler: ({ prompt }) => {
        invokedPrompts.push(prompt);
        return Promise.resolve(`Delegated (${prompt.length} chars)`);
      },
    });

    const seenHistories: HistoryEvent[][] = [];
    const state = { step: 0 };

    await pipe(
      injectCallModel((receivedHistory) => {
        seenHistories.push(JSON.parse(JSON.stringify(receivedHistory)));
        state.step++;
        if (state.step === 1) {
          return Promise.resolve([
            toolUseTurn({
              id: "call-placeholder-attempt",
              name: "run_in_new_thread",
              args: {
                target: "release-worker",
                prompt:
                  '[Compacted argument (3729 chars — omitted from history; inspect original via read_scratch_file("args-call_hallucinated"))]',
              },
            }),
          ]);
        }
        if (state.step === 2) {
          return Promise.resolve([
            toolUseTurn({
              id: "call-clean-retry",
              name: "run_in_new_thread",
              args: {
                target: "release-worker",
                prompt: "Verify checksums and publish release notes.",
              },
            }),
          ]);
        }
        return Promise.resolve([
          ownUtteranceTurn("Release check delegated cleanly."),
        ]);
      }),
      agentDeps(history),
    )(() =>
      runAgent({
        provider: "moonshot",
        maxIterations: 6,
        tools: [delegateTool],
        skills: [],
        prompt: "You are a helpful coordinator.",
        timezoneIANA: "UTC",
      })
    )();

    assertEquals(invokedPrompts, [
      "Verify checksums and publish release notes.",
    ]);

    const step2History = seenHistories[1] ?? [];
    const rejectedCallInStep2 = step2History.find(
      (e): e is Extract<HistoryEvent, { type: "tool_call" }> =>
        e.type === "tool_call" && e.id === "call-placeholder-attempt",
    );
    const rejectionResultInStep2 = step2History.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" &&
        e.toolCallId === "call-placeholder-attempt",
    );
    assert(rejectedCallInStep2 && rejectionResultInStep2);

    assertEquals(rejectedCallInStep2.parameters, {
      target: "release-worker",
      prompt: "(invalid placeholder omitted — rejected by validator)",
    });
    assert(
      !JSON.stringify(rejectedCallInStep2.parameters).includes(
        compactedToolCallArgsMarker,
      ),
      "Step 2 history must not echo [Compacted argument in rejected tool_call parameters",
    );
    assert(
      rejectionResultInStep2.result.includes('"prompt"'),
      `Expected rejection error to name offending parameter "prompt", got: ${rejectionResultInStep2.result}`,
    );
    assert(
      rejectionResultInStep2.result.includes("history-compaction placeholder"),
      "Rejection error must retain history-compaction placeholder phrasing",
    );
    assert(
      !rejectionResultInStep2.result.includes(compactedToolCallArgsMarker),
      `Rejection error must not echo literal ${compactedToolCallArgsMarker}, got: ${rejectionResultInStep2.result}`,
    );
    assert(isPlaceholderRejectionToolResult(rejectionResultInStep2.result));
  },
);

Deno.test(
  "findCompactedToolCallArgsPlaceholderPaths reports dotted paths and isPlaceholderRejectionToolResult recognizes legacy and new errors",
  () => {
    assertEquals(
      findCompactedToolCallArgsPlaceholderPaths({
        prompt: "[Compacted argument (500 chars — omitted from history)]",
      }),
      ["prompt"],
    );
    assertEquals(
      findCompactedToolCallArgsPlaceholderPaths({
        command: "delegate/run",
        params: {
          mode: "fast",
          prompt: "[Compacted argument (500 chars — omitted from history)]",
          items: [
            "clean",
            "[Compacted argument (100 chars — omitted from history)]",
          ],
        },
      }),
      ["params.prompt", "params.items[1]"],
    );
    assertEquals(
      findCompactedToolCallArgsPlaceholderPaths({ prompt: "normal text" }),
      [],
    );
    assert(
      isPlaceholderRejectionToolResult(
        "Error: Tool arguments contain a history-compaction placeholder.",
      ),
    );
    assert(
      isPlaceholderRejectionToolResult(
        'Error: Tool call rejected because YOUR call literally passed a history-compaction placeholder in "prompt".',
      ),
    );
    assert(!isPlaceholderRejectionToolResult("Command succeeded."));
    assert(!isPlaceholderRejectionToolResult(undefined));
  },
);
