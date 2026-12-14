import { assert, assertEquals } from "@std/assert";
import { pipe } from "gamla";
import { z } from "zod/v4";
import {
  type HistoryEvent,
  injectAccessHistory,
  injectCallModel,
  injectOutputEvent,
  missingTerminalToolCorrectionText,
  noResponseTag,
  ownUtteranceTurn,
  participantUtteranceTurn,
  runAgent,
  type Skill,
  tool,
  toolUseTurn,
} from "../mod.ts";

const inMemoryDeps = (history: HistoryEvent[]) =>
  pipe(
    injectAccessHistory(() => Promise.resolve([...history])),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
  );

const lookupSkill: Skill = {
  name: "lookup",
  description: "Lookup external metrics.",
  instructions: "Use lookup/fetch to gather metrics.",
  tools: [
    tool({
      name: "fetch",
      description: "Fetch metrics",
      parameters: z.object({ topic: z.string() }),
      handler: ({ topic }) => Promise.resolve(`Metrics for ${topic}: 42`),
    }),
  ],
};

const finishTool = tool({
  name: "end_thread_with_result",
  description: "Finish the child thread and return a concise result.",
  parameters: z.object({ result: z.string() }),
  handler: () =>
    Promise.resolve({
      result: "Result sent to parent thread.",
      answersUser: true,
      terminal: true,
    }),
});

Deno.test(
  "requiredTerminalTool intercepts premature plain utterance right after learn_skill and nudges model to finish",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "thread-system",
        text: "Gather metrics.",
      }),
    ];
    let step = 0;
    let sawCorrection = false;

    const fakeModel = (received: HistoryEvent[]): Promise<HistoryEvent[]> => {
      step++;
      if (step === 1) {
        return Promise.resolve([
          toolUseTurn({ name: "learn_skill", args: { skillName: "lookup" } }),
        ]);
      }
      if (step === 2) {
        return Promise.resolve([
          ownUtteranceTurn(
            "I'll start by loading the lookup skill and checking metrics.",
          ),
        ]);
      }
      sawCorrection = sawCorrection ||
        received.some(
          (e) =>
            e.type === "own_thought" &&
            e.text ===
              missingTerminalToolCorrectionText("end_thread_with_result"),
        );
      if (step === 3) {
        return Promise.resolve([
          toolUseTurn({
            name: "run_command",
            args: { command: "lookup/fetch", params: { topic: "adoption" } },
          }),
        ]);
      }
      return Promise.resolve([
        toolUseTurn({
          name: "end_thread_with_result",
          args: { result: "Adoption metric is 42." },
        }),
      ]);
    };

    await pipe(
      injectCallModel(fakeModel),
      inMemoryDeps(history),
    )(() =>
      runAgent({
        provider: "anthropic",
        maxIterations: 6,
        tools: [finishTool],
        skills: [lookupSkill],
        prompt: "You are a worker thread.",
        timezoneIANA: "UTC",
        requiredTerminalTool: { name: "end_thread_with_result" },
      })
    )();

    assert(
      sawCorrection,
      "Expected missingTerminalToolCorrectionText in retry history",
    );
    assert(
      !history.some((e) => e.type === "own_utterance"),
      "Premature narration utterance must not be emitted into history",
    );
    assert(
      history.some(
        (e) => e.type === "tool_call" && e.name === "end_thread_with_result",
      ),
      "Child thread must complete via end_thread_with_result",
    );
  },
);

Deno.test(
  "requiredTerminalTool intercepts silent do_nothing after tool output, but pauses cleanly when shouldEnforce returns false",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "thread-system",
        text: "Inspect output.",
      }),
    ];
    let step = 0;
    const inspectTool = tool({
      name: "check_progress",
      description: "Inspect command output",
      parameters: z.object({}),
      handler: () => Promise.resolve("Exit code: 0\nAll checks passed."),
    });

    const fakeModel = (): Promise<HistoryEvent[]> => {
      step++;
      if (step === 1) {
        return Promise.resolve([
          toolUseTurn({ name: "check_progress", args: {} }),
        ]);
      }
      if (step === 2) {
        return Promise.resolve([ownUtteranceTurn(noResponseTag)]);
      }
      return Promise.resolve([
        toolUseTurn({
          name: "end_thread_with_result",
          args: { result: "All checks passed." },
        }),
      ]);
    };

    await pipe(
      injectCallModel(fakeModel),
      inMemoryDeps(history),
    )(() =>
      runAgent({
        provider: "anthropic",
        maxIterations: 5,
        tools: [inspectTool, finishTool],
        skills: [],
        prompt: "You are a worker thread.",
        timezoneIANA: "UTC",
        requiredTerminalTool: {
          name: "end_thread_with_result",
          shouldEnforce: () => true,
        },
      })
    )();

    assert(
      history.some(
        (e) => e.type === "tool_call" && e.name === "end_thread_with_result",
      ),
      "Silent exit after check_progress must be nudged to call end_thread_with_result",
    );

    // When shouldEnforce returns false (e.g. pending async VM callback), turn pauses without retrying
    const pausedHistory: HistoryEvent[] = [
      participantUtteranceTurn({ name: "thread-system", text: "Run build." }),
    ];
    let pausedSteps = 0;
    await pipe(
      injectCallModel(() => {
        pausedSteps++;
        return Promise.resolve([ownUtteranceTurn(noResponseTag)]);
      }),
      inMemoryDeps(pausedHistory),
    )(() =>
      runAgent({
        provider: "anthropic",
        maxIterations: 5,
        tools: [finishTool],
        skills: [],
        prompt: "You are a worker thread.",
        timezoneIANA: "UTC",
        requiredTerminalTool: {
          name: "end_thread_with_result",
          shouldEnforce: () => false,
        },
      })
    )();

    assertEquals(
      pausedSteps,
      1,
      "When shouldEnforce is false, turn must pause cleanly without retrying",
    );
  },
);
