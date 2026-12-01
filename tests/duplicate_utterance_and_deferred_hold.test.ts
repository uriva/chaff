import { assert, assertEquals } from "@std/assert";
import { z } from "zod/v4";
import { runAgent } from "../mod.ts";
import { agentDeps } from "../test_helpers.ts";
import {
  type HistoryEvent,
  injectCallModel,
  ownUtteranceTurn,
  participantUtteranceTurn,
  tool,
  toolUseTurn,
} from "../src/agent.ts";

const makeDelegateTool = (maxLen: number) =>
  tool({
    name: "delegate_work",
    description: "Run work in background.",
    parameters: z.object({ prompt: z.string() }),
    handler: ({ prompt }) =>
      prompt.length > maxLen
        ? Promise.resolve(`Error: prompt exceeds ${maxLen} characters.`)
        : Promise.resolve(undefined),
  });

Deno.test("deferred tool validation failure holds premature own_utterance so retry emits acknowledgement once", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "rebuild all assets" }),
  ];
  const ackText = "On it — rebuilding all assets now.";
  let calls = 0;

  await injectCallModel((_events) => {
    calls++;
    if (calls === 1) {
      return Promise.resolve([
        toolUseTurn({
          id: "call-1",
          name: "delegate_work",
          args: { prompt: "x".repeat(50) },
        }),
        ownUtteranceTurn(ackText),
      ]);
    }
    return Promise.resolve([
      toolUseTurn({
        id: "call-2",
        name: "delegate_work",
        args: { prompt: "concise prompt" },
      }),
      ownUtteranceTurn(ackText),
    ]);
  })(async () => {
    await agentDeps(history)(runAgent)({
      maxIterations: 10,
      tools: [makeDelegateTool(20)],
      deferredToolNames: ["delegate_work"],
      prompt: "You are a helpful assistant.",
      timezoneIANA: "UTC",
    });
  })();

  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(calls, 2);
  assertEquals(
    utterances.length,
    1,
    `Expected exactly 1 acknowledgement utterance, got ${utterances.length}`,
  );
  assert(
    utterances[0].type === "own_utterance" && utterances[0].text === ackText,
  );
});

Deno.test("deferred tool returning terminal result drops held premature own_utterance", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "start job" }),
  ];
  const terminalDelegate = tool({
    name: "delegate_work",
    description: "Run work in background.",
    parameters: z.object({ prompt: z.string() }),
    handler: () =>
      Promise.resolve({
        result: "Quota exceeded; user notified.",
        terminal: true,
        answersUser: true,
      }),
  });

  await injectCallModel(() =>
    Promise.resolve([
      toolUseTurn({
        id: "call-quota",
        name: "delegate_work",
        args: { prompt: "do work" },
      }),
      ownUtteranceTurn("On it — starting background work."),
    ])
  )(async () => {
    await agentDeps(history)(runAgent)({
      maxIterations: 10,
      tools: [terminalDelegate],
      deferredToolNames: ["delegate_work"],
      prompt: "You are a helpful assistant.",
      timezoneIANA: "UTC",
    });
  })();

  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(
    utterances.length,
    0,
    `Premature ack must not be emitted when deferred tool terminates synchronously, got ${utterances.length}`,
  );
});

Deno.test("same-run duplicate own_utterance across tool iterations is suppressed", async () => {
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "check status" }),
  ];
  const lookupTool = tool({
    name: "check_status",
    description: "Check status.",
    parameters: z.object({}),
    handler: () => Promise.resolve("Error: temporary glitch, retry"),
  });
  let calls = 0;

  await injectCallModel(() => {
    calls++;
    if (calls === 1) {
      return Promise.resolve([
        toolUseTurn({ id: "call-s1", name: "check_status", args: {} }),
        ownUtteranceTurn("Checking status now..."),
      ]);
    }
    return Promise.resolve([
      ownUtteranceTurn("Checking  status\nnow..."),
    ]);
  })(async () => {
    await agentDeps(history)(runAgent)({
      maxIterations: 10,
      tools: [lookupTool],
      prompt: "You are a helpful assistant.",
      timezoneIANA: "UTC",
    });
  })();

  const utterances = history.filter((e) => e.type === "own_utterance");
  assertEquals(calls, 2);
  assertEquals(
    utterances.length,
    1,
    `Expected duplicate same-run utterance to be suppressed, got ${utterances.length}`,
  );
});
