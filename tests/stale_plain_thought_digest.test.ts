import { assert, assertEquals } from "@std/assert";
import { runAgent } from "../mod.ts";
import {
  type HistoryEvent,
  injectCallModel,
  ownThoughtTurn,
  ownUtteranceTurn,
  participantUtteranceTurn,
} from "../src/agent.ts";
import { agentDeps } from "../test_helpers.ts";

const hour = 60 * 60 * 1000;

const proactiveNote = (match: number) =>
  `PROACTIVE TASK: You have a task to complete. This event just landed and its computed taste match for this user is ${match}%. This is only a moderate match so consider carefully whether it is worth interrupting the user before delivering it.`;

const compactedSummaryText =
  "[This summary covers the period from 2026-08-20 09:00 to 2026-08-20 18:00]\n\nThe user asked about jazz concerts and the bot recommended two events in Tel Aviv.";

const stalePlainThought = (
  text: string,
  ageMs: number,
): HistoryEvent => ({
  ...ownThoughtTurn(text),
  timestamp: Date.now() - ageMs,
});

Deno.test("older platform notifications keep full text in model context until regular compaction", async () => {
  let captured: HistoryEvent[] = [];
  const fakeCallModel = (events: HistoryEvent[]) => {
    captured = events;
    return Promise.resolve([ownUtteranceTurn("Noted.")]);
  };
  await injectCallModel(fakeCallModel)(async () => {
    await agentDeps([
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Keep me posted on events.",
        }),
        timestamp: Date.now() - 3 * hour,
      },
      stalePlainThought(proactiveNote(86), 2 * hour),
      stalePlainThought(proactiveNote(88), 1 * hour),
      {
        ...ownThoughtTurn(compactedSummaryText),
        timestamp: Date.now() - 2 * hour,
      },
      stalePlainThought("A note from before the user last spoke.", 5 * hour),
    ])(runAgent)({
      maxIterations: 1,
      tools: [],
      prompt: "You are a helper.",
      timezoneIANA: "UTC",
    });
  })();

  const thoughts = captured.filter((e) => e.type === "own_thought");
  assertEquals(
    thoughts.some((e) => e.text === proactiveNote(86)),
    true,
    "older platform notification must survive verbatim until compaction",
  );
  assertEquals(
    thoughts.some((e) => e.text === proactiveNote(88)),
    true,
    "older platform notification must survive verbatim until compaction",
  );
  assert(
    !thoughts.some((e) =>
      e.text.startsWith("[Earlier platform notification (")
    ),
    "platform notifications must not be folded to truncated digests",
  );
});

Deno.test("recent platform notifications and compaction summaries keep full text", async () => {
  let captured: HistoryEvent[] = [];
  const fakeCallModel = (events: HistoryEvent[]) => {
    captured = events;
    return Promise.resolve([ownUtteranceTurn("Noted.")]);
  };
  const recentNote = proactiveNote(92);
  await injectCallModel(fakeCallModel)(async () => {
    await agentDeps([
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Keep me posted on events.",
        }),
        timestamp: Date.now() - 3 * hour,
      },
      stalePlainThought(recentNote, 5 * 60 * 1000),
      {
        ...ownThoughtTurn(compactedSummaryText),
        timestamp: Date.now() - 3 * hour - 1000,
      },
    ])(runAgent)({
      maxIterations: 1,
      tools: [],
      prompt: "You are a helper.",
      timezoneIANA: "UTC",
    });
  })();

  const thoughts = captured.filter((e) => e.type === "own_thought");
  assertEquals(
    thoughts.some((e) => e.text === recentNote),
    true,
    "recent notification must keep full text",
  );
  assertEquals(
    thoughts.some((e) => e.text === compactedSummaryText),
    true,
    "compaction summaries must never be folded",
  );
});

Deno.test("recent platform notifications survive across participant turns", async () => {
  let captured: HistoryEvent[] = [];
  const fakeCallModel = (events: HistoryEvent[]) => {
    captured = events;
    return Promise.resolve([ownUtteranceTurn("Noted.")]);
  };
  const recentProactiveNote = proactiveNote(95);
  await injectCallModel(fakeCallModel)(async () => {
    await agentDeps([
      {
        ...ownThoughtTurn(recentProactiveNote),
        timestamp: Date.now() - 3 * 60 * 1000,
      },
      {
        ...ownUtteranceTurn("You have a new update."),
        timestamp: Date.now() - 2 * 60 * 1000,
      },
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Tell me more about it.",
        }),
        timestamp: Date.now() - 1 * 60 * 1000,
      },
    ])(runAgent)({
      maxIterations: 1,
      tools: [],
      prompt: "You are a helper.",
      timezoneIANA: "UTC",
    });
  })();

  const thoughts = captured.filter((e) => e.type === "own_thought");
  assertEquals(
    thoughts.some((e) => e.text === recentProactiveNote),
    true,
    "recent platform notification from before participant message must survive in model context",
  );
});
