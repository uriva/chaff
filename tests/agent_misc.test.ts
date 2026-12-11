import { assert, assertEquals } from "@std/assert";
import { pipe } from "gamla";
import type { ChatCompletionMessageParam } from "openai/resources/index.mjs";
import { z } from "zod/v4";
import { genJsonFromConvo } from "../mod.ts";
import {
  type HistoryEvent,
  overrideTime,
  participantUtteranceTurn,
} from "../src/agent.ts";
import { agentDeps, runForAllProviders } from "../test_helpers.ts";

runForAllProviders(
  "returns valid result for hello schema",
  async () => {
    const schema = z.object({ hello: z.string() });
    const messages: ChatCompletionMessageParam[] = [
      { role: "system", content: "Say hello as JSON." },
      { role: "user", content: "hello" },
    ];
    const tiers = ["lite", "flash", "pro"] as const;
    const results = await Promise.allSettled(
      tiers.map(async (tier) => {
        const result = await genJsonFromConvo(
          { provider: "google", tier },
          messages,
          schema,
        );
        assertEquals(result, { hello: result.hello });
      }),
    );
    const firstRejected = results.find(
      (r): r is PromiseRejectedResult => r.status === "rejected",
    );
    if (firstRejected) throw firstRejected.reason;
  },
);

runForAllProviders(
  "agent repeats back order of four speakers",
  async (runAgentWithProvider) => {
    const mockHistory = [
      { name: "Alice", text: "Hi everyone" },
      { name: "Bob", text: "Yo" },
      { name: "Carol", text: "Howdy" },
      { name: "Dave", text: "Hello" },
      {
        name: "Alice",
        text:
          "List the speakers in the order they first spoke. Reply ONLY with: Alice,Bob,Carol,Dave",
      },
    ].map(participantUtteranceTurn);

    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 5,
      tools: [],
      prompt:
        "You are an AI that strictly follows formatting instructions. When asked to list speakers, reply exactly as instructed without extra text.",
      timezoneIANA: "UTC",
    });

    const answer = mockHistory.find((
      e,
    ): e is Extract<HistoryEvent, { type: "own_utterance" }> =>
      e.type === "own_utterance" && "text" in e && typeof e.text === "string" &&
      e.text.trim().startsWith("Alice")
    );
    assert(answer, "AI should respond with an own_utterance");
    const normalized = answer.text.replace(/\s/g, "");
    assertEquals(normalized, "Alice,Bob,Carol,Dave");
  },
);

runForAllProviders(
  "agent knows the time from message timestamps",
  async (runAgentWithProvider) => {
    await pipe(
      overrideTime(() => new Date("2026-02-05T21:34:00Z").getTime()),
    )(async () => {
      const mockHistory: HistoryEvent[] = [
        participantUtteranceTurn({
          name: "user",
          text: "What time is it right now?",
        }),
      ];

      await agentDeps(mockHistory)(runAgentWithProvider)({
        maxIterations: 2,
        tools: [],
        prompt:
          "You are a helpful assistant. When asked about the time, look at the timestamp shown in brackets before the user's message.",
        timezoneIANA: "America/New_York",
      });

      const response = mockHistory.find((
        e,
      ): e is Extract<HistoryEvent, { type: "own_utterance" }> =>
        e.type === "own_utterance" && !!e.text
      );
      assert(response, "AI should respond with an own_utterance");
      assert(
        response.text.includes("4:34") || response.text.includes("4:34 PM"),
        `AI should mention the time 4:34 PM (got: ${response.text})`,
      );
    })();
  },
);
