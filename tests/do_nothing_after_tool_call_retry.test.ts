import { assertEquals } from "@std/assert";
import { runAgent } from "../mod.ts";
import { agentDeps, someTool } from "../test_helpers.ts";
import {
  doNothingEvent,
  doNothingToolName,
  type HistoryEvent,
  injectCallModel,
  noResponseTag,
  ownUtteranceTurn,
  participantUtteranceTurn,
  unaddressedToolResultCorrectionText,
} from "../src/agent.ts";
import { setThinkingLevelToolName } from "../src/utils.ts";

Deno.test(
  "runAgent - nudges model when do_nothing is emitted after tool calls without answering user message",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Create a customer service AI agent for my business.",
      }),
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      if (turnCount === 1) {
        return Promise.resolve([
          {
            type: "tool_call",
            id: "call-1",
            name: "test_tool",
            parameters: {},
            description: "Executing test tool",
            isOwn: true as const,
            timestamp: Date.now(),
          },
        ]);
      }
      if (turnCount === 2) {
        // Model returns do_nothing on turn 2 after tool execution (the production bug)
        return Promise.resolve([doNothingEvent()]);
      }
      return Promise.resolve([
        ownUtteranceTurn("Here is your created agent!"),
      ]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You are an agent builder.",
        timezoneIANA: "UTC",
      });
    })();

    const ownUtterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(
      ownUtterances.length,
      1,
      "Expected agent to send an own_utterance to the user after being nudged",
    );
    assertEquals(ownUtterances[0].text, "Here is your created agent!");
    const doNothings = history.filter((e) => e.type === "do_nothing");
    assertEquals(
      doNothings.length,
      0,
      "Intermediate retried do_nothing should not be emitted to persistent history",
    );
  },
);

Deno.test(
  "runAgent - nudges model when do_nothing is emitted without prior tool calls on unanswered user message",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "How is it going?",
      }),
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      if (turnCount === 1) {
        // Model returns only thoughts / empty text (do_nothing) on turn 1
        return Promise.resolve([doNothingEvent()]);
      }
      return Promise.resolve([
        ownUtteranceTurn("It is going great, almost done!"),
      ]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You are a helpful assistant.",
        timezoneIANA: "UTC",
      });
    })();

    const ownUtterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(
      ownUtterances.length,
      1,
      "Expected agent to send an own_utterance to the user after being nudged on turn 1",
    );
    assertEquals(ownUtterances[0].text, "It is going great, almost done!");
    const doNothings = history.filter((e) => e.type === "do_nothing");
    assertEquals(
      doNothings.length,
      0,
      "Intermediate retried do_nothing should not be emitted to persistent history",
    );
  },
);

Deno.test(
  "runAgent - respects explicit do_nothing tool call when model chooses to stay silent",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Check my email but if no emails don't answer me.",
      }),
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      if (turnCount === 1) {
        return Promise.resolve([
          {
            type: "tool_call",
            id: "call-1",
            name: "test_tool",
            parameters: {},
            description: "Checking email",
            isOwn: true as const,
            timestamp: Date.now(),
          },
        ]);
      }
      // Model explicitly calls do_nothing tool because no emails were found per user instruction
      return Promise.resolve([
        {
          type: "tool_call",
          id: "call-2",
          name: doNothingToolName,
          parameters: {
            reason: "No emails found, remaining silent per user request.",
          },
          description: "Staying silent per user instruction",
          isOwn: true as const,
          timestamp: Date.now(),
        },
      ]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt:
          "You check emails. If user asks to stay silent when no emails, call do_nothing.",
        timezoneIANA: "UTC",
      });
    })();

    const ownUtterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(
      ownUtterances.length,
      0,
      "Expected agent to remain silent when explicitly calling do_nothing tool",
    );
    assertEquals(
      turnCount,
      2,
      "Expected agent to exit on turn 2 when calling do_nothing tool explicitly",
    );
  },
);

Deno.test(
  "runAgent - respects model choosing do_nothing twice (max retries reached)",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Check my email but if no emails don't answer me.",
      }),
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      if (turnCount === 1) {
        return Promise.resolve([
          {
            type: "tool_call",
            id: "call-1",
            name: "test_tool",
            parameters: {},
            description: "Checking email",
            isOwn: true as const,
            timestamp: Date.now(),
          },
        ]);
      }
      // Model persists in choosing do_nothing even after nudge
      return Promise.resolve([doNothingEvent()]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt:
          "You check emails. If user asks to stay silent when no emails, stay silent.",
        timezoneIANA: "UTC",
      });
    })();

    const ownUtterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(
      ownUtterances.length,
      0,
      "Expected agent to remain silent after max do_nothing retries",
    );
  },
);

Deno.test(
  "runAgent - nudges model when implicit do_nothing follows a tool_result after an interim status utterance",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Find the best frame and make a sticker.",
        }),
        timestamp: now - 4000,
      },
      {
        ...ownUtteranceTurn("Searching for the right moment..."),
        timestamp: now - 3000,
      },
      {
        type: "tool_call",
        id: "call-post-interim",
        name: "test_tool",
        parameters: {},
        description: "Inspecting candidate frame",
        isOwn: true,
        timestamp: now - 2000,
      },
      {
        type: "tool_result",
        id: "res-post-interim",
        toolCallId: "call-post-interim",
        result: "Preview extracted at 00:01:00.",
        isOwn: true,
        timestamp: now - 1000,
      },
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      if (turnCount === 1) {
        return Promise.resolve([doNothingEvent()]);
      }
      return Promise.resolve([ownUtteranceTurn("Here is your sticker!")]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You are a helpful media assistant.",
        timezoneIANA: "UTC",
      });
    })();

    const ownUtterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(
      ownUtterances.length,
      2,
      "Expected agent to continue and reply after being nudged on an unaddressed tool_result",
    );
    assertEquals(ownUtterances[1].text, "Here is your sticker!");
    assertEquals(
      history.filter((e) => e.type === "do_nothing").length,
      0,
      "Retried implicit do_nothing should not be persisted",
    );
  },
);

Deno.test(
  "runAgent - nudges model when deferred tool_call started before an interim utterance completes after it",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Fetch the report.",
        }),
        timestamp: now - 4000,
      },
      {
        type: "tool_call",
        id: "call-deferred-1",
        name: "test_tool",
        parameters: {},
        description: "Fetching report",
        isOwn: true,
        timestamp: now - 3000,
      },
      {
        ...ownUtteranceTurn("Still fetching your report..."),
        timestamp: now - 2000,
      },
      {
        type: "tool_result",
        id: "res-deferred-1",
        toolCallId: "call-deferred-1",
        result: "Report ready: Q4 revenue up 20%.",
        isOwn: true,
        timestamp: now - 1000,
      },
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      if (turnCount === 1) {
        return Promise.resolve([doNothingEvent()]);
      }
      return Promise.resolve([ownUtteranceTurn("Q4 revenue is up 20%.")]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You are a helpful assistant.",
        timezoneIANA: "UTC",
      });
    })();

    const ownUtterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(ownUtterances.length, 2);
    assertEquals(ownUtterances[1].text, "Q4 revenue is up 20%.");
  },
);

Deno.test(
  "runAgent - allows silent wait when another deferred tool call is still pending",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Check two frames.",
        }),
        timestamp: now - 4000,
      },
      {
        type: "tool_call",
        id: "call-a",
        name: "test_tool",
        parameters: {},
        description: "Checking frame A",
        isOwn: true,
        timestamp: now - 3000,
      },
      {
        type: "tool_call",
        id: "call-b",
        name: "test_tool",
        parameters: {},
        description: "Checking frame B",
        isOwn: true,
        timestamp: now - 3000,
      },
      {
        ...ownUtteranceTurn("Checking both frames now..."),
        timestamp: now - 2000,
      },
      {
        type: "tool_result",
        id: "res-a",
        toolCallId: "call-a",
        result: "Frame A ready.",
        isOwn: true,
        timestamp: now - 1000,
      },
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      return Promise.resolve([doNothingEvent()]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        deferredToolNames: ["test_tool"],
        prompt: "You are a helpful assistant.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      turnCount,
      1,
      "Expected agent not to retry do_nothing while another deferred tool is still pending",
    );
  },
);

Deno.test(
  "runAgent - still respects explicit do_nothing tool call after post-utterance tool_result",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Monitor and only alert me if something fails.",
        }),
        timestamp: now - 4000,
      },
      {
        ...ownUtteranceTurn("Monitoring started."),
        timestamp: now - 3000,
      },
      {
        type: "tool_call",
        id: "call-check",
        name: "test_tool",
        parameters: {},
        description: "Checking status",
        isOwn: true,
        timestamp: now - 2000,
      },
      {
        type: "tool_result",
        id: "res-check",
        toolCallId: "call-check",
        result: "All systems healthy.",
        isOwn: true,
        timestamp: now - 1000,
      },
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      return Promise.resolve([
        {
          type: "tool_call",
          id: "call-silent",
          name: doNothingToolName,
          parameters: { reason: "All healthy, no alert needed." },
          description: "Staying silent",
          isOwn: true,
          timestamp: Date.now(),
        },
      ]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You monitor systems.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      turnCount,
      1,
      "Expected explicit do_nothing tool call to exit without nudging",
    );
    assertEquals(
      history.filter((e) => e.type === "own_utterance").length,
      1,
    );
  },
);

Deno.test(
  "runAgent - respects explicit [no response] tag after post-utterance tool_result without nudging",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text:
            "Handle issues in the background and only ping me if action is needed.",
        }),
        timestamp: now - 4000,
      },
      {
        ...ownUtteranceTurn("Handling in the background."),
        timestamp: now - 3000,
      },
      {
        type: "tool_call",
        id: "call-bg",
        name: "test_tool",
        parameters: {},
        description: "Running background task",
        isOwn: true,
        timestamp: now - 2000,
      },
      {
        type: "tool_result",
        id: "res-bg",
        toolCallId: "call-bg",
        result: "Task completed cleanly. No user action needed.",
        isOwn: true,
        timestamp: now - 1000,
      },
    ];

    let turnCount = 0;
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      turnCount++;
      return Promise.resolve([ownUtteranceTurn("[no response]")]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You handle background tasks silently unless action is needed.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      turnCount,
      1,
      "Expected explicit [no response] after post-utterance tool_result to exit on turn 1 without nudging",
    );
    assertEquals(
      history.filter((e) => e.type === "own_utterance").length,
      1,
    );
    assertEquals(
      history.filter((e) => e.type === "do_nothing").length,
      1,
    );
  },
);

Deno.test(
  "runAgent - respects explicit [no response] tag on a user message without unanswered-user-gate retries",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "alice",
        text: "Thanks, sounds good.",
      }),
    ];

    const calls = { count: 0 };
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      calls.count++;
      return Promise.resolve([ownUtteranceTurn(noResponseTag)]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt:
          `You are in a group chat. Output ${noResponseTag} when no reply is needed.`,
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      calls.count,
      1,
      "Expected explicit [no response] on a user message to exit on turn 1 without retrying",
    );
    assertEquals(
      history.filter((e) => e.type === "do_nothing").length,
      1,
    );
  },
);

Deno.test(
  "runAgent - still nudges explicit [no response] when a deferred tool is pending and the user is waiting",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Start the background export.",
        }),
        timestamp: now - 3_000,
      },
      {
        type: "tool_call",
        id: "call-deferred-1",
        name: "test_tool",
        parameters: {},
        description: "Starting export",
        isOwn: true,
        timestamp: now - 2_000,
      },
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Also, what time zone are you using?",
        }),
        timestamp: now - 1_000,
      },
    ];

    const calls = { count: 0 };
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      calls.count++;
      return Promise.resolve(
        calls.count === 1
          ? [ownUtteranceTurn(noResponseTag)]
          : [ownUtteranceTurn("I am using UTC while your export runs.")],
      );
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        deferredToolNames: ["test_tool"],
        prompt: "You run background exports.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      calls.count,
      2,
      "Expected pending deferred user-waiting turn to still nudge past [no response]",
    );
    assertEquals(
      history.filter((e) => e.type === "own_utterance").length,
      1,
    );
  },
);

Deno.test(
  "runAgent - nudges explicit [no response] after substantive tool_result when user message is still unacknowledged",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Please look up the quarterly report.",
        }),
        timestamp: now - 3_000,
      },
      {
        type: "tool_call",
        id: "call-report",
        name: "test_tool",
        parameters: {},
        description: "Looking up report",
        isOwn: true,
        timestamp: now - 2_000,
      },
      {
        type: "tool_result",
        id: "res-report",
        toolCallId: "call-report",
        result: "Quarterly report: 42 rows found.",
        isOwn: true,
        timestamp: now - 1_000,
      },
    ];

    const calls = { count: 0, sawToolCorrection: false };
    const fakeCallModel = (
      seenHistory: HistoryEvent[],
    ): Promise<HistoryEvent[]> => {
      calls.count++;
      if (calls.count === 1) {
        return Promise.resolve([ownUtteranceTurn(noResponseTag)]);
      }
      calls.sawToolCorrection = seenHistory.some(
        (e) =>
          e.type === "own_thought" &&
          e.text === unaddressedToolResultCorrectionText,
      );
      return Promise.resolve([
        ownUtteranceTurn("I found 42 rows in the quarterly report."),
      ]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You help users look up reports.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      calls.count,
      2,
      "Expected [no response] after substantive tool_result with unacknowledged user to trigger retry",
    );
    assertEquals(calls.sawToolCorrection, true);
    assertEquals(
      history.filter((e) => e.type === "own_utterance").length,
      1,
    );
  },
);

Deno.test(
  "runAgent - nudges explicit [no response] after set_thinking_level following substantive tool_result when user is unacknowledged",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Check the latest latency metrics.",
        }),
        timestamp: now - 3_000,
      },
      {
        type: "tool_call",
        id: "call-metrics",
        name: "test_tool",
        parameters: {},
        description: "Checking metrics",
        isOwn: true,
        timestamp: now - 2_000,
      },
      {
        type: "tool_result",
        id: "res-metrics",
        toolCallId: "call-metrics",
        result: "Latency p95: 12ms.",
        isOwn: true,
        timestamp: now - 1_000,
      },
    ];

    const calls = { count: 0, sawToolCorrection: false };
    const fakeCallModel = (
      seenHistory: HistoryEvent[],
    ): Promise<HistoryEvent[]> => {
      calls.count++;
      if (calls.count === 1) {
        return Promise.resolve([
          {
            type: "tool_call",
            id: "call-think",
            name: setThinkingLevelToolName,
            parameters: { level: "high" },
            description: "Adjusting thinking level",
            isOwn: true,
            timestamp: Date.now(),
          },
        ]);
      }
      if (calls.count === 2) {
        return Promise.resolve([ownUtteranceTurn(noResponseTag)]);
      }
      calls.sawToolCorrection = seenHistory.some(
        (e) =>
          e.type === "own_thought" &&
          e.text === unaddressedToolResultCorrectionText,
      );
      return Promise.resolve([
        ownUtteranceTurn("The latest p95 latency is 12ms."),
      ]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You report system metrics.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      calls.count,
      3,
      "Expected [no response] after set_thinking_level + substantive tool_result to trigger retry",
    );
    assertEquals(calls.sawToolCorrection, true);
    assertEquals(
      history.filter((e) => e.type === "own_utterance").length,
      1,
    );
  },
);

Deno.test(
  "runAgent - respects explicit [no response] after substantive tool_result when user was already acknowledged by an acknowledgesUser tool",
  async () => {
    const now = Date.now();
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text: "Deliver the summary and record the audit log.",
        }),
        timestamp: now - 5_000,
      },
      {
        type: "tool_call",
        id: "call-deliver",
        name: "deliver_tool",
        parameters: {},
        description: "Delivering summary",
        isOwn: true,
        timestamp: now - 4_000,
      },
      {
        type: "tool_result",
        id: "res-deliver",
        toolCallId: "call-deliver",
        result: "Summary delivered.",
        acknowledgesUser: true,
        isOwn: true,
        timestamp: now - 3_000,
      },
      {
        type: "tool_call",
        id: "call-audit",
        name: "test_tool",
        parameters: {},
        description: "Recording audit log",
        isOwn: true,
        timestamp: now - 2_000,
      },
      {
        type: "tool_result",
        id: "res-audit",
        toolCallId: "call-audit",
        result: "Audit log recorded.",
        isOwn: true,
        timestamp: now - 1_000,
      },
    ];

    const calls = { count: 0 };
    const fakeCallModel = (): Promise<HistoryEvent[]> => {
      calls.count++;
      return Promise.resolve([ownUtteranceTurn(noResponseTag)]);
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [someTool],
        prompt: "You deliver summaries and log audits.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(
      calls.count,
      1,
      "Expected [no response] to exit silently when user was already acknowledged by an acknowledgesUser tool",
    );
    assertEquals(
      history.filter((e) => e.type === "do_nothing").length,
      1,
    );
  },
);
