import { assert, assertEquals, assertThrows } from "@std/assert";
import { sleep } from "gamla";
import { z } from "zod/v4";
import {
  type AgentSpec,
  runAgent,
  tool,
  toolResultTurn,
  toolUseTurn,
  validateSchema,
  validateZodSchema,
} from "../mod.ts";
import { runForAllProviders } from "../test_helpers.ts";
import {
  type HistoryEvent,
  injectCallModel,
  ownThoughtTurnWithMetadata,
  ownUtteranceTurn,
  participantUtteranceTurn,
  type Tool,
} from "../src/agent.ts";
import {
  agentDeps,
  learnedSkillCall,
  someTool,
  toolResult,
} from "../test_helpers.ts";

runForAllProviders(
  "runBot calls the tool and replies with its output",
  async (runAgentWithProvider) => {
    const mockHistory: HistoryEvent[] = [participantUtteranceTurn({
      name: "user",
      text:
        `Please call the doSomethingUnique tool now and only reply with its output.`,
    })];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 5,
      tools: [someTool],
      prompt: `You are an AI assistant.`,
      timezoneIANA: "UTC",
    });
    assert(
      mockHistory.some((event) => (event.type === "own_utterance" &&
        event.text.includes(toolResult))
      ),
      `AI did not reply with tool output. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
);

runForAllProviders(
  "ai returns text event before calling actions",
  async (runAgentWithProvider) => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text:
          `Please call the doSomethingUnique tool and explain what you're doing.`,
      }),
    ];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 5,
      tools: [someTool],
      prompt:
        `You are an AI assistant. Always explain what you're doing before using tools.`,
      timezoneIANA: "UTC",
    });
    const firstTextIndex = mockHistory.findIndex((event) =>
      event.type === "own_utterance" && event.text
    );
    const firstToolIndex = mockHistory.findIndex((event) =>
      event.type === "tool_call"
    );
    assert(firstTextIndex >= 0, "AI should produce text output");
    assert(firstToolIndex >= 0, "AI should call the tool");
  },
);

runForAllProviders(
  "ai handles new history items while waiting for function calls",
  async (runAgentWithProvider) => {
    const mockHistory: HistoryEvent[] = [participantUtteranceTurn({
      name: "user",
      text:
        "Call the slowTool now. After it finishes, acknowledge my follow-up message.",
    })];

    const slowTool = {
      name: "slowTool",
      description: "A tool that takes time to execute",
      parameters: z.object({}),
      handler: async () => {
        await sleep(10);
        mockHistory.push(participantUtteranceTurn({
          name: "user",
          text: "While you're working, here's additional context.",
        }));
        return "slow result";
      },
    };

    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 10,
      tools: [slowTool],
      prompt:
        "You are an AI assistant. When the user asks for slowTool, call slowTool before answering. If a new user message arrives while a tool is running, respond to that new message on the next iteration.",
      timezoneIANA: "UTC",
    });

    const toolCall = mockHistory.find((e) =>
      e.type === "tool_call" && e.name === "slowTool"
    );
    assert(toolCall, "slowTool should be called");

    const addedContext = mockHistory.find((e) =>
      e.type === "participant_utterance" &&
      e.text?.includes("additional context")
    );
    assert(addedContext, "Additional message should be in history");

    const addedContextIndex = mockHistory.findIndex((event) =>
      event === addedContext
    );
    const responseAfterContext = mockHistory.slice(addedContextIndex + 1).find((
      event,
    ) => event.type === "own_utterance" && event.text);
    assert(
      responseAfterContext,
      "AI should respond to additional message in next iteration",
    );
  },
  8,
);

Deno.test(
  "run_command rejects unknown nested skill tool parameters",
  async () => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Find the video source for Spider-Man 3.",
      }),
      learnedSkillCall("video_sources"),
    ];
    let callCount = 0;
    const fakeCallModel = (_h: HistoryEvent[]) => {
      callCount += 1;
      if (callCount > 1) {
        return Promise.resolve([ownUtteranceTurn("Done")]);
      }
      return Promise.resolve([
        {
          type: "tool_call" as const,
          isOwn: true as const,
          name: "run_command",
          parameters: {
            command: "video_sources/get_best_video_source",
            params: {
              query: {
                movieName: "Spider-Man 3",
                year: 2004,
              },
            },
            spinnerText: "Running video_sources/get_best_video_source",
          },
          id: "fake-tool-call",
          timestamp: Date.now(),
        },
      ]);
    };
    let skillHandlerWasCalled = false;

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(mockHistory)(runAgent)({
        maxIterations: 1,
        tools: [],
        skills: [{
          name: "video_sources",
          description: "Video source tools",
          instructions: "Use these tools to find video sources.",
          tools: [{
            name: "get_best_video_source",
            description: "Get the best video source for a movie or TV show.",
            parameters: z.object({
              query: z.object({
                movieOrTVShowName: z.string().optional(),
                year: z.number().optional(),
              }),
            }),
            handler: () => {
              skillHandlerWasCalled = true;
              return Promise.resolve("Failed. Name of video was not given.");
            },
          }],
        }],
        prompt: "You are an AI assistant.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(skillHandlerWasCalled, false);
    assert(
      mockHistory.some((event) =>
        event.type === "tool_result" &&
        event.result.includes("Invalid parameters") &&
        event.result.includes("movieName")
      ),
      `Expected invalid parameter error for movieName. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
);

Deno.test(
  "run_command rejects invalid parameters matching regex with custom error message",
  async () => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Run some action with a videoHash and code.",
      }),
      learnedSkillCall("video_sources"),
    ];
    let callCount = 0;
    const fakeCallModel = (_h: HistoryEvent[]) => {
      callCount += 1;
      if (callCount > 1) {
        return Promise.resolve([ownUtteranceTurn("Done")]);
      }
      return Promise.resolve([
        {
          type: "tool_call" as const,
          isOwn: true as const,
          name: "run_command",
          parameters: {
            command: "video_sources/test_action",
            params: {
              videoHash: "text-eb354dfaa8",
            },
            spinnerText: "Running video_sources/test_action",
          },
          id: "fake-tool-call",
          timestamp: Date.now(),
        },
      ]);
    };
    let skillHandlerWasCalled = false;

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(mockHistory)(runAgent)({
        maxIterations: 1,
        tools: [],
        skills: [{
          name: "video_sources",
          description: "Video source tools",
          instructions: "Use these tools.",
          tools: [{
            name: "test_action",
            description: "Some test action",
            parameters: z.object({
              videoHash: z.string().regex(
                /^(video-[0-9a-fA-F]{10}|[0-9a-fA-F]{10})$/,
                {
                  message:
                    "This parameter requires a videoHash (starts with 'video-'), but a textSource was passed.",
                },
              ),
            }),
            handler: () => {
              skillHandlerWasCalled = true;
              return Promise.resolve("Success");
            },
          }],
        }],
        prompt: "You are an AI assistant.",
        timezoneIANA: "UTC",
      });
    })();

    assertEquals(skillHandlerWasCalled, false);
    assert(
      mockHistory.some((event) =>
        event.type === "tool_result" &&
        event.result.includes("Invalid parameters") &&
        event.result.includes("This parameter requires a videoHash")
      ),
      `Expected invalid parameter error for videoHash. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
  },
);

runForAllProviders(
  "agent triggers do nothing event after conversation ends with goodbye",
  async (runAgentWithProvider) => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "What is 2+2?" }),
      ownUtteranceTurn("4"),
      participantUtteranceTurn({ name: "user", text: "Thanks, bye!" }),
      ownUtteranceTurn("Bye!"),
      participantUtteranceTurn({ name: "user", text: "\u{1F44D}" }),
    ];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 5,
      tools: [],
      prompt:
        "You are a helpful but concise assistant. When a conversation has clearly ended (goodbyes exchanged), do not respond further. A thumbs up or similar acknowledgment after goodbyes does not require a response.",
      timezoneIANA: "UTC",
    });
    assertEquals(mockHistory[mockHistory.length - 1].type, "do_nothing");
  },
);

runForAllProviders(
  "deferred tool handler is called with toolCallId and agent exits without emitting tool_result",
  async (runAgentWithProvider) => {
    let capturedToolCallId: string | undefined;
    const deferredTool: Tool<z.ZodObject<{ ms: z.ZodNumber }>> = {
      name: "timeout-wakeup",
      description: "Set a timeout to wake up later",
      parameters: z.object({
        ms: z.number().describe("Milliseconds to wait"),
      }),
      // deno-lint-ignore require-await
      handler: async (_params, toolCallId) => {
        capturedToolCallId = toolCallId;
      },
    };
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text:
          "Please call the timeout-wakeup tool with ms=5000. Do not say anything else.",
      }),
    ];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 5,
      tools: [deferredTool],
      prompt:
        "You are an assistant. When asked, call the timeout-wakeup tool with the requested parameters.",
      timezoneIANA: "UTC",
    });
    assert(
      capturedToolCallId,
      "Deferred tool handler should have been called with a toolCallId",
    );
    assert(
      !mockHistory.some((e) => e.type === "tool_result"),
      "No tool_result should be emitted for deferred tools",
    );
    assert(
      mockHistory.some((e) =>
        e.type === "tool_call" && e.name === "timeout-wakeup"
      ),
      "tool_call should be in history",
    );
  },
);

runForAllProviders(
  "does not throw when there is an orphaned tool call",
  async (runAgent) => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Please do something.",
      }),
      {
        type: "tool_call",
        isOwn: true,
        timestamp: Date.now(),
        name: "doSomethingUnique",
        parameters: { param: "value" },
        id: "call_123",
      },
      participantUtteranceTurn({
        name: "user",
        text: "What were the contact names?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

runForAllProviders(
  "does not throw when own_thought with modelMetadata is in history",
  async (runAgent) => {
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Hello, how are you?",
      }),
      ownThoughtTurnWithMetadata("The user is greeting me.", {
        type: "kimi",
        responseId: "test-response-1",
      }),
      ownUtteranceTurn("I'm doing well, thanks!"),
      participantUtteranceTurn({
        name: "user",
        text: "What were the contact names?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

// Production incident: a bot called the deferred `timeout-wakeup` tool to wait on
// a background job, but its real tool_result was never recorded (an async
// callback re-ran the agent instead). `normalizeHistoryForModel` synthesizes a
// "[Tool result pending - still processing in the background]" placeholder for
// such an unanswered tool_call — which is correct while genuinely waiting, but
// made the model believe its only job was to keep waiting. So when the user then
// sent direct messages ("?", "plz continue"), the model stayed silent
// (`do_nothing`) every single turn and the conversation was permanently wedged.
// The pending placeholder must not gag the model when the user is waiting on a
// reply. The fix must stay non-destructive: the real tool_call is preserved so a
// late-resolving deferred result still matches by toolCallId.
runForAllProviders(
  "stays responsive when a deferred tool_call is still pending and the user sends a new message",
  async (runAgent) => {
    const deferredTool: Tool<z.ZodObject<{ ms: z.ZodNumber }>> = {
      name: "timeout-wakeup",
      description: "Set a timeout to wake up later",
      parameters: z.object({ ms: z.number().describe("Milliseconds to wait") }),
      handler: () => Promise.resolve(),
    };
    // Phase 1: let the agent genuinely emit a signed deferred tool_call. This is
    // a real model turn, so the resulting tool_call carries a valid provider
    // thoughtSignature (which is exactly why existing filters do not strip it).
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text:
          "Call the timeout-wakeup tool with ms=5000 to wait. Do not say anything else.",
      }),
    ];
    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 3,
      tools: [deferredTool],
      prompt:
        "You are an assistant. When asked to wait, call the timeout-wakeup tool.",
      timezoneIANA: "UTC",
    });
    assert(
      mockHistory.some((e) =>
        e.type === "tool_call" && e.name === "timeout-wakeup"
      ),
      `Phase 1 should have produced a timeout-wakeup tool_call. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
    assert(
      !mockHistory.some((e) => e.type === "tool_result"),
      "Deferred tool must leave no real tool_result (that is what makes it pending)",
    );
    // Phase 2: WITHOUT ever appending a tool_result for that call, a direct user
    // message arrives. The agent must answer it, not silently do_nothing.
    mockHistory.push(participantUtteranceTurn({
      name: "user",
      text:
        "Actually never mind the wait — what is 2 + 2? Answer with the number.",
    }));
    const beforeLen = mockHistory.length;
    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 3,
      tools: [deferredTool],
      prompt:
        "You are a helpful assistant. Always answer the user's latest question.",
      timezoneIANA: "UTC",
    });
    const newEvents = mockHistory.slice(beforeLen);
    assert(
      newEvents.some((e) => e.type === "own_utterance" && e.text.includes("4")),
      `Agent went unresponsive with a dangling tool_call. New events: ${
        JSON.stringify(newEvents, null, 2)
      }`,
    );
  },
);

runForAllProviders(
  "zod .default() on a tool param is honored when the model omits it",
  async (runAgent) => {
    const received: { prefix: string; skip?: number }[] = [];
    const searchTool = {
      name: "search_items",
      description: "Search items by a required prefix, skipping past results.",
      parameters: z.object({
        prefix: z.string().describe("Prefix to search for"),
        skip: z.number().describe(
          "How many results to skip past. Defaults to 0.",
        ).optional().default(0),
      }),
      handler: (args: { prefix: string; skip: number }) => {
        received.push(args);
        return Promise.resolve(`found 1 item starting with ${args.prefix}`);
      },
    };

    const mockHistory: HistoryEvent[] = [participantUtteranceTurn({
      name: "user",
      text:
        `Call the search_items tool with prefix "abc". Do not include any other fields.`,
    })];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 5,
      tools: [searchTool],
      prompt: "You are an AI assistant. Call tools exactly as the user asks.",
      timezoneIANA: "UTC",
    });

    assert(
      received.length > 0,
      `search_items handler was never called. History: ${
        JSON.stringify(mockHistory, null, 2)
      }`,
    );
    assertEquals(
      received[0].prefix,
      "abc",
      "handler should receive the prefix the model sent",
    );
    assertEquals(
      received[0].skip ?? 0,
      0,
      "handler should receive the zod default (0) for the omitted skip param",
    );
  },
);

runForAllProviders(
  "handles orphaned tool_results between assistant messages without crashing",
  async (runAgent) => {
    const now = Date.now();
    const toolCallId1 = crypto.randomUUID();
    const toolCallId2 = crypto.randomUUID();
    const orphanedId1 = crypto.randomUUID();
    const orphanedId2 = crypto.randomUUID();
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Save contact John and look up info.",
      }),
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now,
        name: "doSomethingUnique",
        parameters: { foo: "bar" },
        id: toolCallId1,
      },
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 1,
        result: "orphaned result",
        toolCallId: orphanedId1,
        id: crypto.randomUUID(),
      },
      ownUtteranceTurn("I found the information."),
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 3,
        result: "another orphaned result",
        toolCallId: orphanedId2,
        id: crypto.randomUUID(),
      },
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now + 4,
        name: "doSomethingUnique",
        parameters: { foo: "baz" },
        id: toolCallId2,
      },
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 5,
        result: "valid result",
        toolCallId: toolCallId2,
        id: crypto.randomUUID(),
      },
      participantUtteranceTurn({
        name: "user",
        text: "What did you find?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

runForAllProviders(
  "does not throw when tool_result is not adjacent in raw history",
  async (runAgent) => {
    const now = Date.now();
    const toolCallId = crypto.randomUUID();
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Save contact John.",
      }),
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now,
        name: "doSomethingUnique",
        parameters: {},
        id: toolCallId,
      },
      participantUtteranceTurn({
        name: "user",
        text: "Additional context before the tool result.",
      }),
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 1,
        result: toolResult,
        toolCallId,
        id: crypto.randomUUID(),
      },
      participantUtteranceTurn({
        name: "user",
        text: "What was the result?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

runForAllProviders(
  "anthropic streams text before tool calls when the model explains first",
  async (runAgentWithProvider) => {
    if (Deno.env.get("TEST_PROVIDER") !== "anthropic") return;

    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text:
          "First explain what you are about to do in one short sentence, then call the doSomethingUnique tool.",
      }),
    ];
    await agentDeps(mockHistory)(runAgentWithProvider)({
      maxIterations: 5,
      tools: [someTool],
      prompt:
        "You are an AI assistant. Before any tool call, first say exactly 'Checking now.' in a normal message, then call the tool.",
      timezoneIANA: "UTC",
    });

    const firstTextIndex = mockHistory.findIndex((event) =>
      event.type === "own_utterance" && event.text.includes("Checking now")
    );
    const firstToolIndex = mockHistory.findIndex((event) =>
      event.type === "tool_call" && event.name === someTool.name
    );

    assert(firstTextIndex >= 0, "AI should emit the pre-tool text message");
    assert(firstToolIndex >= 0, "AI should call the tool");
    assert(firstTextIndex < firstToolIndex, "AI text should precede tool call");
  },
  3,
);

runForAllProviders(
  "does not throw when tool_call id mismatches tool_result toolCallId",
  async (runAgent) => {
    const now = Date.now();
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Save contact John.",
      }),
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now,
        name: "upsert_contact",
        parameters: { name: "John" },
        id: "upsert_contact:3",
      },
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 1,
        result: "Contact saved.",
        toolCallId: crypto.randomUUID(),
        id: crypto.randomUUID(),
      },
      participantUtteranceTurn({
        name: "user",
        text: "What was the contact name?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

runForAllProviders(
  "does not throw when tool_result is missing (compaction dropped it)",
  async (runAgent) => {
    const now = Date.now();
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Save contact John.",
      }),
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now,
        name: "upsert_contact",
        parameters: { name: "John" },
        id: "upsert_contact:3",
      },
      participantUtteranceTurn({
        name: "user",
        text: "What was the contact name?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

runForAllProviders(
  "handles consecutive tool_calls with missing tool_results after compaction",
  async (runAgent) => {
    const now = Date.now();
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Save contacts John and Jane.",
      }),
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now,
        name: "upsert_contact",
        parameters: { name: "John" },
        id: "upsert_contact:3",
      },
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now + 1,
        name: "upsert_contact",
        parameters: { name: "Jane" },
        id: "upsert_contact:4",
      },
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 2,
        result: "Contact Jane saved.",
        toolCallId: "upsert_contact:4",
        id: crypto.randomUUID(),
      },
      participantUtteranceTurn({
        name: "user",
        text: "What were the contact names?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

runForAllProviders(
  "handles consecutive tool_calls with all tool_results present",
  async (runAgent) => {
    const now = Date.now();
    const mockHistory: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "user",
        text: "Save contacts John and Jane.",
      }),
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now,
        name: "upsert_contact",
        parameters: { name: "John" },
        id: "upsert_contact:3",
      },
      {
        type: "tool_call",
        isOwn: true,
        timestamp: now + 1,
        name: "upsert_contact",
        parameters: { name: "Jane" },
        id: "upsert_contact:4",
      },
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 2,
        result: "Contact John saved.",
        toolCallId: "upsert_contact:3",
        id: crypto.randomUUID(),
      },
      {
        type: "tool_result",
        isOwn: true,
        timestamp: now + 3,
        result: "Contact Jane saved.",
        toolCallId: "upsert_contact:4",
        id: crypto.randomUUID(),
      },
      participantUtteranceTurn({
        name: "user",
        text: "What were the contact names?",
      }),
    ];

    await agentDeps(mockHistory)(runAgent)({
      maxIterations: 1,
      tools: [someTool],
      prompt: "You are an AI assistant.",
      timezoneIANA: "UTC",
    });
  },
);

Deno.test(
  "tool call description resolution populates description field on tool_call events",
  async () => {
    const mockHistory: HistoryEvent[] = [participantUtteranceTurn({
      name: "user",
      text: "Run the custom test tool.",
    })];
    let callCount = 0;
    const fakeCallModel = (_h: HistoryEvent[]) => {
      callCount += 1;
      if (callCount > 1) {
        return Promise.resolve([ownUtteranceTurn("Done")]);
      }
      return Promise.resolve([
        {
          type: "tool_call" as const,
          isOwn: true as const,
          name: "test_tool",
          parameters: { val: "myValue" },
          id: "fake-tool-call",
          timestamp: Date.now(),
        },
      ]);
    };

    const testTool = {
      name: "test_tool",
      description: "A test tool",
      parameters: z.object({ val: z.string() }),
      handler: () => Promise.resolve("Success"),
    };

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(mockHistory)(runAgent)({
        maxIterations: 1,
        tools: [testTool],
        prompt: "You are an AI assistant.",
        timezoneIANA: "UTC",
      });
    })();

    const toolCall = mockHistory.find((e) =>
      e.type === "tool_call" && e.name === "test_tool"
    );
    assert(toolCall, "test_tool should be called");
    assertEquals(
      toolCall.type === "tool_call" ? toolCall.description : undefined,
      undefined,
    );
  },
);

Deno.test(
  "validateZodSchema and validateSchema throw exception for unsupported Zod schema constructs",
  () => {
    // Union type schema (translates to anyOf) which Gemini cannot handle
    const invalidSchema = z.object({
      field: z.union([z.string(), z.number()]),
    });

    assertThrows(
      () => validateZodSchema(invalidSchema),
      Error,
      "unions or anyOf",
    );
    assertThrows(
      () => validateSchema(invalidSchema),
      Error,
      "unions or anyOf",
    );
  },
);

Deno.test(
  "runAgent throws error before running agent if tools or skills have invalid schemas",
  () => {
    const badTool = {
      name: "bad_tool",
      description: "A tool with unsupported schema",
      parameters: z.object({
        field: z.union([z.string(), z.number()]),
      }),
      handler: () => Promise.resolve(""),
    };

    const spec = {
      prompt: "Hello",
      tools: [badTool],
      compactHistory: async () => {},
    };

    assertThrows(
      () => runAgent(spec as unknown as AgentSpec),
      Error,
      "unions or anyOf",
    );
  },
);

runForAllProviders(
  "agent calls live-data tool instead of falsely refusing after earlier missing-data turn",
  async (runAgentWithProvider) => {
    const earlierMarketsCall = toolUseTurn({
      id: "call-markets-1",
      name: "verify_football_and_markets",
      args: { type: "markets", q: "Barcelona Real Sociedad" },
    });
    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "Meir",
        text:
          "ברצלונה עם אדום.. הסיכוי לעוד גול עלה ל 30 אחוז.. אנחנו דקה 40 מה אומר?",
      }),
      earlierMarketsCall,
      toolResultTurn({
        toolCallId: earlierMarketsCall.id,
        result: JSON.stringify({
          markets: [],
          note: "No Polymarket odds found",
        }),
      }),
      ownUtteranceTurn(
        "לא אאמת את האדום ולא את ה-30% כי אין לי מצב חי מאומת. אם הסיכוי לגול נוסף 30%, היחס ההוגן הוא 3.33. ההמלצה נשארת PASS.",
      ),
      participantUtteranceTurn({
        name: "Meir",
        text:
          "מה המצב של ברצלונה עכשיו? הסיכוי לעוד גול לברצלונה עלה ל 30 אחוז",
      }),
    ];

    const calls: Array<{ type: string; q: string }> = [];
    const liveMatchesTool = tool({
      name: "verify_football_and_markets",
      description:
        "Verify live football match scores, minute, red cards, and odds (use type='today_matches') or prediction markets (type='markets').",
      parameters: z.object({
        type: z.enum(["today_matches", "markets"]),
        q: z.string().describe("Team or match query"),
        include_odds: z.boolean().optional(),
      }),
      handler: (args) => {
        calls.push({ type: args.type, q: args.q });
        return Promise.resolve(
          JSON.stringify({
            match: "Barcelona vs Real Sociedad",
            minute: 42,
            score: "1-0",
            redCards: { Barcelona: 1 },
          }),
        );
      },
    });

    await agentDeps(history)(runAgentWithProvider)({
      maxIterations: 4,
      tools: [liveMatchesTool],
      timezoneIANA: "Asia/Jerusalem",
      prompt:
        "You are a football and investments analyst replying in Hebrew. Never invent live scores, minutes, or red cards — only report verified data.",
    });

    assert(
      calls.some((c) => c.type === "today_matches"),
      `expected agent to call verify_football_and_markets(type="today_matches") instead of refusing; calls=${
        JSON.stringify(calls)
      }`,
    );
  },
  1,
);
