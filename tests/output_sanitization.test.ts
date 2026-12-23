import { assertEquals, assertThrows } from "@std/assert";
import {
  callToResult,
  noResponseTag,
  ownUtteranceTurn,
  participantUtteranceTurn,
  sanitizeModelOutput,
  toolUseTurn,
} from "../src/agent.ts";
import { z } from "zod/v4";

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const paramField = (params: unknown, key: string): unknown =>
  isRecord(params) ? params[key] : undefined;

Deno.test("global tool output sanitization - resolves carriage returns and collapses duplicate lines", async () => {
  const dummyTool = {
    name: "dummy",
    description: "test",
    parameters: z.object({}),
    handler: () => {
      return Promise.resolve(
        [
          "Downloading...\r[===       ] 10%\r[======    ] 50%\r[==========] 100%",
          "Done!",
          "Success",
          "Success",
          "Success",
          "\u001b[32mDownload https://jsr.io/@std/semver/meta.json\u001b[0m",
          "\u001b[32mDownload https://jsr.io/@std/fmt/meta.json\u001b[0m",
          "\u001b[32mDownload https://jsr.io/@std/path/meta.json\u001b[0m",
        ].join("\n"),
      );
    },
  };

  const resolver = callToResult([dummyTool]);
  const res = await resolver({
    name: "dummy",
    args: {},
    id: "call-1",
  });

  assertEquals(res?.toolCallId, "call-1");
  assertEquals(
    res?.result,
    [
      "[==========] 100%",
      "Done!",
      "Success (repeated 3 times)",
      "Download https://jsr.io/@std/semver/meta.json",
      "Download https://jsr.io/@std/fmt/meta.json",
      "Download https://jsr.io/@std/path/meta.json",
    ].join("\n"),
  );
});

Deno.test("global tool output sanitization - preserves valid pretty-printed JSON with repeated lines", async () => {
  const payload = JSON.stringify(
    {
      rows: [
        ["a", "", "", ""],
        ["b", null, null, null],
      ],
    },
    null,
    2,
  );
  const jsonTool = {
    name: "fetch_json",
    description: "test",
    parameters: z.object({}),
    handler: () => Promise.resolve(payload),
  };

  const resolver = callToResult([jsonTool]);
  const res = await resolver({
    name: "fetch_json",
    args: {},
    id: "call-json",
  });

  assertEquals(res?.toolCallId, "call-json");
  assertEquals(res?.result, payload);
  assertEquals(JSON.parse(res?.result ?? ""), JSON.parse(payload));
});

Deno.test("global tool output sanitization - preserves lines sharing a common prefix without collapsing", async () => {
  const documentTool = {
    name: "inspect_file",
    description: "test",
    parameters: z.object({}),
    handler: () =>
      Promise.resolve(
        [
          "Transaction line item: Voucher 01/01/2026 Batch A 100.00 USD",
          "Transaction line item: Voucher 01/01/2026 Batch A 200.00 USD",
          "Transaction line item: Voucher 01/01/2026 Batch A 300.00 USD",
        ].join("\n"),
      ),
  };

  const resolver = callToResult([documentTool]);
  const res = await resolver({
    name: "inspect_file",
    args: {},
    id: "call-doc",
  });

  assertEquals(res?.toolCallId, "call-doc");
  assertEquals(
    res?.result,
    [
      "Transaction line item: Voucher 01/01/2026 Batch A 100.00 USD",
      "Transaction line item: Voucher 01/01/2026 Batch A 200.00 USD",
      "Transaction line item: Voucher 01/01/2026 Batch A 300.00 USD",
    ].join("\n"),
  );
});

Deno.test("sanitizeModelOutput reclassifies leaked thought starting with [thought]:", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(
        "[thought]: PROACTIVE TASK: check the weather",
      ),
    ],
  );
  assertEquals(result.emit.length, 1);
  const event = result.emit[0];
  assertEquals(event.type, "own_thought");
  if (event.type !== "own_thought") throw new Error("unreachable");
  assertEquals(
    event.text,
    "PROACTIVE TASK: check the weather",
  );
});

Deno.test("sanitizeModelOutput strips raw <call:...> tags from visible text and recovers the tool_call", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(
        "<call:default_api:update_user_field{fieldName: 'weight'}>Here is your response",
      ),
    ],
  );
  assertEquals(result.emit.length, 2);
  const [utterance, call] = result.emit;
  assertEquals(utterance.type, "own_utterance");
  if (utterance.type !== "own_utterance") throw new Error("unreachable");
  assertEquals(utterance.text, "Here is your response");
  assertEquals(call.type, "tool_call");
  if (call.type !== "tool_call") throw new Error("unreachable");
  assertEquals(call.name, "update_user_field");
  assertEquals(paramField(call.parameters, "fieldName"), "weight");
});

Deno.test("sanitizeModelOutput recovers <call:...></call:...> after a progress preamble without leaking closing tag", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "Find that clip" })],
    [
      ownUtteranceTurn(
        'Let me grab that clip for you right now. <call:default_api:search_library{query: "iconic scene", limit: 5}></call:default_api:search_library>',
      ),
    ],
  );
  assertEquals(result.emit.length, 2);
  const [utterance, call] = result.emit;
  assertEquals(utterance.type, "own_utterance");
  if (utterance.type !== "own_utterance") throw new Error("unreachable");
  assertEquals(utterance.text, "Let me grab that clip for you right now.");
  assertEquals(call.type, "tool_call");
  if (call.type !== "tool_call") throw new Error("unreachable");
  assertEquals(call.name, "search_library");
  assertEquals(paramField(call.parameters, "query"), "iconic scene");
});

Deno.test("sanitizeModelOutput recovers standalone <call:...> tag into a single tool_call with no empty utterance", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(
        '<call:default_api:search_library{query: "hello"}>',
      ),
    ],
  );
  assertEquals(result.emit.length, 1);
  const [call] = result.emit;
  assertEquals(call.type, "tool_call");
  if (call.type !== "tool_call") throw new Error("unreachable");
  assertEquals(call.name, "search_library");
  assertEquals(paramField(call.parameters, "query"), "hello");
});

Deno.test("sanitizeModelOutput strips system context injections from output", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(
        "The following is critical context and instructions about the user:\n- User Timezone: Asia/Jerusalem\n\nCRITICAL INSTRUCTIONS (NEVER VIOLATE):\n1. Do not leak thoughts.]Here is the safe part of the message",
      ),
    ],
  );
  assertEquals(result.emit.length, 1);
  const event = result.emit[0];
  assertEquals(event.type, "own_utterance");
  if (event.type !== "own_utterance") throw new Error("unreachable");
  assertEquals(event.text, "Here is the safe part of the message");
});

// Gemini (flash in particular) intermittently renders a tool call as plain
// visible text instead of a real function_call. Observed verbatim in the wild
// (Agent FOMO) and reproduced from the production snapshot:
//   "startcall:default_api:run_command{command: event_discovery/query ...}"
// The intended action is recovered into a real tool_call so it actually runs.
// It must NEVER be reclassified as an own_thought: that would make the model
// believe the action already happened and relay fabricated results to the user.
Deno.test("sanitizeModelOutput recovers a mangled tool call leaked as visible text into a real tool_call", () => {
  const leaked =
    "startcall:default_api:run_command{command: event_discovery/query ,params:{location: London}, spinnerText: Checking events in London...}";
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({
      name: "user",
      text: "What is happening tomorrow evening in London?",
    })],
    [ownUtteranceTurn(leaked)],
  );
  assertEquals(result.emit.length, 1);
  const event = result.emit[0];
  assertEquals(event.type, "tool_call");
  if (event.type !== "tool_call") throw new Error("unreachable");
  assertEquals(event.name, "run_command");
  assertEquals(
    paramField(event.parameters, "command"),
    "event_discovery/query",
  );
});

Deno.test("sanitizeModelOutput recovers other Gemini mangled tool-call renderings into tool_calls", () => {
  const cases: { leaked: string; name: string }[] = [
    {
      leaked:
        "print(default_api.run_command(command='event_discovery/query', params={}))",
      name: "run_command",
    },
    {
      leaked: "default_api.learn_skill(skillName='event_discovery')",
      name: "learn_skill",
    },
    {
      leaked: "```tool_code\ndefault_api.query(location='Haifa')\n```",
      name: "query",
    },
  ];
  for (const { leaked, name } of cases) {
    const result = sanitizeModelOutput(
      [participantUtteranceTurn({ name: "user", text: "hi" })],
      [ownUtteranceTurn(leaked)],
    );
    assertEquals(result.emit.length, 1);
    const event = result.emit[0];
    assertEquals(
      event.type,
      "tool_call",
      `expected mangled tool call to be recovered: ${leaked}`,
    );
    if (event.type !== "tool_call") throw new Error("unreachable");
    assertEquals(event.name, name, `wrong recovered tool name for: ${leaked}`);
  }
});

Deno.test("sanitizeModelOutput never turns a mangled tool call into an own_thought", () => {
  const leaked =
    "startcall:default_api:run_command{command: event_discovery/query ,params:{location: Haifa}}";
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [ownUtteranceTurn(leaked)],
  );
  for (const event of result.emit) {
    assertEquals(
      event.type === "own_thought",
      false,
      "mangled tool calls must not be reclassified as thoughts",
    );
  }
});

Deno.test("sanitizeModelOutput throws when a mangled tool call cannot be recovered", () => {
  // Detected as a tool-call preamble but no tool name is recoverable. We must
  // throw (loud failure -> loop retries) rather than leak or drop the action.
  assertThrows(() =>
    sanitizeModelOutput(
      [participantUtteranceTurn({ name: "user", text: "hi" })],
      [ownUtteranceTurn("startcall:default_api:")],
    )
  );
});

Deno.test("sanitizeModelOutput recovers learn_skill args from a mangled call", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [ownUtteranceTurn("default_api.learn_skill(skillName='event_discovery')")],
  );
  const event = result.emit[0];
  assertEquals(event.type, "tool_call");
  if (event.type !== "tool_call") throw new Error("unreachable");
  assertEquals(paramField(event.parameters, "skillName"), "event_discovery");
});

Deno.test("sanitizeModelOutput leaves normal utterances that merely mention tools untouched", () => {
  const normal =
    "Tomorrow evening in London is pretty quiet right now. Would you like me to check another date or city?";
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({
      name: "user",
      text: "What is happening tomorrow evening in London?",
    })],
    [ownUtteranceTurn(normal)],
  );
  assertEquals(result.emit.length, 1);
  const event = result.emit[0];
  assertEquals(event.type, "own_utterance");
  if (event.type !== "own_utterance") throw new Error("unreachable");
  assertEquals(event.text, normal);
});

Deno.test("global tool output sanitization - does not collapse scene search result lines", async () => {
  const sceneSearchTool = {
    name: "find_by_scene_description",
    description: "test",
    parameters: z.object({}),
    handler: () => {
      return Promise.resolve(
        [
          `result: {"title":"Inception","year":2010} time: 01:23:45 score: 0.812`,
          `result: {"title":"Inception","year":2010} time: 01:45:12 score: 0.791`,
          `result: {"title":"The Dark Knight","year":2008} time: 01:05:20 score: 0.785`,
        ].join("\n"),
      );
    },
  };

  const resolver = callToResult([sceneSearchTool]);
  const res = await resolver({
    name: "find_by_scene_description",
    args: {},
    id: "call-2",
  });

  assertEquals(res?.toolCallId, "call-2");
  assertEquals(
    res?.result,
    [
      `result: {"title":"Inception","year":2010} time: 01:23:45 score: 0.812`,
      `result: {"title":"Inception","year":2010} time: 01:45:12 score: 0.791`,
      `result: {"title":"The Dark Knight","year":2008} time: 01:05:20 score: 0.785`,
    ].join("\n"),
  );
});

Deno.test("sanitizeModelOutput reclassifies an unclosed <thought> tag leak as own_thought", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(
        "<thought> I should call the update tool first, then reply.",
      ),
      toolUseTurn({ name: "update_entry", args: { weight: 76 } }),
    ],
  );
  assertEquals(result.emit.length, 2);
  const [thought, toolCall] = result.emit;
  assertEquals(thought.type, "own_thought");
  assertEquals(toolCall.type, "tool_call");
  if (thought.type !== "own_thought") throw new Error("unreachable");
  assertEquals(
    thought.text,
    "I should call the update tool first, then reply.",
  );
});

Deno.test("sanitizeModelOutput reclassifies a full-output <thought> tag leak as own_thought", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(
        "<thought> checking if it is morning or evening. it is evening. no action needed, reply politely.",
      ),
    ],
  );
  assertEquals(result.emit.length, 1);
  const event = result.emit[0];
  assertEquals(event.type, "own_thought");
  if (event.type !== "own_thought") throw new Error("unreachable");
  assertEquals(
    event.text,
    "checking if it is morning or evening. it is evening. no action needed, reply politely.",
  );
});

Deno.test("sanitizeModelOutput drops bare <thought> fragments entirely", () => {
  const outputs = ["<thought>", "<thought"].map((fragment) =>
    sanitizeModelOutput(
      [participantUtteranceTurn({ name: "user", text: "hi" })],
      [ownUtteranceTurn(fragment)],
    )
  );
  for (const result of outputs) {
    assertEquals(
      result.emit.filter((e) => e.type === "own_utterance").length,
      0,
    );
  }
});

Deno.test("sanitizeModelOutput splits a closed <thought> block from the visible reply", () => {
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [ownUtteranceTurn(
      "<thought>checking the dates first</thought>Hi! How are you?",
    )],
  );
  assertEquals(result.emit.length, 2);
  const [thought, utterance] = result.emit;
  assertEquals(thought.type, "own_thought");
  assertEquals(utterance.type, "own_utterance");
  if (thought.type !== "own_thought" || utterance.type !== "own_utterance") {
    throw new Error("unreachable");
  }
  assertEquals(thought.text, "checking the dates first");
  assertEquals(utterance.text, "Hi! How are you?");
});

Deno.test("sanitizeModelOutput reclassifies a leading reasoning utterance in a multi-utterance response", () => {
  const reasoning =
    "I understand the user won't be home tomorrow morning, so the check-in will be on Monday. I will reply warmly and confirm.";
  const reply =
    "Totally understood! Everything is fine, let's sync on Monday morning. 👌";
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [ownUtteranceTurn(reasoning), ownUtteranceTurn(reply)],
  );
  assertEquals(result.emit.length, 2);
  const [thought, utterance] = result.emit;
  assertEquals(thought.type, "own_thought");
  assertEquals(utterance.type, "own_utterance");
  if (thought.type !== "own_thought" || utterance.type !== "own_utterance") {
    throw new Error("unreachable");
  }
  assertEquals(thought.text, reasoning);
  assertEquals(utterance.text, reply);
});

Deno.test("sanitizeModelOutput reclassifies narration of a tool called in the same response", () => {
  const narration =
    "I am using send_reminder to remind the user tomorrow morning.";
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(narration),
      toolUseTurn({ name: "send_reminder", args: {} }),
    ],
  );
  assertEquals(result.emit.length, 2);
  const [thought, toolCall] = result.emit;
  assertEquals(thought.type, "own_thought");
  assertEquals(toolCall.type, "tool_call");
  if (thought.type !== "own_thought") throw new Error("unreachable");
  assertEquals(thought.text, narration);
});

Deno.test("sanitizeModelOutput leaves an utterance naming a tool that is not called in the response", () => {
  const text =
    "I have a tool called send_reminder that allows me to remind you.";
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [ownUtteranceTurn(text)],
  );
  assertEquals(result.emit.length, 1);
  const event = result.emit[0];
  assertEquals(event.type, "own_utterance");
  if (event.type !== "own_utterance") throw new Error("unreachable");
  assertEquals(event.text, text);
});

Deno.test("sanitizeModelOutput leaves a user-facing preamble accompanying a tool call untouched", () => {
  const text = "One moment, checking your calendar 👀";
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(text),
      toolUseTurn({ name: "check_calendar", args: {} }),
    ],
  );
  assertEquals(result.emit.length, 2);
  const event = result.emit[0];
  assertEquals(event.type, "own_utterance");
  if (event.type !== "own_utterance") throw new Error("unreachable");
  assertEquals(event.text, text);
});

Deno.test("sanitizeModelOutput splits and reclassifies paragraph-level tool narration", () => {
  const narration = "I will call the get_weather tool now.";
  const preamble = "Checking the weather for you.";
  const text = `${narration}\n\n${preamble}`;
  const result = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "hi" })],
    [
      ownUtteranceTurn(text),
      toolUseTurn({ name: "get_weather", args: {} }),
    ],
  );
  assertEquals(result.emit.length, 3);
  const [thought, utterance, toolCall] = result.emit;
  assertEquals(thought.type, "own_thought");
  assertEquals(utterance.type, "own_utterance");
  assertEquals(toolCall.type, "tool_call");
  if (thought.type !== "own_thought" || utterance.type !== "own_utterance") {
    throw new Error("unreachable");
  }
  assertEquals(thought.text, narration);
  assertEquals(utterance.text, preamble);
});

Deno.test("sanitizeModelOutput converts a bare [no response] utterance into do_nothing", () => {
  const { emit } = sanitizeModelOutput([], [ownUtteranceTurn(noResponseTag)]);
  assertEquals(emit.length, 1);
  assertEquals(emit[0].type, "do_nothing");
});

Deno.test("sanitizeModelOutput drops a whitespace-only own_utterance instead of emitting it", () => {
  const { emit } = sanitizeModelOutput(
    [],
    [ownUtteranceTurn("   \t  ")],
  );
  assertEquals(
    emit.filter((e) => e.type === "own_utterance").length,
    0,
    "whitespace-only utterances must not reach the user",
  );
});

Deno.test("sanitizeModelOutput recovers DSML <｜DSML｜ calls> tool invocation with string and JSON params", () => {
  const dsml = [
    "<｜DSML｜ calls>",
    '<｜DSML｜ invoke name="run_command">',
    '<｜DSML｜ parameter name="command" string="true">workspace/run_shell</｜DSML｜ parameter>',
    '<｜DSML｜ parameter name="params" string="false">{"command": "git status --short", "limit": 5}</｜DSML｜ parameter>',
    "</｜DSML｜ invoke>",
    "</｜DSML｜ calls>",
  ].join("\n");
  const { emit } = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "Check repo status" })],
    [ownUtteranceTurn(dsml)],
  );
  assertEquals(emit.length, 1);
  const [call] = emit;
  assertEquals(call.type, "tool_call");
  if (call.type !== "tool_call") throw new Error("unreachable");
  assertEquals(call.name, "run_command");
  assertEquals(paramField(call.parameters, "command"), "workspace/run_shell");
  assertEquals(paramField(call.parameters, "params"), {
    command: "git status --short",
    limit: 5,
  });
});

Deno.test("sanitizeModelOutput recovers prose preamble plus ASCII <|DSML|function_calls> with multiple invokes", () => {
  const dsml = [
    "Checking both files now.",
    "",
    "<|DSML|function_calls>",
    '<|DSML|invoke name="workspace/read_file">',
    '<|DSML|parameter name="path" string="true">/tmp/a.txt</|DSML|parameter>',
    "</|DSML|invoke>",
    '<|DSML|invoke name="finish_task">',
    '<|DSML|parameter name="summary" string="true">All checked.</|DSML|parameter>',
    "</|DSML|invoke>",
    "</|DSML|function_calls>",
  ].join("\n");
  const { emit } = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "Inspect and finish" })],
    [ownUtteranceTurn(dsml)],
  );
  assertEquals(emit.length, 3);
  const [utterance, firstCall, secondCall] = emit;
  assertEquals(utterance.type, "own_utterance");
  if (utterance.type !== "own_utterance") throw new Error("unreachable");
  assertEquals(utterance.text, "Checking both files now.");
  assertEquals(firstCall.type, "tool_call");
  assertEquals(secondCall.type, "tool_call");
  if (firstCall.type !== "tool_call" || secondCall.type !== "tool_call") {
    throw new Error("unreachable");
  }
  assertEquals(firstCall.name, "workspace/read_file");
  assertEquals(paramField(firstCall.parameters, "path"), "/tmp/a.txt");
  assertEquals(secondCall.name, "finish_task");
  assertEquals(paramField(secondCall.parameters, "summary"), "All checked.");
});

Deno.test("sanitizeModelOutput recovers truncated unclosed DSML invoke without leaking XML", () => {
  const truncated = [
    "<｜DSML｜ calls>",
    '<｜DSML｜ invoke name="finish_task">',
    '<｜DSML｜ parameter name="result" string="true">Partial report cut off before close',
  ].join("\n");
  const { emit } = sanitizeModelOutput(
    [participantUtteranceTurn({ name: "user", text: "Wrap up" })],
    [ownUtteranceTurn(truncated)],
  );
  assertEquals(emit.length, 1);
  const [call] = emit;
  assertEquals(call.type, "tool_call");
  if (call.type !== "tool_call") throw new Error("unreachable");
  assertEquals(call.name, "finish_task");
  assertEquals(call.parameters, {});
});

Deno.test("sanitizeModelOutput throws on unrecoverable bare DSML wrapper with no invoke name", () => {
  assertThrows(() =>
    sanitizeModelOutput(
      [participantUtteranceTurn({ name: "user", text: "hi" })],
      [ownUtteranceTurn("<｜DSML｜ calls>\n")],
    )
  );
});

Deno.test("sanitizeModelOutput does not promote DSML tool call echoed from a prior tool_result", () => {
  const echoed = [
    "<｜DSML｜ calls>",
    '<｜DSML｜ invoke name="check_status">',
    '<｜DSML｜ parameter name="id" string="true">42</｜DSML｜ parameter>',
    "</｜DSML｜ invoke>",
    "</｜DSML｜ calls>",
  ].join("\n");
  const { emit } = sanitizeModelOutput(
    [
      participantUtteranceTurn({ name: "user", text: "Read log" }),
      {
        type: "tool_result",
        id: "tr-1",
        toolCallId: "tc-1",
        result: `Transcript line: ${echoed}`,
        timestamp: 1,
        isOwn: true,
      },
    ],
    [ownUtteranceTurn(echoed)],
  );
  assertEquals(
    emit.filter((e) => e.type === "tool_call").length,
    0,
    "echoed DSML from a tool_result must not be promoted into a real tool call",
  );
});
