import { assert, assertEquals } from "@std/assert";
import { z } from "zod/v4";
import { runAgent } from "../mod.ts";
import {
  type CallModel,
  callToResult,
  commandRewrittenCorrection,
  correctionPrefix,
  createReadScratchFileTool,
  createSkillTools,
  formatSkillsPrompt,
  getSpecForTurn,
  type HistoryEvent,
  injectCallModel,
  ownUtteranceTurn,
  participantUtteranceTurn,
  qualifiedToolName,
  readScratchFileToolName,
  resolveToolDescription,
  runCommandToolName,
  tool,
  topLevelToolCorrection,
} from "../src/agent.ts";
import type { AgentSpec, Skill } from "../src/agent.ts";
import { agentDeps } from "../test_helpers.ts";

const todoWrite = tool({
  name: "todo_write",
  description: "write todos",
  parameters: z.object({ todos: z.array(z.string()) }),
  handler: ({ todos }) => Promise.resolve(`wrote ${todos.length} todos`),
});

const sharedDelete = tool({
  name: "delete",
  description: "delete something",
  parameters: z.object({ id: z.string() }),
  handler: ({ id }) => Promise.resolve(`deleted ${id}`),
});

const todoSkill: Skill = {
  name: "todo",
  description: "todo skill",
  instructions: "x",
  tools: [todoWrite],
};

const fileSkill: Skill = {
  name: "file",
  description: "file skill",
  instructions: "x",
  tools: [sharedDelete],
};

const dbSkill: Skill = {
  name: "db",
  description: "db skill",
  instructions: "x",
  tools: [sharedDelete],
};

const canonicalCommand = qualifiedToolName(todoSkill.name, todoWrite.name);
const misroutedCommand = `file/${todoWrite.name}`;

Deno.test("bare unambiguous skill tool name is auto-routed via run_command", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out = await callToResult(skillTools, [todoSkill])({
    name: "todo_write",
    args: { todos: ["a", "b"] },
    id: "call-1",
  });
  if (!out) throw new Error("expected a result");
  if (!out.result.includes("wrote 2 todos")) {
    throw new Error(`expected handler output, got: ${out.result}`);
  }
});

const bareCorrection = correctionPrefix([
  commandRewrittenCorrection("todo_write", canonicalCommand),
]);
const colonCorrection = correctionPrefix([
  commandRewrittenCorrection("todo:todo_write", canonicalCommand),
]);
const underscoreCorrection = correctionPrefix([
  commandRewrittenCorrection("todo_todo_write", canonicalCommand),
]);

Deno.test("underscore-form direct skill tool call surfaces a canonical-name correction", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out = await callToResult(skillTools, [todoSkill])({
    name: "todo_todo_write",
    args: { todos: ["a", "b"] },
    id: "call-underscore-note",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith(underscoreCorrection), true);
  assertEquals(out.result.includes("wrote 2 todos"), true);
});

Deno.test("bare direct skill tool call surfaces a canonical-name correction", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out = await callToResult(skillTools, [todoSkill])({
    name: "todo_write",
    args: { todos: ["a", "b"] },
    id: "call-bare-note",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith(bareCorrection), true);
  assertEquals(out.result.includes("wrote 2 todos"), true);
});

Deno.test("colon-form direct skill tool call surfaces a canonical-name correction", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out = await callToResult(skillTools, [todoSkill])({
    name: "todo:todo_write",
    args: { todos: ["a", "b"] },
    id: "call-colon-note",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith(colonCorrection), true);
  assertEquals(out.result.includes("wrote 2 todos"), true);
});

Deno.test("canonical skill tool call produces no correction prefix", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out = await callToResult(skillTools, [todoSkill])({
    name: canonicalCommand,
    args: { todos: ["a", "b"] },
    id: "call-canonical-note",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith("[arguments auto-corrected:"), false);
  assertEquals(out.result, "wrote 2 todos");
});

Deno.test("nested run_command colon-form command surfaces a canonical-name correction", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const runCommand = skillTools.find((t) => t.name === runCommandToolName);
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "todo:todo_write",
      params: { todos: ["a", "b"] },
      spinnerText: "writing",
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.startsWith(colonCorrection), true);
  assertEquals(out.includes("wrote 2 todos"), true);
});

Deno.test("nested run_command underscore-form command surfaces a canonical-name correction", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const runCommand = skillTools.find((t) => t.name === runCommandToolName);
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "todo_todo_write",
      params: { todos: ["a", "b"] },
      spinnerText: "writing",
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.startsWith(underscoreCorrection), true);
  assertEquals(out.includes("wrote 2 todos"), true);
});

Deno.test("agent-level: a bare skill tool call surfaces the canonical command correction", async () => {
  const executed: string[][] = [];
  const recordingTodoSkill: Skill = {
    ...todoSkill,
    tools: [{
      ...todoWrite,
      handler: ({ todos }) => {
        executed.push(todos);
        return Promise.resolve(`wrote ${todos.length} todos`);
      },
    }],
  };
  const bareCall = (): HistoryEvent => ({
    type: "tool_call",
    isOwn: true,
    id: "bare-1",
    timestamp: Date.now(),
    name: todoWrite.name,
    parameters: { todos: ["a", "b"] },
  });
  const fakeModel: CallModel = () =>
    Promise.resolve(
      executed.length > 0 ? [ownUtteranceTurn("done")] : [bareCall()],
    );
  const history: HistoryEvent[] = [participantUtteranceTurn({
    name: "user",
    text: "Write the todos a and b.",
  })];
  await injectCallModel(fakeModel)(() =>
    agentDeps(history)(runAgent)({
      maxIterations: 4,
      tools: [],
      skills: [recordingTodoSkill],
      prompt: "You help users manage todos.",
      timezoneIANA: "UTC",
    })
  )();
  assertEquals(
    executed.length,
    1,
    `bare call should still execute the target tool once. History: ${
      JSON.stringify(history, null, 2)
    }`,
  );
  const toolResult = history.find(
    (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
      e.type === "tool_result" && e.toolCallId === "bare-1",
  );
  assert(
    toolResult?.result.startsWith(bareCorrection),
    `tool result should surface the canonical command correction, got: ${toolResult?.result}`,
  );
});

Deno.test("bare ambiguous skill tool name still returns not-found", async () => {
  const skillTools = createSkillTools([fileSkill, dbSkill]);
  const out = await callToResult(skillTools, [fileSkill, dbSkill])({
    name: "delete",
    args: { id: "x" },
    id: "call-2",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith(`Tool "delete" not found.`), true);
});

Deno.test("bare unknown tool name returns not-found", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out = await callToResult(skillTools, [todoSkill])({
    name: "nonexistent_tool",
    args: {},
    id: "call-3",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(
    out.result.startsWith(`Tool "nonexistent_tool" not found.`),
    true,
  );
});

Deno.test("prefixed or malformed learn_skill calls are normalized and routed correctly", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out1 = await callToResult(skillTools, [todoSkill])({
    name: "todo/learn_skill",
    args: { spinnerText: "Learning todo skill" },
    id: "call-4",
  });
  if (!out1) throw new Error("expected a result");
  assertEquals(out1.result.includes("learned successfully"), true);

  const out2 = await callToResult(skillTools, [todoSkill])({
    name: "learn_skill",
    args: { skill: "todo", spinnerText: "Learning todo skill" },
    id: "call-5",
  });
  if (!out2) throw new Error("expected a result");
  assertEquals(out2.result.includes("learned successfully"), true);
});

Deno.test("auto-routed skill tool name successfully resolves description", () => {
  const skillTools = createSkillTools([todoSkill]);
  const desc = resolveToolDescription(
    skillTools,
    "todo_write",
    { todos: ["a", "b"] },
    [todoSkill],
  );
  assertEquals(desc, undefined);
});

Deno.test("run_command with bare tool name auto-corrects and routes correctly", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "todo_write",
      params: { todos: ["a", "b"] },
      spinnerText: "writing",
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.includes("wrote 2 todos"), true);
});

Deno.test("run_command with incorrect prefix auto-corrects and routes correctly", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "default_api/todo_write",
      params: { todos: ["a", "b"] },
      spinnerText: "writing",
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.includes("wrote 2 todos"), true);
});

Deno.test("formatSkillsPrompt outputs fully-qualified tool names", () => {
  const prompt = formatSkillsPrompt([todoSkill]);
  assertEquals(prompt.includes("- todo/todo_write:"), true);
  assertEquals(prompt.includes("- todo_write:"), false);
});

// A model that read about a tool inside another skill's instructions can
// attribute it to the wrong skill (e.g. a travel-guide skill telling the model
// to "use geocode" when geocode lives in the geo skill). When the tool name
// exists in exactly one other skill, run_command must retarget the call there
// and surface the canonical command, instead of failing with "not found".

Deno.test("run_command retargets a tool misrouted to another existing skill", async () => {
  const skillTools = createSkillTools([fileSkill, todoSkill]);
  const runCommand = skillTools.find((t) => t.name === runCommandToolName);
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: misroutedCommand,
      params: { todos: ["a", "b"] },
      spinnerText: "writing",
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.includes("wrote 2 todos"), true);
  assertEquals(
    out.includes(canonicalCommand),
    true,
    `result should surface the canonical command "${canonicalCommand}", got: ${out}`,
  );
});

Deno.test("run_command does not retarget when the tool name is ambiguous across other skills", async () => {
  const skillTools = createSkillTools([todoSkill, fileSkill, dbSkill]);
  const runCommand = skillTools.find((t) => t.name === runCommandToolName);
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: `todo/${sharedDelete.name}`,
      params: { id: "x" },
      spinnerText: "deleting",
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(
    out.startsWith(`Tool "${sharedDelete.name}" not found in skill "todo".`),
    true,
  );
});

Deno.test("agent-level: a misrouted skill command executes the target tool and surfaces the canonical command", async () => {
  const executed: string[][] = [];
  const recordingTodoSkill: Skill = {
    ...todoSkill,
    tools: [{
      ...todoWrite,
      handler: ({ todos }) => {
        executed.push(todos);
        return Promise.resolve(`wrote ${todos.length} todos`);
      },
    }],
  };
  const misrouteCall = (): HistoryEvent => ({
    type: "tool_call",
    isOwn: true,
    id: "misroute-1",
    timestamp: Date.now(),
    name: runCommandToolName,
    parameters: {
      command: misroutedCommand,
      params: { todos: ["a", "b"] },
      spinnerText: "writing",
    },
  });
  const fakeModel: CallModel = () =>
    Promise.resolve(
      executed.length > 0 ? [ownUtteranceTurn("done")] : [misrouteCall()],
    );
  const history: HistoryEvent[] = [participantUtteranceTurn({
    name: "user",
    text: "Write the todos a and b.",
  })];
  await injectCallModel(fakeModel)(() =>
    agentDeps(history)(runAgent)({
      maxIterations: 4,
      tools: [],
      skills: [fileSkill, recordingTodoSkill],
      prompt: "You help users manage todos.",
      timezoneIANA: "UTC",
    })
  )();
  assertEquals(
    executed.length,
    1,
    `misrouted command should still execute the target tool once. History: ${
      JSON.stringify(history, null, 2)
    }`,
  );
  const toolResult = history.find(
    (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
      e.type === "tool_result" && e.toolCallId === "misroute-1",
  );
  assert(
    toolResult?.result.includes(canonicalCommand),
    `tool result should surface the canonical command "${canonicalCommand}", got: ${toolResult?.result}`,
  );
});

// Regression: a skill whose tool names already embed the skill prefix (e.g. a
// tool literally named "browser/create" inside the "browser" skill) must not be
// rendered to the model as a doubled "browser/browser/create" command, and if
// the model ever emits that doubled form it must still resolve.
const prefixedCreate = tool({
  name: "browser/create",
  description: "create a browser",
  parameters: z.object({}),
  handler: () => Promise.resolve("browser created"),
});

const prefixedBrowserSkill: Skill = {
  name: "browser",
  description: "browser skill",
  instructions: "x",
  tools: [prefixedCreate],
};

Deno.test("skill with self-prefixed tool names is not double-prefixed in prompts", () => {
  const prompt = formatSkillsPrompt([prefixedBrowserSkill]);
  assertEquals(prompt.includes("browser/browser/create"), false);
  assertEquals(prompt.includes("- browser/create:"), true);
});

Deno.test("active skills prompt does not double-prefix self-prefixed tool names", () => {
  const spec: AgentSpec = {
    tools: [],
    skills: [prefixedBrowserSkill],
    prompt: "Help.",
  } as unknown as AgentSpec;

  const history = [
    {
      id: "call-1",
      type: "tool_call" as const,
      isOwn: true as const,
      name: "learn_skill",
      parameters: { skillName: "browser" },
      timestamp: 1000,
    },
    {
      id: "result-1",
      type: "tool_result" as const,
      isOwn: true as const,
      toolCallId: "call-1",
      result: "Skill learned successfully.",
      timestamp: 2000,
    },
  ];

  const specTurn2 = getSpecForTurn(spec, history);
  assertEquals(specTurn2.prompt.includes("browser/browser/create"), false);
  assertEquals(specTurn2.prompt.includes("browser/create(params:"), true);
});

Deno.test("run_command tolerates a doubled skill/skill/tool prefix", async () => {
  const skillTools = createSkillTools([prefixedBrowserSkill]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    { command: "browser/browser/create", params: {}, spinnerText: "creating" },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.includes("browser created"), true);
});

Deno.test("active skills prompt includes tool names and descriptions", () => {
  const spec: AgentSpec = {
    tools: [],
    skills: [todoSkill],
    prompt: "Help.",
  } as unknown as AgentSpec;

  const history = [
    {
      id: "call-1",
      type: "tool_call" as const,
      isOwn: true as const,
      name: "learn_skill",
      parameters: { skillName: "todo" },
      timestamp: 1000,
    },
    {
      id: "result-1",
      type: "tool_result" as const,
      isOwn: true as const,
      toolCallId: "call-1",
      result: "Skill learned successfully.",
      timestamp: 2000,
    },
  ];

  const specTurn2 = getSpecForTurn(spec, history);
  assertEquals(specTurn2.prompt.includes("todo/todo_write(params:"), true);
});

Deno.test(
  "run_command with top-level tool executes the tool and surfaces a correction",
  async () => {
    const topTool = tool({
      name: "ping",
      description: "ping tool",
      parameters: z.object({ message: z.string() }),
      handler: ({ message }) => Promise.resolve(`pong: ${message}`),
    });
    const skillTools = createSkillTools([todoSkill], [topTool]);
    const runCommand = skillTools.find((t) => t.name === runCommandToolName);
    if (!runCommand) throw new Error("run_command missing");
    const out = await runCommand.handler(
      {
        command: "ping",
        params: { message: "hello" },
        spinnerText: "pinging",
      },
      "call-id",
    );
    if (typeof out !== "string") throw new Error("expected string result");
    assertEquals(out.includes(topLevelToolCorrection("ping")), true);
    assertEquals(out.includes("pong: hello"), true);
  },
);

Deno.test(
  "run_command with read_scratch_file executes scratchpad reader and surfaces a correction",
  async () => {
    const store = new Map<string, string>([
      ["scratch-1", "line 1\nline 2\nline 3"],
    ]);
    const scratchTool = createReadScratchFileTool({
      get: (id: string) => Promise.resolve(store.get(id)),
      set: (id: string, content: string) => {
        store.set(id, content);
        return Promise.resolve();
      },
    });
    const skillTools = createSkillTools([todoSkill], [scratchTool]);
    const runCommand = skillTools.find((t) => t.name === runCommandToolName);
    if (!runCommand) throw new Error("run_command missing");
    const out = await runCommand.handler(
      {
        command: readScratchFileToolName,
        params: { id: "scratch-1", startLine: 1, limit: 10 },
        spinnerText: "reading",
      },
      "call-id",
    );
    if (typeof out !== "string") throw new Error("expected string result");
    assertEquals(
      out.includes(topLevelToolCorrection(readScratchFileToolName)),
      true,
    );
    assertEquals(out.includes("line 1"), true);
  },
);

Deno.test(
  "agent-level: a top-level tool invoked via run_command executes successfully and surfaces correction",
  async () => {
    const executed: string[] = [];
    const topTool = tool({
      name: "echo_note",
      description: "echo note",
      parameters: z.object({ note: z.string() }),
      handler: ({ note }) => {
        executed.push(note);
        return Promise.resolve(`echoed: ${note}`);
      },
    });
    const runCommandCall = (): HistoryEvent => ({
      type: "tool_call",
      isOwn: true,
      id: "rc-top-1",
      timestamp: Date.now(),
      name: runCommandToolName,
      parameters: {
        command: "echo_note",
        params: { note: "test-note" },
        spinnerText: "echoing",
      },
    });
    const fakeModel: CallModel = () =>
      Promise.resolve(
        executed.length > 0 ? [ownUtteranceTurn("done")] : [runCommandCall()],
      );
    const history: HistoryEvent[] = [participantUtteranceTurn({
      name: "user",
      text: "Echo the note test-note.",
    })];
    await injectCallModel(fakeModel)(() =>
      agentDeps(history)(runAgent)({
        maxIterations: 4,
        tools: [topTool],
        skills: [todoSkill],
        prompt: "You help users.",
        timezoneIANA: "UTC",
      })
    )();
    assertEquals(
      executed.length,
      1,
      `top-level tool should execute once via run_command. History: ${
        JSON.stringify(history, null, 2)
      }`,
    );
    const toolResult = history.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "rc-top-1",
    );
    assert(toolResult, "expected tool result for rc-top-1");
    assertEquals(
      toolResult.result.includes(topLevelToolCorrection("echo_note")),
      true,
    );
    assertEquals(toolResult.result.includes("echoed: test-note"), true);
  },
);

Deno.test(
  "agent-level: blended tool calls (run_scratch_pad with embedded command and run_scratch_file typo) resolve to read_scratch_file",
  async () => {
    const store = new Map<string, string>([
      ["call_1", "alpha\nbeta\ngamma"],
    ]);
    const scratchPad = {
      get: (id: string) => Promise.resolve(store.get(id)),
      set: (id: string, content: string) => {
        store.set(id, content);
        return Promise.resolve();
      },
    };
    let step = 0;
    const fakeModel: CallModel = () => {
      step++;
      if (step === 1) {
        return Promise.resolve([{
          type: "tool_call",
          isOwn: true,
          id: "blend-1",
          timestamp: Date.now(),
          name: "run_scratch_pad",
          parameters: {
            command: readScratchFileToolName,
            params: { id: "call_1", startLine: 1, limit: 10 },
          },
        }]);
      }
      if (step === 2) {
        return Promise.resolve([{
          type: "tool_call",
          isOwn: true,
          id: "blend-2",
          timestamp: Date.now(),
          name: "run_scratch_file",
          parameters: { id: "call_1", startLine: 1, limit: 10 },
        }]);
      }
      return Promise.resolve([ownUtteranceTurn("done")]);
    };
    const history: HistoryEvent[] = [participantUtteranceTurn({
      name: "user",
      text: "Read the scratch pad.",
    })];
    await injectCallModel(fakeModel)(() =>
      agentDeps(history)(runAgent)({
        maxIterations: 5,
        tools: [],
        skills: [todoSkill],
        prompt: "You help users.",
        timezoneIANA: "UTC",
        toolOutputScratchPad: scratchPad,
      })
    )();
    const res1 = history.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "blend-1",
    );
    const res2 = history.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "blend-2",
    );
    assert(res1, "expected tool result for blend-1");
    assert(res2, "expected tool result for blend-2");
    assertEquals(res1.result.includes("alpha"), true);
    assertEquals(
      res1.result.includes(
        commandRewrittenCorrection("run_scratch_pad", readScratchFileToolName),
      ),
      true,
    );
    assertEquals(res2.result.includes("alpha"), true);
    assertEquals(
      res2.result.includes(
        commandRewrittenCorrection("run_scratch_file", readScratchFileToolName),
      ),
      true,
    );
  },
);

Deno.test("calling an unloaded skill name directly explains to call learn_skill instead of circular Did you mean", async () => {
  const skillTools = createSkillTools([todoSkill]);
  const out = await callToResult(skillTools, [todoSkill])({
    name: "todo",
    args: { query: "test" },
    id: "call-skill-name",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith(`Tool "todo" not found.`), true);
  assertEquals(out.result.includes(`Did you mean "todo"`), false);
  assertEquals(out.result.includes(`"todo" is a skill, not a tool`), true);
  assertEquals(out.result.includes(`learn_skill({ skillName: "todo" })`), true);
  assertEquals(out.result.includes(runCommandToolName), true);
});
