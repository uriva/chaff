import { assert, assertEquals, assertStringIncludes } from "@std/assert";
import { z } from "zod/v4";
import { runAgent } from "../mod.ts";
import {
  type AgentSpec,
  createReadScratchFileTool,
  forcedStopUtterance,
  type HistoryEvent,
  injectCallModel,
  maxToolOutputChars,
  ownUtteranceTurn,
  participantUtteranceTurn,
  runCommandToolName,
  type ToolOutputScratchPad,
  unlearnSkillToolName,
} from "../src/agent.ts";
import { agentDeps } from "../test_helpers.ts";

const makeMemoryScratchPad = (
  entries: Record<string, string>,
): ToolOutputScratchPad => ({
  get: (id: string) => Promise.resolve(entries[id]),
  set: (id: string, content: string) => {
    entries[id] = content;
    return Promise.resolve();
  },
});

Deno.test(
  "read_scratch_file supports charOffset pagination across long single lines without truncation loss",
  async () => {
    const markerMid = "MIDDLE_MARKER_998877";
    const markerEnd = "TAIL_MARKER_112233";
    const longLine = "a".repeat(2500) + markerMid + "b".repeat(2500) +
      markerEnd;
    const tool = createReadScratchFileTool(
      makeMemoryScratchPad({ "doc-1": `header\n${longLine}\nfooter` }),
    );
    const first = await tool.handler({ id: "doc-1", startLine: 2 }, "c1");
    assert(typeof first === "string");
    assertStringIncludes(first, "charOffset");
    assert(!first.includes(markerEnd));

    const second = await tool.handler(
      { id: "doc-1", startLine: 2, charOffset: 2000 },
      "c2",
    );
    assert(typeof second === "string");
    assertStringIncludes(second, markerMid);

    const third = await tool.handler(
      { id: "doc-1", startLine: 2, charOffset: 4000 },
      "c3",
    );
    assert(typeof third === "string");
    assertStringIncludes(third, markerEnd);
  },
);

Deno.test(
  "read_scratch_file stops at first line exceeding char budget instead of skipping it and packing later short lines",
  async () => {
    const bigLines = Array.from(
      { length: 12 },
      (_, i) => `LINE_${i + 1}_` + "x".repeat(1900),
    );
    const shortTail = "SHORT_TAIL_LINE_MUST_NOT_LEAPFROG";
    const content = [...bigLines, shortTail].join("\n");
    assert(content.length > maxToolOutputChars);
    const tool = createReadScratchFileTool(
      makeMemoryScratchPad({ "doc-2": content }),
    );
    const page1 = await tool.handler({ id: "doc-2", startLine: 1 }, "c1");
    assert(typeof page1 === "string");
    assert(
      !page1.includes(shortTail),
      `Page 1 must not skip overflowing lines to include "${shortTail}". Got tail: ${
        page1.slice(-300)
      }`,
    );
    const nextMatch = page1.match(/startLine=(\d+)/);
    assert(nextMatch, `Expected next startLine hint in page 1: ${page1}`);
    const nextStart = Number(nextMatch[1]);
    const page2 = await tool.handler(
      { id: "doc-2", startLine: nextStart },
      "c2",
    );
    assert(typeof page2 === "string");
    assertStringIncludes(page2, `LINE_${nextStart}_`);
    assertStringIncludes(page2, shortTail);
  },
);

Deno.test(
  "runAgent deduplicates parallel unlearn_skill calls and drops unlearn_skill emitted alongside same-skill tool calls",
  async () => {
    const sampleSkill = {
      name: "alpha",
      description: "Alpha helper",
      instructions: "Use alpha/ping",
      tools: [{
        name: "ping",
        description: "Ping",
        parameters: z.object({ v: z.string() }),
        handler: ({ v }: { v: string }) => Promise.resolve(`pong:${v}`),
      }],
    };
    const history: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "run alpha twice" }),
    ];
    const turns: HistoryEvent[][] = [
      [{
        type: "tool_call",
        id: "call-1",
        name: runCommandToolName,
        parameters: { command: "alpha/ping", params: { v: "1" } },
        isOwn: true,
        timestamp: 1,
      }],
      [
        {
          type: "tool_call",
          id: "call-2",
          name: runCommandToolName,
          parameters: { command: "alpha/ping", params: { v: "2" } },
          isOwn: true,
          timestamp: 2,
        },
        {
          type: "tool_call",
          id: "unlearn-same-batch",
          name: unlearnSkillToolName,
          parameters: { skillName: "alpha" },
          isOwn: true,
          timestamp: 2,
        },
      ],
      [
        {
          type: "tool_call",
          id: "unlearn-dup-1",
          name: unlearnSkillToolName,
          parameters: { skillName: "alpha" },
          isOwn: true,
          timestamp: 3,
        },
        {
          type: "tool_call",
          id: "unlearn-dup-2",
          name: unlearnSkillToolName,
          parameters: { skillName: "alpha" },
          isOwn: true,
          timestamp: 3,
        },
      ],
      [ownUtteranceTurn("All done.")],
    ];
    let idx = 0;
    await injectCallModel(() =>
      Promise.resolve(turns[idx++] ?? [ownUtteranceTurn("All done.")])
    )(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [],
        skills: [sampleSkill],
        prompt: "You are a helpful assistant.",
        timezoneIANA: "UTC",
      });
    })();

    const unlearnCalls = history.filter((e) =>
      e.type === "tool_call" && e.name === unlearnSkillToolName
    );
    assertEquals(
      unlearnCalls.length,
      1,
      `Expected exactly 1 deduplicated unlearn_skill call (not same-batch conflict or duplicate). Got: ${
        JSON.stringify(unlearnCalls)
      }`,
    );
  },
);

Deno.test(
  "runAgent suppresses forcedStopUtterance when suppressForcedStopUtterance is true",
  async () => {
    const pingTool = {
      name: "ping",
      description: "Ping",
      parameters: z.object({}),
      handler: () => Promise.resolve("ok"),
    };
    const history: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "keep working" }),
    ];
    const spec: AgentSpec = {
      maxIterations: 2,
      hardMaxIterations: 3,
      tools: [pingTool],
      prompt: "Background worker.",
      timezoneIANA: "UTC",
      suppressForcedStopUtterance: true,
    };
    let n = 0;
    await injectCallModel(() =>
      Promise.resolve([{
        type: "tool_call",
        id: `ping-${++n}`,
        name: "ping",
        parameters: {},
        isOwn: true,
        timestamp: n,
      }])
    )(async () => {
      await agentDeps(history)(runAgent)(spec);
    })();

    const forcedStops = history.filter((e) =>
      e.type === "own_utterance" && e.text === forcedStopUtterance
    );
    assertEquals(forcedStops.length, 0);
  },
);
