import { assert, assertEquals, assertStringIncludes } from "@std/assert";
import { z } from "zod/v4";
import { runAgent } from "../mod.ts";
import {
  type AgentSpec,
  createReadScratchFileTool,
  forcedStopUtterance,
  type HistoryEvent,
  injectCallModel,
  learnSkillToolName,
  maxToolOutputChars,
  ownThoughtTurn,
  ownUtteranceTurn,
  participantUtteranceTurn,
  runCommandToolName,
  skillUnlearnedSuccessMessage,
  skillUnlearnSkippedMarkerText,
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

Deno.test(
  "unlearn_skill allows deactivation in a new proactive run after a prior proactive run deactivated the same skill, while still blocking same-run thrashing",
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
    const priorUnlearnCallId = "old-unlearn-1";
    const history: HistoryEvent[] = [
      ownThoughtTurn("PROACTIVE TASK: Day 1 notification"),
      {
        type: "tool_call",
        id: "old-learn-1",
        name: learnSkillToolName,
        parameters: { skillName: "alpha" },
        isOwn: true,
        timestamp: 100,
      },
      {
        type: "tool_result",
        id: "old-learn-1-res",
        toolCallId: "old-learn-1",
        result: 'Skill "alpha" learned successfully.',
        isOwn: true,
        timestamp: 101,
      },
      {
        type: "tool_call",
        id: priorUnlearnCallId,
        name: unlearnSkillToolName,
        parameters: { skillName: "alpha" },
        isOwn: true,
        timestamp: 102,
      },
      {
        type: "tool_result",
        id: "old-unlearn-1-res",
        toolCallId: priorUnlearnCallId,
        result: skillUnlearnedSuccessMessage("alpha"),
        isOwn: true,
        timestamp: 103,
      },
      ownThoughtTurn("PROACTIVE TASK: Day 6 notification"),
    ];
    const turns: HistoryEvent[][] = [
      [{
        type: "tool_call",
        id: "new-ping-1",
        name: runCommandToolName,
        parameters: { command: "alpha/ping", params: { v: "day6" } },
        isOwn: true,
        timestamp: 600,
      }],
      [{
        type: "tool_call",
        id: "new-unlearn-1",
        name: unlearnSkillToolName,
        parameters: { skillName: "alpha" },
        isOwn: true,
        timestamp: 601,
      }],
      [{
        type: "tool_call",
        id: "new-ping-2",
        name: runCommandToolName,
        parameters: { command: "alpha/ping", params: { v: "day6-again" } },
        isOwn: true,
        timestamp: 602,
      }],
      [{
        type: "tool_call",
        id: "new-unlearn-2",
        name: unlearnSkillToolName,
        parameters: { skillName: "alpha" },
        isOwn: true,
        timestamp: 603,
      }],
      [ownUtteranceTurn("Done.")],
    ];
    let idx = 0;
    await injectCallModel(() =>
      Promise.resolve(turns[idx++] ?? [ownUtteranceTurn("Done.")])
    )(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 10,
        tools: [],
        skills: [sampleSkill],
        prompt: "You are a proactive assistant.",
        timezoneIANA: "UTC",
      });
    })();

    const firstUnlearnResult = history.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "new-unlearn-1",
    );
    const secondUnlearnResult = history.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "new-unlearn-2",
    );
    assert(firstUnlearnResult, "Expected tool_result for new-unlearn-1");
    assertEquals(
      firstUnlearnResult.result,
      skillUnlearnedSuccessMessage("alpha"),
    );
    assert(secondUnlearnResult, "Expected tool_result for new-unlearn-2");
    assertStringIncludes(
      secondUnlearnResult.result,
      skillUnlearnSkippedMarkerText,
    );
  },
);

Deno.test(
  "spilled single-line JSON formats to multi-line before preview/notice and charOffset past EOL hints startLine pagination",
  async () => {
    const entries: Record<string, string> = {};
    const scratchPad = makeMemoryScratchPad(entries);
    const payload = JSON.stringify({
      events: Array.from({ length: 250 }, (_, i) => ({
        id: `evt-${i}`,
        title: `Event number ${i}`,
        detail: "Repeated descriptive text for testing spill formatting.",
      })),
    });
    assert(!payload.includes("\n"));
    assert(payload.length > maxToolOutputChars);

    const bigJsonTool = {
      name: "get_big_json",
      description: "Returns a large single-line JSON payload.",
      parameters: z.object({}),
      handler: () => Promise.resolve(payload),
    };
    const history: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "fetch json" }),
    ];
    let idx = 0;
    const turns: HistoryEvent[][] = [
      [{
        type: "tool_call",
        id: "json-call-1",
        name: "get_big_json",
        parameters: {},
        isOwn: true,
        timestamp: 1,
      }],
      [{
        type: "tool_call",
        id: "bad-offset-call",
        name: "read_scratch_file",
        parameters: { id: "json-call-1", startLine: 1, charOffset: 15000 },
        isOwn: true,
        timestamp: 2,
      }],
      [ownUtteranceTurn("Fetched.")],
    ];
    await injectCallModel(() =>
      Promise.resolve(turns[idx++] ?? [ownUtteranceTurn("Fetched.")])
    )(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 6,
        tools: [bigJsonTool],
        prompt: "You are a helpful assistant.",
        timezoneIANA: "UTC",
        toolOutputScratchPad: scratchPad,
      });
    })();

    const spillResult = history.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "json-call-1",
    );
    assert(spillResult, "Expected spilled tool result");
    const linesMatch = spillResult.result.match(/(\d+) lines total/);
    assert(
      linesMatch,
      `Expected multi-line count in notice: ${spillResult.result}`,
    );
    assert(
      Number(linesMatch[1]) > 10,
      `Expected pretty-printed multi-line totalLines > 10, got ${
        linesMatch[1]
      }`,
    );
    const startLineMatch = spillResult.result.match(/startLine:\s*(\d+)/);
    assert(startLineMatch, `Expected startLine hint: ${spillResult.result}`);

    const badOffsetResult = history.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === "bad-offset-call",
    );
    assert(badOffsetResult, "Expected charOffset error tool result");
    assertStringIncludes(
      badOffsetResult.result,
      "paginate with startLine/numLines or grep instead of charOffset",
    );

    const readTool = createReadScratchFileTool(scratchPad);
    const page2 = await readTool.handler(
      { id: "json-call-1", startLine: Number(startLineMatch[1]), numLines: 20 },
      "read-page-2",
    );
    assert(typeof page2 === "string");
    assertStringIncludes(
      page2,
      `[Showing lines ${startLineMatch[1]}-`,
    );
    assertEquals(JSON.parse(entries["json-call-1"]).events.length, 250);
  },
);
