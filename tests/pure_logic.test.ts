import { assert, assertEquals, assertRejects, assertThrows } from "@std/assert";
import { type Content, ThinkingLevel } from "@google/genai";
import { z } from "zod/v4";
import { tool } from "../mod.ts";
import {
  commandRewrittenCorrection,
  correctionPrefix,
  createSkillTools,
  estimateAgentInputTokens,
  formatSkillsPrompt,
  type HistoryEvent,
  historyHasPendingDeferredUserWaitingNudge,
  injectAccessHistory,
  injectOutputEvent,
  injectShouldAbort,
  learnSkillToolName,
  maxUtteranceChars,
  normalizeHistoryForModel,
  ownThoughtTurn,
  ownThoughtTurnWithMetadata,
  ownUtteranceTurn,
  participantUtteranceTurn,
  resolveToolDescription,
  runAbstractAgent,
  runCommandToolName,
  sanitizeHistorySkillsForModel,
  sanitizeModelOutput,
  type Skill,
  skillLearnedSuccessMessage,
  skillLoadedResultText,
  skillUnlearnAlreadyInactiveMarkerText,
  skillUnlearnedSkippedMessage,
  skillUnlearnSkippedMarkerText,
  systemNotificationPrefix,
  toolResultTurn,
  toolUseTurn,
} from "../src/agent.ts";
import {
  arrayWrapCorrection,
  coerceArgs,
  jsonArrayParseCorrection,
} from "../src/argCoercion.ts";
import {
  appendInternalSentTimestamp,
  formatInternalSentTimestamp,
  hasInternalSentTimestampSuffix,
  stripAllInternalSentTimestamps,
  stripInternalSentTimestampSuffix,
} from "../src/internalMessageMetadata.ts";
import {
  groupToolCallPairs,
  hasInterveningConversationTurn,
} from "../src/compaction.ts";
import {
  buildReq,
  computeInvalidToolCallReplacements,
  filterOrphanedToolResults,
  geminiMalformedFunctionCallError,
  geminiOutputToHistoryEvents,
  isSafetyBlockReason,
  promptBlockReasonPrefix,
  rejectMalformedFunctionCall,
  safetyWarningText,
  stripEmbeddedThoughtPatterns,
} from "../src/geminiAgent.ts";
import { formatInternalThought } from "../src/jsonThought.ts";
import {
  geminiFallbackVersion,
  geminiFlashVersion,
  geminiProVersion,
} from "../src/gemini.ts";
import { learnedSkillCall } from "../test_helpers.ts";
import {
  collapseDuplicatedText,
  geminiUploadJsonParseErrorMessage,
  isEmojiFlood,
  isRepetitionFlood,
  isRetryableError,
  isRetryableUploadError,
  isSyntheticTimeoutError,
  syntheticTimeoutMarker,
} from "../src/utils.ts";

Deno.test("filterOrphanedToolResults logic", () => {
  const baseAuth = { isOwn: true, id: "msg-id", timestamp: 100 } as const;
  const mkCall = (
    id: string,
    name: string,
    timestamp: number,
  ) => ({
    ...baseAuth,
    type: "tool_call" as const,
    id,
    name,
    timestamp,
    parameters: {},
    modelMetadata: { type: "gemini", responseId: "r1", thoughtSignature: "" },
  });
  const mkResult = (
    timestamp: number,
    toolCallId?: string,
  ) => ({
    ...baseAuth,
    type: "tool_result" as const,
    timestamp,
    toolCallId,
    result: "res",
    modelMetadata: { type: "gemini", responseId: "r1", thoughtSignature: "" },
  });

  // Case 1: Result without toolCallId is filtered out
  const h1 = [
    mkCall("c1", "toolA", 100),
    mkResult(101),
  ];
  // @ts-ignore - types match roughly
  assertEquals(filterOrphanedToolResults(h1).length, 1);

  // Case 2: Orphaned (no call at all, no toolCallId)
  const h2 = [
    mkResult(101),
  ];
  // @ts-ignore - types match roughly
  assertEquals(filterOrphanedToolResults(h2).length, 0);

  // Case 3: Strict match by toolCallId
  const h3 = [
    mkCall("c1", "toolA", 100),
    mkCall("c2", "toolA", 102),
    mkResult(103, "c2"),
    mkResult(104, "c1"),
  ];
  // @ts-ignore - types match roughly
  assertEquals(filterOrphanedToolResults(h3).length, 4);

  // Case 4: Strict match with duplicate prevention
  const h4 = [
    mkCall("c1", "toolA", 100),
    mkResult(103, "c1"),
    mkResult(104), // No toolCallId, filtered out
  ];
  // @ts-ignore - types match roughly
  assertEquals(filterOrphanedToolResults(h4).length, 2);

  // Case 5: Multiple results without toolCallId all filtered
  const h5 = [
    mkCall("c1", "toolA", 100),
    mkResult(101),
    mkResult(102),
  ];
  // @ts-ignore - types match roughly
  assertEquals(filterOrphanedToolResults(h5).length, 1);
});

Deno.test(
  "skills: run_command actually executes the skill tool handler",
  async () => {
    let handlerWasCalled = false;

    const testTool = tool({
      name: "test_tool",
      description: "Test tool",
      parameters: z.object({ value: z.number() }),
      handler: ({ value }) => {
        handlerWasCalled = true;
        return Promise.resolve(`Result: ${value * 2}`);
      },
    });

    const skillTools = createSkillTools([{
      name: "test",
      description: "Test skill",
      instructions: "Test instructions",
      tools: [testTool],
    }]);
    const runCommandTool = skillTools.find((t) =>
      t.name === runCommandToolName
    );

    if (!runCommandTool) {
      throw new Error("run_command tool not found");
    }

    const result = await runCommandTool.handler({
      command: "test/test_tool",
      params: { value: 5 },
    }, "test-call-id");

    assert(handlerWasCalled, "Handler should have been called");
    assertEquals(result, "Result: 10");
  },
);

Deno.test(
  "skills: run_command handles tool names that include the skill prefix",
  async () => {
    let calledWith = "";
    const prefixedTool = tool({
      name: "browser/create",
      description: "Create browser",
      parameters: z.object({}),
      handler: () => {
        calledWith = "create";
        return Promise.resolve("session_id: abc");
      },
    });
    const skillTools = createSkillTools([{
      name: "browser",
      description: "Browser",
      instructions: "Use it",
      tools: [prefixedTool],
    }]);
    const runCommandTool = skillTools.find((t) =>
      t.name === runCommandToolName
    );
    if (!runCommandTool) throw new Error("run_command not found");
    const result = await runCommandTool.handler(
      { command: "browser/create", params: {} },
      "test-call-id",
    );
    assertEquals(calledWith, "create");
    assertEquals(result, "session_id: abc");
  },
);

Deno.test(
  `skills: ${learnSkillToolName} returns actual skill details`,
  async () => {
    const weatherSkill = {
      name: "weather",
      description: "Weather information service",
      instructions: "Always ask for location before checking weather",
      tools: [
        {
          name: "get_forecast",
          description: "Get weather forecast",
          parameters: z.object({ location: z.string() }),
          handler: () => Promise.resolve("Sunny"),
        },
      ],
    };

    const skillTools = createSkillTools([weatherSkill]);
    const learnSkillTool = skillTools.find((t) =>
      t.name === learnSkillToolName
    );

    if (!learnSkillTool) {
      throw new Error(`${learnSkillToolName} tool not found`);
    }

    const result = await learnSkillTool.handler(
      { skillName: "weather" },
      "test-call-id",
    );

    assert(typeof result === "string", "Result should be a string");
    assert(result.includes("learned successfully"), "Should report success");
    assert(result.includes("weather"), "Should specify skill name");
  },
);

Deno.test(
  "direct skillName/toolName call is routed through run_command",
  async () => {
    let handlerCalledWith = "";
    const history: HistoryEvent[] = [learnedSkillCall("my_skill")];

    const testSkillTool = tool({
      name: "get_info",
      description: "Get info",
      parameters: z.object({ query: z.string() }),
      handler: ({ query }) => {
        handlerCalledWith = query;
        return Promise.resolve(`info for ${query}`);
      },
    });

    const mockCallModel = (h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      const hasCall = h.some((e) =>
        e.type === "tool_call" && e.name === "my_skill/get_info"
      );
      if (hasCall) return Promise.resolve([ownUtteranceTurn("Done")]);
      return Promise.resolve([{
        type: "tool_call" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true,
        name: "my_skill/get_info",
        parameters: { query: "test" },
        modelMetadata: undefined,
      }]);
    };

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 2,
        tools: [],
        skills: [{
          name: "my_skill",
          description: "A skill",
          instructions: "Use it",
          tools: [testSkillTool],
        }],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    assertEquals(handlerCalledWith, "test");
    const toolResult = history.find((e) =>
      e.type === "tool_result" && e.result === "info for test"
    );
    assert(toolResult, "Should have tool result with correct output");
  },
);

Deno.test(
  "direct skillName:toolName call (colon form) is routed through run_command",
  async () => {
    let handlerCalledWith = "";
    const history: HistoryEvent[] = [learnedSkillCall("web")];

    const testSkillTool = tool({
      name: "read_url",
      description: "Read a URL",
      parameters: z.object({ url: z.string() }),
      handler: ({ url }) => {
        handlerCalledWith = url;
        return Promise.resolve(`content of ${url}`);
      },
    });

    const mockCallModel = (h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      const hasCall = h.some((e) =>
        e.type === "tool_call" && e.name === "web:read_url"
      );
      if (hasCall) return Promise.resolve([ownUtteranceTurn("Done")]);
      return Promise.resolve([{
        type: "tool_call" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true,
        name: "web:read_url",
        parameters: { url: "https://example.com" },
        modelMetadata: undefined,
      }]);
    };

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 2,
        tools: [],
        skills: [{
          name: "web",
          description: "Web skill",
          instructions: "Use it",
          tools: [testSkillTool],
        }],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    assertEquals(handlerCalledWith, "https://example.com");
    const toolResult = history.find((e) =>
      e.type === "tool_result" &&
      e.result ===
        correctionPrefix([
            commandRewrittenCorrection("web:read_url", "web/read_url"),
          ]) + "content of https://example.com"
    );
    assert(toolResult, "Should have tool result with correct output");
  },
);

Deno.test("stripEmbeddedThoughtPatterns removes thoughts from mixed text", () => {
  const mixed =
    `Great choice! Here are the scenes:\n<video controls><source src="https://fake-url.com/video" type="video/mp4" /></video>${
      formatInternalThought(
        'DOWNLOAD COMPLETE. Confirmed media HTML:\n<video controls><source src="https://api.find-scene.com/s/7c2a10" type="video/mp4" /></video>',
      )
    } ${
      formatInternalThought(
        'DOWNLOAD COMPLETE. Confirmed media HTML:\n<video controls><source src="https://api.find-scene.com/s/9d4f32" type="video/mp4" /></video>',
      )
    }`;
  assertEquals(
    stripEmbeddedThoughtPatterns(mixed),
    'Great choice! Here are the scenes:\n<video controls><source src="https://fake-url.com/video" type="video/mp4" /></video>',
  );
});

Deno.test("stripEmbeddedThoughtPatterns preserves text without thoughts", () => {
  const plain = "Hello! Here is a regular message with no special patterns.";
  assertEquals(stripEmbeddedThoughtPatterns(plain), plain);
});

Deno.test("stripEmbeddedThoughtPatterns returns empty for thought-only text", () => {
  const thoughtOnly = formatInternalThought("some thought content");
  assertEquals(stripEmbeddedThoughtPatterns(thoughtOnly), "");
});

Deno.test("stripEmbeddedThoughtPatterns removes JSON thoughts from mixed text", () => {
  const mixed =
    '{\n  "thought": "recommending extreme sports"\n}Great choice! Let us schedule it.';
  assertEquals(
    stripEmbeddedThoughtPatterns(mixed),
    "Great choice! Let us schedule it.",
  );
});

Deno.test("stripEmbeddedThoughtPatterns returns empty for empty JSON thought prefix with no content", () => {
  const emptyJson = '{\n  "thought": ""\n}';
  assertEquals(stripEmbeddedThoughtPatterns(emptyJson), "");
});

Deno.test("invalid Gemini tool calls rewrite to useful thoughts without internals", () => {
  const history = [
    {
      type: "tool_call" as const,
      isOwn: true,
      id: "call-id",
      timestamp: 1,
      name: "run_command",
      parameters: { command: "x", params: { query: "abc" } },
      modelMetadata: {
        type: "gemini" as const,
        responseId: "resp",
        thoughtSignature: "",
      },
    },
    {
      type: "tool_result" as const,
      isOwn: true,
      id: "result-id",
      timestamp: 2,
      toolCallId: "call-id",
      result: "useful result",
    },
  ];

  const { filtered, replacements } = computeInvalidToolCallReplacements(
    // deno-lint-ignore no-explicit-any
    history as any,
  );

  assertEquals(filtered.length, 0);
  assertEquals(replacements["call-id"].type, "own_thought");
  assertEquals(replacements["result-id"].type, "own_thought");
  const replacementText = JSON.stringify(replacements);
  assert(replacementText.includes("I previously called the tool run_command"));
  assert(replacementText.includes("useful result"));
  assertEquals(replacementText.includes("thought signature"), false);
  assertEquals(replacementText.includes("Removed tool"), false);
});

Deno.test(
  "geminiOutputToHistoryEvents propagates sibling thoughtSignature to function_call part",
  () => {
    const events = geminiOutputToHistoryEvents([
      {
        type: "text",
        text: "Thinking...",
        thought: true,
        thoughtSignature: "sig-from-thought",
      },
      {
        type: "function_call",
        functionCall: { name: "my_tool", args: {} },
      },
    ]);
    const toolCall = events.find((e) => e.type === "tool_call");
    assert(toolCall);
    assertEquals(
      "modelMetadata" in toolCall && toolCall.modelMetadata?.thoughtSignature,
      "sig-from-thought",
    );
  },
);

Deno.test(
  "filterAndRewriteInvalidToolCalls preserves tool_call when sibling thought in same response has thoughtSignature",
  () => {
    const history = [
      {
        type: "own_thought" as const,
        isOwn: true,
        id: "thought-id",
        timestamp: 1,
        text: "Thinking...",
        modelMetadata: {
          type: "gemini" as const,
          responseId: "resp-1",
          thoughtSignature: "sig-from-thought",
        },
      },
      {
        type: "tool_call" as const,
        isOwn: true,
        id: "call-id",
        timestamp: 1,
        name: "run_command",
        parameters: { command: "x" },
        modelMetadata: {
          type: "gemini" as const,
          responseId: "resp-1",
          thoughtSignature: "",
        },
      },
      {
        type: "tool_result" as const,
        isOwn: true,
        id: "result-id",
        timestamp: 2,
        toolCallId: "call-id",
        result: "useful result",
      },
    ];

    const { filtered, replacements } = computeInvalidToolCallReplacements(
      // deno-lint-ignore no-explicit-any
      history as any,
    );
    assertEquals(filtered.length, 3);
    assertEquals(Object.keys(replacements).length, 0);
  },
);

Deno.test("tool_call with empty thoughtSignature omits field from API request", () => {
  const events = [
    {
      type: "participant_utterance" as const,
      isOwn: false as const,
      id: "msg-1",
      timestamp: 100,
      name: "user",
      text: "do something",
    },
    {
      type: "tool_call" as const,
      isOwn: true as const,
      id: "tc-1",
      timestamp: 101,
      name: "my_tool",
      parameters: { arg: "val" },
      modelMetadata: {
        type: "gemini" as const,
        responseId: "r1",
        thoughtSignature: "",
      },
    },
    {
      type: "tool_result" as const,
      isOwn: true as const,
      id: "tr-1",
      timestamp: 102,
      toolCallId: "tc-1",
      result: "done",
    },
  ];
  const req = buildReq(ThinkingLevel.HIGH, "prompt", [], "UTC", undefined)(
    events,
  );
  const contents = req.contents as Content[];
  const modelContents = contents.filter((c: Content) => c.role === "model");
  for (const content of modelContents) {
    for (const part of content.parts ?? []) {
      if (part.functionCall) {
        assert(
          !("thoughtSignature" in part),
          `Expected functionCall part to NOT have thoughtSignature field when it's empty, but found: ${
            JSON.stringify(part)
          }`,
        );
      }
    }
  }
});

Deno.test("tool_call with non-empty thoughtSignature preserves it in API request", () => {
  const events = [
    {
      type: "participant_utterance" as const,
      isOwn: false as const,
      id: "msg-1",
      timestamp: 100,
      name: "user",
      text: "do something",
    },
    {
      type: "tool_call" as const,
      isOwn: true as const,
      id: "tc-1",
      timestamp: 101,
      name: "my_tool",
      parameters: { arg: "val" },
      modelMetadata: {
        type: "gemini" as const,
        responseId: "r1",
        thoughtSignature: "abc123signature",
      },
    },
    {
      type: "tool_result" as const,
      isOwn: true as const,
      id: "tr-1",
      timestamp: 102,
      toolCallId: "tc-1",
      result: "done",
    },
  ];
  const req = buildReq(ThinkingLevel.HIGH, "prompt", [], "UTC", undefined)(
    events,
  );
  const contents = req.contents as Content[];
  const modelContents = contents.filter((c: Content) => c.role === "model");
  let foundFc = false;
  for (const content of modelContents) {
    for (const part of content.parts ?? []) {
      if (part.functionCall) {
        foundFc = true;
        assertEquals(
          part.thoughtSignature,
          "abc123signature",
          "Expected thoughtSignature to be preserved when non-empty",
        );
      }
    }
  }
  assert(foundFc, "Expected to find a functionCall part");
});

Deno.test("isEmojiFlood returns false for normal text", () => {
  assertEquals(isEmojiFlood("Hello world! This is normal text."), false);
  assertEquals(isEmojiFlood("Some emojis are fine 😀🎉👍"), false);
});

Deno.test("isEmojiFlood returns true for emoji flood", () => {
  const flood = "😀".repeat(101);
  assertEquals(isEmojiFlood(flood), true);
});

Deno.test("isEmojiFlood returns false at exactly 100 emojis", () => {
  assertEquals(isEmojiFlood("😀".repeat(100)), false);
});

Deno.test("isEmojiFlood returns false for long text with scattered emojis", () => {
  const normalTextWithManyEmojis = "party ".repeat(500) + "🎉".repeat(120);
  assertEquals(isEmojiFlood(normalTextWithManyEmojis), false);
});

Deno.test("isEmojiFlood returns true for high density of emojis exceeding limit", () => {
  const highDensityFlood = "party " + "🎉".repeat(120);
  assertEquals(isEmojiFlood(highDensityFlood), true);
});

Deno.test(
  "emoji flood in model response causes retry and eventual throw",
  async () => {
    const history: HistoryEvent[] = [];
    const emojiFlood = "🤖".repeat(200);
    let callCount = 0;

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      callCount++;
      return Promise.resolve([{
        type: "own_utterance" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        text: emojiFlood,
      }]);
    };

    await assertRejects(
      () =>
        injectAccessHistory(() => Promise.resolve(history))(
          injectOutputEvent((event) => {
            history.push(event);
            return Promise.resolve();
          })(runAbstractAgent),
        )(
          {
            maxIterations: 10,
            tools: [],
            prompt: "test",
            timezoneIANA: "UTC",
          },
          mockCallModel,
        ),
      Error,
      "model keeps producing emoji flood responses",
    );

    assertEquals(callCount, 3, "should have retried exactly 3 times");
    assertEquals(history.length, 0, "no events should have been emitted");
  },
);

Deno.test(
  "emoji flood recovery: model succeeds after initial flood",
  async () => {
    const history: HistoryEvent[] = [];
    let callCount = 0;

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      callCount++;
      if (callCount <= 2) {
        return Promise.resolve([{
          type: "own_utterance" as const,
          id: crypto.randomUUID(),
          timestamp: Date.now(),
          isOwn: true as const,
          text: "🤖".repeat(200),
        }]);
      }
      return Promise.resolve([{
        type: "own_utterance" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        text: "A normal response",
      }]);
    };

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 10,
        tools: [],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    assertEquals(callCount, 3, "should have called model 3 times");
    assertEquals(history.length, 1, "should have emitted the normal response");
    const emitted = history[0];
    assertEquals(emitted.type, "own_utterance");
    if (emitted.type === "own_utterance") {
      assertEquals(emitted.text, "A normal response");
    }
  },
);

Deno.test("isRepetitionFlood returns false for normal text", () => {
  assertEquals(isRepetitionFlood("Hello world! This is normal text."), false);
  assertEquals(isRepetitionFlood("ha ha ha ha ha"), false);
  assertEquals(isRepetitionFlood("yes yes yes"), false);
});

Deno.test("collapseDuplicatedText behavior", () => {
  // 1. Should not interfere with short organic repetitions
  assertEquals(collapseDuplicatedText("yes yes yes"), "yes yes yes");
  assertEquals(
    collapseDuplicatedText("ha ha ha ha ha ha ha ha ha ha ha ha ha ha"),
    "ha ha ha ha ha ha ha ha ha ha ha ha ha ha",
  );

  // 2. Should collapse perfect duplicate > 80 chars
  const longSentence =
    "This is a very long sentence designed to test the duplication collapsing helper. It must be more than eighty characters long.";
  const duplicated = `${longSentence} ${longSentence}`;
  assertEquals(collapseDuplicatedText(duplicated), longSentence);

  // 3. Should not collapse non-perfect duplicates
  const almostDuplicated =
    `${longSentence} ${longSentence} slightly different ending.`;
  assertEquals(collapseDuplicatedText(almostDuplicated), almostDuplicated);
});

Deno.test("collapseDuplicatedText collapses whole-message repetitions", () => {
  const verse =
    "The morning routine is ready. Drink water, stretch for ten minutes, and take a short walk before breakfast.";
  // 1. Exact triple repetition separated by blank lines
  const tripled = `${verse}\n\n${verse}\n\n${verse}`;
  assertEquals(collapseDuplicatedText(tripled), verse);
  // 2. Exact quadruple repetition with no separators at all
  const quadrupledNoSep = verse + verse + verse + verse;
  assertEquals(collapseDuplicatedText(quadrupledNoSep), verse);
  // 3. Repetitions with mixed trailing separators
  const mixedSeps = `${verse}\n\n${verse}\n${verse}\n\n\n${verse}`;
  assertEquals(collapseDuplicatedText(mixedSeps), verse);
  // 4. Final repetition truncated mid-way (output cut off while repeating)
  const withTruncatedTail = `${verse}\n\n${verse}\n\n${verse}\n\n${
    verse.slice(0, 40)
  }`;
  assertEquals(collapseDuplicatedText(withTruncatedTail), verse);
});

Deno.test("collapseDuplicatedText tolerates emphasis variation between repetitions", () => {
  // The model sometimes regenerates a repetition with slightly different
  // markdown emphasis (e.g. ** vs *). The whole message is still one
  // repetition block and must collapse to the first, formatting intact.
  const firstRep =
    "**Daily summary**\n\nYou logged every meal today. Great consistency, keep the streak going strong!";
  const secondRep =
    "*Daily summary*\n\nYou logged every meal today. Great consistency, keep the streak going strong!";
  assertEquals(
    collapseDuplicatedText(`${firstRep}\n\n${secondRep}`),
    firstRep,
  );
});

Deno.test("collapseDuplicatedText leaves non-periodic and degenerate input alone", () => {
  // 1. Two different paragraphs must survive
  const para1 =
    "Here is your plan for tomorrow: start with protein, then a short walk, and log your weight before eating breakfast.";
  const para2 =
    "For dinner, prefer something light: a salad with eggs or a vegetable stir fry, and remember to drink enough water.";
  const twoParagraphs = `${para1}\n\n${para2}`;
  assertEquals(collapseDuplicatedText(twoParagraphs), twoParagraphs);
  // 2. Repetition of punctuation-only content is not a message duplication
  const rule = "-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-";
  const rules = Array(8).fill(rule).join("");
  assertEquals(collapseDuplicatedText(rules), rules);
});

Deno.test("geminiOutputToHistoryEvents collapses duplicated text parts", () => {
  const longSentence =
    "This is a very long sentence designed to test the duplication collapsing helper. It must be more than eighty characters long.";
  const duplicated = `${longSentence} ${longSentence}`;

  const output = [
    {
      type: "text" as const,
      text: duplicated,
    },
  ];

  const events = geminiOutputToHistoryEvents(output);
  assertEquals(events.length, 1);
  assertEquals(events[0].type, "own_utterance");
  assertEquals(
    (events[0] as Extract<HistoryEvent, { type: "own_utterance" }>).text,
    longSentence,
  );
});

Deno.test("isRepetitionFlood returns true for </u> flood", () => {
  const flood = "Some text " + "</u>".repeat(70);
  assertEquals(isRepetitionFlood(flood), true);
});

Deno.test("isRepetitionFlood returns true for varied repeated tokens", () => {
  assertEquals(isRepetitionFlood("</b>".repeat(50)), true);
  assertEquals(isRepetitionFlood("ab".repeat(40)), true);
  assertEquals(isRepetitionFlood("x".repeat(30)), true);
});

Deno.test("isRepetitionFlood boundary: exactly 30 reps triggers, 29 does not", () => {
  assertEquals(isRepetitionFlood("</u>".repeat(30)), true);
  assertEquals(isRepetitionFlood("</u>".repeat(29)), false);
});

Deno.test(
  "repetition flood in model response causes retry and eventual throw",
  async () => {
    const history: HistoryEvent[] = [];
    const repetitionFlood = "Hello " + "</u>".repeat(100);
    let callCount = 0;

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      callCount++;
      return Promise.resolve([{
        type: "own_utterance" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        text: repetitionFlood,
      }]);
    };

    await assertRejects(
      () =>
        injectAccessHistory(() => Promise.resolve(history))(
          injectOutputEvent((event) => {
            history.push(event);
            return Promise.resolve();
          })(runAbstractAgent),
        )(
          {
            maxIterations: 10,
            tools: [],
            prompt: "test",
            timezoneIANA: "UTC",
          },
          mockCallModel,
        ),
      Error,
      "model keeps producing repetition flood responses",
    );

    assertEquals(callCount, 3, "should have retried exactly 3 times");
    assertEquals(history.length, 0, "no events should have been emitted");
  },
);

Deno.test(
  "repetition flood recovery: model succeeds after initial flood",
  async () => {
    const history: HistoryEvent[] = [];
    let callCount = 0;

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      callCount++;
      if (callCount <= 2) {
        return Promise.resolve([{
          type: "own_utterance" as const,
          id: crypto.randomUUID(),
          timestamp: Date.now(),
          isOwn: true as const,
          text: "Hi " + "</u>".repeat(100),
        }]);
      }
      return Promise.resolve([{
        type: "own_utterance" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        text: "A normal response",
      }]);
    };

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 10,
        tools: [],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    assertEquals(callCount, 3, "should have called model 3 times");
    assertEquals(history.length, 1, "should have emitted the normal response");
    const emitted = history[0];
    assertEquals(emitted.type, "own_utterance");
    if (emitted.type === "own_utterance") {
      assertEquals(emitted.text, "A normal response");
    }
  },
);

Deno.test(
  "empty own_utterance from model is not emitted to user",
  async () => {
    const history: HistoryEvent[] = [];
    let callCount = 0;

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      callCount++;
      if (callCount === 1) {
        return Promise.resolve([{
          type: "own_utterance" as const,
          id: crypto.randomUUID(),
          timestamp: Date.now(),
          isOwn: true as const,
          text: "",
        }]);
      }
      return Promise.resolve([{
        type: "own_utterance" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        text: "Real response",
      }]);
    };

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 5,
        tools: [],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    const emptyUtterances = history.filter(
      (e) => e.type === "own_utterance" && !e.text.trim(),
    );
    assertEquals(
      emptyUtterances.length,
      0,
      "should not emit empty own_utterance events",
    );
    assert(
      history.some((e) =>
        e.type === "own_utterance" && e.text === "Real response"
      ),
      "should emit the real response",
    );
  },
);

Deno.test(
  "whitespace-only own_utterance from model is not emitted to user",
  async () => {
    const history: HistoryEvent[] = [];
    let callCount = 0;

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      callCount++;
      if (callCount === 1) {
        return Promise.resolve([{
          type: "own_utterance" as const,
          id: crypto.randomUUID(),
          timestamp: Date.now(),
          isOwn: true as const,
          text: "   \n  ",
        }]);
      }
      return Promise.resolve([{
        type: "own_utterance" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        text: "Real response",
      }]);
    };

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 5,
        tools: [],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    const emptyUtterances = history.filter(
      (e) => e.type === "own_utterance" && !e.text.trim(),
    );
    assertEquals(
      emptyUtterances.length,
      0,
      "should not emit whitespace-only own_utterance events",
    );
  },
);

Deno.test(
  "own_utterance with empty text but attachments is preserved",
  async () => {
    const history: HistoryEvent[] = [];

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> =>
      Promise.resolve([{
        type: "own_utterance" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        text: "",
        attachments: [{
          kind: "inline" as const,
          mimeType: "image/png",
          dataBase64: "iVBORw0KGgo=",
        }],
      }]);

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 2,
        tools: [],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    const utterances = history.filter((e) => e.type === "own_utterance");
    assertEquals(
      utterances.length,
      1,
      "should preserve utterance with attachments",
    );
  },
);

Deno.test(
  "intentional do_nothing from model stops the agent",
  async () => {
    const history: HistoryEvent[] = [];
    let callCount = 0;

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> => {
      callCount++;
      return Promise.resolve([{
        type: "do_nothing" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
      }]);
    };

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 5,
        tools: [],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    assertEquals(callCount, 1, "should call model only once and stop");
    assert(
      history.some((e) => e.type === "do_nothing"),
      "should emit the do_nothing event",
    );
  },
);

Deno.test(
  "calling do_nothing tool emits do_nothing event and stops the agent",
  async () => {
    const history: HistoryEvent[] = [];

    const mockCallModel = (_h: HistoryEvent[]): Promise<HistoryEvent[]> =>
      Promise.resolve([{
        type: "tool_call" as const,
        id: crypto.randomUUID(),
        timestamp: Date.now(),
        isOwn: true as const,
        name: "do_nothing",
        parameters: {},
        modelMetadata: undefined,
      }]);

    await injectAccessHistory(() => Promise.resolve(history))(
      injectOutputEvent((event) => {
        history.push(event);
        return Promise.resolve();
      })(runAbstractAgent),
    )(
      {
        maxIterations: 5,
        tools: [],
        prompt: "test",
        timezoneIANA: "UTC",
      },
      mockCallModel,
    );

    const visibleUtterances = history.filter(
      (e) => e.type === "own_utterance" && e.text.trim() !== "",
    );
    assertEquals(
      visibleUtterances.length,
      0,
      "should have no visible utterance",
    );
    assert(
      history.some((e) => e.type === "do_nothing"),
      "should emit a do_nothing event",
    );
    assert(
      !history.some((e) => e.type === "tool_result"),
      "should not emit a tool_result for do_nothing",
    );
  },
);

const longParagraphs = (count: number, charsPerParagraph: number) =>
  Array.from(
    { length: count },
    (_, i) => `Paragraph ${i + 1}: ${"x".repeat(charsPerParagraph)}`,
  ).join("\n\n");

Deno.test("sanitizeModelOutput splits over-cap own_utterance into multiple", () => {
  const original = longParagraphs(6, 1500);
  assert(original.length > maxUtteranceChars);
  const { emit } = sanitizeModelOutput([], [ownUtteranceTurn(original)]);
  const utterances = emit.filter((e) => e.type === "own_utterance");
  assert(utterances.length > 1, "expected split into multiple utterances");
  utterances.forEach((u) => {
    if (u.type !== "own_utterance") throw new Error("unreachable");
    assert(
      u.text.length <= maxUtteranceChars,
      `chunk length ${u.text.length} exceeds cap ${maxUtteranceChars}`,
    );
    assert(u.text.length > 0, "chunk should be non-empty");
  });
  const ids = new Set(utterances.map((u) => u.id));
  assertEquals(ids.size, utterances.length, "chunks must have unique ids");
});

Deno.test("sanitizeModelOutput leaves under-cap own_utterance unchanged", () => {
  const event = ownUtteranceTurn("short message");
  const { emit } = sanitizeModelOutput([], [event]);
  assertEquals(emit.length, 1);
  assertEquals(emit[0], event);
});

Deno.test("sanitizeModelOutput hard-splits a single huge wordless run", () => {
  const original = "a".repeat(maxUtteranceChars * 2 + 137);
  const { emit } = sanitizeModelOutput([], [ownUtteranceTurn(original)]);
  const utterances = emit.filter((e) => e.type === "own_utterance");
  assert(utterances.length >= 3);
  utterances.forEach((u) => {
    if (u.type !== "own_utterance") throw new Error("unreachable");
    assert(u.text.length <= maxUtteranceChars);
  });
});

const buildSyntheticTimeoutError = () => {
  const err = new Error("Model call timed out");
  Object.assign(err, { status: 503, [syntheticTimeoutMarker]: true });
  return err;
};

const buildRealServerError = () => {
  const err = new Error("Internal server error");
  Object.assign(err, { status: 503 });
  return err;
};

Deno.test("isSyntheticTimeoutError identifies marked synthetic timeouts", () => {
  assert(isSyntheticTimeoutError(buildSyntheticTimeoutError()));
  assert(!isSyntheticTimeoutError(buildRealServerError()));
  assert(!isSyntheticTimeoutError(new Error("plain")));
  assert(!isSyntheticTimeoutError(null));
});

Deno.test("isRetryableError excludes synthetic timeouts to prevent retry-amplified hangs", () => {
  assert(
    !isRetryableError(buildSyntheticTimeoutError()),
    "synthetic 503 from withTimeout must not be retried; the underlying request may still complete and compound wall-clock under SIGTERM window",
  );
  assert(
    isRetryableError(buildRealServerError()),
    "real 503 from Gemini server must still be retried",
  );
  const rateLimit = new Error("too many requests");
  Object.assign(rateLimit, { status: 429 });
  assert(isRetryableError(rateLimit));
  assert(
    isRetryableError(new TypeError("error reading a body")),
    "transient network/fetch failures must be retried",
  );
  assert(
    isRetryableError(new TypeError("Failed to fetch")),
    "fetch failures must be retried",
  );
  assert(
    isRetryableError(new SyntaxError("Unexpected token < in JSON")),
    "JSON parse errors from gateway HTML error pages must be retried",
  );
});

Deno.test("isRetryableUploadError retries transient JSON-parse and network failures from Gemini uploadBlob", () => {
  assert(
    isRetryableUploadError(new SyntaxError(geminiUploadJsonParseErrorMessage)),
    "the Gemini SDK's uploadBlob parses error bodies as JSON; a transient non-JSON body surfaces as SyntaxError and the idempotent upload must be retried",
  );
  assert(
    isRetryableUploadError(new TypeError("error reading a body")),
    "transient network/connection failures during upload must be retried",
  );
  assert(isRetryableUploadError(buildRealServerError()));
  const rateLimit = new Error("too many requests");
  Object.assign(rateLimit, { status: 429 });
  assert(isRetryableUploadError(rateLimit));
});

Deno.test("isSyntheticTimeoutError marks errors that should skip same-model retry but use fallback model", () => {
  const timeout = buildSyntheticTimeoutError();
  assert(isSyntheticTimeoutError(timeout));
  assert(!isRetryableError(timeout));
});

Deno.test("Gemini timeout fallback model differs from primary models and uses flash-lite", () => {
  assertEquals(geminiFallbackVersion, "gemini-3.5-flash-lite");
  assertEquals(new Set([geminiFallbackVersion, geminiFlashVersion]).size, 2);
  assertEquals(new Set([geminiFallbackVersion, geminiProVersion]).size, 2);
});

Deno.test("Gemini MALFORMED_FUNCTION_CALL is retryable instead of do_nothing", () => {
  const error = assertThrows(
    () => rejectMalformedFunctionCall("MALFORMED_FUNCTION_CALL", []),
    Error,
    "MALFORMED_FUNCTION_CALL",
  );
  assert(
    isRetryableError(error),
    "Gemini malformed function-call responses should use retry/fallback path, not empty-output do_nothing",
  );
  assert(isRetryableError(geminiMalformedFunctionCallError([])));
});

Deno.test("Gemini MALFORMED_FUNCTION_CALL rejects even when parts are present", () => {
  // Gemini can return an empty-args functionCall shell plus the raw arg-JSON
  // as text fragments next to a MALFORMED_FUNCTION_CALL finish reason.
  const garbageParts = [
    { functionCall: { name: "update_user_field", args: {} } },
    { text: ",userId:" },
    { text: "972506207421" },
  ];
  assertThrows(
    () => rejectMalformedFunctionCall("MALFORMED_FUNCTION_CALL", garbageParts),
    Error,
    "MALFORMED_FUNCTION_CALL",
  );
});

Deno.test("isRepetitionFlood detects repeated sub-strings", () => {
  assert(isRepetitionFlood("abc".repeat(30)));
  assert(isRepetitionFlood("X".repeat(30)));
  assert(!isRepetitionFlood("abcabc"));
  assert(!isRepetitionFlood("normal sentence with normal words"));
});

Deno.test("formatSkillsPrompt appends compact tool names and descriptions under each skill", () => {
  const dummyTool = tool({
    name: "add_numbers",
    description: "Add two numbers together",
    parameters: z.object({ a: z.number(), b: z.number() }),
    handler: () => Promise.resolve(""),
  });
  const skills: Skill[] = [{
    name: "calculator",
    description: "Mathematical operations skill",
    instructions: "Do math",
    tools: [dummyTool],
  }];
  const prompt = formatSkillsPrompt(skills);
  assertEquals(
    prompt,
    "- calculator: Mathematical operations skill\n  Tools:\n    - calculator/add_numbers: Add two numbers together",
  );
});

Deno.test("resolveToolDescription resolves description from run_command spinnerText", () => {
  const dummySkillTool = tool({
    name: "dummy_tool",
    description: "A dummy tool",
    parameters: z.object({ comment: z.string().optional() }),
    handler: () => Promise.resolve(""),
  });
  const skills: Skill[] = [{
    name: "dummy_skill",
    description: "A dummy skill",
    instructions: "Dummy",
    tools: [dummySkillTool],
  }];
  const allTools = createSkillTools(skills);
  const resolved = resolveToolDescription(
    allTools,
    "run_command",
    {
      command: "dummy_skill/dummy_tool",
      params: {},
      spinnerText: "Performing a background task",
    },
    skills,
  );
  assertEquals(resolved, "Performing a background task");
});

Deno.test("createSkillTools describes spinnerText to match conversation language", () => {
  const dummySkillTool = tool({
    name: "dummy_tool",
    description: "A dummy tool",
    parameters: z.object({ comment: z.string().optional() }),
    handler: () => Promise.resolve(""),
  });
  const skills: Skill[] = [{
    name: "dummy_skill",
    description: "A dummy skill",
    instructions: "Dummy",
    tools: [dummySkillTool],
  }];
  const allTools = createSkillTools(skills);
  const runCommand = allTools.find((t) => t.name === "run_command");
  assert(runCommand !== undefined);
  const shape =
    (runCommand.parameters as z.ZodObject<{ spinnerText: z.ZodString }>).shape;
  const desc = shape.spinnerText.description ?? "";
  assert(
    desc.includes("same language as the conversation"),
    "spinnerText description must instruct matching the conversation language",
  );
  assert(
    desc.toLowerCase().includes("default to english"),
    "spinnerText description must specify defaulting to English on URL/media-only inputs",
  );
  assert(
    !/[\u0590-\u05FF]/.test(desc),
    "spinnerText description must not embed Hebrew example strings that bias URL-only chats",
  );
});

Deno.test("createSkillTools run_command parameters allow omitting spinnerText", () => {
  const dummySkillTool = tool({
    name: "dummy_tool",
    description: "A dummy tool",
    parameters: z.object({ comment: z.string().optional() }),
    handler: () => Promise.resolve(""),
  });
  const skills: Skill[] = [{
    name: "dummy_skill",
    description: "A dummy skill",
    instructions: "Dummy",
    tools: [dummySkillTool],
  }];
  const allTools = createSkillTools(skills);
  const runCommand = allTools.find((t) => t.name === "run_command")!;
  const parsed = runCommand.parameters.safeParse({
    command: "dummy_skill/dummy_tool",
    params: {},
  });
  assertEquals(parsed.success, true);
});

import { zodToGeminiParameters } from "../src/gemini.ts";

Deno.test("zodToGeminiParameters converts ZodLiteral (const) to enum with single value", () => {
  const schema = z.object({
    type: z.literal("custom_event"),
    value: z.string(),
  });
  const result = zodToGeminiParameters(schema);
  // deno-lint-ignore no-explicit-any
  const typeProp = (result as any).properties?.type;
  assertEquals(typeProp.const, undefined);
  assertEquals(typeProp.enum, ["custom_event"]);
});

Deno.test({
  name:
    "estimateAgentInputTokens accurately estimates non-ASCII (Hebrew) characters higher than English characters",
}, async () => {
  const spec = {
    prompt: "",
    tools: [],
    skills: [],
    maxIterations: 5,
    timezoneIANA: "UTC",
  };

  const englishText =
    "hello world! this is a test of english token estimation.";
  const hebrewText =
    "שלום עולם! זהו מבחן של הערכת אסימונים בעברית לעומת אנגלית.";

  const englishEvent = {
    id: "1",
    timestamp: 1000,
    type: "participant_utterance" as const,
    text: englishText,
    isOwn: false as const,
    name: "user",
  };

  const hebrewEvent = {
    id: "2",
    timestamp: 1000,
    type: "participant_utterance" as const,
    text: hebrewText,
    isOwn: false as const,
    name: "user",
  };

  const englishTokens = await estimateAgentInputTokens(spec, [englishEvent]);
  const hebrewTokens = await estimateAgentInputTokens(spec, [hebrewEvent]);

  assertEquals(englishTokens < hebrewTokens, true);
  assertEquals(hebrewTokens > 50, true);
});

Deno.test("isSafetyBlockReason logic classification", () => {
  assertEquals(isSafetyBlockReason("SAFETY"), true);
  assertEquals(isSafetyBlockReason("safety"), true);
  assertEquals(isSafetyBlockReason("RECITATION"), true);
  assertEquals(isSafetyBlockReason("BLOCKLIST"), true);
  assertEquals(isSafetyBlockReason("PROHIBITED_CONTENT"), true);
  assertEquals(isSafetyBlockReason("SPII"), true);
  assertEquals(isSafetyBlockReason("STOP"), false);
  assertEquals(isSafetyBlockReason("MAX_TOKENS"), false);
  assertEquals(isSafetyBlockReason(undefined), false);
});

// A prompt-level block (`promptFeedback.blockReason`) returns zero candidates,
// so the candidate `finishReason` is undefined. Previously the agent recorded a
// silent `do_nothing`, making the bot look dead to a waiting user. These reasons
// are now marked with `promptBlockReasonPrefix` and MUST route to the
// user-facing safety message regardless of the specific block reason string
// (Gemini uses SAFETY / OTHER / BLOCKLIST / PROHIBITED_CONTENT / IMAGE_SAFETY).
Deno.test("prompt-block reasons always classify as safety block", () => {
  for (
    const reason of [
      "PROHIBITED_CONTENT",
      "SAFETY",
      "OTHER",
      "BLOCKLIST",
      "IMAGE_SAFETY",
    ]
  ) {
    assertEquals(
      isSafetyBlockReason(promptBlockReasonPrefix + reason),
      true,
      `prompt block ${reason} should classify as safety block`,
    );
  }
  // The prefix without a real block reason is still a block signal.
  assertEquals(isSafetyBlockReason(promptBlockReasonPrefix), true);
});

const syntheticResultFor = (
  history: HistoryEvent[],
  toolCallId: string,
): string => {
  const normalized = normalizeHistoryForModel(history);
  const result = normalized.find((e) =>
    e.type === "tool_result" && "toolCallId" in e && e.toolCallId === toolCallId
  );
  assert(result && "result" in result, "expected a synthetic tool_result");
  return result.result;
};

Deno.test("normalizeHistoryForModel: pending deferred call keeps waiting placeholder while genuinely waiting", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
  ];
  const text = syntheticResultFor(history, call.id);
  assert(
    text.includes("still processing"),
    `expected still-processing placeholder, got: ${text}`,
  );
  assert(
    !text.includes("respond to the user"),
    "must not nudge to respond when no later user message",
  );
});

// When the user is waiting on a pending deferred call, the tool_call + its
// synthetic pending functionResponse are REMOVED from the model view (they
// dominate a light model into "keep waiting"). They are replaced by a model-role
// utterance so the model sees a clean "user asked a question" as the final turn.
Deno.test("normalizeHistoryForModel: replaces a pending deferred call with a model utterance (drops the functionResponse) when a later user message is unanswered", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
    participantUtteranceTurn({
      name: "user",
      text: "actually, are you there?",
    }),
  ];
  const normalized = normalizeHistoryForModel(history);
  assert(
    !normalized.some((e) => e.type === "tool_call" && e.id === call.id),
    "the dangling tool_call must be dropped from the model view",
  );
  assert(
    !normalized.some((e) =>
      e.type === "tool_result" && "toolCallId" in e && e.toolCallId === call.id
    ),
    "no synthetic pending functionResponse must be emitted for the dropped call",
  );
  assert(
    normalized.some((e) =>
      e.type === "own_utterance" &&
      e.text.includes("background task")
    ),
    "a model-role utterance must stand in for the dropped tool_call",
  );
});

// normalizeHistoryForModel must ALSO append a high-authority system-notification
// nudge (an own_thought with no metadata, which renders as a
// `[System notification: ...]` part) as the LAST event so it targets the latest
// turn and reinforces the substitution above.
Deno.test("normalizeHistoryForModel: appends a system-notification nudge as the last event when a user is waiting on a pending deferred call", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
    participantUtteranceTurn({ name: "user", text: "what is 2 + 2?" }),
  ];
  const normalized = normalizeHistoryForModel(history);
  const last = normalized[normalized.length - 1];
  assertEquals(
    last.type,
    "own_thought",
    "the nudge must be an own_thought so it renders as a system notification",
  );
  assert(
    "text" in last &&
      typeof last.text === "string" &&
      last.text.includes("Respond to the user's latest message"),
    `expected the system-notification nudge text, got: ${JSON.stringify(last)}`,
  );
  assert(
    !("modelMetadata" in last) ||
      (last as { modelMetadata?: unknown }).modelMetadata === undefined,
    "the nudge must NOT carry modelMetadata, else it renders as model content " +
      `instead of a ${systemNotificationPrefix} part`,
  );
});

Deno.test("historyHasPendingDeferredUserWaitingNudge: detects the injected nudge so providers can drop the [no response] license", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const waiting = normalizeHistoryForModel([
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
    participantUtteranceTurn({ name: "user", text: "what is 2 + 2?" }),
  ]);
  assert(
    historyHasPendingDeferredUserWaitingNudge(waiting),
    "must detect the nudge when the user is waiting on a pending deferred call",
  );
  const notWaiting = normalizeHistoryForModel([
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
  ]);
  assert(
    !historyHasPendingDeferredUserWaitingNudge(notWaiting),
    "must not detect a nudge when the user is not waiting",
  );
});

Deno.test("normalizeHistoryForModel: does NOT append a system-notification nudge while genuinely waiting (no later user message)", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
  ];
  const normalized = normalizeHistoryForModel(history);
  assert(
    !normalized.some((e) =>
      e.type === "own_thought" &&
      "text" in e &&
      e.text.includes("Respond to the user's latest message")
    ),
    "must not inject the nudge when the user is not waiting on a reply",
  );
});

Deno.test("normalizeHistoryForModel: does NOT append nudge when later user message has already been answered", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
    participantUtteranceTurn({ name: "user", text: "what is 2 + 2?" }),
    ownUtteranceTurn("4"),
  ];
  const normalized = normalizeHistoryForModel(history);
  assert(
    !historyHasPendingDeferredUserWaitingNudge(normalized),
    "must not detect nudge when the later user message was answered",
  );
  assert(
    !normalized.some((e) =>
      e.type === "own_thought" &&
      "text" in e &&
      e.text.includes("Respond to the user's latest message")
    ),
    "must not inject the nudge when the user message has already been answered",
  );
});

Deno.test("normalizeHistoryForModel: does NOT append nudge for an earlier tool_call if an own_utterance already intervened before the latest user message", () => {
  const call = toolUseTurn({ name: "react_to_message", args: { emoji: "👍" } });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
    participantUtteranceTurn({ name: "user", text: "what is 2 + 2?" }),
    ownUtteranceTurn("4"),
    participantUtteranceTurn({ name: "user", text: "what is 3 + 3?" }),
  ];
  const normalized = normalizeHistoryForModel(history);
  assert(
    !historyHasPendingDeferredUserWaitingNudge(normalized),
    "must not detect nudge for a past tool_call that was already followed by an own_utterance",
  );
  assert(
    !normalized.some((e) =>
      e.type === "own_thought" &&
      "text" in e &&
      e.text.includes("Respond to the user's latest message")
    ),
    "must not inject the nudge when an earlier tool call has already been answered by an own utterance",
  );
});

// Anthropic hard-rejects any request where a tool_use id carries more than one
// tool_result ("each tool_use must have a single result"). Duplicate delivery
// of a background result can place two results for one call into persisted
// history; the model view must collapse them to a single result.
Deno.test("normalizeHistoryForModel: collapses duplicate tool_results for one tool_call into a single result", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
    toolResultTurn({ result: "first delivery", toolCallId: call.id }),
    toolResultTurn({ result: "duplicate delivery", toolCallId: call.id }),
    participantUtteranceTurn({ name: "user", text: "what happened?" }),
  ];
  const normalized = normalizeHistoryForModel(history);
  const resultsForCall = normalized.filter((e) =>
    e.type === "tool_result" && "toolCallId" in e && e.toolCallId === call.id
  );
  assertEquals(
    resultsForCall.length,
    1,
    `expected exactly one tool_result for ${call.id}, got ${resultsForCall.length}`,
  );
  assertEquals(
    resultsForCall[0].type === "tool_result" && resultsForCall[0].result,
    "first delivery",
    "the chronologically first delivered result must win",
  );
});

Deno.test("normalizeHistoryForModel: does NOT append nudge for ancient dangling tool call when subsequent turns are answered and a proactive task runs", () => {
  const danglingCall = toolUseTurn({
    name: "run_command",
    args: { command: "some_old_command" },
  });
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "hello" }),
    danglingCall,
    participantUtteranceTurn({ name: "user", text: "what events are there?" }),
    ownUtteranceTurn("Here are the events..."),
    ownThoughtTurn("PROACTIVE TASK: send daily digest"),
  ];
  const normalized = normalizeHistoryForModel(history);
  assert(
    !historyHasPendingDeferredUserWaitingNudge(normalized),
    "must not detect nudge during proactive task when all user messages are answered",
  );
  assert(
    !normalized.some((e) =>
      e.type === "own_thought" &&
      "text" in e &&
      e.text.includes("Respond to the user's latest message")
    ),
    "must not inject nudge during proactive tasks",
  );
});

Deno.test("normalizeHistoryForModel: a real result for a late-resolving deferred call still matches (non-destructive)", () => {
  const call = toolUseTurn({ name: "timeout-wakeup", args: { ms: 5000 } });
  const realResult: HistoryEvent = {
    type: "tool_result",
    isOwn: true,
    id: "real-result",
    timestamp: Date.now(),
    result: "TIMEOUT WAKEUP (5 seconds elapsed)",
    toolCallId: call.id,
  };
  // Simulates the deferred tool resolving on a later turn, after the user spoke.
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "please wait" }),
    call,
    participantUtteranceTurn({ name: "user", text: "are you there?" }),
    ownUtteranceTurn("Yes, still waiting on the task."),
    realResult,
  ];
  const normalized = normalizeHistoryForModel(history);
  const results = normalized.filter((e) =>
    e.type === "tool_result" && "toolCallId" in e && e.toolCallId === call.id
  );
  assertEquals(
    results.length,
    1,
    "the real result must be used, not synthesized",
  );
  assert(
    "result" in results[0] && results[0].result.includes("TIMEOUT WAKEUP"),
    "the real deferred result must survive normalization",
  );
  assertEquals(
    normalized.at(-1)?.id,
    "real-result",
    "late-resolving deferred result must remain at its chronological arrival position at the tail",
  );
  assertEquals(
    normalized.at(-2)?.id,
    call.id,
    "deferred tool_call must be paired immediately before its late-resolving result at the tail",
  );
});

Deno.test("normalizeHistoryForModel: deferred tool_result stays after an intervening plain own_thought platform notification", () => {
  const call = toolUseTurn({ name: "run-query", args: { query: "status" } });
  const progressNote = ownThoughtTurn(
    "Background job is still running (50% complete).",
  );
  const realResult: HistoryEvent = {
    type: "tool_result",
    isOwn: true,
    id: "real-result",
    timestamp: Date.now(),
    result: "Job finished: 12 items matched.",
    toolCallId: call.id,
  };
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "run the query" }),
    call,
    progressNote,
    realResult,
  ];
  const normalized = normalizeHistoryForModel(history);
  assertEquals(
    normalized.map((e) => e.id),
    [history[0].id, progressNote.id, call.id, realResult.id],
    "plain platform notification must stay before the resolved [tool_call, tool_result] pair",
  );
  assertEquals(
    hasInterveningConversationTurn(history, 1, 3),
    true,
    "plain own_thought without modelMetadata must count as an intervening conversation turn",
  );
  assertEquals(
    groupToolCallPairs(history).map((g) => g.map((e) => e.id)),
    [[history[0].id], [progressNote.id], [call.id, realResult.id]],
  );
});

Deno.test("normalizeHistoryForModel: model thinking own_thought with modelMetadata does not count as an intervening conversation turn", () => {
  const call = toolUseTurn({ name: "lookup", args: { id: "1" } });
  const modelThought = ownThoughtTurnWithMetadata("Checking parameters.", {
    thoughtSignature: "sig-1",
  });
  const realResult: HistoryEvent = {
    type: "tool_result",
    isOwn: true,
    id: "res-1",
    timestamp: Date.now(),
    result: "Found item 1.",
    toolCallId: call.id,
  };
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "user", text: "look up item 1" }),
    call,
    modelThought,
    realResult,
  ];
  assertEquals(
    hasInterveningConversationTurn(history, 1, 3),
    false,
    "own_thought with modelMetadata must not be treated as an intervening conversation turn",
  );
  const normalized = normalizeHistoryForModel(history);
  assertEquals(
    normalized.map((e) => e.id),
    [history[0].id, call.id, realResult.id, modelThought.id],
  );
});

Deno.test("normalizeHistoryForModel: recent proactive task survives when participant replies afterwards", () => {
  const now = Date.now();
  const proactiveNote =
    "PROACTIVE TASK: You have a task to complete: User quota review requested";
  const history: HistoryEvent[] = [
    {
      ...ownThoughtTurn(proactiveNote),
      timestamp: now - 120_000,
    },
    {
      ...ownUtteranceTurn("You have a new update. Please reply here."),
      timestamp: now - 90_000,
    },
    {
      ...participantUtteranceTurn({ name: "user", text: "yes please" }),
      timestamp: now - 60_000,
    },
  ];
  const normalized = normalizeHistoryForModel(history);
  const found = normalized.some((e) =>
    e.type === "own_thought" && "text" in e && e.text === proactiveNote
  );
  assertEquals(
    found,
    true,
    "recent proactive task must survive across participant reply",
  );
});

Deno.test(
  "buildReq guarantees non-empty final user turn when participant utterance has empty text and no parts",
  () => {
    const events = [
      {
        type: "participant_utterance" as const,
        id: "u1",
        timestamp: 1000,
        name: "user",
        text: "hello",
        isOwn: false as const,
      },
      {
        type: "own_utterance" as const,
        id: "b1",
        timestamp: 2000,
        text: "hi there",
        isOwn: true as const,
      },
      {
        type: "participant_utterance" as const,
        id: "u2",
        timestamp: 3000,
        name: "user",
        text: "",
        attachments: [],
        isOwn: false as const,
      },
    ];
    const req = buildReq(ThinkingLevel.HIGH, "prompt", [], "UTC", undefined)(
      events,
    );
    const contents = req.contents as Content[];
    assertEquals(contents.length > 0, true);
    const lastContent = contents[contents.length - 1];
    assertEquals(lastContent.role, "user");
    assertEquals(
      Boolean(lastContent.parts && lastContent.parts.length > 0),
      true,
    );
  },
);

Deno.test(
  "runAbstractAgent aborts after callModel when shouldAbort becomes true while model call was in flight",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "First question" }),
    ];
    let aborted = false;
    let toolExecuted = false;
    const deferredTool = tool({
      name: "run_in_new_thread",
      description: "Run in new thread",
      parameters: z.object({}),
      handler: () => {
        toolExecuted = true;
        return Promise.resolve();
      },
    });
    await injectShouldAbort(() => Promise.resolve(aborted))(
      injectAccessHistory(() => Promise.resolve(history))(
        injectOutputEvent((e) => {
          history.push(e);
          return Promise.resolve();
        })(() =>
          runAbstractAgent(
            {
              maxIterations: 3,
              tools: [deferredTool],
              prompt: "You are a helpful assistant.",
              timezoneIANA: "UTC",
            },
            () => {
              aborted = true;
              return Promise.resolve([
                toolUseTurn({
                  id: "superseded-call",
                  name: "run_in_new_thread",
                  args: {},
                }),
                ownUtteranceTurn("Stale reply"),
              ]);
            },
          )
        ),
      ),
    )();
    assertEquals(
      toolExecuted,
      false,
      "Superseded run must not execute tool calls",
    );
    assertEquals(
      history.length,
      1,
      "Superseded run must not emit stale events to history",
    );
  },
);

Deno.test(
  "sanitizeHistorySkillsForModel preserves failed learn_skill error results instead of overwriting with skillLoadedResultText",
  () => {
    const failedCall = toolUseTurn({
      id: "learn-fail-1",
      name: learnSkillToolName,
      args: { skillName: "missing-skill" },
    });
    const failedResult = toolResultTurn({
      toolCallId: failedCall.id,
      result: 'Skill "missing-skill" not found. Available skills: web',
    });
    const okCall = toolUseTurn({
      id: "learn-ok-1",
      name: learnSkillToolName,
      args: { skillName: "web" },
    });
    const okResult = toolResultTurn({
      toolCallId: okCall.id,
      result: skillLearnedSuccessMessage("web"),
    });
    const sanitized = sanitizeHistorySkillsForModel([
      participantUtteranceTurn({ name: "user", text: "use missing-skill" }),
      failedCall,
      failedResult,
      okCall,
      okResult,
    ]);
    const sanitizedFailed = sanitized.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === failedCall.id,
    );
    const sanitizedOk = sanitized.find(
      (e): e is Extract<HistoryEvent, { type: "tool_result" }> =>
        e.type === "tool_result" && e.toolCallId === okCall.id,
    );
    assertEquals(
      sanitizedFailed?.result,
      'Skill "missing-skill" not found. Available skills: web',
    );
    assertEquals(sanitizedOk?.result, skillLoadedResultText);
  },
);

Deno.test(
  "normalizeHistoryForModel filters out stale safety block utterances from prior turns while keeping current turn safety block",
  () => {
    const history: HistoryEvent[] = [
      {
        ...participantUtteranceTurn({ name: "user", text: "first turn" }),
        timestamp: 1000,
      },
      {
        ...ownUtteranceTurn(safetyWarningText),
        timestamp: 2000,
      },
      {
        ...participantUtteranceTurn({ name: "user", text: "second turn" }),
        timestamp: 3000,
      },
    ];
    const normalized = normalizeHistoryForModel(history);
    assertEquals(
      normalized.some(
        (e) => e.type === "own_utterance" && e.text === safetyWarningText,
      ),
      false,
      "Stale safety block utterance from prior turn must be stripped from normalized history",
    );
  },
);

Deno.test(
  "coerceArgs parses stringified JSON arrays while still wrapping plain strings",
  () => {
    const schema = z.toJSONSchema(
      z.object({
        items: z.array(z.string()),
        single: z.array(z.string()),
      }),
    );
    const { args, corrections } = coerceArgs(schema, {
      items: '["one", "two"]',
      single: "plain",
    });
    assertEquals(args, { items: ["one", "two"], single: ["plain"] });
    assertEquals(corrections, [
      jsonArrayParseCorrection("items"),
      arrayWrapCorrection("single"),
    ]);
  },
);

Deno.test(
  "skillUnlearnedSkippedMessage reports not_active as already inactive without claiming left active",
  () => {
    const notActiveMsg = skillUnlearnedSkippedMessage("lookup", "not_active");
    assert(
      !notActiveMsg.includes(skillUnlearnSkippedMarkerText),
      `not_active message must not say left active. Got: "${notActiveMsg}"`,
    );
    assert(notActiveMsg.includes(skillUnlearnAlreadyInactiveMarkerText));
    const stillInUseMsg = skillUnlearnedSkippedMessage(
      "lookup",
      "still_in_use",
    );
    assert(stillInUseMsg.includes(skillUnlearnSkippedMarkerText));
  },
);

Deno.test(
  "formatInternalSentTimestamp includes weekday and round-trips through strip helpers alongside legacy timestamps",
  () => {
    const ts = Date.UTC(2026, 11, 13, 16, 14, 0);
    const formatted = formatInternalSentTimestamp(ts, "UTC");
    assert(
      formatted.startsWith("Sun,"),
      `Expected weekday prefix in formatted timestamp, got: "${formatted}"`,
    );
    const tagged = appendInternalSentTimestamp("hello world", ts, "UTC");
    assertEquals(hasInternalSentTimestampSuffix(tagged), true);
    assertEquals(stripInternalSentTimestampSuffix(tagged), "hello world");
    assertEquals(
      stripAllInternalSentTimestamps(`${tagged} | ${tagged}`),
      "hello world | hello world",
    );
    const legacy = "hello world — sent Mar 30, 2026, 3:12 PM";
    assertEquals(hasInternalSentTimestampSuffix(legacy), true);
    assertEquals(stripInternalSentTimestampSuffix(legacy), "hello world");
  },
);
