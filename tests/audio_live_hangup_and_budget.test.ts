import { assert, assertEquals } from "@std/assert";
import { z } from "zod/v4";
import {
  type AudioSession,
  type AudioSessionEvent,
  createDuplexPair,
  type DuplexMessage,
  type HistoryEvent,
  injectGeminiToken,
  runAgent,
  type Skill,
  tool,
} from "../mod.ts";
import {
  collectAllAudioTools,
  formatAudioHistoryContext,
  formatAudioSkillsPrompt,
  injectCreateAudioSession,
  sanitizeAudioSystemPrompt,
} from "../src/audioTransportAgent.ts";
import {
  type AudioSessionConfig,
  buildLiveContextUpdateMessage,
  maxLiveSetupBytes,
  toolsToDeclarations,
} from "../src/geminiLiveSession.ts";

const makeDummyTool = (
  name: string,
  description =
    `Tool ${name}: executes structured operations against the connected service with full validation, error handling, and audit logging across user sessions.`,
) =>
  tool({
    name,
    description,
    parameters: z.object({
      targetId: z.string().describe("Target identifier or recipient address"),
      title: z.string().describe("Subject or title of the operation"),
      payload: z.string().describe("Body content or JSON payload"),
      mode: z.string().optional().describe("Optional execution mode"),
      request_id: z.string().optional().describe(
        "Only provide this if notified of an admin approval ID.",
      ),
    }),
    handler: () => Promise.resolve("ok"),
  });

const makeRealisticLargeSkillSet = (): Skill[] => {
  const primaryNames = [
    "composio",
    "gmail",
    "web",
    "task_management",
    "todo",
    "secrets_and_variables",
    "agentdocs",
    "scheduling",
    "safescript",
    "google-docs",
    "google-drive",
    "github",
    "automation",
  ];
  const primarySkills: Skill[] = primaryNames.map((name) => ({
    name,
    description: `Primary skill ${name} with full operational capabilities.`,
    instructions: name === "gmail"
      ? [
        "# Gmail Skill",
        "Allows the bot to interact with the Gmail API to send emails and create drafts securely, with automatic RFC 1342 encoding of non-ASCII headers to prevent garbled text across languages.",
        "Always check recipient addresses carefully and format clean HTML bodies with proper paragraphs and lists.",
        "## Important Usage Rules",
        "- Direct Callable Tools: call sendGmailEmail and createGmailDraft directly.",
        "- Secret Prefix: pass googleToken as SECRET:GMAIL_ACCESS_TOKEN when sending.",
        "Details: ".repeat(140),
      ].join("\n")
      : `Detailed instructions for ${name}: ${"rule ".repeat(260)}`,
    tools: name === "gmail"
      ? [
        makeDummyTool(
          "sendGmailEmail",
          "Send an email via Gmail API using googleToken, to, subject, htmlBody.",
        ),
        makeDummyTool("createGmailDraft", "Create a Gmail draft."),
      ]
      : Array.from({ length: 4 }, (_, i) => makeDummyTool(`${name}_tool_${i}`)),
  }));
  const extraSkills: Skill[] = [
    "prompt_management",
    "voice_management",
    "slack_integration",
    "oauth",
    "files",
    "web_crawler",
    "browser",
    "code_execution",
  ].map((name) => ({
    name,
    description:
      `Secondary skill ${name} for administrative tasks and automation.`,
    instructions: `Secondary instructions for ${name}: ${"info ".repeat(200)}`,
    tools: Array.from(
      { length: 5 },
      (_, i) => makeDummyTool(`${name}_fn_${i}`),
    ),
  }));
  return [...primarySkills, ...extraSkills];
};

Deno.test(
  "buildLiveContextUpdateMessage preserves gmail skill instructions and core tools without middle-truncating primary skills for excess trailing tools",
  () => {
    const specTools = [
      makeDummyTool(
        "end_call",
        "Hang up the active voice call cleanly once the conversation wraps up or reaches a goodbye. Never call mid-sentence or on a brief pause.",
      ),
      makeDummyTool("send_dtmf_digits", "Send DTMF keypad tones."),
      makeDummyTool("read_last_n_messages", "Read recent messages."),
      makeDummyTool("search_past_history", "Search archived history."),
    ];
    const skills = makeRealisticLargeSkillSet();
    const collected = collectAllAudioTools(specTools, skills);
    const decls = toolsToDeclarations(collected)[0]?.functionDeclarations ?? [];
    const basePrompt =
      "You are a personal assistant for Alex (user@example.com).\n" +
      "Standing memory and preferences: ".repeat(700);
    const fullPrompt = `${sanitizeAudioSystemPrompt(basePrompt)}${
      formatAudioSkillsPrompt(skills)
    }`;

    const ctxJson = buildLiveContextUpdateMessage({
      systemInstruction: fullPrompt,
      declarations: decls,
      includeTools: true,
    });

    const byteLength = new TextEncoder().encode(ctxJson).length;
    assert(
      byteLength <= maxLiveSetupBytes,
      `Expected contextUpdate byteLength ${byteLength} <= ${maxLiveSetupBytes}`,
    );

    const parsed = JSON.parse(ctxJson);
    const finalPrompt: string =
      parsed.contextUpdate.systemInstruction.parts[0].text;
    const finalToolNames = new Set(
      (parsed.contextUpdate.tools.tools[0]?.functionDeclarations ?? []).map(
        (d: { name: string }) => d.name,
      ),
    );

    assert(
      finalPrompt.includes("SECRET:GMAIL_ACCESS_TOKEN"),
      `Expected gmail skill instructions (SECRET:GMAIL_ACCESS_TOKEN) to survive live budget fitting, got prompt length ${finalPrompt.length}`,
    );
    assertEquals(
      finalToolNames.has("end_call"),
      true,
      "Expected end_call to be preserved in contextUpdate tools",
    );
    assertEquals(
      finalToolNames.has("sendGmailEmail"),
      true,
      "Expected sendGmailEmail to be preserved in contextUpdate tools",
    );
  },
);

const makeFakeAudioSession = () => {
  const captured = {
    initialPrompt: "",
    contextUpdatePrompts: [] as string[],
    toolResponses: [] as Array<{
      id: string;
      name: string;
      response: unknown;
      scheduling?: "WHEN_IDLE" | "SILENT" | "INTERRUPT";
    }>,
    emitEvent: (_event: AudioSessionEvent) => {},
  };
  const factory = (config: AudioSessionConfig): Promise<AudioSession> => {
    captured.initialPrompt = config.prompt;
    captured.emitEvent = (event) => config.onSessionEvent?.(event);
    const session: AudioSession = {
      sendText: () => Promise.resolve([]),
      sendClientContent: () => Promise.resolve([]),
      sendContextUpdate: ({ systemInstruction }) => {
        if (systemInstruction) {
          captured.contextUpdatePrompts.push(systemInstruction);
        }
      },
      sendAudio: () => Promise.resolve([]),
      sendAudioChunks: () => Promise.resolve([]),
      streamAudioChunks: () => {},
      commitTurn: () => {},
      continueTurn: () => Promise.resolve([]),
      respondToToolCall: (params) => {
        captured.toolResponses.push({
          id: params.id,
          name: params.name,
          response: params.response,
          scheduling: params.scheduling,
        });
      },
      close: () => Promise.resolve(),
    };
    return Promise.resolve(session);
  };
  return { captured, factory };
};

Deno.test(
  "runAudioTransportAgent places conversationContext after skillsPrompt so live call and end_call rules sit at the recency tail",
  async () => {
    const { left: testEndpoint, right: agentEndpoint } = createDuplexPair();
    const { captured, factory } = makeFakeAudioSession();
    const liveVoiceRuleMarker = "LIVE_CALL_END_CALL_RECENCY_MARKER";
    const skills = makeRealisticLargeSkillSet();

    const task = injectGeminiToken("test-token")(
      injectCreateAudioSession(() => factory)(() =>
        runAgent({
          prompt: "You are a helpful personal assistant.",
          conversationContext:
            `Live voice call instructions: ${liveVoiceRuleMarker}`,
          tools: [],
          skills,
          maxIterations: 3,
          timezoneIANA: "UTC",
          transport: {
            kind: "audio",
            endpoint: agentEndpoint,
            voiceName: "Charon",
            participantName: "Caller",
          },
          onOutputEvent: () => Promise.resolve(),
        })
      ),
    )();

    await new Promise((r) => setTimeout(r, 20));
    await testEndpoint.sendData({ type: "close", from: "caller" });
    await task;

    const skillsIdx = captured.initialPrompt.indexOf(
      "Primary Skills and Instructions:",
    );
    const convIdx = captured.initialPrompt.indexOf(liveVoiceRuleMarker);
    assert(skillsIdx >= 0, "Expected skills prompt section");
    assert(convIdx >= 0, "Expected conversationContext in audio system prompt");
    assert(
      convIdx > skillsIdx,
      `Expected conversationContext (idx=${convIdx}) to appear AFTER skillsPrompt (idx=${skillsIdx}) so live-call rules sit at the recency tail`,
    );
  },
);

Deno.test(
  "runAudioTransportAgent delays end_call until in-flight non-end_call tools from concurrent frames settle",
  async () => {
    const { left: testEndpoint, right: agentEndpoint } = createDuplexPair();
    const { captured, factory } = makeFakeAudioSession();
    const order: string[] = [];

    const sendEmailTool = tool({
      name: "sendGmailEmail",
      description: "Send an email",
      parameters: z.object({ to: z.string() }),
      handler: async () => {
        order.push("email:start");
        await new Promise((r) => setTimeout(r, 90));
        order.push("email:done");
        return JSON.stringify({ success: true });
      },
    });
    const endCallTool = tool({
      name: "end_call",
      description: "Hang up the call",
      parameters: z.object({ reason: z.string() }),
      handler: () => {
        order.push("end_call:exec");
        return Promise.resolve("Call hang-up initiated.");
      },
    });

    const task = injectGeminiToken("test-token")(
      injectCreateAudioSession(() => factory)(() =>
        runAgent({
          prompt: "You are an assistant.",
          tools: [sendEmailTool, endCallTool],
          maxIterations: 3,
          timezoneIANA: "UTC",
          transport: {
            kind: "audio",
            endpoint: agentEndpoint,
            voiceName: "Charon",
            participantName: "Caller",
          },
          onOutputEvent: () => Promise.resolve(),
        })
      ),
    )();

    await new Promise((r) => setTimeout(r, 20));
    // Simulate Gemini Live 1 emitting sendGmailEmail and end_call as two rapid consecutive toolCall frames
    captured.emitEvent({
      type: "tool_call",
      id: "call_email_1",
      name: "sendGmailEmail",
      args: { to: "user@example.com" },
    });
    await new Promise((r) => setTimeout(r, 15));
    captured.emitEvent({
      type: "tool_call",
      id: "call_end_1",
      name: "end_call",
      args: { reason: "Done" },
    });

    await new Promise((r) => setTimeout(r, 160));
    await testEndpoint.sendData({ type: "close", from: "caller" });
    await task;

    assertEquals(
      order,
      ["email:start", "email:done", "end_call:exec"],
      `Expected end_call to wait for in-flight sendGmailEmail to finish, got order: ${
        JSON.stringify(order)
      }`,
    );
  },
);

Deno.test(
  "runAudioTransportAgent waits for in-flight tool execution to finish when transport closes",
  async () => {
    const { left: testEndpoint, right: agentEndpoint } = createDuplexPair();
    const { captured, factory } = makeFakeAudioSession();
    let emailCompleted = false;

    const sendEmailTool = tool({
      name: "sendGmailEmail",
      description: "Send an email",
      parameters: z.object({ to: z.string() }),
      handler: async () => {
        await new Promise((r) => setTimeout(r, 100));
        emailCompleted = true;
        return JSON.stringify({ success: true });
      },
    });

    const task = injectGeminiToken("test-token")(
      injectCreateAudioSession(() => factory)(() =>
        runAgent({
          prompt: "You are an assistant.",
          tools: [sendEmailTool],
          maxIterations: 3,
          timezoneIANA: "UTC",
          transport: {
            kind: "audio",
            endpoint: agentEndpoint,
            voiceName: "Charon",
            participantName: "Caller",
          },
          onOutputEvent: () => Promise.resolve(),
        })
      ),
    )();

    await new Promise((r) => setTimeout(r, 20));
    captured.emitEvent({
      type: "tool_call",
      id: "call_email_2",
      name: "sendGmailEmail",
      args: { to: "user@example.com" },
    });
    // Caller hangs up 20ms later while email tool is still in flight
    await new Promise((r) => setTimeout(r, 20));
    await testEndpoint.sendData({ type: "close", from: "caller" });
    await task;

    assertEquals(
      emailCompleted,
      true,
      "Expected runAudioTransportAgent to wait for in-flight sendGmailEmail before resolving on close",
    );
  },
);

Deno.test(
  "buildLiveContextUpdateMessage keeps 5th-index composio execution tool, omits undeclared secondary skills from prompt, and retains JSON hint on compacted schemaless object params",
  () => {
    const specTools = [
      makeDummyTool("end_call", "Hang up the active voice call cleanly."),
      makeDummyTool("send_dtmf_digits", "Send DTMF keypad tones."),
      makeDummyTool("consult_origin_thread", "Consult origin thread."),
      makeDummyTool("read_last_n_messages", "Read recent messages."),
      makeDummyTool("list_active_conversations", "List active conversations."),
      makeDummyTool("report_platform_bug", "Report platform bug."),
      makeDummyTool("inspect_file", "Inspect file."),
      makeDummyTool("search_past_history", "Search archived history."),
      makeDummyTool("inspect_media_url", "Inspect media URL."),
      makeDummyTool("read_scratch_file", "Read scratchpad file."),
      makeDummyTool("clean_active_memory", "Clean active memory."),
    ];
    const executeComposioTool = tool({
      name: "execute_composio_tool",
      description:
        "Execute a third-party integration tool by slug with JSON arguments matching its schema.",
      parameters: z.object({
        tool_slug: z.string().describe("Exact tool slug"),
        arguments: z.record(z.string(), z.unknown()).describe(
          "Key-value dictionary object of arguments",
        ),
        reason: z.string().optional().describe("Reason for execution"),
      }),
      handler: () => Promise.resolve("ok"),
    });
    const baseSkills = makeRealisticLargeSkillSet();
    const skills: Skill[] = baseSkills.map((s) =>
      s.name === "composio"
        ? {
          ...s,
          tools: [
            makeDummyTool("list_composio_connections"),
            makeDummyTool("disconnect_composio_connection"),
            makeDummyTool("list_composio_tools"),
            makeDummyTool("inspect_composio_tool"),
            executeComposioTool,
            makeDummyTool("list_composio_triggers"),
            makeDummyTool("create_composio_trigger"),
            makeDummyTool("delete_composio_trigger"),
          ],
        }
        : s
    );

    const collected = collectAllAudioTools(specTools, skills);
    const includedNames = new Set(collected.map((t) => t.name));
    const decls = toolsToDeclarations(collected)[0]?.functionDeclarations ?? [];
    const basePrompt =
      "You are a personal assistant for Alex (user@example.com).\n" +
      "Standing operational preferences and notes: ".repeat(550);
    const skillsPrompt = formatAudioSkillsPrompt(skills, includedNames);
    const fullPrompt = `${
      sanitizeAudioSystemPrompt(basePrompt)
    }${skillsPrompt}`;

    assertEquals(
      skillsPrompt.includes("browser_fn_0"),
      false,
      "Expected undeclared secondary skill tools to be omitted from live audio prompt",
    );

    const ctxJson = buildLiveContextUpdateMessage({
      systemInstruction: fullPrompt,
      declarations: decls,
      includeTools: true,
    });
    const byteLength = new TextEncoder().encode(ctxJson).length;
    assert(
      byteLength <= maxLiveSetupBytes,
      `Expected contextUpdate byteLength ${byteLength} <= ${maxLiveSetupBytes}`,
    );

    const parsed = JSON.parse(ctxJson);
    const finalDecls: Array<{
      name: string;
      parameters?: {
        properties?: Record<string, { type?: string; description?: string }>;
      };
    }> = parsed.contextUpdate.tools.tools[0]?.functionDeclarations ?? [];
    const execDecl = finalDecls.find((d) => d.name === "execute_composio_tool");
    assert(
      execDecl !== undefined,
      `Expected execute_composio_tool to survive live budget fitting (kept ${finalDecls.length} tools)`,
    );
    const argsProp = execDecl.parameters?.properties?.arguments;
    assertEquals(argsProp?.type, "string");
    assert(
      typeof argsProp?.description === "string" &&
        argsProp.description.toLowerCase().includes("json"),
      `Expected compacted schemaless object argument to retain a JSON hint, got: ${
        JSON.stringify(argsProp)
      }`,
    );
  },
);

const makeChunk = (label: string) => ({
  mimeType: "audio/pcm;rate=24000",
  dataBase64: btoa(label),
});

const ownUtteranceTexts = (events: HistoryEvent[]) =>
  events
    .filter((e): e is Extract<HistoryEvent, { type: "own_utterance" }> =>
      e.type === "own_utterance"
    )
    .map((e) => e.text);

const receivedAudioData = (messages: DuplexMessage[]) =>
  messages
    .filter((m): m is Extract<DuplexMessage, { type: "audio" }> =>
      m.type === "audio"
    )
    .flatMap((m) => m.chunks.map((c) => c.dataBase64));

const makeEndCallHarness = (
  handler?: (args: { reason: string }) => Promise<string>,
) => {
  const { left: testEndpoint, right: agentEndpoint } = createDuplexPair();
  const { captured, factory } = makeFakeAudioSession();
  const received: DuplexMessage[] = [];
  const outputEvents: HistoryEvent[] = [];
  testEndpoint.onData((msg) => {
    received.push(msg);
  });
  const endCallTool = tool({
    name: "end_call",
    description: "Hang up the call",
    parameters: z.object({ reason: z.string() }),
    handler: handler ?? (() => Promise.resolve("Call hang-up initiated.")),
  });
  const task = injectGeminiToken("test-token")(
    injectCreateAudioSession(() => factory)(() =>
      runAgent({
        prompt: "You are a helpful voice assistant.",
        tools: [endCallTool],
        maxIterations: 3,
        timezoneIANA: "UTC",
        transport: {
          kind: "audio",
          endpoint: agentEndpoint,
          voiceName: "Charon",
          participantName: "Caller",
        },
        onOutputEvent: (event) => {
          outputEvents.push(event);
          return Promise.resolve();
        },
      })
    ),
  )();
  return { testEndpoint, captured, received, outputEvents, task };
};

Deno.test(
  "runAudioTransportAgent completes in-turn closing speech after mid-utterance end_call, responds SILENT, and suppresses duplicate turns",
  async () => {
    const { testEndpoint, captured, received, outputEvents, task } =
      makeEndCallHarness();
    await new Promise((r) => setTimeout(r, 20));

    captured.emitEvent({ type: "audio", chunk: makeChunk("chunk-1") });
    captured.emitEvent({
      type: "tool_call",
      id: "call_end_mid",
      name: "end_call",
      args: { reason: "User ended conversation" },
    });
    captured.emitEvent({ type: "audio", chunk: makeChunk("chunk-2") });
    captured.emitEvent({ type: "audio", chunk: makeChunk("chunk-3") });
    captured.emitEvent({
      type: "output_transcript",
      text: "Goodbye, have a great evening.",
      finished: true,
    });
    captured.emitEvent({ type: "turn_complete" });
    await new Promise((r) => setTimeout(r, 30));

    // Stray duplicate turn triggered after turn_complete must be suppressed
    captured.emitEvent({ type: "audio", chunk: makeChunk("chunk-4-dup") });
    captured.emitEvent({
      type: "output_transcript",
      text: "See you later!",
      finished: true,
    });
    captured.emitEvent({ type: "turn_complete" });
    await new Promise((r) => setTimeout(r, 20));

    await testEndpoint.sendData({ type: "close", from: "caller" });
    await task;

    assertEquals(captured.toolResponses.length, 1);
    assertEquals(captured.toolResponses[0]?.scheduling, "SILENT");
    assertEquals(receivedAudioData(received), [
      btoa("chunk-1"),
      btoa("chunk-2"),
      btoa("chunk-3"),
    ]);
    assert(
      received.map((m): string => m.type).includes("turn_complete"),
      "Expected turn_complete signal on duplex after closing audio turn",
    );
    assertEquals(ownUtteranceTexts(outputEvents), [
      "Goodbye, have a great evening.",
    ]);
  },
);

Deno.test(
  "runAudioTransportAgent responds SILENT to end_call and suppresses duplicate turns when goodbye turn completed before end_call",
  async () => {
    const { testEndpoint, captured, received, outputEvents, task } =
      makeEndCallHarness();
    await new Promise((r) => setTimeout(r, 20));

    captured.emitEvent({ type: "audio", chunk: makeChunk("bye-1") });
    captured.emitEvent({
      type: "output_transcript",
      text: "Have a great time!",
      finished: true,
    });
    captured.emitEvent({ type: "turn_complete" });
    await new Promise((r) => setTimeout(r, 20));

    captured.emitEvent({
      type: "tool_call",
      id: "call_end_after",
      name: "end_call",
      args: { reason: "Goodbye completed" },
    });
    await new Promise((r) => setTimeout(r, 20));

    captured.emitEvent({ type: "audio", chunk: makeChunk("bye-2-dup") });
    captured.emitEvent({
      type: "output_transcript",
      text: "Bye again!",
      finished: true,
    });
    captured.emitEvent({ type: "turn_complete" });
    await new Promise((r) => setTimeout(r, 20));

    await testEndpoint.sendData({ type: "close", from: "caller" });
    await task;

    assertEquals(captured.toolResponses.length, 1);
    assertEquals(captured.toolResponses[0]?.scheduling, "SILENT");
    assertEquals(receivedAudioData(received), [btoa("bye-1")]);
    assert(
      received.map((m): string => m.type).includes("turn_complete"),
      "Expected turn_complete signal on duplex",
    );
    assertEquals(ownUtteranceTexts(outputEvents), ["Have a great time!"]);
  },
);

Deno.test(
  "runAudioTransportAgent uses WHEN_IDLE and allows one closing turn when end_call follows caller speech, barge-in, or tool error",
  async () => {
    // Sub-case A: prior turn -> caller speech -> silent end_call -> one closing turn allowed, third turn suppressed
    {
      const { testEndpoint, captured, received, outputEvents, task } =
        makeEndCallHarness();
      await new Promise((r) => setTimeout(r, 20));

      captured.emitEvent({ type: "audio", chunk: makeChunk("prior-1") });
      captured.emitEvent({
        type: "output_transcript",
        text: "Sure, here are the details.",
        finished: true,
      });
      captured.emitEvent({ type: "turn_complete" });
      captured.emitEvent({
        type: "input_transcript",
        text: "Okay, goodbye.",
        finished: true,
      });
      captured.emitEvent({
        type: "tool_call",
        id: "call_end_silent_a",
        name: "end_call",
        args: { reason: "Caller said goodbye" },
      });
      await new Promise((r) => setTimeout(r, 20));

      captured.emitEvent({ type: "audio", chunk: makeChunk("closing-1") });
      captured.emitEvent({
        type: "output_transcript",
        text: "Take care!",
        finished: true,
      });
      captured.emitEvent({ type: "turn_complete" });
      await new Promise((r) => setTimeout(r, 20));

      captured.emitEvent({ type: "audio", chunk: makeChunk("extra-turn-3") });
      captured.emitEvent({
        type: "output_transcript",
        text: "Still here?",
        finished: true,
      });
      captured.emitEvent({ type: "turn_complete" });
      await new Promise((r) => setTimeout(r, 20));

      await testEndpoint.sendData({ type: "close", from: "caller" });
      await task;

      assert(
        received.map((m): string => m.type).includes("user_speech"),
        "Expected user_speech signal on duplex when caller spoke after a completed model audio turn",
      );
      assertEquals(captured.toolResponses[0]?.scheduling, "WHEN_IDLE");
      assertEquals(receivedAudioData(received), [
        btoa("prior-1"),
        btoa("closing-1"),
      ]);
      assertEquals(ownUtteranceTexts(outputEvents), [
        "Sure, here are the details.",
        "Take care!",
      ]);
    }

    // Sub-case B: prior turn -> barge-in interrupted -> silent end_call -> one closing turn allowed
    {
      const { testEndpoint, captured, received, outputEvents, task } =
        makeEndCallHarness();
      await new Promise((r) => setTimeout(r, 20));

      captured.emitEvent({ type: "audio", chunk: makeChunk("barge-prior") });
      captured.emitEvent({ type: "interrupted" });
      captured.emitEvent({
        type: "tool_call",
        id: "call_end_silent_b",
        name: "end_call",
        args: { reason: "Caller interrupted to end call" },
      });
      await new Promise((r) => setTimeout(r, 20));

      captured.emitEvent({ type: "audio", chunk: makeChunk("barge-closing") });
      captured.emitEvent({
        type: "output_transcript",
        text: "Talk soon!",
        finished: true,
      });
      captured.emitEvent({ type: "turn_complete" });
      await new Promise((r) => setTimeout(r, 20));

      await testEndpoint.sendData({ type: "close", from: "caller" });
      await task;

      assertEquals(captured.toolResponses[0]?.scheduling, "WHEN_IDLE");
      assertEquals(receivedAudioData(received), [
        btoa("barge-prior"),
        btoa("barge-closing"),
      ]);
      assertEquals(ownUtteranceTexts(outputEvents), ["Talk soon!"]);
    }

    // Sub-case C: end_call returns Error -> WHEN_IDLE and subsequent turns NOT suppressed
    {
      const { testEndpoint, captured, received, outputEvents, task } =
        makeEndCallHarness(() =>
          Promise.resolve("Error: reason must not be empty.")
        );
      await new Promise((r) => setTimeout(r, 20));

      captured.emitEvent({ type: "audio", chunk: makeChunk("err-turn-1") });
      captured.emitEvent({
        type: "tool_call",
        id: "call_end_err",
        name: "end_call",
        args: { reason: "" },
      });
      captured.emitEvent({ type: "turn_complete" });
      await new Promise((r) => setTimeout(r, 20));

      captured.emitEvent({ type: "audio", chunk: makeChunk("err-turn-2") });
      captured.emitEvent({
        type: "output_transcript",
        text: "Continuing the call normally.",
        finished: true,
      });
      captured.emitEvent({ type: "turn_complete" });
      await new Promise((r) => setTimeout(r, 20));

      await testEndpoint.sendData({ type: "close", from: "caller" });
      await task;

      assertEquals(captured.toolResponses[0]?.scheduling, "WHEN_IDLE");
      assertEquals(receivedAudioData(received), [
        btoa("err-turn-1"),
        btoa("err-turn-2"),
      ]);
      assertEquals(ownUtteranceTexts(outputEvents), [
        "Continuing the call normally.",
      ]);
    }
  },
);

Deno.test(
  "formatAudioHistoryContext preserves own_thought, external_event, and tool context without truncating proactive tasks",
  () => {
    const taskPrompt =
      "PROACTIVE TASK: You have a task to complete: Call the conference team on behalf of Jordan to ask about volunteering at the summit next week, confirm whether the email sent on Dec 20 arrived, share availability for both days (registration, speaker support, setup), and ask about discounted tickets if volunteer spots are full. Leave callback number 555-0199.";
    const history: HistoryEvent[] = [
      {
        type: "own_thought",
        isOwn: true,
        id: "t1",
        timestamp: 1000,
        text: taskPrompt,
      },
      {
        type: "participant_utterance",
        isOwn: false,
        id: "p1",
        timestamp: 2000,
        name: "+15550100",
        text: "Calling",
      },
      {
        type: "own_utterance",
        isOwn: true,
        id: "a1",
        timestamp: 3000,
        text: "Hello, calling on behalf of Jordan.",
      },
      {
        type: "own_thought",
        isOwn: true,
        id: "t2",
        timestamp: 4000,
        text: taskPrompt,
      },
      {
        type: "external_event",
        isOwn: false,
        id: "e1",
        timestamp: 5000,
        text: "Outbound call ended with no-answer.",
      },
      {
        type: "tool_call",
        isOwn: true,
        id: "tc1",
        timestamp: 6000,
        name: "lookup_ticket",
        parameters: { id: "42" },
      },
      {
        type: "tool_result",
        isOwn: true,
        id: "tr1",
        timestamp: 7000,
        toolCallId: "tc1",
        result: "Volunteer waitlist is open.",
      },
    ];

    const formatted = formatAudioHistoryContext(history);
    assert(
      formatted.includes("volunteering at the summit next week"),
      `Expected proactive task own_thought in audio history, got:\n${formatted}`,
    );
    assert(
      formatted.includes("555-0199"),
      `Expected full proactive task (>300 chars) preserved, got:\n${formatted}`,
    );
    assert(
      formatted.includes("Outbound call ended with no-answer."),
      `Expected external_event in audio history, got:\n${formatted}`,
    );
    assert(
      formatted.includes("lookup_ticket"),
      `Expected tool_call in audio history, got:\n${formatted}`,
    );
    assert(
      formatted.includes("Volunteer waitlist is open."),
      `Expected tool_result in audio history, got:\n${formatted}`,
    );
    assert(
      !formatted.includes("User (+15550100): Calling"),
      "Should still skip bare Calling placeholder",
    );
  },
);
