import { assert, assertEquals } from "@std/assert";
import { z } from "zod/v4";
import {
  type AudioSession,
  type AudioSessionEvent,
  createDuplexPair,
  injectGeminiToken,
  runAgent,
  type Skill,
  tool,
} from "../mod.ts";
import {
  collectAllAudioTools,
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
    toolResponses: [] as Array<{ id: string; name: string; response: unknown }>,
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
