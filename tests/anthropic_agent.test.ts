import { assert, assertEquals } from "@std/assert";
import { pipe } from "gamla";
import {
  accessAnthropicModel,
  anthropicHaikuModelVersion,
  anthropicModelVersion,
  anthropicOpusModelVersion,
  type AnthropicRequestParams,
  type AnthropicResponseObject,
  anthropicSonnetModelVersion,
  type AnthropicStreamEvent,
  anthropicUsageToTokenUsage,
  buildAnthropicReq,
  hasAnthropicToken,
  type HistoryEvent,
  injectAccessHistory,
  injectAnthropicModel,
  injectAnthropicResponse,
  injectAnthropicResponseStream,
  injectAnthropicToken,
  injectMetadataStore,
  injectOutputEvent,
  injectTokenUsage,
  participantUtteranceTurn,
  runAgent,
  ThinkingLevel,
  thinkingLevelToAnthropicEffort,
  type TokenUsage,
  tool,
  toolResultTurn,
  toolUseTurn,
  z,
} from "../mod.ts";
import { encodeBase64 } from "../src/runtime.ts";

const noopMetadataStore = () => ({
  get: () => Promise.resolve(null),
  set: () => Promise.resolve(),
  mget: () => Promise.resolve([]),
});

const createAsyncStream = async function* (
  events: AnthropicStreamEvent[],
): AsyncIterable<AnthropicStreamEvent> {
  for (const event of events) {
    yield event;
  }
};

Deno.test("buildAnthropicReq uses latest models, ephemeral cache breakpoints, and ThinkingLevel effort mapping", async () => {
  assertEquals(anthropicOpusModelVersion, "claude-opus-5-6");
  assertEquals(anthropicSonnetModelVersion, "claude-sonnet-5-6");
  assertEquals(anthropicHaikuModelVersion, "claude-haiku-5-5");
  assertEquals(anthropicModelVersion, anthropicSonnetModelVersion);
  assertEquals(accessAnthropicModel(), anthropicSonnetModelVersion);

  assertEquals(thinkingLevelToAnthropicEffort(ThinkingLevel.MINIMAL), "low");
  assertEquals(thinkingLevelToAnthropicEffort(ThinkingLevel.LOW), "low");
  assertEquals(thinkingLevelToAnthropicEffort(ThinkingLevel.MEDIUM), "medium");
  assertEquals(thinkingLevelToAnthropicEffort(ThinkingLevel.HIGH), "high");
  assertEquals(thinkingLevelToAnthropicEffort(undefined), undefined);

  const weatherTool = tool({
    name: "get_weather",
    description: "Get weather",
    parameters: z.object({ city: z.string() }),
    handler: () => Promise.resolve("Sunny"),
  });
  const duplicateTool = tool({
    name: "get_weather",
    description: "Duplicate",
    parameters: z.object({ city: z.string() }),
    handler: () => Promise.resolve("Rainy"),
  });
  const events: HistoryEvent[] = [
    participantUtteranceTurn({ name: "Alice", text: "What is the weather?" }),
  ];

  const opusReq = await injectAnthropicModel(anthropicOpusModelVersion)(() =>
    buildAnthropicReq(
      "You are helpful.",
      [weatherTool, duplicateTool],
      undefined,
      "UTC",
      undefined,
      undefined,
      false,
      ThinkingLevel.HIGH,
    )(events)
  )();

  assertEquals(opusReq.model, anthropicOpusModelVersion);
  assertEquals(opusReq.system, [{
    type: "text",
    text: "You are helpful.",
    cache_control: { type: "ephemeral" },
  }]);
  assertEquals(opusReq.tools?.length, 1);
  assertEquals(opusReq.tools?.[0].name, "get_weather");
  assertEquals(opusReq.tools?.[0].cache_control, { type: "ephemeral" });
  assertEquals(opusReq.thinking, { type: "adaptive" });
  assertEquals(opusReq.output_config, { effort: "high" });
  const lastUserBlocks = opusReq.messages[opusReq.messages.length - 1].content;
  assert(Array.isArray(lastUserBlocks));
  assertEquals(
    lastUserBlocks[lastUserBlocks.length - 1],
    {
      type: "text",
      text: (lastUserBlocks[lastUserBlocks.length - 1] as { text: string })
        .text,
      cache_control: { type: "ephemeral" },
    },
  );

  const haikuLowReq = await injectAnthropicModel(anthropicHaikuModelVersion)(
    () =>
      buildAnthropicReq(
        "You are helpful.",
        [weatherTool],
        undefined,
        "UTC",
        1024,
        undefined,
        true,
        ThinkingLevel.LOW,
      )(events),
  )();

  assertEquals(haikuLowReq.model, anthropicHaikuModelVersion);
  assertEquals(haikuLowReq.thinking, undefined);
  assertEquals(haikuLowReq.output_config, undefined);
  assertEquals(haikuLowReq.tool_choice, { type: "none" });
});

Deno.test("buildAnthropicReq forwards image, PDF, and text attachments on participant messages and tool_result events", async () => {
  const txtBase64 = encodeBase64(new TextEncoder().encode("hello world"));
  const events: HistoryEvent[] = [
    participantUtteranceTurn({
      name: "Alice",
      text: "Inspect these",
      attachments: [
        {
          kind: "inline",
          mimeType: "application/pdf",
          dataBase64: "JVBERi0xLjQ=",
          caption: "spec.pdf",
        },
        {
          kind: "inline",
          mimeType: "text/plain",
          dataBase64: txtBase64,
          caption: "notes.txt",
        },
      ],
    }),
    toolUseTurn({ id: "call_1", name: "inspect_media", args: {} }),
    toolResultTurn({
      toolCallId: "call_1",
      result: "Captured screenshot",
      attachments: [
        {
          kind: "inline",
          mimeType: "image/jpg",
          dataBase64: "/9j/4AAQ=",
        },
        {
          kind: "inline",
          mimeType: "application/pdf",
          dataBase64: "JVBERi0xLjQ=",
          caption: "report.pdf",
        },
      ],
    }),
  ];

  const req = await buildAnthropicReq(
    "System",
    [],
    undefined,
    "UTC",
    undefined,
  )(events);

  const firstUser = req.messages[0];
  assert(Array.isArray(firstUser.content));
  assert(
    firstUser.content.some((b) =>
      b.type === "document" && b.source.type === "base64" &&
      b.source.media_type === "application/pdf"
    ),
  );
  assert(
    firstUser.content.some((b) =>
      b.type === "text" && b.text.includes("hello world")
    ),
  );

  const toolResultMsg = req.messages[2];
  assert(Array.isArray(toolResultMsg.content));
  const toolResultBlock = toolResultMsg.content[0];
  assertEquals(toolResultBlock.type, "tool_result");
  assert(
    toolResultBlock.type === "tool_result" &&
      Array.isArray(toolResultBlock.content) &&
      toolResultBlock.content.some((b) =>
        b.type === "image" && b.source.type === "base64" &&
        b.source.media_type === "image/jpeg"
      ),
  );
  assert(
    toolResultMsg.content.some((b) =>
      b.type === "document" && b.source.type === "base64" &&
      b.source.media_type === "application/pdf"
    ),
  );
});

Deno.test("anthropicUsageToTokenUsage rolls cache creation and cache read into promptTokenCount", () => {
  assertEquals(
    anthropicUsageToTokenUsage({
      input_tokens: 100,
      cache_creation_input_tokens: 50,
      cache_read_input_tokens: 200,
      output_tokens: 40,
    }),
    {
      promptTokenCount: 350,
      cachedContentTokenCount: 200,
      candidatesTokenCount: 40,
      totalTokenCount: 390,
    },
  );
});

Deno.test("runAgent with provider=anthropic reports token usage and executes tools in streaming and non-streaming modes", async () => {
  assertEquals(hasAnthropicToken(), false);
  assertEquals(
    await injectAnthropicToken("sk-ant-test")(() => hasAnthropicToken())(),
    true,
  );

  const nonStreamingRequests: AnthropicRequestParams[] = [];
  const recordedUsage: { usage: TokenUsage; model: string }[] = [];
  const history: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Ping" }),
  ];

  const pingTool = tool({
    name: "ping_service",
    description: "Ping a service",
    parameters: z.object({ target: z.string() }),
    handler: ({ target }) => Promise.resolve(`pong:${target}`),
  });

  let callCount = 0;
  const mockNonStreaming = (
    req: AnthropicRequestParams,
  ): Promise<AnthropicResponseObject> => {
    nonStreamingRequests.push(req);
    callCount++;
    if (callCount === 1) {
      return Promise.resolve({
        content: [
          { type: "thinking", thinking: "Calling ping tool" },
          {
            type: "tool_use",
            id: "toolu_1",
            name: "ping_service",
            input: { target: "api" },
          },
        ],
        usage: {
          input_tokens: 120,
          cache_creation_input_tokens: 80,
          cache_read_input_tokens: 0,
          output_tokens: 25,
        },
      });
    }
    return Promise.resolve({
      content: [{ type: "text", text: "Service replied pong:api." }],
      usage: {
        input_tokens: 30,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 200,
        output_tokens: 12,
      },
    });
  };

  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectAnthropicModel(anthropicOpusModelVersion),
    injectAnthropicResponse(mockNonStreaming),
    injectTokenUsage((usage, model) => {
      recordedUsage.push({ usage, model });
    }),
    injectAccessHistory(() => Promise.resolve(history)),
    injectOutputEvent((event) => {
      history.push(event);
      return Promise.resolve();
    }),
  )(() =>
    runAgent({
      provider: "anthropic",
      prompt: "You are a concise helper.",
      tools: [pingTool],
      maxIterations: 4,
      timezoneIANA: "UTC",
      disableStreaming: true,
      thinkingLevel: ThinkingLevel.MEDIUM,
    })
  )();

  assertEquals(nonStreamingRequests.length, 2);
  assertEquals(nonStreamingRequests[0].model, anthropicOpusModelVersion);
  assertEquals(nonStreamingRequests[0].output_config, { effort: "medium" });
  assertEquals(recordedUsage.length, 2);
  assertEquals(recordedUsage[0], {
    model: anthropicOpusModelVersion,
    usage: {
      promptTokenCount: 200,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 25,
      totalTokenCount: 225,
    },
  });
  assertEquals(recordedUsage[1], {
    model: anthropicOpusModelVersion,
    usage: {
      promptTokenCount: 230,
      cachedContentTokenCount: 200,
      candidatesTokenCount: 12,
      totalTokenCount: 242,
    },
  });
  assert(
    history.some((e) =>
      e.type === "own_utterance" && e.text.includes("pong:api")
    ),
  );

  // Streaming path with usage across message_start + message_delta
  const streamHistory: HistoryEvent[] = [
    participantUtteranceTurn({ name: "User", text: "Hi" }),
  ];
  const streamUsage: { usage: TokenUsage; model: string }[] = [];
  const streamedChunks: string[] = [];

  await pipe(
    injectMetadataStore(noopMetadataStore),
    injectAnthropicModel(anthropicHaikuModelVersion),
    injectAnthropicResponseStream(() =>
      Promise.resolve(
        createAsyncStream([
          {
            type: "message_start",
            message: {
              usage: {
                input_tokens: 40,
                cache_read_input_tokens: 100,
                cache_creation_input_tokens: 10,
                output_tokens: 1,
              },
            },
          },
          {
            type: "content_block_start",
            index: 0,
            content_block: { type: "text", text: "" },
          },
          {
            type: "content_block_delta",
            index: 0,
            delta: { type: "text_delta", text: "Hello " },
          },
          {
            type: "content_block_delta",
            index: 0,
            delta: { type: "text_delta", text: "there!" },
          },
          { type: "content_block_stop", index: 0 },
          {
            type: "message_delta",
            usage: { output_tokens: 18 },
          },
        ]),
      )
    ),
    injectTokenUsage((usage, model) => {
      streamUsage.push({ usage, model });
    }),
    injectAccessHistory(() => Promise.resolve(streamHistory)),
    injectOutputEvent((event) => {
      streamHistory.push(event);
      return Promise.resolve();
    }),
  )(() =>
    runAgent({
      provider: "anthropic",
      prompt: "You are a concise helper.",
      tools: [],
      maxIterations: 1,
      timezoneIANA: "UTC",
      disableStreaming: false,
      onStreamChunk: (chunk) => {
        streamedChunks.push(chunk);
      },
    })
  )();

  assertEquals(streamedChunks.join(""), "Hello there!");
  assertEquals(streamUsage, [{
    model: anthropicHaikuModelVersion,
    usage: {
      promptTokenCount: 150,
      cachedContentTokenCount: 100,
      candidatesTokenCount: 18,
      totalTokenCount: 168,
    },
  }]);
});
