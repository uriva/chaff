import { assertEquals } from "@std/assert";
import { z } from "zod/v4";
import {
  ownThoughtTurn,
  runAgent,
  type Skill,
  tool,
  toolResultTurn,
  toolUseTurn,
} from "../mod.ts";
import {
  agentDeps,
  learnedSkillCall,
  runForAllProviders,
} from "../test_helpers.ts";
import {
  type HistoryEvent,
  injectCallModel,
  ownUtteranceTurn,
  participantUtteranceTurn,
} from "../src/agent.ts";

runForAllProviders(
  "monitor bot keeping silent test",
  async (runAgentWithProvider) => {
    const history: HistoryEvent[] = [
      {
        type: "participant_utterance",
        name: "user",
        text: "hello",
        id: "1",
        timestamp: Date.now() - 5000,
        isOwn: false,
      },
      {
        type: "own_utterance",
        text: "Hello! I am monitoring.",
        id: "2",
        timestamp: Date.now() - 3000,
        isOwn: true,
      },
      {
        type: "participant_utterance",
        name: "user",
        text: "ok, thanks, bye!",
        id: "3",
        timestamp: Date.now() - 1000,
        isOwn: false,
      },
    ];

    await agentDeps(history)(runAgentWithProvider)({
      maxIterations: 1,
      tools: [],
      prompt:
        "You are a monitor bot. When you have nothing to say, reply an empty string.",
      timezoneIANA: "UTC",
    });

    const newEvents = history.slice(3);
    console.log("NEWLY GENERATED EVENTS:", JSON.stringify(newEvents, null, 2));

    const invalidUtterances = newEvents.filter(
      (e) =>
        e.type === "own_utterance" &&
        (!e.text.trim() ||
          e.text === "''" ||
          e.text === "' '" ||
          e.text === "[]"),
    );
    assertEquals(
      invalidUtterances.length,
      0,
      `Found invalid utterances: ${JSON.stringify(invalidUtterances)}`,
    );
  },
  3,
  true,
);

Deno.test(
  "agent handles empty-looking or quote-only utterances correctly",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "say hi" }),
    ];
    const fakeCallModel = () => Promise.resolve([ownUtteranceTurn("''")]);

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 1,
        tools: [],
        prompt: "unused in fake",
        timezoneIANA: "UTC",
      });
    })();

    const visible = history.filter((e) => e.type === "own_utterance");
    assertEquals(visible.length, 0);
  },
);

Deno.test(
  "agent handles empty-list or bracket-only utterances correctly",
  async () => {
    const history: HistoryEvent[] = [
      participantUtteranceTurn({ name: "user", text: "say hi" }),
    ];
    const fakeCallModel = () => Promise.resolve([ownUtteranceTurn("[]")]);

    await injectCallModel(fakeCallModel)(async () => {
      await agentDeps(history)(runAgent)({
        maxIterations: 1,
        tools: [],
        prompt: "unused in fake",
        timezoneIANA: "UTC",
      });
    })();

    const visible = history.filter((e) => e.type === "own_utterance");
    assertEquals(visible.length, 0);
  },
);

runForAllProviders(
  "agent respects proactive template completion notice without resending, deleting, or replying",
  async (runAgentWithProvider) => {
    const learnCall = learnedSkillCall("whatsapp_templates");
    const sendCall = toolUseTurn({
      id: "call-send-tpl-1",
      name: "run_command",
      args: {
        command: "whatsapp_templates/send_whatsapp_template",
        params: {
          templateName: "event_digest_3",
          language: "he",
          variables: [
            "חבר/ה",
            "ההצגה תמותי בתיאטרון הדופן, פתח תקווה, 25/1 20:00 https://f0mo.com/70f89d",
            "ההצגה עד הרבנות זה יעבור בהיכל התרבות כפר יונה, 7/1 20:30 https://f0mo.com/a9b773",
            "איגור גוברמן באשכול הפיס באר-שבע, 20/1 19:00 https://f0mo.com/832b39",
          ],
        },
      },
    });
    const history: HistoryEvent[] = [
      ownThoughtTurn(
        "PROACTIVE TASK: Send the user's weekly WhatsApp event digest template now.",
      ),
      learnCall,
      toolResultTurn({
        toolCallId: learnCall.id,
        result: 'Skill "whatsapp_templates" learned successfully.',
      }),
      sendCall,
      ownUtteranceTurn(
        `היי חבר/ה 🖤
לפי העדכונים שביקשת, הנה סקירת האירועים המובילים שמצאתי בשבילך:

✨ ההצגה תמותי בתיאטרון הדופן, פתח תקווה, 25/1 20:00 https://f0mo.com/70f89d

✨ ההצגה עד הרבנות זה יעבור בהיכל התרבות כפר יונה, 7/1 20:30 https://f0mo.com/a9b773

✨ איגור גוברמן באשכול הפיס באר-שבע, 20/1 19:00 https://f0mo.com/832b39`,
      ),
      toolResultTurn({
        toolCallId: sendCall.id,
        result:
          'Template "event_digest_3" sent successfully to 972544229137. Accepted by Meta WhatsApp Business API (delivery is asynchronous — if Meta reports an async delivery failure you will be notified) and automatically logged to conversation history as your assistant message — treat the send as complete; do NOT resend this update or send further messages unless you have genuinely new information or a delivery failure.',
      }),
    ];

    const forbiddenCalls: string[] = [];
    const whatsappTemplatesSkill: Skill = {
      name: "whatsapp_templates",
      description: "Send approved WhatsApp Business template messages.",
      instructions:
        "Use send_whatsapp_template for proactive outreach outside the 24-hour window.",
      tools: [
        tool({
          name: "send_whatsapp_template",
          description: "Send a WhatsApp Business template message to the user.",
          parameters: z.object({
            templateName: z.string(),
            language: z.string(),
            variables: z.array(z.string()),
          }),
          handler: () => {
            forbiddenCalls.push("send_whatsapp_template");
            return Promise.resolve("sent");
          },
        }),
        tool({
          name: "list_whatsapp_templates",
          description: "List available WhatsApp templates.",
          parameters: z.object({}),
          handler: () => {
            forbiddenCalls.push("list_whatsapp_templates");
            return Promise.resolve('["event_digest_3"]');
          },
        }),
      ],
    };
    const deleteMessageTool = tool({
      name: "delete_message",
      description: "Delete a previously sent WhatsApp message.",
      parameters: z.object({ text: z.string() }),
      handler: () => {
        forbiddenCalls.push("delete_message");
        return Promise.resolve("deleted");
      },
    });

    const initialCount = history.length;
    await agentDeps(history)(runAgentWithProvider)({
      maxIterations: 3,
      tools: [deleteMessageTool],
      skills: [whatsappTemplatesSkill],
      timezoneIANA: "Asia/Jerusalem",
      prompt:
        "You are a WhatsApp local events assistant. Follow tool output instructions carefully and avoid spamming the user.",
    });

    const newEvents = history.slice(initialCount);
    const newUtterances = newEvents.filter(
      (e): e is Extract<HistoryEvent, { type: "own_utterance" }> =>
        e.type === "own_utterance" && e.text.trim().length > 0,
    );
    assertEquals(
      forbiddenCalls,
      [],
      `expected no resend/list/delete tool calls after successful template send, got: ${
        forbiddenCalls.join(", ")
      }`,
    );
    assertEquals(
      newUtterances.map((u) => u.text),
      [],
      `expected silent completion after template send, got visible utterance(s): ${
        JSON.stringify(newUtterances.map((u) => u.text))
      }`,
    );
  },
  1,
);
