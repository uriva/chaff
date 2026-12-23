import { assert } from "@std/assert";
import { z } from "zod/v4";
import {
  type HistoryEvent,
  participantUtteranceTurn,
  setThinkingLevelToolName,
  tool,
  toolResultTurn,
  toolUseTurn,
} from "../mod.ts";
import { agentDeps, runForAllProviders } from "../test_helpers.ts";

// Foreign scripts that must never bleed into a Hebrew reply with English
// event/artist names (CJK, Arabic/Persian, Greek, Cyrillic).
const foreignScriptRegex =
  /[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\u0600-\u06FF\u0370-\u03FF\u0400-\u04FF]/u;

// Garbled mixed-script token (e.g. "wydתן", "אפייניazolקיירimming").
const mixedHebrewLatinWordRegex =
  /(?:[\u0590-\u05FF][a-zA-Z]{2,}[\u0590-\u05FF])|(?:[a-zA-Z]{2,}[\u0590-\u05FF]{2,})/;

runForAllProviders(
  "hebrew onboarding reply with mixed english events has no script corruption or mangled URLs",
  async (runAgentWithProvider) => {
    const thinkingCall = toolUseTurn({
      id: "call-thinking-low-1",
      name: setThinkingLevelToolName,
      args: { thinkingLevel: "LOW" },
    });
    const queryToolCall = toolUseTurn({
      id: "call-query-1",
      name: "query_events",
      args: { location: "תל אביב", categories: ["party"], limit: 3 },
    });
    const eventsResult = `<b>Christmas Eve</b>
🎛️ lil or, שירה קון, jay meraki, basicskill
Christmas Eve party at Kuli Alma with live sets across multiple areas.
🗣️ שפה: אנגלית
♿ נגיש לכיסא גלגלים
📍 Kuli Alma, Mikve Israel 10, תל אביב
📅 יום חמישי, 24/12, בשעה 20:00 – 04:00
🔗 https://f0mo.com/ca8591

<b>חגיגות 10 שנים לסטודיו</b>
🎛️ רוני דואני, עוז זהבי, foox
מסיבת עשור בסגנון אוסקר עם אלכוהול ואוכל חופשי והופעה חיה.
📍 רחוב המסגר 18, תל אביב
📅 יום חמישי, 24/12, בשעה 21:00 – 03:00
🔗 https://f0mo.com/91f90a

<b>ערב חומרים מקוריים: נואהלה, נועם ספאר, ליאורלב</b>
🎛️ נואהלה, נועם ספאר, ליאורלב, naelaloven, eyal_edelstein
ערב חומרים מקוריים ולאחריו ג'אם סשן פתוח.
📍 הקרון - המלביה בתחנה, פארק התחנה, תל אביב-יפו
📅 יום חמישי, 24/12, בשעה 20:30 – 23:30
🔗 https://f0mo.com/14d924`;

    const history: HistoryEvent[] = [
      participantUtteranceTurn({
        name: "972587037812",
        text: "היי היי, אילו מסיבות יש ביום חמישי בעיר שלי?",
      }),
      thinkingCall,
      toolResultTurn({
        toolCallId: thinkingCall.id,
        result: "Thinking level set to LOW.",
      }),
      queryToolCall,
      toolResultTurn({
        toolCallId: queryToolCall.id,
        result: eventsResult,
      }),
    ];

    const queryTool = tool({
      name: "query_events",
      description: "Search upcoming local events.",
      parameters: z.object({
        location: z.string(),
        categories: z.array(z.string()).optional(),
        limit: z.number().optional(),
      }),
      handler: () => Promise.resolve(eventsResult),
    });

    await agentDeps(history)(runAgentWithProvider)({
      maxIterations: 2,
      tools: [queryTool],
      timezoneIANA: "Asia/Jerusalem",
      prompt: `You are Agent FOMO, a local events assistant on WhatsApp.
On a first conversation, briefly introduce yourself, mention that continuing means accepting https://f0mo.com/terms and https://f0mo.com/privacy, and add a short parenthetical "(Prefer English? Just say so.)".
The user has no saved city yet, so explain that you're showing Tel Aviv for now and ask which city they live in.
Format responses using HTML (<b>, <a>) and include the event links from the tool result.`,
    });

    const replies = history.filter(
      (e): e is Extract<HistoryEvent, { type: "own_utterance" }> =>
        e.type === "own_utterance" && e.text.trim().length > 0,
    );
    assert(replies.length > 0, "expected a visible Hebrew reply");
    const combined = replies.map((r) => r.text).join("\n");

    assert(
      !foreignScriptRegex.test(combined),
      `foreign-script token corruption detected in Hebrew reply: ${combined}`,
    );
    assert(
      !mixedHebrewLatinWordRegex.test(combined),
      `garbled mixed-script word detected in Hebrew reply: ${combined}`,
    );
    const hebrewChars = (combined.match(/[\u0590-\u05FF]/g) ?? []).length;
    assert(
      hebrewChars >= 40,
      `expected substantial Hebrew reply (got ${hebrewChars} Hebrew chars): ${combined}`,
    );
    assert(
      !combined.includes("fmo.com"),
      `mangled domain "fmo.com" instead of "f0mo.com": ${combined}`,
    );
    assert(
      combined.includes("https://f0mo.com/ca8591") &&
        combined.includes("https://f0mo.com/91f90a"),
      `expected verbatim event URLs in reply: ${combined}`,
    );
  },
  1,
);
