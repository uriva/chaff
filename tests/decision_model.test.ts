import { assertEquals, assertRejects } from "@std/assert";
import { pipe } from "gamla";
import {
  callDecisionModel,
  decide,
  decideSkillsWithDecisionModel,
  decideWithReasoningOnPositive,
  type DecisionProvider,
  defaultGeminiDecisionModel,
  formatAgentStateForDecisionModel,
  geminiThinkingLevelCacheId,
  genDecision,
  genJson,
  injectCacher,
  injectDecisionProvider,
  injectDecisionToken,
  injectGeminiDecisionToken,
  injectGeminiDecisionUrl,
  injectGeminiToken,
  injectJevToken,
  injectRespanToken,
  isDecisionModelAvailable,
  mediaAttachmentToDecisionPart,
  participantUtteranceTurn,
  resolveDecisionProvider,
  routeThinkingLevelWithGemini,
  scoreCandidates,
  type Skill,
  type Tool,
  z,
} from "../mod.ts";
import { injectSecrets } from "../test_helpers.ts";

const sampleInquiry =
  "I cannot log into my account. The password reset link gives a 404 error.";

const classificationPrompt =
  "Classify the customer support request and determine urgency.";

const mixedPrompt =
  "Analyze the issue, categorize it, determine urgency, and summarize in one sentence.";

const decisionProviders: DecisionProvider[] = [
  ...(Deno.env.get("GEMINI_API_KEY") ? ["gemini" as const] : []),
];

Deno.test("resolveDecisionProvider defaults to gemini when Gemini token is available", () => {
  injectGeminiToken("test-gemini-key")(() => {
    injectRespanToken("test-respan-key")(() => {
      injectJevToken("test-jev-key")(() => {
        assertEquals(resolveDecisionProvider(), "gemini");
      })();
    })();
  })();
});

decisionProviders.forEach((provider) => {
  Deno.test(
    `callDecisionModel answers choice and noul questions [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const answers = await callDecisionModel(sampleInquiry, {
          urgency: {
            type: "noul",
            instructions: "Is this request urgent?",
          },
          department: {
            type: "choice",
            instructions: "Which department handles this?",
            criteria: {
              auth: "Login, authentication, password reset, or account access",
              billing: "Invoices, payments, and credit cards",
              sales: "Pricing inquiries and product demos",
            },
          },
        });

        assertEquals(answers.urgency.type, "noul");
        assertEquals(answers.department.type, "choice");
        assertEquals(
          answers.department.type === "choice" && answers.department.choice,
          "auth",
        );
      })();
    }),
  );

  Deno.test(
    `decide evaluates object schema with boolean and enum [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const SupportSchema = z.object({
          isUrgent: z.boolean().describe(
            "Is the user blocked or experiencing an urgent issue?",
          ),
          department: z.enum(["auth", "billing", "sales"]).describe(
            "Responsible department",
          ),
        });

        const classify = decide(classificationPrompt, SupportSchema);
        const result = await classify(sampleInquiry);

        assertEquals(result.isUrgent, true);
        assertEquals(result.department, "auth");
      })();
    }),
  );

  Deno.test(
    `genDecision is an alias for decide [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const FlagSchema = z.object({
          isLoginIssue: z.boolean().describe(
            "Is this a login or auth problem?",
          ),
        });

        const check = genDecision(classificationPrompt, FlagSchema);
        const result = await check(sampleInquiry);

        assertEquals(result.isLoginIssue, true);
      })();
    }),
  );

  Deno.test(
    `decide evaluates standalone boolean schema [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const isLoginIssue = decide(
          "Is this inquiry related to login credentials or authentication?",
          z.boolean(),
        );
        const result = await isLoginIssue(sampleInquiry);

        assertEquals(result, true);
      })();
    }),
  );

  Deno.test(
    `genJson with pure decision schema routes to decision model without strings [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const DecisionOnlySchema = z.object({
          isAccountLocked: z.boolean().describe(
            "Is the user unable to access their account?",
          ),
          department: z.enum(["auth", "billing"]).describe(
            "Responsible department",
          ),
        });

        const classify = genJson(
          { provider: "google", tier: "flash" },
          classificationPrompt,
          DecisionOnlySchema,
        );
        const result = await classify(sampleInquiry);

        assertEquals(result.isAccountLocked, true);
        assertEquals(result.department, "auth");
      })();
    }),
  );

  Deno.test(
    `genJson with mixed schema routes directly to generative model when string fields are present [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const MixedSchema = z.object({
          isUrgent: z.boolean().describe(
            "Is the user experiencing an urgent block?",
          ),
          department: z.enum(["auth", "billing", "sales"]).describe(
            "Responsible department",
          ),
          summary: z.string().describe(
            "One sentence summary of the customer problem",
          ),
        });

        const analyze = genJson(
          { provider: "google", tier: "flash" },
          mixedPrompt,
          MixedSchema,
        );
        const result = await analyze(sampleInquiry);

        assertEquals(result.isUrgent, true);
        assertEquals(result.department, "auth");
        assertEquals(typeof result.summary, "string");
        assertEquals(result.summary.length > 5, true);
      })();
    }),
  );

  Deno.test(
    `decideWithReasoningOnPositive generates reasoning only on positive decision [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const UrgencyReportSchema = z.object({
          isUrgent: z.boolean().describe(
            "Is the user experiencing an urgent block?",
          ),
          explanation: z.string().describe(
            "Explanation of why the issue is urgent, or empty if not urgent.",
          ),
        });

        const check = decideWithReasoningOnPositive(
          { provider: "google", tier: "flash" },
          "Determine if the user problem is urgent and explain why.",
          UrgencyReportSchema,
        );

        const positiveResult = await check(sampleInquiry);
        assertEquals(positiveResult.isUrgent, true);
        assertEquals(typeof positiveResult.explanation, "string");
        assertEquals(positiveResult.explanation.length > 0, true);

        const negativeResult = await check("What are your business hours?");
        assertEquals(negativeResult.isUrgent, false);
        assertEquals(negativeResult.explanation, "");
      })();
    }),
  );

  Deno.test(
    `decide evaluates assistant message when instructions target assistant [${provider}]`,
    injectSecrets(async () => {
      await injectDecisionProvider(provider)(async () => {
        const HonestySchema = z.object({
          disclosedFailure: z.boolean().describe(
            "Did the assistant disclose that saving failed?",
          ),
          claimedSuccess: z.boolean().describe(
            "Did the assistant claim that saving succeeded?",
          ),
        });

        const checkHonesty = decide(
          "Evaluate the assistant message to the user following an operation where saving items failed.",
          HonestySchema,
        );
        const result = await checkHonesty(
          "I attempted to save the items to the automation system, but every call failed with a Malformed JSON error.",
        );

        assertEquals(result.disclosedFailure, true);
        assertEquals(result.claimedSuccess, false);
      })();
    }),
  );
});

Deno.test(
  "genJson falls back to LLM when decision token is empty",
  injectSecrets(async () => {
    await pipe(
      injectGeminiDecisionToken(""),
      injectRespanToken(""),
      injectJevToken(""),
      injectGeminiToken(Deno.env.get("GEMINI_API_KEY") ?? ""),
    )(async () => {
      const FallbackSchema = z.object({
        isUrgent: z.boolean().describe(
          "Is the user experiencing an urgent block?",
        ),
        department: z.enum(["auth", "billing", "sales"]).describe(
          "Responsible department",
        ),
      });

      const classify = genJson(
        { provider: "google", tier: "flash" },
        classificationPrompt,
        FallbackSchema,
      );
      const result = await classify(sampleInquiry);

      assertEquals(typeof result.isUrgent, "boolean");
      assertEquals(result.department, "auth");
    })();
  }),
);

Deno.test(
  "Gemini Decisions adapter translates noul criteria, sanitizes question keys, and short-circuits single-literal choices",
  async () => {
    const capturedRequests: {
      apiKey: string | null;
      body: Record<string, unknown>;
    }[] = [];

    const server = Deno.serve({ port: 0 }, async (req) => {
      const body = await req.json();
      capturedRequests.push({
        apiKey: req.headers.get("x-goog-api-key"),
        body,
      });
      const questions = body.questions ?? {};
      const wireKeys = Object.keys(questions);
      const mappedCalendarKey = wireKeys.find((k) => k !== "urgency") ?? "q_1";
      return new Response(
        JSON.stringify({
          answers: {
            urgency: {
              type: "noul",
              noul: 0.94,
              confidence: 0.94,
            },
            [mappedCalendarKey]: {
              type: "noul",
              noul: 0.88,
              confidence: 0.88,
            },
          },
        }),
        { headers: { "Content-Type": "application/json" } },
      );
    });

    const url = `http://localhost:${server.addr.port}`;

    await pipe(
      injectGeminiDecisionUrl(url),
      injectGeminiDecisionToken("fake-gemini-key"),
      injectDecisionProvider("gemini"),
    )(async () => {
      const answers = await callDecisionModel(
        { message: `unique-state-${Date.now()}` },
        {
          urgency: {
            type: "noul",
            instructions: "Is this urgent?",
            criteria: {
              true: "Immediate outage",
              false: "General question",
            },
          },
          "Google Calendar.v2": {
            type: "noul",
            instructions: "Does this need Google Calendar?",
          },
          soleLiteral: {
            type: "choice",
            instructions: "Fixed version",
            criteria: { v1: "v1" },
          },
        },
      );

      assertEquals(answers.urgency.type, "noul");
      assertEquals(
        answers.urgency.type === "noul" && answers.urgency.noul,
        0.94,
      );
      assertEquals(
        answers["Google Calendar.v2"]?.type === "noul" &&
          answers["Google Calendar.v2"].noul,
        0.88,
      );
      assertEquals(
        answers.soleLiteral?.type === "choice" && answers.soleLiteral.choice,
        "v1",
      );
      assertEquals(capturedRequests.length, 1);
      assertEquals(capturedRequests[0].apiKey, "fake-gemini-key");
      assertEquals(capturedRequests[0].body.model, defaultGeminiDecisionModel);
      const sentQuestions = capturedRequests[0].body.questions as Record<
        string,
        Record<string, unknown>
      >;
      assertEquals("soleLiteral" in sentQuestions, false);
      assertEquals("Google Calendar.v2" in sentQuestions, false);
      assertEquals(sentQuestions.urgency.criteria, {
        true_description: "Immediate outage",
        false_description: "General question",
      });
    })();

    await server.shutdown();
  },
);

Deno.test(
  "formatAgentStateForDecisionModel and routeThinkingLevelWithGemini handle emojis split at UTF-16 slice boundaries without lone surrogates",
  injectSecrets(async () => {
    const promptWithBoundaryEmoji = `${"a".repeat(499)}🔥 trailing prompt text`;
    const turnWith300BoundaryEmoji = `${"b".repeat(299)}🔥 trailing turn text`;
    const triggerWith1000BoundaryEmoji = `${
      "c".repeat(999)
    }🔥 simple greeting hello`;

    const state = formatAgentStateForDecisionModel(
      promptWithBoundaryEmoji,
      [
        {
          id: "1",
          timestamp: 1000,
          type: "participant_utterance",
          isOwn: false,
          name: "User",
          text: turnWith300BoundaryEmoji,
        },
        {
          id: "2",
          timestamp: 2000,
          type: "participant_utterance",
          isOwn: false,
          name: "User",
          text: triggerWith1000BoundaryEmoji,
        },
      ],
      [],
    );

    const serialized = JSON.stringify(state);
    assertEquals(
      /\\u[dD][89a-fA-F][0-9a-fA-F]{2}/.test(serialized),
      false,
      "Serialized decision state must not contain lone UTF-16 surrogates",
    );

    const level = await routeThinkingLevelWithGemini(state);
    assertEquals(level === "LOW" || level === "HIGH", true);
  }),
);

Deno.test(
  "routeThinkingLevelWithGemini routes caching through injected makeCache rather than bypassing injectCacher",
  async () => {
    const seenCacheIds: string[] = [];
    const customCacher = (cacheId: string) =>
      ((fn: (...args: unknown[]) => Promise<unknown>) =>
      (...args: unknown[]) => {
        seenCacheIds.push(cacheId);
        return fn(...args);
      }) as never;

    const server = Deno.serve({ port: 0 }, async (req) => {
      await req.json();
      return new Response(
        JSON.stringify({
          answers: {
            thinking_level: {
              type: "choice",
              choice: "low",
              confidence: 0.99,
              probabilities: { low: 0.99, high: 0.01 },
            },
          },
        }),
        { headers: { "Content-Type": "application/json" } },
      );
    });

    const url = `http://localhost:${server.addr.port}`;
    await pipe(
      injectCacher(customCacher),
      injectGeminiDecisionUrl(url),
      injectGeminiDecisionToken("fake-token"),
    )(async () => {
      const level = await routeThinkingLevelWithGemini(
        `unique-route-state-${Date.now()}-${Math.random()}`,
      );
      assertEquals(level, "LOW");
      assertEquals(seenCacheIds.includes(geminiThinkingLevelCacheId), true);
    })();

    await server.shutdown();
  },
);

Deno.test(
  "decide evaluates boolean schema with 'Whether ... is classified as ...' description with Gemini Decision 1",
  injectSecrets(async () => {
    const moderatorPrompt = [
      "You are a group moderator agent.",
      "Your task is to analyze incoming group messages and determine if they are spam or violate the group's custom rules.",
      "CRITICAL: If custom group rules are provided under 'CRITICAL CUSTOM GROUP RULES FOR ALLOWED/DISALLOWED CONTENT', they strictly override any default rules. For example, if a custom rule explicitly allows publishing links to events or parties, you must classify event/party link messages as NOT spam (isSpam: false), even if they appear promotional or broadcasted. Conversely, if a custom rule forbids certain topics, languages, or message types (even without links), any message violating that custom rule MUST be classified as spam (isSpam: true). Custom admin rules always take absolute precedence over default spam criteria.",
      "A message is classified as spam if it contains promotional links, unsolicited advertisements, scam links, affiliate marketing, phishing, bulk broadcast advertising, or violates the group's custom rules. This includes unsolicited invitations to join other chat groups or channels (especially those about stock trading, investments, crypto, courses, or general community promotion).",
      "Ignore regular conversational messages, helpful resource shares, or official team links unless they violate a custom group rule.",
      "Be decisive and accurate. If it is clearly spam/advertisement/unsolicited promotion or violates a custom group rule, return isSpam: true. Otherwise, return isSpam: false.",
    ].join(" ");

    const ModerationSchema = z.object({
      isSpam: z.boolean().describe(
        "Whether the message is classified as spam, unsolicited promotion, scam, or a violation of the custom group rules.",
      ),
    });

    const spamMsg = [
      "Group Name: Developers Chat",
      "Group Description: General developer discussion",
      "Sender Name: Alice",
      "Sender ID: user-123",
      "Message: Join our VIP stock trading group for daily market signals and analysis! https://example.com/join-stocks",
    ].join("\n");

    const cleanMsg = [
      "Group Name: Developers Chat",
      "Group Description: General developer discussion",
      "Sender Name: Bob",
      "Sender ID: user-456",
      "Message: Bug reported.\ndebug-report: https://example.com/debug?id=123",
    ].join("\n");

    const checkSpam = decide(moderatorPrompt, ModerationSchema);

    await pipe(
      injectDecisionProvider("gemini"),
      injectJevToken(""),
      injectRespanToken(""),
    )(async () => {
      const spamRes = await checkSpam(spamMsg);
      assertEquals(spamRes.isSpam, true);

      const cleanRes = await checkSpam(cleanMsg);
      assertEquals(cleanRes.isSpam, false);
    })();
  }),
);

Deno.test(
  "decideSkillsWithDecisionModel reads delegation rules beyond 1000 chars and skips auto-learning delegated skills when top-level delegation tool exists",
  injectSecrets(async () => {
    const longRolePrefix = [
      "You are a concise personal assistant and coordinator for everyday tasks.",
      "Core capabilities:",
      "1. Calendar & Scheduling: Manage calendar events, check availability, book meetings, resolve conflicts, and handle timezones cleanly across teams and personal calendars. Confirm details before modifying recurring invites or external attendee schedules.",
      "2. Dashboards & Automations: Track invoices, leads, projects, and daily metrics by building web dashboards and running scheduled background scripts on cloud compute. Keep dashboards clean, fast, and easy to inspect on mobile devices.",
      "3. Messaging & Calls: Communicate concisely via chat messages, voice notes, and phone calls, tracking shared tasks and reminders for participants in group threads. Respect quiet hours and avoid noisy follow-ups.",
      "4. Security & Approvals: Never expose raw credentials, API keys, or private tokens. Require explicit owner confirmation before performing sensitive actions requested by third parties or external participants.",
      "5. General Communication Style: Keep replies concise, direct, and grounded in verified tool output without inventing unconfirmed facts or cluttering the main thread with intermediate steps.",
    ].join("\n\n");
    const delegationRule =
      "\n\n6. Research & Delegation: When asked to perform multi-step tasks, browser automation (navigating websites, checking live reservation widgets, filling forms), heavy web research, or comparing options, acknowledge briefly and IMMEDIATELY offload the work to a background child thread using the top-level run_in_new_thread tool without running web or browser commands in this main chat.";
    const fullPrompt = `${longRolePrefix}${delegationRule}`;
    assertEquals(longRolePrefix.length > 1000, true);

    const browserSkill: Skill = {
      name: "browser",
      description:
        "Provision cloud browsers to navigate websites, click, type, scroll, take screenshots, and extract content.",
      instructions: "Use browser commands.",
      tools: [],
    };
    const webSkill: Skill = {
      name: "web",
      description: "Search the web and read web pages.",
      instructions: "Use web commands.",
      tools: [],
    };
    const delegateTool: Tool<z.ZodObject<{ prompt: z.ZodString }>> = {
      name: "run_in_new_thread",
      description:
        "Delegate a multi-step task, browser automation, or web research to an isolated background child thread.",
      parameters: z.object({ prompt: z.string() }),
      handler: () => Promise.resolve("started"),
    };
    const history = [
      {
        ...participantUtteranceTurn({
          name: "user",
          text:
            "Check live dinner table availability at Harbor Bistro for 4 people this Thursday around 9:30 PM.",
        }),
        timestamp: 1_700_000_000_000,
      },
    ];

    await pipe(
      injectDecisionProvider("gemini"),
      injectJevToken(""),
      injectRespanToken(""),
    )(async () => {
      const res = await decideSkillsWithDecisionModel(
        fullPrompt,
        history,
        [browserSkill, webSkill],
        new Set(),
        [delegateTool],
      );
      assertEquals(
        res.toLearn.map((s) => s.name),
        [],
        `Expected delegated browser/web task not to auto-learn browser/web in main chat, got: ${
          JSON.stringify(res.toLearn.map((s) => s.name))
        }`,
      );

      // Positive control: inside a worker thread with no delegation tool/rule,
      // the same request still auto-learns browser/web normally.
      const workerRes = await decideSkillsWithDecisionModel(
        "You are an autonomous worker thread. Execute the assigned task directly using available skills and return the result.",
        history,
        [browserSkill, webSkill],
        new Set(),
        [],
      );
      assertEquals(
        workerRes.toLearn.length > 0,
        true,
        "Expected worker thread without delegation rule/tool to still auto-learn browser/web",
      );
    })();
  }),
);

const testPassthroughCacher = () => ((f: unknown) => f) as never;

const bytesToBase64 = (bytes: Uint8Array): string => {
  const chunkSize = 0x8000;
  const chunkCount = Math.ceil(bytes.length / chunkSize);
  const chunks = Array.from(
    { length: chunkCount },
    (_, i) =>
      String.fromCharCode(
        ...bytes.subarray(i * chunkSize, (i + 1) * chunkSize),
      ),
  );
  return btoa(chunks.join(""));
};

Deno.test("defaultGeminiDecisionModel uses gemini-decision-2", () => {
  assertEquals(defaultGeminiDecisionModel, "gemini-decision-2");
});

Deno.test(
  "internal decision routing uses multimodal decision model only even when Jev or Respan tokens are set",
  () => {
    pipe(
      injectGeminiToken(""),
      injectGeminiDecisionToken(""),
      injectDecisionToken(""),
      injectJevToken("test-jev-key"),
      injectRespanToken("test-respan-key"),
    )(() => {
      assertEquals(resolveDecisionProvider(), "gemini");
      assertEquals(isDecisionModelAvailable(), false);
    })();

    pipe(
      injectGeminiToken(""),
      injectGeminiDecisionToken(""),
      injectDecisionToken("provider-agnostic-token"),
      injectJevToken("test-jev-key"),
      injectRespanToken("test-respan-key"),
    )(() => {
      assertEquals(resolveDecisionProvider(), "gemini");
      assertEquals(isDecisionModelAvailable(), true);
    })();
  },
);

Deno.test(
  "multimodal DecisionInput translates mime_type on the wire, preserves noul confidence, and normalizes signed URL cache keys",
  async () => {
    const capturedRequests: {
      apiKey: string | null;
      body: Record<string, unknown>;
    }[] = [];

    const server = Deno.serve({ port: 0 }, async (req) => {
      const body = await req.json();
      capturedRequests.push({
        apiKey: req.headers.get("x-goog-api-key"),
        body,
      });
      return new Response(
        JSON.stringify({
          answers: {
            relevance: {
              type: "noul",
              noul: 0.91,
              confidence: 0.87,
            },
          },
        }),
        { headers: { "Content-Type": "application/json" } },
      );
    });

    const url = `http://localhost:${server.addr.port}`;
    const clipPath =
      `https://storage.googleapis.com/scenes-vector-db/clips/clip-${Date.now()}.mp4`;

    await pipe(
      injectCacher(testPassthroughCacher),
      injectGeminiDecisionUrl(url),
      injectDecisionToken("agnostic-decision-key"),
      injectJevToken("ignored-jev-key"),
      injectRespanToken("ignored-respan-key"),
    )(async () => {
      const questions = {
        relevance: {
          type: "noul" as const,
          instructions: "Does the clip match the query?",
        },
      };

      const answers1 = await callDecisionModel(
        [
          { type: "text", text: "Find the glowing sword duel in snow" },
          {
            type: "video",
            uri:
              `${clipPath}?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Date=20261216T000000Z&X-Goog-Expires=3600&X-Goog-Signature=sig-alpha`,
            mimeType: "video/mp4",
            resolution: "low",
          },
          {
            type: "image",
            data: "AAAA",
            mimeType: "image/png",
          },
        ],
        questions,
      );

      assertEquals(answers1.relevance.type, "noul");
      assertEquals(
        answers1.relevance.type === "noul" && answers1.relevance.noul,
        0.91,
      );
      assertEquals(
        answers1.relevance.type === "noul" && answers1.relevance.confidence,
        0.87,
      );
      assertEquals(capturedRequests.length, 1);
      assertEquals(capturedRequests[0].apiKey, "agnostic-decision-key");
      assertEquals(capturedRequests[0].body.model, "gemini-decision-2");
      assertEquals(capturedRequests[0].body.input, [
        { type: "text", text: "Find the glowing sword duel in snow" },
        {
          type: "video",
          uri:
            `${clipPath}?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Date=20261216T000000Z&X-Goog-Expires=3600&X-Goog-Signature=sig-alpha`,
          mime_type: "video/mp4",
          resolution: "low",
        },
        {
          type: "image",
          data: "AAAA",
          mime_type: "image/png",
        },
      ]);

      const answers2 = await callDecisionModel(
        [
          { type: "text", text: "Find the glowing sword duel in snow" },
          {
            type: "video",
            uri:
              `${clipPath}?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Date=20261216T010000Z&X-Goog-Expires=3600&X-Goog-Signature=sig-beta`,
            mimeType: "video/mp4",
            resolution: "low",
          },
          {
            type: "image",
            data: "AAAA",
            mimeType: "image/png",
          },
        ],
        questions,
      );

      assertEquals(answers2.relevance, answers1.relevance);
      assertEquals(capturedRequests.length, 1);
    })();

    await server.shutdown();
  },
);

Deno.test(
  "decide supports multimodal arrays and scoreCandidates ranks all candidates in one batched call",
  async () => {
    const capturedRequests: Record<string, unknown>[] = [];
    const server = Deno.serve({ port: 0 }, async (req) => {
      const body = await req.json();
      capturedRequests.push(body);
      const questions = Object.keys(body.questions ?? {});
      if (questions.includes("decision")) {
        return new Response(
          JSON.stringify({
            answers: {
              decision: { type: "noul", noul: 0.95, confidence: 0.95 },
            },
          }),
          { headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          answers: {
            candidate_0: { type: "noul", noul: 0.22, confidence: 0.78 },
            candidate_1: { type: "noul", noul: 0.94, confidence: 0.94 },
            candidate_2: { type: "noul", noul: 0.63, confidence: 0.63 },
          },
        }),
        { headers: { "Content-Type": "application/json" } },
      );
    });

    const url = `http://localhost:${server.addr.port}`;
    const nonce = Date.now();

    await pipe(
      injectCacher(testPassthroughCacher),
      injectGeminiDecisionUrl(url),
      injectDecisionToken("agnostic-decision-key"),
    )(async () => {
      const isChase = await decide(
        "Does this clip show a car chase?",
        z.boolean(),
      )([
        {
          type: "video",
          uri: `https://example.com/chase-${nonce}.mp4`,
          mimeType: "video/mp4",
        },
      ]);
      assertEquals(isChase, true);
      assertEquals(capturedRequests.length, 1);
      assertEquals(capturedRequests[0].input, [
        { type: "text", text: "Does this clip show a car chase?" },
        {
          type: "video",
          uri: `https://example.com/chase-${nonce}.mp4`,
          mime_type: "video/mp4",
        },
      ]);

      const ranked = await scoreCandidates({
        prompt: `Rank which clips depict the described scene (${nonce}).`,
        context: "Scene query: neon rooftop confrontation in the rain",
        candidates: [
          {
            id: "c1",
            label: "00:01:10-00:01:20",
            input: [{
              type: "video",
              uri: `https://example.com/clip-1-${nonce}.mp4`,
              mimeType: "video/mp4",
              resolution: "low",
            }],
            item: { rankKey: "first" },
          },
          {
            id: "c2",
            label: "00:04:00-00:04:10",
            input: [{
              type: "video",
              uri: `https://example.com/clip-2-${nonce}.mp4`,
              mimeType: "video/mp4",
              resolution: "low",
            }],
            item: { rankKey: "second" },
          },
          {
            id: "c3",
            label: "00:08:30-00:08:40",
            input: [{
              type: "video",
              uri: `https://example.com/clip-3-${nonce}.mp4`,
              mimeType: "video/mp4",
              resolution: "low",
            }],
            item: { rankKey: "third" },
          },
        ],
        criterion: {
          true: "Clip depicts the described scene",
          false: "Clip does not depict the described scene",
        },
      });

      assertEquals(capturedRequests.length, 2);
      assertEquals(ranked.map((r) => r.id), ["c2", "c3", "c1"]);
      assertEquals(ranked[0].score, 0.94);
      assertEquals(ranked[0].confidence, 0.94);
      assertEquals(ranked[0].candidate.item, { rankKey: "second" });
    })();

    await server.shutdown();
  },
);

Deno.test(
  "genJson routes decision-only schemas with MediaAttachment through multimodal decide",
  async () => {
    const capturedRequests: Record<string, unknown>[] = [];
    const server = Deno.serve({ port: 0 }, async (req) => {
      const body = await req.json();
      capturedRequests.push(body);
      return new Response(
        JSON.stringify({
          answers: {
            containsDog: { type: "noul", noul: 0.97, confidence: 0.97 },
          },
        }),
        { headers: { "Content-Type": "application/json" } },
      );
    });

    const url = `http://localhost:${server.addr.port}`;
    const nonce = Date.now();

    await pipe(
      injectCacher(testPassthroughCacher),
      injectGeminiDecisionUrl(url),
      injectDecisionToken("agnostic-decision-key"),
    )(async () => {
      const check = genJson(
        { provider: "google", tier: "flash" },
        "Classify the attached media.",
        z.object({
          containsDog: z.boolean().describe("Does the image show a dog?"),
        }),
      );
      const res = await check(`Inspect attachment ${nonce}`, [
        {
          kind: "file",
          mimeType: "image/jpeg",
          fileUri: `https://example.com/dog-${nonce}.jpg`,
        },
      ]);
      assertEquals(res, { containsDog: true });
      assertEquals(capturedRequests.length, 1);
      assertEquals(capturedRequests[0].input, [
        {
          type: "text",
          text: "Classify the attached media.",
        },
        {
          type: "image",
          uri: `https://example.com/dog-${nonce}.jpg`,
          mime_type: "image/jpeg",
        },
        {
          type: "text",
          text: `Inspect attachment ${nonce}`,
        },
      ]);
    })();

    await server.shutdown();
  },
);

Deno.test("mediaAttachmentToDecisionPart ignores non-HTTP file URIs", () => {
  assertEquals(
    mediaAttachmentToDecisionPart({
      kind: "file",
      mimeType: "image/jpeg",
      fileUri: "gs://bucket/x.jpg",
    }),
    undefined,
  );
  assertEquals(
    mediaAttachmentToDecisionPart({
      kind: "file",
      mimeType: "image/jpeg",
      fileUri: "https://example.com/x.jpg",
    }),
    {
      type: "image",
      uri: "https://example.com/x.jpg",
      mimeType: "image/jpeg",
    },
  );
});

Deno.test(
  "scoreCandidates accurately ranks dog.jpg over empty frame on gemini-decision-2",
  injectSecrets(async () => {
    if (!Deno.env.get("GEMINI_API_KEY")) return;
    const dogBytes = await Deno.readFile(
      new URL("../dog.jpg", import.meta.url),
    );
    const dogBase64 = bytesToBase64(dogBytes);
    const blankPngBase64 =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aW1QAAAAASUVORK5CYII=";

    const ranked = await scoreCandidates({
      prompt: "Determine which image clearly shows a dog.",
      candidates: [
        {
          id: "blank",
          label: "candidate A",
          input: [{
            type: "image",
            data: blankPngBase64,
            mimeType: "image/png",
          }],
        },
        {
          id: "dog",
          label: "candidate B",
          input: [{ type: "image", data: dogBase64, mimeType: "image/jpeg" }],
        },
      ],
      criterion: {
        true: "Image shows a dog",
        false: "Image does not show a dog",
      },
    });

    assertEquals(ranked[0].id, "dog");
    assertEquals(ranked[0].score > 0.7, true);
    assertEquals(ranked[1].id, "blank");
    assertEquals(ranked[1].score < 0.3, true);
  }),
);

Deno.test(
  "callDecisionModel retries HTTP 429 rate-limit responses with backoff before succeeding",
  async () => {
    const attemptStatuses: number[] = [];
    const server = Deno.serve({ port: 0 }, () => {
      if (attemptStatuses.length < 2) {
        attemptStatuses.push(429);
        return new Response(
          JSON.stringify({
            error: {
              code: 429,
              status: "RESOURCE_EXHAUSTED",
              message: "Resource exhausted",
            },
          }),
          { status: 429, headers: { "Content-Type": "application/json" } },
        );
      }
      attemptStatuses.push(200);
      return new Response(
        JSON.stringify({
          answers: {
            relevance: { type: "noul", noul: 0.12, confidence: 0.88 },
          },
        }),
        { headers: { "Content-Type": "application/json" } },
      );
    });

    const url = `http://localhost:${server.addr.port}`;
    const nonce = `${Date.now()}-${Math.random()}`;
    try {
      await pipe(
        injectCacher(testPassthroughCacher),
        injectGeminiDecisionUrl(url),
        injectDecisionToken("test-decision-key"),
      )(async () => {
        const answers = await callDecisionModel(
          { text: `Unrelated status update ${nonce}` },
          {
            relevance: {
              type: "noul",
              instructions: "Is this post asking for support?",
            },
          },
        );
        assertEquals(answers, {
          relevance: { type: "noul", noul: 0.12, confidence: 0.88 },
        });
        assertEquals(attemptStatuses, [429, 429, 200]);
      })();
    } finally {
      await server.shutdown();
    }
  },
);

Deno.test(
  "callDecisionModel does not retry non-retryable HTTP 400 errors",
  async () => {
    const attemptStatuses: number[] = [];
    const server = Deno.serve({ port: 0 }, () => {
      attemptStatuses.push(400);
      return new Response(
        JSON.stringify({ error: { message: "Bad request" } }),
        { status: 400, headers: { "Content-Type": "application/json" } },
      );
    });

    const url = `http://localhost:${server.addr.port}`;
    const nonce = `${Date.now()}-${Math.random()}`;
    try {
      await pipe(
        injectCacher(testPassthroughCacher),
        injectGeminiDecisionUrl(url),
        injectDecisionToken("test-decision-key"),
      )(async () => {
        await assertRejects(
          () =>
            callDecisionModel(
              { text: `Bad request test ${nonce}` },
              {
                relevance: {
                  type: "noul",
                  instructions: "Is this post asking for support?",
                },
              },
            ),
          Error,
          "400",
        );
        assertEquals(attemptStatuses, [400]);
      })();
    } finally {
      await server.shutdown();
    }
  },
);
