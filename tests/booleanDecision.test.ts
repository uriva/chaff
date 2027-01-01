import { assertEquals, assertRejects } from "@std/assert";
import { evaluateBooleanDecision, injectDecisionModel } from "../mod.ts";

Deno.test("evaluateBooleanDecision uses primary noul decision model and threshold", async () => {
  const high = await injectDecisionModel(() =>
    Promise.resolve({ decision: { type: "noul", noul: 0.82 } })
  )(() =>
    evaluateBooleanDecision({
      question: "Is this an urgent customer escalation?",
      context: { text: "Production checkout is returning 500s." },
      threshold: 0.65,
    })
  )();

  assertEquals(high, {
    trigger: true,
    score: 0.82,
    threshold: 0.65,
    source: "decision_model",
  });

  const low = await injectDecisionModel(() =>
    Promise.resolve({ decision: { type: "noul", noul: 0.25 } })
  )(() =>
    evaluateBooleanDecision({
      question: "Is this an urgent customer escalation?",
      context: { text: "Thanks for the update!" },
      threshold: 0.65,
    })
  )();

  assertEquals(low, {
    trigger: false,
    score: 0.25,
    threshold: 0.65,
    source: "decision_model",
  });
});

Deno.test("evaluateBooleanDecision falls back cleanly when primary fails and fallback is enabled", async () => {
  const primaryErrors: unknown[] = [];
  const res = await injectDecisionModel(() =>
    Promise.reject(new Error("primary unavailable"))
  )(() =>
    evaluateBooleanDecision({
      question: "Should this trigger?",
      context: { event: "deploy.failed" },
      threshold: 0.7,
      onPrimaryError: (err) => {
        primaryErrors.push(err);
      },
      fallback: () => Promise.resolve({ decision: true }),
    })
  )();

  assertEquals(primaryErrors.length, 1);
  assertEquals(res, {
    trigger: true,
    score: null,
    threshold: 0.7,
    source: "gen_json_fallback",
  });
});

Deno.test("evaluateBooleanDecision fails closed when primary is injected and fallback is disabled", async () => {
  await assertRejects(
    () =>
      injectDecisionModel(() => Promise.reject(new Error("injected failure")))(
        () =>
          evaluateBooleanDecision({
            question: "Should this trigger?",
            context: { event: "ping" },
            allowFallbackOnPrimaryError: false,
          }),
      )(),
    Error,
    "injected failure",
  );
});
