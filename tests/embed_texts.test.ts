import { assertEquals, assertRejects } from "@std/assert";
import type {
  EmbedContentParameters,
  EmbedContentResponse,
} from "@google/genai";
import {
  embedText,
  embedTexts,
  geminiEmbedBatchSize,
  geminiEmbeddingVersion,
  injectGeminiEmbedContent,
} from "../mod.ts";

Deno.test("embedTexts returns empty array without calling provider on empty input", async () => {
  let called = 0;
  const result = await injectGeminiEmbedContent(() => {
    called++;
    return Promise.resolve({ embeddings: [] });
  })(() => embedTexts([]))();
  assertEquals(result, []);
  assertEquals(called, 0);
});

Deno.test("embedTexts wraps each text as its own Content entry, chunks by batch size, and forwards config", async () => {
  const seenRequests: EmbedContentParameters[] = [];
  const total = geminiEmbedBatchSize + 5;
  const inputs = Array.from(
    { length: total },
    (_, i) => i === 0 ? "   " : `sample text ${i}`,
  );

  const fakeEmbed = (
    req: EmbedContentParameters,
  ): Promise<EmbedContentResponse> => {
    seenRequests.push(req);
    const contents = Array.isArray(req.contents) ? req.contents : [];
    return Promise.resolve({
      embeddings: contents.map((_, idx) => ({
        values: [seenRequests.length, idx],
      })),
    });
  };

  const vectors = await injectGeminiEmbedContent(fakeEmbed)(() =>
    embedTexts(inputs, { outputDimensionality: 256, taskType: "CLUSTERING" })
  )();

  assertEquals(seenRequests.length, 2);
  assertEquals(seenRequests[0].model, geminiEmbeddingVersion);
  assertEquals(seenRequests[0].config, {
    outputDimensionality: 256,
    taskType: "CLUSTERING",
  });
  const firstBatch = seenRequests[0].contents;
  assertEquals(Array.isArray(firstBatch) ? firstBatch.length : 0, 100);
  assertEquals(
    Array.isArray(firstBatch) ? firstBatch[0] : null,
    { parts: [{ text: " " }] },
  );
  assertEquals(
    Array.isArray(firstBatch) ? firstBatch[1] : null,
    { parts: [{ text: "sample text 1" }] },
  );
  const secondBatch = seenRequests[1].contents;
  assertEquals(Array.isArray(secondBatch) ? secondBatch.length : 0, 5);
  assertEquals(vectors.length, total);
  assertEquals(vectors[0], [1, 0]);
  assertEquals(vectors[total - 1], [2, 4]);
});

Deno.test("embedText returns a single embedding vector", async () => {
  const vector = await injectGeminiEmbedContent(() =>
    Promise.resolve({ embeddings: [{ values: [0.25, 0.75] }] })
  )(() => embedText("hello world", { outputDimensionality: 2 }))();
  assertEquals(vector, [0.25, 0.75]);
});

Deno.test("embedTexts throws loudly on mismatched count or empty vector", async () => {
  await assertRejects(
    () =>
      injectGeminiEmbedContent(() =>
        Promise.resolve({ embeddings: [{ values: [0.1] }] })
      )(() => embedTexts(["one", "two"]))(),
    Error,
    "returned 1 embeddings for 2 inputs",
  );

  await assertRejects(
    () =>
      injectGeminiEmbedContent(() =>
        Promise.resolve({ embeddings: [{ values: [] }] })
      )(() => embedTexts(["one"]))(),
    Error,
    "empty vector at index 0",
  );
});
