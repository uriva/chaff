import { assertEquals } from "@std/assert";
import { z } from "zod/v4";
import {
  arrayWrapCorrection,
  booleanParseCorrection,
  coerceArgs,
  jsonArrayParseCorrection,
  nullOptionalOmitCorrection,
  numberParseCorrection,
  quotedKeyUnwrapCorrection,
  rootJsonObjectParseCorrection,
} from "../src/argCoercion.ts";

const schemaOf = (s: z.ZodType) => z.toJSONSchema(s);

Deno.test("coerceArgs no-op when args already match", () => {
  const schema = schemaOf(
    z.object({
      query: z.object({
        name: z.string(),
        episode: z.number(),
        season: z.number(),
      }),
      timeout: z.number().optional(),
    }),
  );
  const input = {
    query: { name: "x", episode: 1, season: 2 },
    timeout: 5,
  };
  const { args, corrections } = coerceArgs(schema, input);
  assertEquals(args, input);
  assertEquals(corrections, []);
});

Deno.test("coerceArgs wraps flat args into nested object when unambiguous", () => {
  const schema = schemaOf(
    z.object({
      query: z.object({
        name: z.string(),
        episode: z.number(),
        season: z.number(),
      }),
      timeout: z.number().optional(),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    name: "x",
    episode: 1,
    season: 2,
  });
  assertEquals(args, { query: { name: "x", episode: 1, season: 2 } });
  assertEquals(corrections.length, 3);
});

Deno.test("coerceArgs corrects case mismatch on key", () => {
  const schema = schemaOf(z.object({ name: z.string() }));
  const { args, corrections } = coerceArgs(schema, { Name: "x" });
  assertEquals(args, { name: "x" });
  assertEquals(corrections.length, 1);
});

Deno.test("coerceArgs corrects snake_case to camelCase", () => {
  const schema = schemaOf(z.object({ episodeNumber: z.number() }));
  const { args, corrections } = coerceArgs(schema, { episode_number: 3 });
  assertEquals(args, { episodeNumber: 3 });
  assertEquals(corrections.length, 1);
});

Deno.test("coerceArgs corrects PascalCase to camelCase", () => {
  const schema = schemaOf(z.object({ episodeNumber: z.number() }));
  const { args, corrections } = coerceArgs(schema, { EpisodeNumber: 3 });
  assertEquals(args, { episodeNumber: 3 });
  assertEquals(corrections.length, 1);
});

Deno.test("coerceArgs corrects kebab-case to camelCase", () => {
  const schema = schemaOf(z.object({ episodeNumber: z.number() }));
  const { args, corrections } = coerceArgs(schema, { "episode-number": 3 });
  assertEquals(args, { episodeNumber: 3 });
  assertEquals(corrections.length, 1);
});

Deno.test("coerceArgs leaves args alone when ambiguous", () => {
  const schema = schemaOf(
    z.object({
      a: z.object({ shared: z.string() }),
      b: z.object({ shared: z.string() }),
    }),
  );
  const input = { shared: "x" };
  const { args, corrections } = coerceArgs(schema, input);
  assertEquals(args, input);
  assertEquals(corrections, []);
});

Deno.test("coerceArgs relocates a single wrong key to deep path when unique", () => {
  const schema = schemaOf(
    z.object({
      query: z.object({
        filters: z.object({
          season: z.number(),
        }),
      }),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    query: { filters: {}, season: 2 },
  });
  assertEquals(args, { query: { filters: { season: 2 } } });
  assertEquals(corrections.length, 1);
});

Deno.test("coerceArgs handles multiple wrong keys one at a time", () => {
  const schema = schemaOf(
    z.object({
      query: z.object({
        name: z.string(),
        episode: z.number(),
      }),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    Name: "x",
    Episode: 1,
  });
  assertEquals(args, { query: { name: "x", episode: 1 } });
  assertEquals(corrections.length, 2);
});

Deno.test("coerceArgs preserves correctly placed keys at top level", () => {
  const schema = schemaOf(
    z.object({
      query: z.object({ name: z.string() }),
      timeout: z.number().optional(),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    query: { name: "x" },
    Timeout: 5,
  });
  assertEquals(args, { query: { name: "x" }, timeout: 5 });
  assertEquals(corrections.length, 1);
});

Deno.test("coerceArgs nests flat title under query for video source schema", () => {
  const schema = schemaOf(
    z.object({
      query: z.object({
        title: z.string().nullable().optional(),
        year: z.number().nullable().optional(),
        season: z.number().nullable().optional(),
      }),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    title: "Never Let Me Go",
  });
  assertEquals(args, { query: { title: "Never Let Me Go" } });
  assertEquals(corrections.length, 1);
});

Deno.test("coerceArgs treats undefined as empty object when schema expects an object", () => {
  const schema = schemaOf(z.object({}));
  const { args, corrections } = coerceArgs(schema, undefined);
  assertEquals(args, {});
  assertEquals(corrections, []);
});

Deno.test("coerceArgs wraps a scalar into a single-element array when schema expects an array", () => {
  const schema = schemaOf(
    z.object({ query: z.array(z.string()).optional(), mapId: z.string() }),
  );
  const { args, corrections } = coerceArgs(schema, {
    mapId: "m1",
    query: "ramen",
  });
  assertEquals(args, { mapId: "m1", query: ["ramen"] });
  assertEquals(corrections, [arrayWrapCorrection("query")]);
});

Deno.test("coerceArgs wraps a single object into an array when schema expects an array of objects", () => {
  const schema = schemaOf(
    z.object({ filters: z.array(z.object({ season: z.number() })) }),
  );
  const { args, corrections } = coerceArgs(schema, { filters: { season: 2 } });
  assertEquals(args, { filters: [{ season: 2 }] });
  assertEquals(corrections, [arrayWrapCorrection("filters")]);
});

Deno.test("coerceArgs wraps scalars nested deep in the args tree", () => {
  const schema = schemaOf(
    z.object({
      query: z.object({ tags: z.array(z.string()), name: z.string() }),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    query: { tags: "a", name: "x" },
  });
  assertEquals(args, { query: { tags: ["a"], name: "x" } });
  assertEquals(corrections, [arrayWrapCorrection("query.tags")]);
});

Deno.test("coerceArgs leaves existing arrays untouched", () => {
  const schema = schemaOf(z.object({ query: z.array(z.string()).optional() }));
  const input = { query: ["a", "b"] };
  const { args, corrections } = coerceArgs(schema, input);
  assertEquals(args, input);
  assertEquals(corrections, []);
});

Deno.test("coerceArgs does not unwrap an array when schema expects a string", () => {
  const schema = schemaOf(z.object({ query: z.string().optional() }));
  const input = { query: ["a", "b"] };
  const { args, corrections } = coerceArgs(schema, input);
  assertEquals(args, input);
  assertEquals(corrections, []);
});

Deno.test("coerceArgs wraps after renaming when both are needed", () => {
  const schema = schemaOf(z.object({ query: z.array(z.string()) }));
  const { args, corrections } = coerceArgs(schema, { Query: "x" });
  assertEquals(args, { query: ["x"] });
  assertEquals(corrections.length, 2);
  assertEquals(corrections[1], arrayWrapCorrection("query"));
});

Deno.test("coerceArgs wraps scalar items inside array-of-object elements", () => {
  const schema = schemaOf(
    z.object({
      groups: z.array(z.object({ tags: z.array(z.string()) })),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    groups: [{ tags: "a" }],
  });
  assertEquals(args, { groups: [{ tags: ["a"] }] });
  assertEquals(corrections, [arrayWrapCorrection("groups.0.tags")]);
});

Deno.test("coerceArgs parses stringified JSON arrays into real arrays", () => {
  const schema = schemaOf(
    z.object({
      tags: z.array(z.string()),
      emptyList: z.array(z.string()).optional(),
      nested: z.object({ items: z.array(z.number()) }).optional(),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    tags: '  ["alpha", "beta"]  ',
    emptyList: "[]",
    nested: { items: "[1, 2, 3]" },
  });
  assertEquals(args, {
    tags: ["alpha", "beta"],
    emptyList: [],
    nested: { items: [1, 2, 3] },
  });
  assertEquals(corrections, [
    jsonArrayParseCorrection("tags"),
    jsonArrayParseCorrection("emptyList"),
    jsonArrayParseCorrection("nested.items"),
  ]);
});

Deno.test("coerceArgs still wraps non-JSON or malformed bracket strings into single-element arrays", () => {
  const schema = schemaOf(
    z.object({
      tags: z.array(z.string()),
      raw: z.array(z.string()),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    tags: "single-tag",
    raw: "[not valid json]",
  });
  assertEquals(args, {
    tags: ["single-tag"],
    raw: ["[not valid json]"],
  });
  assertEquals(corrections, [
    arrayWrapCorrection("tags"),
    arrayWrapCorrection("raw"),
  ]);
});

Deno.test("coerceArgs parses stringified JSON arrays after key rename and inside array elements", () => {
  const schema = schemaOf(
    z.object({
      groups: z.array(z.object({ tags: z.array(z.string()) })),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    Groups: '[{"tags": "[\\"x\\", \\"y\\"]"}]',
  });
  assertEquals(args, { groups: [{ tags: ["x", "y"] }] });
  assertEquals(corrections.length, 3);
  assertEquals(corrections[1], jsonArrayParseCorrection("groups"));
  assertEquals(corrections[2], jsonArrayParseCorrection("groups.0.tags"));
});

Deno.test("coerceArgs leaves stringified JSON array untouched when schema expects a string", () => {
  const schema = schemaOf(z.object({ payload: z.string() }));
  const input = { payload: '["a", "b"]' };
  const { args, corrections } = coerceArgs(schema, input);
  assertEquals(args, input);
  assertEquals(corrections, []);
});

Deno.test("coerceArgs parses stringified root JSON object and applies downstream coercions", () => {
  const schema = schemaOf(
    z.object({
      projectId: z.string(),
      issueNumbers: z.array(z.number()),
    }),
  );
  const { args, corrections } = coerceArgs(
    schema,
    '{"project_id": "p1", "issueNumbers": "[3, 4]"}',
  );
  assertEquals(args, { projectId: "p1", issueNumbers: [3, 4] });
  assertEquals(corrections[0], rootJsonObjectParseCorrection);
  assertEquals(corrections[2], jsonArrayParseCorrection("issueNumbers"));
});

Deno.test("coerceArgs leaves invalid stringified root JSON untouched", () => {
  const schema = schemaOf(z.object({ projectId: z.string() }));
  const { args, corrections } = coerceArgs(schema, "not-json");
  assertEquals(args, "not-json");
  assertEquals(corrections, []);
});

Deno.test("coerceArgs coerces numeric strings in scalar, nullable, and array number fields", () => {
  const schema = schemaOf(
    z.object({
      limit: z.number().int(),
      ratio: z.number().nullable(),
      ids: z.array(z.number()),
      singleId: z.array(z.number()),
      jsonStringIds: z.array(z.number()),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    limit: " 25 ",
    ratio: "-1.5",
    ids: ["3", "4"],
    singleId: "7",
    jsonStringIds: '["8", "9"]',
  });
  assertEquals(args, {
    limit: 25,
    ratio: -1.5,
    ids: [3, 4],
    singleId: [7],
    jsonStringIds: [8, 9],
  });
  assertEquals(corrections, [
    jsonArrayParseCorrection("jsonStringIds"),
    arrayWrapCorrection("singleId"),
    numberParseCorrection("limit"),
    numberParseCorrection("ratio"),
    numberParseCorrection("ids.0"),
    numberParseCorrection("ids.1"),
    numberParseCorrection("singleId.0"),
    numberParseCorrection("jsonStringIds.0"),
    numberParseCorrection("jsonStringIds.1"),
  ]);
});

Deno.test("coerceArgs does not coerce numeric strings when schema allows strings or string is invalid for integer", () => {
  const schema = schemaOf(
    z.object({
      text: z.string(),
      either: z.union([z.string(), z.number()]),
      count: z.number().int(),
      emptyNum: z.number(),
    }),
  );
  const input = {
    text: "42",
    either: "42",
    count: "3.5",
    emptyNum: "   ",
  };
  const { args, corrections } = coerceArgs(schema, input);
  assertEquals(args, input);
  assertEquals(corrections, []);
});

Deno.test("coerceArgs coerces boolean strings when schema expects boolean and leaves string-allowing unions untouched", () => {
  const schema = schemaOf(
    z.object({
      lineNumbers: z.boolean().optional(),
      verbose: z.boolean().nullable(),
      flags: z.array(z.boolean()),
      text: z.string(),
      either: z.union([z.string(), z.boolean()]),
      invalid: z.boolean(),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    lineNumbers: "false",
    verbose: " TRUE ",
    flags: ["true", "false"],
    text: "false",
    either: "true",
    invalid: "yes",
  });
  assertEquals(args, {
    lineNumbers: false,
    verbose: true,
    flags: [true, false],
    text: "false",
    either: "true",
    invalid: "yes",
  });
  assertEquals(corrections, [
    booleanParseCorrection("lineNumbers"),
    booleanParseCorrection("verbose"),
    booleanParseCorrection("flags.0"),
    booleanParseCorrection("flags.1"),
  ]);
});

Deno.test("coerceArgs omits null values on optional non-nullable fields while preserving nullable and required fields", () => {
  const schema = schemaOf(
    z.object({
      query: z.string(),
      animated: z.boolean().optional(),
      season: z.number().optional(),
      nested: z.object({
        dubbed: z.string().optional(),
        requiredFlag: z.boolean(),
      }).optional(),
      nullableOpt: z.string().nullable().optional(),
      requiredBool: z.boolean(),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    query: "hero entrance",
    animated: null,
    season: null,
    nested: {
      dubbed: null,
      requiredFlag: true,
    },
    nullableOpt: null,
    requiredBool: null,
  });
  assertEquals(args, {
    query: "hero entrance",
    nested: { requiredFlag: true },
    nullableOpt: null,
    requiredBool: null,
  });
  assertEquals(corrections, [
    nullOptionalOmitCorrection("animated"),
    nullOptionalOmitCorrection("season"),
    nullOptionalOmitCorrection("nested.dubbed"),
  ]);
});

Deno.test("coerceArgs omits null optional value after key style rewrite and inside arrays of objects", () => {
  const schema = schemaOf(
    z.object({
      isAnimated: z.boolean().optional(),
      items: z.array(
        z.object({
          name: z.string(),
          note: z.string().optional(),
        }),
      ).optional(),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    is_animated: null,
    items: [{ name: "scene", note: null }],
  });
  assertEquals(args, {
    items: [{ name: "scene" }],
  });
  assertEquals(corrections, [
    'moved "is_animated" to "isAnimated"',
    nullOptionalOmitCorrection("items.0.note"),
    nullOptionalOmitCorrection("isAnimated"),
  ]);
});

Deno.test("coerceArgs unwraps literal double quotes around nested free-form object keys", () => {
  const schema = schemaOf(
    z.object({
      params: z.object({
        headers: z.record(z.string(), z.unknown()),
      }),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    params: {
      headers: {
        '"x-webhook-signature"': "sha256=deadbeef",
      },
    },
  });
  assertEquals(args, {
    params: {
      headers: {
        "x-webhook-signature": "sha256=deadbeef",
      },
    },
  });
  assertEquals(corrections, [
    quotedKeyUnwrapCorrection("params.headers.x-webhook-signature"),
  ]);
});

Deno.test("coerceArgs unwraps quoted object keys inside arrays", () => {
  const schema = schemaOf(
    z.object({
      items: z.array(z.record(z.string(), z.string())),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    items: [{ '"x-request-id"': "1" }],
  });
  assertEquals(args, {
    items: [{ "x-request-id": "1" }],
  });
  assertEquals(corrections, [
    quotedKeyUnwrapCorrection("items.0.x-request-id"),
  ]);
});

Deno.test("coerceArgs unwraps quoted top-level and known schema property keys", () => {
  const schema = schemaOf(
    z.object({
      "content-type": z.string(),
      "x-api-key": z.string(),
      "a b": z.string().optional(),
      nested: z.object({
        "x-request-id": z.string(),
      }).optional(),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    '"content-type"': "application/json",
    '"x-api-key"': "abc",
    '"a b"': "val",
    '"nested"': { '"x-request-id"': "req-1" },
  });
  assertEquals(args, {
    "content-type": "application/json",
    "x-api-key": "abc",
    "a b": "val",
    nested: { "x-request-id": "req-1" },
  });
  assertEquals(corrections, [
    quotedKeyUnwrapCorrection("content-type"),
    quotedKeyUnwrapCorrection("x-api-key"),
    quotedKeyUnwrapCorrection("a b"),
    quotedKeyUnwrapCorrection("nested"),
    quotedKeyUnwrapCorrection("nested.x-request-id"),
  ]);
});

Deno.test("coerceArgs unwraps quoted keys inside stringified JSON objects", () => {
  const schema = schemaOf(
    z.object({
      params: z.object({
        headers: z.record(z.string(), z.string()),
      }),
    }),
  );
  const { args, corrections } = coerceArgs(schema, {
    params: '{"headers": {"\\"x-webhook-signature\\"": "sha256=deadbeef"}}',
  });
  assertEquals(args, {
    params: {
      headers: {
        "x-webhook-signature": "sha256=deadbeef",
      },
    },
  });
  assertEquals(corrections, [
    quotedKeyUnwrapCorrection("params.headers.x-webhook-signature"),
  ]);
});

Deno.test("coerceArgs preserves quoted keys on collision, literal schema property, inner quotes, empty quotes, and unmatched quote", () => {
  const collisionSchema = schemaOf(
    z.object({
      headers: z.record(z.string(), z.string()),
    }),
  );
  const collisionInput = {
    headers: {
      "x-webhook-signature": "real",
      '"x-webhook-signature"': "quoted",
    },
  };
  assertEquals(coerceArgs(collisionSchema, collisionInput), {
    args: collisionInput,
    corrections: [],
  });

  const literalPropSchema = schemaOf(
    z.object({
      '"content-type"': z.string(),
    }),
  );
  const literalPropInput = {
    '"content-type"': "application/json",
  };
  assertEquals(coerceArgs(literalPropSchema, literalPropInput), {
    args: literalPropInput,
    corrections: [],
  });

  const malformedQuotesSchema = schemaOf(z.record(z.string(), z.string()));
  const malformedQuotesInput = {
    '"a" and "b"': "1",
    '""': "2",
    '"unterminated': "3",
  };
  assertEquals(coerceArgs(malformedQuotesSchema, malformedQuotesInput), {
    args: malformedQuotesInput,
    corrections: [],
  });
});
