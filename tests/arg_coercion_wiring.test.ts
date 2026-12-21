import { assertEquals } from "@std/assert";
import { z } from "zod/v4";
import {
  callToResult,
  createSkillTools,
  runCommandParametersAliasCorrection,
  tool,
} from "../src/agent.ts";
import {
  arrayWrapCorrection,
  numberParseCorrection,
  quotedKeyUnwrapCorrection,
  rootJsonObjectParseCorrection,
} from "../src/argCoercion.ts";

const findEpisode = tool({
  name: "find_episode",
  description: "find an episode",
  parameters: z.object({
    query: z.object({
      name: z.string(),
      episode: z.number(),
      season: z.number(),
    }),
    timeout: z.number().optional(),
  }),
  handler: ({ query, timeout }) =>
    Promise.resolve(
      `found ${query.name} s${query.season}e${query.episode} timeout=${
        timeout ?? "n/a"
      }`,
    ),
});

const getVideoSource = tool({
  name: "get_best_video_source",
  description: "get video source",
  parameters: z.object({
    query: z.object({
      title: z.string(),
      year: z.number().optional(),
    }),
  }),
  handler: ({ query }) => Promise.resolve(`source for ${query.title}`),
});

Deno.test("callToResult coerces flat args into nested shape and prefixes the result", async () => {
  const out = await callToResult([findEpisode])({
    name: "find_episode",
    args: { name: "Lost", episode: 1, season: 2 },
    id: "call-1",
  });
  assertEquals(out?.toolCallId, "call-1");
  if (!out) throw new Error("expected a result");
  // Prefix mentions the auto-correction.
  if (!out.result.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected prefix, got: ${out.result}`);
  }
  // Underlying tool ran with correctly shaped args.
  if (!out.result.includes("found Lost s2e1")) {
    throw new Error(`expected handler result, got: ${out.result}`);
  }
});

Deno.test("callToResult does not add prefix when args are already canonical", async () => {
  const out = await callToResult([findEpisode])({
    name: "find_episode",
    args: { query: { name: "Lost", episode: 1, season: 2 } },
    id: "call-2",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith("[arguments auto-corrected"), false);
});

Deno.test("callToResult prefixes error when coerced args still fail validation", async () => {
  const out = await callToResult([findEpisode])({
    name: "find_episode",
    args: { Name: "Lost" }, // case-corrected to `name`, then validation fails (missing episode/season)
    id: "call-3",
  });
  if (!out) throw new Error("expected a result");
  if (!out.result.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected correction prefix, got: ${out.result}`);
  }
  if (!out.result.includes("Invalid arguments")) {
    throw new Error(`expected validation error, got: ${out.result}`);
  }
});

Deno.test("run_command coerces inner skill-tool params and prefixes the result", async () => {
  const skillTools = createSkillTools([
    {
      name: "video",
      description: "video skill",
      instructions: "x",
      tools: [findEpisode],
    },
  ]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "video/find_episode",
      params: { Name: "Lost", Episode: 1, Season: 2 },
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  if (!out.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected prefix, got: ${out}`);
  }
  if (!out.includes("found Lost s2e1")) {
    throw new Error(`expected handler output, got: ${out}`);
  }
});

Deno.test("run_command leaves canonical params alone", async () => {
  const skillTools = createSkillTools([
    {
      name: "video",
      description: "video skill",
      instructions: "x",
      tools: [findEpisode],
    },
  ]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "video/find_episode",
      params: { query: { name: "Lost", episode: 1, season: 2 } },
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.startsWith("[arguments auto-corrected"), false);
  if (!out.includes("found Lost s2e1")) {
    throw new Error(`expected handler output, got: ${out}`);
  }
});

Deno.test("callToResult error includes expected object shape when string is passed for object", async () => {
  const out = await callToResult([getVideoSource])({
    name: "get_best_video_source",
    args: { query: "Mrs. Doubtfire" },
    id: "call-4",
  });
  if (!out) throw new Error("expected a result");
  if (!out.result.includes("Invalid arguments")) {
    throw new Error(`expected validation error, got: ${out.result}`);
  }
  if (!out.result.includes("expected object")) {
    throw new Error(`expected object type hint, got: ${out.result}`);
  }
  if (!out.result.includes("title: string")) {
    throw new Error(`expected field hint, got: ${out.result}`);
  }
});

Deno.test("run_command error includes expected object shape when string is passed for object", async () => {
  const skillTools = createSkillTools([
    {
      name: "video",
      description: "video skill",
      instructions: "x",
      tools: [getVideoSource],
    },
  ]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "video/get_best_video_source",
      params: { query: "Mrs. Doubtfire" },
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  if (!out.includes("Invalid parameters")) {
    throw new Error(`expected validation error, got: ${out}`);
  }
  if (!out.includes("expected object")) {
    throw new Error(`expected object type hint, got: ${out}`);
  }
  if (!out.includes("title: string")) {
    throw new Error(`expected field hint, got: ${out}`);
  }
});

const searchMap = tool({
  name: "search_map",
  description: "search pins on a map",
  parameters: z.object({
    mapId: z.string(),
    query: z.array(z.string()).optional(),
  }),
  handler: ({ query }) =>
    Promise.resolve(`queries: ${(query ?? []).join(",")}`),
});

Deno.test("callToResult wraps a scalar into an array when the schema expects an array", async () => {
  const out = await callToResult([searchMap])({
    name: "search_map",
    args: { mapId: "m1", query: "ramen" },
    id: "call-5",
  });
  if (!out) throw new Error("expected a result");
  if (!out.result.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected correction prefix, got: ${out.result}`);
  }
  if (!out.result.includes(arrayWrapCorrection("query"))) {
    throw new Error(`expected wrap correction, got: ${out.result}`);
  }
  if (!out.result.includes("queries: ramen")) {
    throw new Error(`expected handler result, got: ${out.result}`);
  }
});

Deno.test("run_command wraps a scalar into an array for a skill tool param", async () => {
  const skillTools = createSkillTools([
    {
      name: "geo",
      description: "geo skill",
      instructions: "x",
      tools: [searchMap],
    },
  ]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "geo/search_map",
      params: { mapId: "m1", query: "ramen" },
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  if (!out.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected correction prefix, got: ${out}`);
  }
  if (!out.includes("queries: ramen")) {
    throw new Error(`expected handler output, got: ${out}`);
  }
});

Deno.test("run_command handles undefined params when sub-tool expects object", async () => {
  const skillTools = createSkillTools([
    {
      name: "video",
      description: "video skill",
      instructions: "x",
      tools: [
        tool({
          name: "check_quota",
          description: "check quota",
          parameters: z.object({}),
          handler: () => Promise.resolve("success"),
        }),
      ],
    },
  ]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "video/check_quota",
      params: undefined,
    },
    "call-id",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  assertEquals(out.includes("success"), true);
});

Deno.test("callToResult with run_command silently accepts params.spinnerText without auto-correction warning", async () => {
  const skillTools = createSkillTools([
    {
      name: "video",
      description: "video skill",
      instructions: "x",
      tools: [findEpisode],
    },
  ]);
  const out = await callToResult(skillTools, [
    {
      name: "video",
      description: "video skill",
      instructions: "x",
      tools: [findEpisode],
    },
  ])({
    name: "run_command",
    args: {
      command: "video/find_episode",
      params: {
        query: { name: "Lost", episode: 1, season: 2 },
        spinnerText: "Searching episode...",
      },
    },
    id: "call-spinner-nested",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result.startsWith("[arguments auto-corrected"), false);
  assertEquals(out.result, "found Lost s2e1 timeout=n/a");
});

Deno.test("callToResult unwraps stringified JSON params wrapper on direct skill tool call", async () => {
  const skill = {
    name: "video",
    description: "video skill",
    instructions: "x",
    tools: [findEpisode],
  };
  const skillTools = createSkillTools([skill]);
  const out = await callToResult(skillTools, [skill])({
    name: "video/find_episode",
    args: {
      params: '{"query": {"name": "Lost", "episode": "1", "season": "2"}}',
    },
    id: "call-stringified-params",
  });
  if (!out) throw new Error("expected a result");
  if (!out.result.includes(rootJsonObjectParseCorrection)) {
    throw new Error(
      `expected root JSON object parse notice, got: ${out.result}`,
    );
  }
  if (!out.result.includes(numberParseCorrection("query.episode"))) {
    throw new Error(`expected number parse notice, got: ${out.result}`);
  }
  if (!out.result.includes("found Lost s2e1")) {
    throw new Error(`expected handler result, got: ${out.result}`);
  }
});

Deno.test("run_command parses stringified JSON params directly", async () => {
  const skill = {
    name: "video",
    description: "video skill",
    instructions: "x",
    tools: [findEpisode],
  };
  const skillTools = createSkillTools([skill]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const out = await runCommand.handler(
    {
      command: "video/find_episode",
      params: '{"query": {"name": "Lost", "episode": 1, "season": 2}}',
    },
    "call-run-cmd-stringified-params",
  );
  if (typeof out !== "string") throw new Error("expected string result");
  if (!out.includes(rootJsonObjectParseCorrection)) {
    throw new Error(`expected root JSON object parse notice, got: ${out}`);
  }
  if (!out.includes("found Lost s2e1")) {
    throw new Error(`expected handler result, got: ${out}`);
  }
});

Deno.test("callToResult preserves legitimate params string field on skill tool", async () => {
  const rawPayloadTool = tool({
    name: "send_raw",
    description: "send raw json payload string",
    parameters: z.object({ params: z.string() }),
    handler: ({ params }) => Promise.resolve(`raw=${params}`),
  });
  const skill = {
    name: "net",
    description: "network skill",
    instructions: "x",
    tools: [rawPayloadTool],
  };
  const skillTools = createSkillTools([skill]);
  const out = await callToResult(skillTools, [skill])({
    name: "net/send_raw",
    args: { params: '{"ok": true}' },
    id: "call-legit-params-string",
  });
  if (!out) throw new Error("expected a result");
  assertEquals(out.result, 'raw={"ok": true}');
});

Deno.test("callToResult coerces numeric strings inside number arrays for skill tool calls", async () => {
  const trackIssues = tool({
    name: "track_issues",
    description: "track active issue numbers",
    parameters: z.object({
      projectId: z.string(),
      issueNumbers: z.array(z.number()).optional(),
    }),
    handler: ({ projectId, issueNumbers }) =>
      Promise.resolve(`${projectId}:${(issueNumbers ?? []).join(",")}`),
  });
  const skill = {
    name: "tracker",
    description: "tracker skill",
    instructions: "x",
    tools: [trackIssues],
  };
  const skillTools = createSkillTools([skill]);

  const singleStr = await callToResult(skillTools, [skill])({
    name: "tracker/track_issues",
    args: { projectId: "p1", issueNumbers: "3" },
    id: "call-single-num-str",
  });
  if (!singleStr) throw new Error("expected a result");
  if (!singleStr.result.includes("p1:3")) {
    throw new Error(`expected coerced single number, got: ${singleStr.result}`);
  }

  const strArray = await callToResult(skillTools, [skill])({
    name: "tracker/track_issues",
    args: { projectId: "p1", issueNumbers: ["3", "4"] },
    id: "call-num-str-arr",
  });
  if (!strArray) throw new Error("expected a result");
  if (!strArray.result.includes("p1:3,4")) {
    throw new Error(`expected coerced number array, got: ${strArray.result}`);
  }
});

Deno.test("callToResult routes direct and bare skill tools with a command parameter instead of hijacking into run_command", async () => {
  const execTool = tool({
    name: "exec",
    description: "run a shell command",
    parameters: z.object({ command: z.string() }),
    handler: ({ command }) => Promise.resolve(`ran:${command}`),
  });
  const readTool = tool({
    name: "read",
    description: "read a file",
    parameters: z.object({
      path: z.string(),
      line_numbers: z.boolean().optional(),
    }),
    handler: ({ path, line_numbers }) =>
      Promise.resolve(`read:${path}:nums=${String(line_numbers)}`),
  });
  const skill = {
    name: "workspace",
    description: "workspace skill",
    instructions: "x",
    tools: [execTool, readTool],
  };
  const skillTools = createSkillTools([skill]);

  const directSlash = await callToResult(skillTools, [skill])({
    name: "workspace/exec",
    args: { command: "cd /tmp/app && ls" },
    id: "call-direct-slash-command-param",
  });
  if (!directSlash) throw new Error("expected a result");
  assertEquals(directSlash.result, "ran:cd /tmp/app && ls");

  const bareExec = await callToResult(skillTools, [skill])({
    name: "exec",
    args: { command: "echo /tmp/ok" },
    id: "call-bare-command-param",
  });
  if (!bareExec) throw new Error("expected a result");
  if (!bareExec.result.includes("ran:echo /tmp/ok")) {
    throw new Error(`expected bare exec result, got: ${bareExec.result}`);
  }

  const boolString = await callToResult(skillTools, [skill])({
    name: "workspace/read",
    args: { path: "/app/main.ts", line_numbers: "false" },
    id: "call-bool-string-param",
  });
  if (!boolString) throw new Error("expected a result");
  if (!boolString.result.includes("read:/app/main.ts:nums=false")) {
    throw new Error(`expected coerced boolean, got: ${boolString.result}`);
  }

  const shellInRunCommand = await callToResult(skillTools, [skill])({
    name: "run_command",
    args: { command: "cd /tmp/app && ls" },
    id: "call-shell-in-run-command",
  });
  if (!shellInRunCommand) throw new Error("expected a result");
  if (!shellInRunCommand.result.includes("skillName/toolName")) {
    throw new Error(
      `expected actionable skillName/toolName guidance, got: ${shellInRunCommand.result}`,
    );
  }
  if (!shellInRunCommand.result.includes('command="workspace/exec"')) {
    throw new Error(
      `expected concrete command-tool example, got: ${shellInRunCommand.result}`,
    );
  }
});

Deno.test("callToResult coerces run_command parameters alias to params", async () => {
  const skill = {
    name: "video",
    description: "video skill",
    instructions: "x",
    tools: [findEpisode],
  };
  const skillTools = createSkillTools([skill]);
  const out = await callToResult(skillTools, [skill])({
    name: "run_command",
    args: {
      command: "video/find_episode",
      parameters: { query: { name: "Lost", episode: 1, season: 2 } },
    },
    id: "call-run-cmd-parameters-alias",
  });
  if (!out) throw new Error("expected a result");
  if (!out.result.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected correction prefix, got: ${out.result}`);
  }
  if (!out.result.includes(runCommandParametersAliasCorrection)) {
    throw new Error(`expected parameters alias notice, got: ${out.result}`);
  }
  if (!out.result.includes("found Lost s2e1")) {
    throw new Error(`expected handler result, got: ${out.result}`);
  }
});

Deno.test("callToResult and run_command unwrap literal quotes around object keys", async () => {
  const sendWebhook = tool({
    name: "send_webhook",
    description: "send a webhook request",
    parameters: z.object({
      params: z.object({
        headers: z.record(z.string(), z.string()),
      }),
    }),
    handler: ({ params }) =>
      Promise.resolve(`headers=${JSON.stringify(params.headers)}`),
  });

  const direct = await callToResult([sendWebhook])({
    name: "send_webhook",
    args: {
      params: {
        headers: { '"x-webhook-signature"': "sha256=deadbeef" },
      },
    },
    id: "call-quoted-key-direct",
  });
  if (!direct) throw new Error("expected a result");
  if (!direct.result.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected correction prefix, got: ${direct.result}`);
  }
  if (
    !direct.result.includes(
      quotedKeyUnwrapCorrection("params.headers.x-webhook-signature"),
    )
  ) {
    throw new Error(`expected quoted key correction, got: ${direct.result}`);
  }
  if (
    !direct.result.includes(
      'headers={"x-webhook-signature":"sha256=deadbeef"}',
    )
  ) {
    throw new Error(`expected unwrapped header key, got: ${direct.result}`);
  }

  const skill = {
    name: "net",
    description: "network skill",
    instructions: "x",
    tools: [sendWebhook],
  };
  const skillTools = createSkillTools([skill]);
  const runCommand = skillTools.find((t) => t.name === "run_command");
  if (!runCommand) throw new Error("run_command missing");
  const viaRunCommand = await runCommand.handler(
    {
      command: "net/send_webhook",
      params: {
        params: {
          headers: { '"x-webhook-signature"': "sha256=deadbeef" },
        },
      },
    },
    "call-quoted-key-run-command",
  );
  if (typeof viaRunCommand !== "string") {
    throw new Error("expected string result");
  }
  if (!viaRunCommand.startsWith("[arguments auto-corrected:")) {
    throw new Error(`expected correction prefix, got: ${viaRunCommand}`);
  }
  if (
    !viaRunCommand.includes(
      quotedKeyUnwrapCorrection("params.headers.x-webhook-signature"),
    )
  ) {
    throw new Error(`expected quoted key correction, got: ${viaRunCommand}`);
  }
  if (
    !viaRunCommand.includes(
      'headers={"x-webhook-signature":"sha256=deadbeef"}',
    )
  ) {
    throw new Error(`expected unwrapped header key, got: ${viaRunCommand}`);
  }
});
