// deno-lint-ignore-file no-explicit-any
// Coerces tool-call arguments toward an intended JSON Schema shape when there
// is exactly one reasonable interpretation. Returns the (possibly rewritten)
// args plus a list of human-readable correction descriptions. Empty list means
// the args were already canonical (or ambiguous, in which case nothing was
// changed).

const normalize = (s: string) => s.toLowerCase().replace(/[_\-\s]/g, "");

const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

type Path = string[];

const schemaProperties = (node: any): Record<string, any> | undefined => {
  if (!node || typeof node !== "object") return undefined;
  if (node.properties) return node.properties;
  if (Array.isArray(node.anyOf)) {
    const merged: Record<string, any> = {};
    node.anyOf.forEach((b: any) => {
      const p = schemaProperties(b);
      if (p) Object.assign(merged, p);
    });
    return Object.keys(merged).length ? merged : undefined;
  }
  return undefined;
};

const collectPaths = (
  schema: any,
  prefix: Path,
  acc: Map<string, Path[]>,
) => {
  const props = schemaProperties(schema);
  if (!props) return;
  Object.entries(props).forEach(([key, child]) => {
    const path = [...prefix, key];
    const norm = normalize(key);
    const list = acc.get(norm) ?? [];
    list.push(path);
    acc.set(norm, list);
    collectPaths(child, path, acc);
  });
};

const propertyAt = (schema: any, path: Path): any | undefined => {
  let cursor: any = schema;
  for (const seg of path) {
    const props = schemaProperties(cursor);
    if (!props || !(seg in props)) return undefined;
    cursor = props[seg];
  }
  return cursor;
};

const hasAtPath = (root: any, path: Path): boolean => {
  let cursor: any = root;
  for (const seg of path) {
    if (!isPlainObject(cursor) || !(seg in cursor)) return false;
    cursor = cursor[seg];
  }
  return true;
};

const setAtPath = (root: any, path: Path, value: unknown): any => {
  if (path.length === 0) return value;
  const [head, ...rest] = path;
  if (Array.isArray(root)) {
    const index = Number(head);
    return root.map((item, i) =>
      i === index ? setAtPath(item, rest, value) : item
    );
  }
  const existing = isPlainObject(root) ? root[head] : undefined;
  const child = isPlainObject(existing) || Array.isArray(existing)
    ? existing
    : {};
  return {
    ...(isPlainObject(root) ? root : {}),
    [head]: setAtPath(child, rest, value),
  };
};

const removeAtPath = (root: any, path: Path): any => {
  if (path.length === 0) return root;
  const [head, ...rest] = path;
  if (Array.isArray(root)) {
    if (rest.length === 0) return root;
    const index = Number(head);
    return root.map((item, i) => i === index ? removeAtPath(item, rest) : item);
  }
  if (!isPlainObject(root) || !(head in root)) return root;
  if (rest.length === 0) {
    const next = { ...root };
    delete next[head];
    return next;
  }
  return { ...root, [head]: removeAtPath(root[head], rest) };
};

type Rewrite = { from: Path; to: Path; value: unknown };

// Finds the first key in `args` (depth-first) that is not valid at its current
// schema path and has exactly one unoccupied destination in the schema.
const findRewrite = (
  schema: any,
  rootArgs: any,
  pathIndex: Map<string, Path[]>,
  args: any,
  schemaPath: Path,
): Rewrite | null => {
  if (!isPlainObject(args)) return null;
  for (const [key, value] of Object.entries(args)) {
    const here = [...schemaPath, key];
    if (propertyAt(schema, here) !== undefined) {
      const deeper = findRewrite(schema, rootArgs, pathIndex, value, here);
      if (deeper) return deeper;
      continue;
    }
    const candidates = pathIndex.get(normalize(key)) ?? [];
    const free = candidates.filter((p) => !hasAtPath(rootArgs, p));
    if (free.length !== 1) continue;
    return { from: here, to: free[0], value };
  }
  return null;
};

const correctionFor = ({ from, to }: Rewrite): string =>
  from.join(".") === to.join(".")
    ? `renamed "${from.join(".")}" (case/style)`
    : `moved "${from.join(".")}" to "${to.join(".")}"`;

const applyRewrite = (root: any, rewrite: Rewrite): any =>
  setAtPath(removeAtPath(root, rewrite.from), rewrite.to, rewrite.value);

export const arrayWrapCorrection = (path: string): string =>
  `wrapped "${path}" in a single-element array`;

export const jsonArrayParseCorrection = (path: string) =>
  `parsed "${path}" from JSON array string`;

export const rootJsonObjectParseCorrection =
  "parsed arguments from JSON object string";

export const numberParseCorrection = (path: string): string =>
  `parsed "${path}" from numeric string`;

export const booleanParseCorrection = (path: string): string =>
  `parsed "${path}" from boolean string`;

export const nullOptionalOmitCorrection = (path: string): string =>
  `omitted null optional "${path}"`;

export const quotedKeyUnwrapCorrection = (path: string): string =>
  `unwrapped literal quotes around key "${path}"`;

const unwrapQuotedKey = (key: string): string | undefined =>
  key.length >= 3 &&
    key.startsWith('"') &&
    key.endsWith('"') &&
    !key.slice(1, -1).includes('"')
    ? key.slice(1, -1)
    : undefined;

const unwrapQuotedKeys = (
  schema: any,
  value: unknown,
  path: Path,
): { value: unknown; corrections: string[] } => {
  if (Array.isArray(value)) {
    const items = value.map((item, idx) =>
      unwrapQuotedKeys(schema?.items, item, [...path, String(idx)])
    );
    return {
      value: items.map((item) => item.value),
      corrections: items.flatMap((item) => item.corrections),
    };
  }
  if (!isPlainObject(value)) return { value, corrections: [] };
  const props = schemaProperties(schema);
  const additionalSchema = isPlainObject(schema?.additionalProperties)
    ? schema.additionalProperties
    : undefined;
  const { obj, corrections } = Object.entries(value).reduce<
    { obj: Record<string, unknown>; corrections: string[] }
  >(
    (acc, [key, rawChild]) => {
      const candidate = unwrapQuotedKey(key);
      const shouldUnwrap = candidate !== undefined &&
        !(props && Object.prototype.hasOwnProperty.call(props, key)) &&
        !Object.prototype.hasOwnProperty.call(value, candidate) &&
        !Object.prototype.hasOwnProperty.call(acc.obj, candidate);
      const finalKey = shouldUnwrap ? candidate : key;
      const nextPath = [...path, finalKey];
      const child = unwrapQuotedKeys(
        props?.[finalKey] ?? additionalSchema,
        rawChild,
        nextPath,
      );
      return {
        obj: { ...acc.obj, [finalKey]: child.value },
        corrections: [
          ...acc.corrections,
          ...(shouldUnwrap
            ? [quotedKeyUnwrapCorrection(nextPath.join("."))]
            : []),
          ...child.corrections,
        ],
      };
    },
    { obj: {}, corrections: [] },
  );
  return { value: obj, corrections };
};

export const parseJsonObjectString = (
  value: string,
): Record<string, unknown> | undefined => {
  const trimmed = value.trim();
  if (trimmed === "") return {};
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) return undefined;
  try {
    const parsed = JSON.parse(trimmed);
    return isPlainObject(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
};

// The array schema node when the value at this path is unambiguously meant to
// be an array: either directly, or via an anyOf with exactly one array branch
// (e.g. a nullable array). Multiple array branches means ambiguous.
const arraySchemaNode = (node: any): any | undefined => {
  if (!node || typeof node !== "object") return undefined;
  if (node.type === "array") return node;
  if (Array.isArray(node.anyOf)) {
    const arrayBranches = node.anyOf.filter(arraySchemaNode);
    return arrayBranches.length === 1 ? arrayBranches[0] : undefined;
  }
  return undefined;
};

type Wrap = { path: Path; value: unknown };

// Finds scalar (or single-object) values sitting at paths whose schema says
// "array": wrapping them into a single-element array has exactly one
// reasonable interpretation. The reverse (array -> scalar) is ambiguous and
// left to validation errors.
const findWraps = (schema: any, args: any, path: Path): Wrap[] => {
  if (!isPlainObject(args)) return [];
  const props = schemaProperties(schema);
  if (!props) return [];
  return Object.entries(args).flatMap(([key, value]) => {
    const child = props[key];
    if (child === undefined || value === undefined || value === null) {
      return [];
    }
    const here = [...path, key];
    const arrayNode = arraySchemaNode(child);
    if (!arrayNode) return findWraps(child, value, here);
    if (!Array.isArray(value)) return [{ path: here, value: [value] }];
    return value.flatMap((item, i) =>
      findWraps(arrayNode.items, item, [...here, String(i)])
    );
  });
};

const objectSchemaNode = (node: any): any | undefined => {
  if (!node || typeof node !== "object") return undefined;
  if (node.type === "object" || node.properties !== undefined) return node;
  if (Array.isArray(node.anyOf)) {
    const objBranches = node.anyOf.filter(objectSchemaNode);
    return objBranches.length === 1 ? objBranches[0] : undefined;
  }
  return undefined;
};

const parseJsonObjectSteps = (schema: any, args: any, path: Path): Wrap[] => {
  if (!isPlainObject(args)) return [];
  const props = schemaProperties(schema);
  if (!props) return [];
  return Object.entries(args).flatMap(([key, value]) => {
    const child = props[key];
    if (child === undefined || value === undefined || value === null) {
      return [];
    }
    const here = [...path, key];
    const objNode = objectSchemaNode(child);
    if (objNode && typeof value === "string") {
      const parsed = parseJsonObjectString(value);
      if (parsed !== undefined) {
        return [
          { path: here, value: parsed },
          ...parseJsonObjectSteps(objNode, parsed, here),
        ];
      }
    }
    if (isPlainObject(value)) {
      return parseJsonObjectSteps(child, value, here);
    }
    return [];
  });
};

const parseJsonArrayString = (value: string): unknown[] | undefined => {
  const trimmed = value.trim();
  if (!trimmed.startsWith("[") || !trimmed.endsWith("]")) return undefined;
  try {
    const parsed = JSON.parse(trimmed);
    return Array.isArray(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
};

const parseJsonArraySteps = (schema: any, args: any, path: Path): Wrap[] => {
  if (!isPlainObject(args)) return [];
  const props = schemaProperties(schema);
  if (!props) return [];
  return Object.entries(args).flatMap(([key, value]) => {
    const child = props[key];
    if (child === undefined || value === undefined || value === null) {
      return [];
    }
    const here = [...path, key];
    const arrayNode = arraySchemaNode(child);
    if (!arrayNode) return parseJsonArraySteps(child, value, here);
    if (typeof value === "string") {
      const parsed = parseJsonArrayString(value);
      if (!parsed) return [];
      return [
        { path: here, value: parsed },
        ...parsed.flatMap((item, i) =>
          parseJsonArraySteps(arrayNode.items, item, [...here, String(i)])
        ),
      ];
    }
    if (Array.isArray(value)) {
      return value.flatMap((item, i) =>
        parseJsonArraySteps(arrayNode.items, item, [...here, String(i)])
      );
    }
    return [];
  });
};

type NumericKind = "number" | "integer";

const allowsString = (node: any): boolean => {
  if (!node || typeof node !== "object") return true;
  if (node.type === "string") return true;
  if (Array.isArray(node.type) && node.type.includes("string")) return true;
  if (Array.isArray(node.anyOf)) return node.anyOf.some(allowsString);
  if (
    node.type === undefined &&
    node.properties === undefined &&
    !Array.isArray(node.oneOf) &&
    !Array.isArray(node.enum) &&
    !("const" in node)
  ) return true;
  return false;
};

const numericSchemaKind = (node: any): NumericKind | undefined => {
  if (!node || typeof node !== "object" || allowsString(node)) {
    return undefined;
  }
  if (node.type === "integer") return "integer";
  if (node.type === "number") return "number";
  if (Array.isArray(node.type)) {
    if (node.type.includes("integer") && !node.type.includes("number")) {
      return "integer";
    }
    if (node.type.includes("number")) return "number";
    return undefined;
  }
  if (Array.isArray(node.anyOf)) {
    const kinds = node.anyOf
      .map(numericSchemaKind)
      .filter((k: NumericKind | undefined): k is NumericKind =>
        k !== undefined
      );
    return kinds.length === 1 ? kinds[0] : undefined;
  }
  return undefined;
};

const decimalNumberPattern = /^-?\d+(?:\.\d+)?$/;

const parseNumericString = (
  value: string,
  kind: NumericKind,
): number | undefined => {
  const trimmed = value.trim();
  if (!decimalNumberPattern.test(trimmed)) return undefined;
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) return undefined;
  if (kind === "integer" && !Number.isInteger(parsed)) return undefined;
  return parsed;
};

const isBooleanSchema = (node: any): boolean => {
  if (!node || typeof node !== "object" || allowsString(node)) return false;
  if (node.type === "boolean") return true;
  if (Array.isArray(node.type) && node.type.includes("boolean")) return true;
  if (Array.isArray(node.anyOf)) {
    return node.anyOf.filter(isBooleanSchema).length === 1;
  }
  return false;
};

const parseBooleanString = (value: string): boolean | undefined => {
  const lowered = value.trim().toLowerCase();
  if (lowered === "true") return true;
  if (lowered === "false") return false;
  return undefined;
};

type PrimitiveCoercion = Wrap & { correction: string };

const allowsNull = (node: any): boolean => {
  if (!node || typeof node !== "object") return true;
  if (node.type === "null") return true;
  if (Array.isArray(node.type) && node.type.includes("null")) return true;
  if (Array.isArray(node.anyOf) && node.anyOf.some(allowsNull)) return true;
  if (Array.isArray(node.oneOf) && node.oneOf.some(allowsNull)) return true;
  if (node.const === null) return true;
  if (Array.isArray(node.enum) && node.enum.includes(null)) return true;
  return node.type === undefined &&
    node.properties === undefined &&
    !Array.isArray(node.anyOf) &&
    !Array.isArray(node.oneOf) &&
    !Array.isArray(node.enum) &&
    !("const" in node);
};

const schemaRequiredKeys = (node: any): Set<string> => {
  if (!node || typeof node !== "object") return new Set();
  if (Array.isArray(node.required)) return new Set(node.required);
  if (node.properties === undefined && Array.isArray(node.anyOf)) {
    return new Set(
      node.anyOf.flatMap((b: any) => [...schemaRequiredKeys(b)]),
    );
  }
  return new Set();
};

const findNullOptionalRemovals = (
  schema: any,
  args: any,
  path: Path,
): Path[] => {
  if (isPlainObject(args)) {
    const props = schemaProperties(schema);
    if (!props) return [];
    const requiredKeys = schemaRequiredKeys(schema);
    return Object.entries(args).flatMap(([key, value]) => {
      const child = props[key];
      if (child === undefined) return [];
      const here = [...path, key];
      if (value === null) {
        return !allowsNull(child) && !requiredKeys.has(key) ? [here] : [];
      }
      return findNullOptionalRemovals(child, value, here);
    });
  }
  if (Array.isArray(args)) {
    const arrayNode = arraySchemaNode(schema);
    if (!arrayNode?.items) return [];
    return args.flatMap((item, i) => {
      const itemSchema = Array.isArray(arrayNode.items)
        ? arrayNode.items[i]
        : arrayNode.items;
      return itemSchema === undefined
        ? []
        : findNullOptionalRemovals(itemSchema, item, [...path, String(i)]);
    });
  }
  return [];
};

const findPrimitiveCoercions = (
  schema: any,
  args: any,
  path: Path,
): PrimitiveCoercion[] => {
  if (args === undefined || args === null) return [];
  if (isPlainObject(args)) {
    const props = schemaProperties(schema);
    if (!props) return [];
    return Object.entries(args).flatMap(([key, value]) =>
      props[key] === undefined
        ? []
        : findPrimitiveCoercions(props[key], value, [...path, key])
    );
  }
  if (Array.isArray(args)) {
    const arrayNode = arraySchemaNode(schema);
    if (!arrayNode?.items) return [];
    return args.flatMap((item, i) => {
      const itemSchema = Array.isArray(arrayNode.items)
        ? arrayNode.items[i]
        : arrayNode.items;
      return itemSchema === undefined
        ? []
        : findPrimitiveCoercions(itemSchema, item, [...path, String(i)]);
    });
  }
  if (typeof args === "string") {
    const kind = numericSchemaKind(schema);
    if (kind) {
      const parsed = parseNumericString(args, kind);
      return parsed === undefined ? [] : [{
        path,
        value: parsed,
        correction: numberParseCorrection(path.join(".")),
      }];
    }
    if (isBooleanSchema(schema)) {
      const parsed = parseBooleanString(args);
      return parsed === undefined ? [] : [{
        path,
        value: parsed,
        correction: booleanParseCorrection(path.join(".")),
      }];
    }
  }
  return [];
};

export const coerceArgs = (
  schema: any,
  args: unknown,
): { args: unknown; corrections: string[] } => {
  const rootParsed = typeof args === "string" && objectSchemaNode(schema)
    ? parseJsonObjectString(args)
    : undefined;
  const rootCorrections = rootParsed !== undefined
    ? [rootJsonObjectParseCorrection]
    : [];
  const normalizedRoot = rootParsed !== undefined
    ? rootParsed
    : (args === undefined || args === null) &&
        (schema?.type === "object" || schemaProperties(schema) !== undefined)
    ? {}
    : args;
  if (!isPlainObject(normalizedRoot)) {
    return { args: normalizedRoot, corrections: [] };
  }
  const jsonParsed = parseJsonObjectSteps(schema, normalizedRoot, []);
  const afterJsonParse = jsonParsed.reduce(
    (acc, { path, value }) => setAtPath(acc, path, value),
    normalizedRoot,
  );
  const { value: afterQuotedKeys, corrections: quotedKeyCorrections } =
    unwrapQuotedKeys(schema, afterJsonParse, []);
  const pathIndex = new Map<string, Path[]>();
  collectPaths(schema, [], pathIndex);
  let current: any = afterQuotedKeys;
  const corrections: string[] = [...rootCorrections, ...quotedKeyCorrections];
  for (let i = 0; i < 32; i++) {
    const rewrite = findRewrite(schema, current, pathIndex, current, []);
    if (!rewrite) break;
    current = applyRewrite(current, rewrite);
    corrections.push(correctionFor(rewrite));
  }
  const nullRemovals = findNullOptionalRemovals(schema, current, []);
  const afterNullRemovals = nullRemovals.reduce(
    (acc, path) => removeAtPath(acc, path),
    current,
  );
  const arrayParses = parseJsonArraySteps(schema, afterNullRemovals, []);
  const afterArrayParse = arrayParses.reduce(
    (acc, { path, value }) => setAtPath(acc, path, value),
    afterNullRemovals,
  );
  const wraps = findWraps(schema, afterArrayParse, []);
  const afterWraps = wraps.reduce(
    (acc, { path, value }) => setAtPath(acc, path, value),
    afterArrayParse,
  );
  const primitiveParses = findPrimitiveCoercions(schema, afterWraps, []);
  return {
    args: primitiveParses.reduce(
      (acc, { path, value }) => setAtPath(acc, path, value),
      afterWraps,
    ),
    corrections: [
      ...corrections,
      ...nullRemovals.map((path) => nullOptionalOmitCorrection(path.join("."))),
      ...arrayParses.map(({ path }) =>
        jsonArrayParseCorrection(path.join("."))
      ),
      ...wraps.map(({ path }) => arrayWrapCorrection(path.join("."))),
      ...primitiveParses.map(({ correction }) => correction),
    ],
  };
};
