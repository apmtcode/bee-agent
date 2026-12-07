/**
 * Tool JSON-schema sanitizer for strict LLM backends.
 *
 * Port of hermes-agent `tools/schema_sanitizer.py`. Some backends reject
 * schema shapes that OpenAI / Anthropic accept without complaint:
 *  - llama.cpp's `json-schema-to-grammar`: `{"type":"object"}` with no
 *    `properties`, bare-string schemas (`additionalProperties: "object"`),
 *    `type: ["string","null"]` arrays, and (reactively) `pattern` / `format`.
 *  - Anthropic: nullable `anyOf`/`oneOf` unions in `input_schema`.
 *  - OpenAI Codex backend: `allOf`/`anyOf`/`oneOf`/`enum`/`not` at the top.
 *  - Fireworks / draft-07-strict validators: `default` next to `$ref`.
 *  - xAI grammar compiler (reactively): `enum` values containing `/`.
 *
 * Changes from hermes:
 *  - The walker is schema-aware. It only descends through keywords that hold
 *    subschemas (`properties`, `items`, `anyOf`, `not`, `if`/`then`/`else`,
 *    `prefixItems`, `patternProperties`, `$defs`, ...). Literal-valued
 *    keywords (`default`, `const`, `enum`, `examples`) and unknown keys are
 *    copied untouched. Hermes recursed generically, so a
 *    `default: ["a", "b"]` became `[{type:"object"},{type:"object"}]`, and
 *    the `$ref`-sibling strip could delete a *property* named `default`
 *    from a `properties` map that also had a property named `$ref`.
 *  - Every pass is non-mutating and reports what it changed
 *    (`SchemaFix { tool, path, kind }`), so callers can log or test it.
 *  - Three tool formats: OpenAI chat (`function.parameters`), Responses
 *    (`parameters`) and Anthropic (`input_schema`).
 *  - `classifySchemaRejection(errorText)` maps a provider 400 to the
 *    reactive strip that fixes it, and `recoverToolSchemas` applies it only
 *    when it actually changes something, so a caller never retries an
 *    identical request.
 */

export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

type JsonObject = { [key: string]: JsonValue };

export type SchemaFixKind =
  | "missing-parameters"
  | "bare-string-schema"
  | "inject-properties"
  | "type-array"
  | "prune-required"
  | "nullable-union"
  | "top-level-combinator"
  | "ref-sibling"
  | "pattern-format"
  | "slash-enum";

export interface SchemaFix {
  tool: string;
  /** JSON-pointer-ish path inside the tool's parameter schema. */
  path: string;
  kind: SchemaFixKind;
  detail?: string;
}

export interface SanitizeOptions {
  /** Set `nullable: true` when collapsing null unions / type arrays. Default true. */
  keepNullableHint?: boolean;
  /** Drop combinators at the top level (Codex rule). Default true. */
  stripTopLevelCombinators?: boolean;
  /** Drop forbidden `$ref` siblings (`default`). Default true. */
  stripRefSiblings?: boolean;
}

export interface SanitizeResult<T> {
  tools: T[];
  fixes: SchemaFix[];
}

const PRIMITIVE_TYPES = new Set(["object", "string", "number", "integer", "boolean", "array", "null"]);
const SINGLE_SUBSCHEMA_KEYS = new Set([
  "items",
  "additionalProperties",
  "additionalItems",
  "not",
  "if",
  "then",
  "else",
  "contains",
  "propertyNames",
  "unevaluatedProperties",
  "unevaluatedItems",
]);
const MAP_SUBSCHEMA_KEYS = new Set(["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"]);
const ARRAY_SUBSCHEMA_KEYS = new Set(["anyOf", "oneOf", "allOf", "prefixItems"]);
const TOP_LEVEL_FORBIDDEN = ["allOf", "anyOf", "oneOf", "enum", "not"] as const;
const REF_FORBIDDEN_SIBLINGS = ["default"] as const;
const NULLABLE_META_KEYS = ["title", "description", "default", "examples"] as const;

function isObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function clone<T>(value: T): T {
  return value === undefined ? value : (JSON.parse(JSON.stringify(value)) as T);
}

function emptyObjectSchema(): JsonObject {
  return { type: "object", properties: {} };
}

/**
 * Apply `visit` bottom-up to every subschema position of `node`.
 * `visit` receives a node whose children are already transformed.
 */
function mapSchema(
  node: JsonValue,
  path: string,
  visit: (node: JsonValue, path: string) => JsonValue,
): JsonValue {
  if (!isObject(node)) return visit(node, path);
  const out: JsonObject = {};
  for (const [key, value] of Object.entries(node)) {
    if (MAP_SUBSCHEMA_KEYS.has(key) && isObject(value)) {
      const mapped: JsonObject = {};
      for (const [name, sub] of Object.entries(value)) {
        mapped[name] = mapSchema(sub, `${path}/${key}/${name}`, visit);
      }
      out[key] = mapped;
    } else if (ARRAY_SUBSCHEMA_KEYS.has(key) && Array.isArray(value)) {
      out[key] = value.map((sub, i) => mapSchema(sub, `${path}/${key}/${i}`, visit));
    } else if (key === "items" && Array.isArray(value)) {
      // Draft-04..2019 tuple form.
      out[key] = value.map((sub, i) => mapSchema(sub, `${path}/items/${i}`, visit));
    } else if (SINGLE_SUBSCHEMA_KEYS.has(key) && typeof value !== "boolean") {
      out[key] = mapSchema(value, `${path}/${key}`, visit);
    } else {
      out[key] = clone(value);
    }
  }
  return visit(out, path);
}

function sanitizeNode(node: JsonValue, path: string, tool: string, opts: Required<SanitizeOptions>, fixes: SchemaFix[]): JsonValue {
  if (typeof node === "string") {
    fixes.push({ tool, path, kind: "bare-string-schema", detail: node });
    if (node === "object" || !PRIMITIVE_TYPES.has(node)) return emptyObjectSchema();
    return { type: node };
  }
  if (!isObject(node)) return node;
  const out: JsonObject = { ...node };

  if (Array.isArray(out.type)) {
    const types = out.type;
    const nonNull = types.filter((t): t is string => typeof t === "string" && t !== "null");
    const replacement = nonNull[0] ?? "object";
    fixes.push({ tool, path, kind: "type-array", detail: JSON.stringify(types) });
    out.type = replacement;
    if (nonNull.length === 1 && types.includes("null") && opts.keepNullableHint && !("nullable" in out)) {
      out.nullable = true;
    }
  }

  if (out.type === "object" && !isObject(out.properties)) {
    out.properties = {};
    fixes.push({ tool, path, kind: "inject-properties" });
  }

  if (out.type === "object" && Array.isArray(out.required)) {
    const props = isObject(out.properties) ? out.properties : {};
    const valid = out.required.filter((r): r is string => typeof r === "string" && Object.hasOwn(props, r));
    if (valid.length !== out.required.length) {
      fixes.push({
        tool,
        path,
        kind: "prune-required",
        detail: out.required.filter((r) => !valid.includes(r as string)).map(String).join(","),
      });
      if (valid.length === 0) delete out.required;
      else out.required = valid;
    }
  }
  return out;
}

function collapseNullableUnion(node: JsonValue, path: string, tool: string, keepHint: boolean, fixes: SchemaFix[]): JsonValue {
  if (!isObject(node)) return node;
  for (const key of ["anyOf", "oneOf"] as const) {
    const variants = node[key];
    if (!Array.isArray(variants)) continue;
    const nonNull = variants.filter((v) => !(isObject(v) && v.type === "null"));
    if (nonNull.length !== 1 || nonNull.length === variants.length) continue;
    const only = nonNull[0];
    const replacement: JsonObject = isObject(only) ? { ...only } : {};
    if (keepHint && !("nullable" in replacement)) replacement.nullable = true;
    for (const meta of NULLABLE_META_KEYS) {
      if (!(meta in node) || meta in replacement) continue;
      if (meta === "default" && "$ref" in replacement) continue;
      replacement[meta] = clone(node[meta]) as JsonValue;
    }
    // Siblings other than the union and its metadata (e.g. `nullable`) are kept.
    for (const [k, v] of Object.entries(node)) {
      if (k === key || k in replacement || (NULLABLE_META_KEYS as readonly string[]).includes(k)) continue;
      replacement[k] = clone(v);
    }
    fixes.push({ tool, path, kind: "nullable-union", detail: key });
    return collapseNullableUnion(replacement, path, tool, keepHint, fixes);
  }
  return node;
}

function stripRefSiblings(node: JsonValue, path: string, tool: string, fixes: SchemaFix[]): JsonValue {
  if (!isObject(node) || !("$ref" in node)) return node;
  const out = { ...node };
  for (const key of REF_FORBIDDEN_SIBLINGS) {
    if (key in out) {
      delete out[key];
      fixes.push({ tool, path, kind: "ref-sibling", detail: key });
    }
  }
  return out;
}

// --------------------------------------------------------------------------
// Tool-format accessors
// --------------------------------------------------------------------------

export type ToolFormat = "openai" | "responses" | "anthropic" | "unknown";

export function detectToolFormat(tool: unknown): ToolFormat {
  if (!isObject(tool)) return "unknown";
  if (isObject(tool.function)) return "openai";
  if ("input_schema" in tool) return "anthropic";
  if ("parameters" in tool || tool.type === "function") return "responses";
  return "unknown";
}

function toolName(tool: unknown): string {
  if (!isObject(tool)) return "<tool>";
  const fn = tool.function;
  const name = isObject(fn) ? fn.name : tool.name;
  return typeof name === "string" && name ? name : "<tool>";
}

function getSchema(tool: JsonObject, format: ToolFormat): JsonValue | undefined {
  if (format === "openai") return (tool.function as JsonObject).parameters;
  if (format === "anthropic") return tool.input_schema;
  if (format === "responses") return tool.parameters;
  return undefined;
}

function setSchema(tool: JsonObject, format: ToolFormat, schema: JsonValue): void {
  if (format === "openai") (tool.function as JsonObject).parameters = schema;
  else if (format === "anthropic") tool.input_schema = schema;
  else if (format === "responses") tool.parameters = schema;
}

function transformTools<T>(
  tools: readonly T[],
  fn: (schema: JsonValue, name: string, fixes: SchemaFix[]) => JsonValue,
  missing?: (name: string, fixes: SchemaFix[]) => JsonValue,
): SanitizeResult<T> {
  const fixes: SchemaFix[] = [];
  const out = tools.map((tool) => {
    const format = detectToolFormat(tool);
    if (format === "unknown") return clone(tool);
    const copy = clone(tool) as unknown as JsonObject;
    const name = toolName(copy);
    const schema = getSchema(copy, format);
    if (!isObject(schema)) {
      if (missing) setSchema(copy, format, missing(name, fixes));
      return copy as unknown as T;
    }
    setSchema(copy, format, fn(schema, name, fixes));
    return copy as unknown as T;
  });
  return { tools: out, fixes };
}

// --------------------------------------------------------------------------
// Public API
// --------------------------------------------------------------------------

/** Sanitize a single parameter schema. Returns a new object. */
export function sanitizeParameterSchema(
  schema: unknown,
  options: SanitizeOptions = {},
  toolNameForFixes = "<tool>",
): { schema: JsonObject; fixes: SchemaFix[] } {
  const opts: Required<SanitizeOptions> = {
    keepNullableHint: options.keepNullableHint ?? true,
    stripTopLevelCombinators: options.stripTopLevelCombinators ?? true,
    stripRefSiblings: options.stripRefSiblings ?? true,
  };
  const fixes: SchemaFix[] = [];
  if (!isObject(schema)) {
    fixes.push({ tool: toolNameForFixes, path: "", kind: "missing-parameters" });
    return { schema: emptyObjectSchema(), fixes };
  }
  let out = mapSchema(clone(schema) as JsonValue, "", (node, path) =>
    sanitizeNode(node, path, toolNameForFixes, opts, fixes),
  );
  out = mapSchema(out, "", (node, path) =>
    collapseNullableUnion(node, path, toolNameForFixes, opts.keepNullableHint, fixes),
  );
  if (opts.stripRefSiblings) {
    out = mapSchema(out, "", (node, path) => stripRefSiblings(node, path, toolNameForFixes, fixes));
  }
  const top: JsonObject = isObject(out) ? { ...out } : emptyObjectSchema();
  // The top level is always an object with properties (tool-call contract).
  if (top.type !== "object") {
    top.type = "object";
    // A collapsed top-level union may have carried a `nullable` hint; a
    // tool's argument object itself is never null.
  }
  delete top.nullable;
  if (!isObject(top.properties)) top.properties = {};
  if (opts.stripTopLevelCombinators) {
    for (const key of TOP_LEVEL_FORBIDDEN) {
      if (key in top) {
        delete top[key];
        fixes.push({ tool: toolNameForFixes, path: "", kind: "top-level-combinator", detail: key });
      }
    }
  }
  return { schema: top, fixes };
}

/**
 * Proactive pass over a tool list: returns sanitized deep copies plus the
 * fixes applied. Unknown-format entries are copied unchanged.
 */
export function sanitizeToolSchemas<T>(tools: readonly T[], options: SanitizeOptions = {}): SanitizeResult<T> {
  return transformTools(
    tools,
    (schema, name, fixes) => {
      const result = sanitizeParameterSchema(schema, options, name);
      fixes.push(...result.fixes);
      return result.schema;
    },
    (name, fixes) => {
      fixes.push({ tool: name, path: "", kind: "missing-parameters" });
      return emptyObjectSchema();
    },
  );
}

/**
 * Reactive: remove `pattern` and `format` from schema nodes (llama.cpp's
 * regex subset rejects `\d`, `\w` and most formats). A *property* named
 * `pattern` is untouched because property names live in `properties`.
 */
export function stripPatternAndFormat<T>(tools: readonly T[]): SanitizeResult<T> {
  return transformTools(tools, (schema, name, fixes) =>
    mapSchema(schema, "", (node, path) => {
      if (!isObject(node)) return node;
      let out: JsonObject | undefined;
      for (const key of ["pattern", "format"]) {
        if (typeof node[key] === "string") {
          out ??= { ...node };
          delete out[key];
          fixes.push({ tool: name, path, kind: "pattern-format", detail: key });
        }
      }
      return out ?? node;
    }),
  );
}

/** Reactive: drop `enum` lists containing a `/` value (xAI grammar compiler). */
export function stripSlashEnums<T>(tools: readonly T[]): SanitizeResult<T> {
  return transformTools(tools, (schema, name, fixes) =>
    mapSchema(schema, "", (node, path) => {
      if (!isObject(node) || !Array.isArray(node.enum)) return node;
      if (!node.enum.some((v) => typeof v === "string" && v.includes("/"))) return node;
      const out = { ...node };
      delete out.enum;
      fixes.push({ tool: name, path, kind: "slash-enum" });
      return out;
    }),
  );
}

export type SchemaRecovery = "pattern-format" | "slash-enum" | "ref-sibling" | "top-level-combinator" | "full-sanitize";

const REJECTION_RULES: Array<{ recovery: SchemaRecovery; test: RegExp }> = [
  { recovery: "ref-sibling", test: /not allowed at the same level as \$ref/i },
  { recovery: "top-level-combinator", test: /not have ['"]?(?:oneOf|anyOf|allOf|enum|not)['"]?.*top level/i },
  { recovery: "pattern-format", test: /failed to parse grammar|unsupported (?:regex|pattern)|pattern\b.*\b(?:not supported|unsupported|invalid)|(?:unsupported|unknown) (?:string )?format/i },
  { recovery: "slash-enum", test: /invalid arguments passed to the model/i },
  {
    recovery: "full-sanitize",
    test: /unable to generate parser|json schema conversion failed|unrecognized schema|invalid schema for function|input_schema/i,
  },
];

/**
 * Map a provider error body to the schema recovery that addresses it, or
 * null when the error is not a tool-schema rejection.
 */
export function classifySchemaRejection(errorText: string): SchemaRecovery | null {
  if (!errorText) return null;
  for (const rule of REJECTION_RULES) {
    if (rule.test.test(errorText)) return rule.recovery;
  }
  return null;
}

export interface SchemaRecoveryResult<T> extends SanitizeResult<T> {
  recovery: SchemaRecovery;
}

/**
 * Pick and apply the recovery for `errorText`. A schema-conversion failure
 * on llama.cpp often comes from `pattern`/`format`, so "full-sanitize"
 * also strips those when the structural pass changes nothing. Returns null
 * if the error isn't a schema rejection or no recovery changes the tools —
 * the caller must not retry the identical request.
 */
export function recoverToolSchemas<T>(tools: readonly T[], errorText: string): SchemaRecoveryResult<T> | null {
  const recovery = classifySchemaRejection(errorText);
  if (!recovery) return null;
  let result: SanitizeResult<T>;
  switch (recovery) {
    case "pattern-format":
      result = stripPatternAndFormat(tools);
      break;
    case "slash-enum":
      result = stripSlashEnums(tools);
      break;
    case "ref-sibling":
      result = transformTools(tools, (schema, name, fixes) =>
        mapSchema(schema, "", (node, path) => stripRefSiblings(node, path, name, fixes)),
      );
      break;
    case "top-level-combinator":
      result = transformTools(tools, (schema, name, fixes) => {
        if (!isObject(schema)) return schema;
        const out = { ...schema };
        for (const key of TOP_LEVEL_FORBIDDEN) {
          if (key in out) {
            delete out[key];
            fixes.push({ tool: name, path: "", kind: "top-level-combinator", detail: key });
          }
        }
        return out;
      });
      break;
    case "full-sanitize": {
      result = sanitizeToolSchemas(tools);
      if (result.fixes.length === 0) {
        const fallback = stripPatternAndFormat(tools);
        if (fallback.fixes.length === 0) return null;
        return { ...fallback, recovery: "pattern-format" };
      }
      break;
    }
  }
  if (result.fixes.length === 0) return null;
  return { ...result, recovery };
}
