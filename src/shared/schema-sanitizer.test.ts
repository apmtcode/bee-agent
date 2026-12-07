import { describe, expect, it } from "vitest";

import {
  classifySchemaRejection,
  detectToolFormat,
  recoverToolSchemas,
  sanitizeParameterSchema,
  sanitizeToolSchemas,
  stripPatternAndFormat,
  stripSlashEnums,
} from "./schema-sanitizer.js";

const openaiTool = (parameters: unknown) => ({ type: "function", function: { name: "t", parameters } });

describe("sanitizeParameterSchema", () => {
  it("injects properties into bare objects and replaces bare-string schemas", () => {
    const { schema, fixes } = sanitizeParameterSchema({
      type: "object",
      properties: {
        opts: { type: "object" },
        extra: { type: "object", properties: {}, additionalProperties: "object" },
        name: "string",
      },
    });
    expect(schema.properties).toEqual({
      opts: { type: "object", properties: {} },
      extra: { type: "object", properties: {}, additionalProperties: { type: "object", properties: {} } },
      name: { type: "string" },
    });
    expect(fixes.map((f) => f.kind).sort()).toEqual(["bare-string-schema", "bare-string-schema", "inject-properties"]);
    expect(fixes.find((f) => f.kind === "inject-properties")?.path).toBe("/properties/opts");
  });

  it("normalizes type arrays with a nullable hint and prunes unknown required", () => {
    const { schema } = sanitizeParameterSchema({
      type: "object",
      properties: { a: { type: ["string", "null"] }, b: { type: ["integer", "string"] } },
      required: ["a", "ghost"],
    });
    expect(schema.properties).toEqual({ a: { type: "string", nullable: true }, b: { type: "integer" } });
    expect(schema.required).toEqual(["a"]);
  });

  it("collapses nullable unions carrying metadata, but not $ref + default", () => {
    const { schema } = sanitizeParameterSchema({
      type: "object",
      properties: {
        s: { anyOf: [{ type: "string" }, { type: "null" }], default: null, description: "d" },
        r: { anyOf: [{ $ref: "#/$defs/Foo" }, { type: "null" }], default: null },
        u: { oneOf: [{ type: "string" }, { type: "integer" }] },
      },
      $defs: { Foo: { type: "object", properties: { x: { type: "string" } } } },
    });
    const props = schema.properties as Record<string, unknown>;
    expect(props.s).toEqual({ type: "string", nullable: true, default: null, description: "d" });
    expect(props.r).toEqual({ $ref: "#/$defs/Foo", nullable: true });
    expect(props.u).toEqual({ oneOf: [{ type: "string" }, { type: "integer" }] });
  });

  it("strips top-level combinators but keeps nested ones; forces an object top level", () => {
    const { schema, fixes } = sanitizeParameterSchema({
      allOf: [{ if: { properties: { a: { const: 1 } } }, then: { required: ["b"] } }],
      properties: { c: { anyOf: [{ type: "string" }, { type: "integer" }] } },
    });
    expect(schema.allOf).toBeUndefined();
    expect(schema.type).toBe("object");
    expect((schema.properties as any).c.anyOf).toHaveLength(2);
    expect(fixes.some((f) => f.kind === "top-level-combinator" && f.detail === "allOf")).toBe(true);
  });

  it("drops default next to $ref anywhere", () => {
    const { schema } = sanitizeParameterSchema({
      type: "object",
      properties: { f: { $ref: "#/$defs/F", default: { x: 1 } } },
      $defs: { F: { type: "object", properties: {} } },
    });
    expect((schema.properties as any).f).toEqual({ $ref: "#/$defs/F" });
  });

  it("does not mangle literal-valued keywords (hermes bug fix)", () => {
    const input = {
      type: "object",
      properties: {
        mode: { type: "string", enum: ["object", "string"], default: "object", examples: ["string"] },
        tags: { type: "array", items: { type: "string" }, default: ["object", "x"] },
        k: { const: { type: "object" } },
        // properties named $ref and default must survive the ref-sibling strip
        weird: {
          type: "object",
          properties: { $ref: { type: "string" }, default: { type: "string" } },
        },
      },
      "x-vendor": ["object"],
    };
    const { schema } = sanitizeParameterSchema(input);
    const props = schema.properties as any;
    expect(props.mode.enum).toEqual(["object", "string"]);
    expect(props.mode.default).toBe("object");
    expect(props.tags.default).toEqual(["object", "x"]);
    expect(props.k.const).toEqual({ type: "object" });
    expect(Object.keys(props.weird.properties)).toEqual(["$ref", "default"]);
    expect(schema["x-vendor"]).toEqual(["object"]);
  });

  it("descends into not/if/then/else, prefixItems, tuple items and patternProperties", () => {
    const { schema } = sanitizeParameterSchema({
      type: "object",
      properties: {
        p: { type: "array", prefixItems: [{ type: "object" }], items: [{ type: ["number", "null"] }] },
        q: { type: "object", patternProperties: { "^x": "object" }, not: { type: "object" } },
      },
    });
    const props = schema.properties as any;
    expect(props.p.prefixItems[0]).toEqual({ type: "object", properties: {} });
    expect(props.p.items[0]).toEqual({ type: "number", nullable: true });
    expect(props.q.patternProperties["^x"]).toEqual({ type: "object", properties: {} });
    expect(props.q.not).toEqual({ type: "object", properties: {} });
  });

  it("never mutates its input and is idempotent", () => {
    const input = { type: "object", properties: { a: { type: ["string", "null"] }, b: { type: "object" } } };
    const snapshot = JSON.stringify(input);
    const once = sanitizeParameterSchema(input).schema;
    expect(JSON.stringify(input)).toBe(snapshot);
    const twice = sanitizeParameterSchema(once);
    expect(twice.schema).toEqual(once);
    expect(twice.fixes).toEqual([]);
  });

  it("substitutes an empty object for missing parameters", () => {
    expect(sanitizeParameterSchema(undefined).schema).toEqual({ type: "object", properties: {} });
  });
});

describe("tool formats", () => {
  it("handles OpenAI, Responses and Anthropic tools and leaves unknown entries alone", () => {
    const tools: unknown[] = [
      openaiTool({ type: "object", properties: { a: { type: "object" } } }),
      { type: "function", name: "r", parameters: { type: "object" } },
      { name: "an", input_schema: { type: "object", properties: { x: "string" } } },
      { type: "function", function: { name: "nop" } },
      "garbage",
    ];
    expect(tools.map(detectToolFormat)).toEqual(["openai", "responses", "anthropic", "openai", "unknown"]);
    const { tools: out, fixes } = sanitizeToolSchemas(tools);
    expect((out[0] as any).function.parameters.properties.a).toEqual({ type: "object", properties: {} });
    expect((out[1] as any).parameters).toEqual({ type: "object", properties: {} });
    expect((out[2] as any).input_schema.properties.x).toEqual({ type: "string" });
    expect((out[3] as any).function.parameters).toEqual({ type: "object", properties: {} });
    expect(out[4]).toBe("garbage");
    expect(new Set(fixes.map((f) => f.tool))).toEqual(new Set(["t", "r", "an", "nop"]));
    expect((tools[0] as any).function.parameters.properties.a).toEqual({ type: "object" });
  });
});

describe("reactive strips", () => {
  it("strips pattern/format keywords but not a property named pattern", () => {
    const tools = [
      openaiTool({
        type: "object",
        properties: {
          pattern: { type: "string", pattern: "\\d+" },
          when: { type: "string", format: "date-time" },
        },
      }),
    ];
    const { tools: out, fixes } = stripPatternAndFormat(tools);
    const props = (out[0] as any).function.parameters.properties;
    expect(Object.keys(props)).toEqual(["pattern", "when"]);
    expect(props.pattern).toEqual({ type: "string" });
    expect(props.when).toEqual({ type: "string" });
    expect(fixes).toHaveLength(2);
    expect((tools[0] as any).function.parameters.properties.when.format).toBe("date-time");
  });

  it("strips only enums containing a slash", () => {
    const tools = [
      openaiTool({
        type: "object",
        properties: {
          model: { type: "string", enum: ["Qwen/Qwen3", "openai/gpt-oss"] },
          size: { type: "string", enum: ["s", "m"] },
        },
      }),
    ];
    const { tools: out, fixes } = stripSlashEnums(tools);
    const props = (out[0] as any).function.parameters.properties;
    expect(props.model.enum).toBeUndefined();
    expect(props.size.enum).toEqual(["s", "m"]);
    expect(fixes).toEqual([{ tool: "t", path: "/properties/model", kind: "slash-enum" }]);
  });
});

describe("classifySchemaRejection / recoverToolSchemas", () => {
  it("classifies known provider errors", () => {
    expect(
      classifySchemaRejection(
        "HTTP 400: Unable to generate parser for this template. JSON schema conversion failed: Unrecognized schema: \"object\"",
      ),
    ).toBe("full-sanitize");
    expect(classifySchemaRejection("keyword(s) ['default'] not allowed at the same level as $ref")).toBe("ref-sibling");
    expect(
      classifySchemaRejection(
        "Invalid schema for function 'X': schema must have type 'object' and not have 'oneOf'/'anyOf'/'allOf'/'enum'/'not' at the top level.",
      ),
    ).toBe("top-level-combinator");
    expect(classifySchemaRejection("Invalid arguments passed to the model")).toBe("slash-enum");
    expect(classifySchemaRejection("failed to parse grammar")).toBe("pattern-format");
    expect(classifySchemaRejection("rate limit exceeded")).toBeNull();
    expect(classifySchemaRejection("")).toBeNull();
  });

  it("applies the matching recovery and returns null when nothing would change", () => {
    const clean = [openaiTool({ type: "object", properties: { a: { type: "string" } } })];
    expect(recoverToolSchemas(clean, "Invalid arguments passed to the model")).toBeNull();
    expect(recoverToolSchemas(clean, "Unable to generate parser for this template")).toBeNull();
    expect(recoverToolSchemas(clean, "connection reset")).toBeNull();

    const withPattern = [openaiTool({ type: "object", properties: { a: { type: "string", pattern: "\\w+" } } })];
    const r = recoverToolSchemas(withPattern, "JSON schema conversion failed");
    expect(r?.recovery).toBe("pattern-format");
    expect((r?.tools[0] as any).function.parameters.properties.a).toEqual({ type: "string" });

    const withRef = [openaiTool({ type: "object", properties: { f: { $ref: "#/$defs/F", default: null } } })];
    const r2 = recoverToolSchemas(withRef, "not allowed at the same level as $ref");
    expect(r2?.recovery).toBe("ref-sibling");
    expect(r2?.fixes.map((f) => f.kind)).toEqual(["ref-sibling"]);

    const withAllOf = [openaiTool({ type: "object", properties: {}, allOf: [{ required: [] }] })];
    const r3 = recoverToolSchemas(withAllOf, "must have type 'object' and not have 'allOf' at the top level");
    expect(r3?.recovery).toBe("top-level-combinator");
    expect((r3?.tools[0] as any).function.parameters.allOf).toBeUndefined();
  });
});
