package main

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

func yamlSchema(t *testing.T, src string) any {
	t.Helper()
	var v any
	if err := yaml.Unmarshal([]byte(src), &v); err != nil {
		t.Fatal(err)
	}
	return v
}

const orderSchema = `
type: object
properties:
  customer:
    type: object
    properties:
      name: { type: string, minLength: 1 }
      email: { type: string }
    required: [name, email]
    additionalProperties: false
  items:
    type: array
    minItems: 1
    maxItems: 3
    items:
      type: object
      properties:
        sku: { type: string, pattern: "^[A-Z]{2}-[0-9]{4}$" }
        quantity: { type: integer, minimum: 1 }
      required: [sku, quantity]
      additionalProperties: false
  priority: { type: string, enum: [low, normal, high] }
  gift: { type: boolean }
  due: { type: string, format: date }
required: [customer, items, priority, gift]
additionalProperties: false
`

func TestValidateArguments(t *testing.T) {
	s, err := CompileSchema(yamlSchema(t, orderSchema))
	if err != nil {
		t.Fatal(err)
	}
	const good = `{"customer":{"name":"Zoë Müller","email":"z@example.com"},"items":[{"sku":"AB-1234","quantity":2}],"priority":"high","gift":true}`
	for _, tc := range []struct {
		name, args, want string
	}{
		{"valid, nested and non-ASCII", good, ""},
		{"valid, non-ASCII written as escapes", strings.Replace(good, "Zoë Müller", `Zo\u00eb M\u00fcller 東京`, 1), ""},
		{"valid, with a date", strings.Replace(good, `"gift":true`, `"gift":true,"due":"2027-01-31"`, 1), ""},
		{"not JSON", `{"customer":`, "arguments are not valid JSON"},
		{"truncated mid-string", good[:40], "arguments are not valid JSON"},
		{"a JSON string, not an object", `"{\"city\":\"Paris\"}"`, "arguments are not a JSON object"},
		{"an array", `[]`, "arguments are not a JSON object"},
		{"missing required", `{"customer":{"name":"A","email":"a@b.c"},"items":[{"sku":"AB-1234","quantity":1}],"priority":"high"}`, "does not match the schema"},
		{"missing nested required", strings.Replace(good, `,"email":"z@example.com"`, "", 1), "does not match the schema"},
		{"enum violated", strings.Replace(good, `"high"`, `"urgent"`, 1), "does not match the schema"},
		{"wrong type", strings.Replace(good, `"gift":true`, `"gift":"yes"`, 1), "does not match the schema"},
		{"empty array under minItems", strings.Replace(good, `[{"sku":"AB-1234","quantity":2}]`, `[]`, 1), "does not match the schema"},
		{"array over maxItems", strings.Replace(good, `[{"sku":"AB-1234","quantity":2}]`, `[{"sku":"AB-1234","quantity":2},{"sku":"AB-1234","quantity":2},{"sku":"AB-1234","quantity":2},{"sku":"AB-1234","quantity":2}]`, 1), "does not match the schema"},
		{"pattern violated in an array item", strings.Replace(good, "AB-1234", "ab-1234", 1), "does not match the schema"},
		{"integer under minimum", strings.Replace(good, `"quantity":2`, `"quantity":0`, 1), "does not match the schema"},
		{"a float where an integer goes", strings.Replace(good, `"quantity":2`, `"quantity":2.5`, 1), "does not match the schema"},
		{"additional property", strings.Replace(good, `"gift":true`, `"gift":true,"note":"x"`, 1), "does not match the schema"},
		{"format date violated", strings.Replace(good, `"gift":true`, `"gift":true,"due":"next week"`, 1), "does not match the schema"},
	} {
		got := ValidateArguments(s, tc.args)
		if tc.want == "" && got != "" {
			t.Errorf("%s: unexpected %q", tc.name, got)
		}
		if tc.want != "" && !strings.Contains(got, tc.want) {
			t.Errorf("%s: got %q, want it to mention %q", tc.name, got, tc.want)
		}
	}
}

func TestValidateArgumentsWithoutASchema(t *testing.T) {
	// A function with no parameters: any object, but an object.
	if got := ValidateArguments(nil, `{}`); got != "" {
		t.Errorf("unexpected %q", got)
	}
	if got := ValidateArguments(nil, ``); !strings.Contains(got, "not valid JSON") {
		t.Errorf("empty arguments: got %q", got)
	}
	if got := ValidateArguments(nil, `null`); !strings.Contains(got, "not a JSON object") {
		t.Errorf("null arguments: got %q", got)
	}
}

func TestValidateJSONAgainstSchemaFeatures(t *testing.T) {
	for _, tc := range []struct {
		name, schema, good, bad string
	}{
		{"const and nullable", `{type: object, properties: {v: {const: 1}, c: {type: [string, "null"]}}, required: [v, c]}`, `{"v":1,"c":null}`, `{"v":2,"c":null}`},
		{"local $ref", `{$defs: {pt: {type: object, properties: {x: {type: integer}}, required: [x]}}, type: object, properties: {a: {$ref: "#/$defs/pt"}}, required: [a]}`, `{"a":{"x":1}}`, `{"a":{"x":"1"}}`},
		{"recursive $ref", `{$defs: {n: {type: object, properties: {v: {type: integer}, next: {anyOf: [{$ref: "#/$defs/n"}, {type: "null"}]}}, required: [v, next]}}, $ref: "#/$defs/n"}`, `{"v":3,"next":{"v":1,"next":null}}`, `{"v":3,"next":{"v":1}}`},
		{"oneOf", `{oneOf: [{type: integer}, {type: string}]}`, `"330 m"`, `true`},
		{"allOf", `{allOf: [{type: object, required: [a]}, {type: object, required: [b]}]}`, `{"a":1,"b":2}`, `{"a":1}`},
		{"string lengths", `{type: string, minLength: 3, maxLength: 5}`, `"abcd"`, `"ab"`},
		{"length counts characters, not bytes", `{type: string, maxLength: 2}`, `"東京"`, `"東京都"`},
		{"top-level array", `{type: array, items: {type: string}, minItems: 1, maxItems: 2}`, `["a"]`, `[]`},
	} {
		s, err := CompileSchema(yamlSchema(t, tc.schema))
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if why := ValidateJSON(s, tc.good); why != "" {
			t.Errorf("%s: %s rejected: %s", tc.name, tc.good, why)
		}
		if why := ValidateJSON(s, tc.bad); why == "" {
			t.Errorf("%s: %s accepted", tc.name, tc.bad)
		}
	}
	s, _ := CompileSchema(yamlSchema(t, `{type: object}`))
	if why := ValidateJSON(s, `{"a":1} trailing`); !strings.Contains(why, "not valid JSON") {
		t.Errorf("text after the JSON value must fail, got %q", why)
	}
}

func TestCompileSchemaFetchesNothing(t *testing.T) {
	if _, err := CompileSchema(yamlSchema(t, `{type: object, properties: {a: {$ref: "https://example.com/s.json"}}}`)); err == nil {
		t.Fatal("a remote $ref must not compile")
	}
	if _, err := CompileSchema(yamlSchema(t, `{type: banana}`)); err == nil {
		t.Fatal("an unknown type must not compile")
	}
}

func TestLintSchema(t *testing.T) {
	for _, tc := range []struct {
		name, schema string
		want         []string
	}{
		{"clean", orderSchema, nil},
		{"not", `{type: object, properties: {a: {not: {type: string}}}}`, []string{"/properties/a/not: `not`"}},
		{"patternProperties", `{type: object, patternProperties: {"^x_": {type: integer}}}`, []string{"/patternProperties: `patternProperties`"}},
		{"remote $ref", `{type: object, properties: {a: {$ref: "https://example.com/s.json"}}}`, []string{"/properties/a/$ref: only a local"}},
		{"nested under anyOf and items", `{type: array, items: {anyOf: [{type: string}, {not: {type: "null"}}]}}`, []string{"/items/anyOf/1/not"}},
		{"under $defs", `{$defs: {x: {patternProperties: {a: {}}}}, $ref: "#/$defs/x"}`, []string{"/$defs/x/patternProperties"}},
		{"a property that happens to be called not", `{type: object, properties: {not: {type: string}, patternProperties: {type: string}}}`, nil},
		{"the word in an enum", `{enum: ["not", "patternProperties"]}`, nil},
		{"empty", `{}`, []string{"the schema is empty"}},
	} {
		got := LintSchema(yamlSchema(t, tc.schema))
		if len(got) != len(tc.want) {
			t.Errorf("%s: got %v, want %d finding(s)", tc.name, got, len(tc.want))
			continue
		}
		for i, w := range tc.want {
			if !strings.Contains(got[i], w) {
				t.Errorf("%s: finding %q does not mention %q", tc.name, got[i], w)
			}
		}
	}
}
