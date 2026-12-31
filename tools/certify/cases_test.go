package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/teraflock/models/tools/validate/certification"
)

// The repository's own suite loads, covers what the design note's
// Certification section lists, and agrees with the index the validator
// reads.
func TestRepositorySuiteLoads(t *testing.T) {
	suite, err := LoadSuite("../..")
	if err != nil {
		t.Fatal(err)
	}
	store, issues, err := certification.Load("../..")
	if err != nil || len(issues) != 0 {
		t.Fatalf("certification.Load: err=%v issues=%v", err, issues)
	}
	if len(store.Cases) != len(suite.Cases) {
		t.Fatalf("the validator's index has %d cases, the suite %d", len(store.Cases), len(suite.Cases))
	}
	index := map[string]certification.CaseRef{}
	for _, c := range store.Cases {
		index[c.ID] = c
	}

	type feature struct {
		group string
		is    func(*Case) bool
	}
	has := func(c *Case, set string) bool { return c.Tools == set }
	features := map[string]feature{
		"auto":                {"tools", func(c *Case) bool { return c.ToolChoice == ChoiceAuto }},
		"none":                {"tools", func(c *Case) bool { return c.ToolChoice == ChoiceNone }},
		"none with reasoning": {"tools", func(c *Case) bool { return c.ToolChoice == ChoiceNone && c.Reasoning == ReasoningDefault }},
		"no call when none needed": {"tools", func(c *Case) bool {
			return c.Expect.Calls != nil && c.Expect.Calls.Max != nil && *c.Expect.Calls.Max == 0
		}},
		"parallel": {"tools", func(c *Case) bool {
			return c.Expect.Calls != nil && c.Expect.Calls.Min != nil && *c.Expect.Calls.Min >= 2
		}},
		"parallel false":            {"tools", func(c *Case) bool { return c.Parallel != nil && !*c.Parallel }},
		"round trip":                {"tools", func(c *Case) bool { return c.Then != nil }},
		"streaming":                 {"tools", func(c *Case) bool { return c.Stream }},
		"nested arguments":          {"tools", func(c *Case) bool { return has(c, "orders") }},
		"non-ASCII arguments":       {"tools", func(c *Case) bool { return has(c, "notes") }},
		"32 definitions":            {"tools", func(c *Case) bool { return has(c, "directory32") }},
		"reasoning on":              {"tools", func(c *Case) bool { return c.Reasoning == ReasoningDefault }},
		"sampled":                   {"tools", func(c *Case) bool { return c.Kind == certification.KindSampled }},
		"required":                  {"tool_choice_forced", func(c *Case) bool { return c.ToolChoice == ChoiceRequired }},
		"named":                     {"tool_choice_forced", func(c *Case) bool { return c.ToolChoice == ChoiceNamed }},
		"forced, parallel false":    {"tool_choice_forced", func(c *Case) bool { return c.Parallel != nil && !*c.Parallel }},
		"forced, strict":            {"tool_choice_forced", func(c *Case) bool { return has(c, "booking") }},
		"forced, streaming":         {"tool_choice_forced", func(c *Case) bool { return c.Stream }},
		"forced, reasoning on":      {"tool_choice_forced", func(c *Case) bool { return c.Reasoning == ReasoningDefault }},
		"forced, 32 definitions":    {"tool_choice_forced", func(c *Case) bool { return has(c, "directory32") }},
		"forced, sampled":           {"tool_choice_forced", func(c *Case) bool { return c.Kind == certification.KindSampled }},
		"json_object":               {"structured_output", func(c *Case) bool { return c.ResponseFormat.Type == "json_object" }},
		"json_schema":               {"structured_output", func(c *Case) bool { return c.ResponseFormat.Type == "json_schema" }},
		"structured, streaming":     {"structured_output", func(c *Case) bool { return c.Stream }},
		"structured, reasoning on":  {"structured_output", func(c *Case) bool { return c.Reasoning == ReasoningDefault }},
		"structured, sampled":       {"structured_output", func(c *Case) bool { return c.Kind == certification.KindSampled }},
		"schema: recursive $ref":    {"structured_output", func(c *Case) bool { return c.ID == "schema-recursive-ref" }},
		"schema: format date":       {"structured_output", func(c *Case) bool { return c.ID == "schema-format-date" }},
		"schema: top-level array":   {"structured_output", func(c *Case) bool { return c.ID == "schema-top-level-array" }},
		"schema: anyOf/oneOf/allOf": {"structured_output", func(c *Case) bool { return c.ID == "schema-all-of" }},
	}
	seen := map[string]bool{}
	for _, c := range suite.Cases {
		ref, ok := index[c.ID]
		if !ok || ref.Group != c.group || ref.Kind != c.Kind {
			t.Errorf("%s: the validator's index says %+v, the suite %s/%s", c.ID, ref, c.group, c.Kind)
		}
		if c.Covers == "" {
			t.Errorf("%s: no `covers` line", c.ID)
		}
		for name, f := range features {
			if f.group == c.group && f.is(c) {
				seen[name] = true
			}
		}
	}
	for name := range features {
		if !seen[name] {
			t.Errorf("no case covers %q", name)
		}
	}
	if n := len(suite.Cases[0].toolset); n == 0 && suite.Cases[0].Tools != "" {
		t.Error("toolsets were not attached")
	}
	for _, c := range suite.Cases {
		if c.Tools == "directory32" && len(c.toolset) != 32 {
			t.Errorf("%s: directory32 has %d definitions", c.ID, len(c.toolset))
		}
	}
	if len(suite.SHA256) != 64 {
		t.Errorf("suite hash %q", suite.SHA256)
	}
}

// miniSuite writes a loadable suite with one case per group into a temp
// root and returns the root. extra is appended to tools.yaml's first case.
func miniSuite(t *testing.T, toolsCase string) string {
	t.Helper()
	root := t.TempDir()
	put := func(rel, body string) {
		t.Helper()
		path := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	put("certification/policy.yaml", "suite_version: 1\nruntime_build: llamacpp-b13368-1\nrequired_lanes: [darwin-arm64-metal]\ntargets: [llama-server, openai]\nsampled: { temperature: 0.7, repeats: 4, min_pass_rate: 0.75 }\n")
	put("certification/families.yaml", "families:\n  testfam:\n    call_open_token: \"<tool_call>\"\n    call_close_token: \"</tool_call>\"\n")
	put("certification/toolsets.yaml", `toolsets:
  weather:
    - name: get_weather
      description: Current weather for a city
      parameters: { type: object, properties: { city: { type: string } }, required: [city] }
    - name: get_time
      parameters: { type: object, properties: { city: { type: string } }, required: [city] }
`)
	if toolsCase == "" {
		toolsCase = `  - id: auto-round-trip
    max_tokens: 100
    tools: weather
    messages: [{ role: user, content: "Weather in Paris?" }]
    expect: { finish: tool_calls, calls: { min: 1, max: 1 } }
    tool_results: { get_weather: '{"temp_c": 37}' }
    then: { expect: { finish: stop, content_matches: "37" } }
  - id: none-clean
    max_tokens: 100
    tools: weather
    tool_choice: none
    messages: [{ role: user, content: "Weather in Paris?" }]
    expect: { finish: stop, content: nonempty }
  - id: sampled-auto
    kind: sampled
    max_tokens: 100
    stream: true
    tools: weather
    messages: [{ role: user, content: "Weather in Paris?" }]
    expect: { finish: tool_calls }
`
	}
	put("certification/cases/tools.yaml", "group: tools\ncases:\n"+toolsCase)
	put("certification/cases/tool_choice_forced.yaml", `group: tool_choice_forced
cases:
  - id: named-time
    max_tokens: 100
    tools: weather
    tool_choice: named
    tool_name: get_time
    messages: [{ role: user, content: "Weather in Paris?" }]
    expect: { finish: tool_calls }
`)
	put("certification/cases/structured_output.yaml", `group: structured_output
cases:
  - id: schema-flat
    max_tokens: 100
    messages: [{ role: user, content: "Largest city in Japan?" }]
    response_format: { type: json_schema, schema: { type: object, properties: { city: { type: string } }, required: [city], additionalProperties: false } }
    expect: { finish: stop }
`)
	put("catalog/test-model.yaml", "id: test-model\nfamily: testfam\nembeddings: false\nquants:\n  - quant: Q4_K_M\n    sha256: "+strings.Repeat("ab", 32)+"\n    size_bytes: 1 # kept\n  - quant: Q8_0\n    sha256: TODO-verify\n    size_bytes: 2\n")
	return root
}

func TestLoadSuiteRejectsBadCases(t *testing.T) {
	base := "    max_tokens: 100\n    messages: [{ role: user, content: hi }]\n"
	for _, tc := range []struct {
		name, body, want string
	}{
		{"a misspelt key", "  - id: a\n" + base + "    tools: weather\n    expects: { finish: stop }\n", "field expects not found"},
		{"an unknown toolset", "  - id: a\n" + base + "    tools: nope\n", `toolset "nope" is not in toolsets.yaml`},
		{"a forced choice in the tools group", "  - id: a\n" + base + "    tools: weather\n    tool_choice: required\n", "tool_choice required and named belong in group tool_choice_forced"},
		{"a named choice of an undefined function", "  - id: a\n" + base + "    tools: weather\n    tool_choice: named\n    tool_name: nope\n", `tool_name "nope" is not in toolset weather`},
		{"no max_tokens", "  - id: a\n    messages: [{ role: user, content: hi }]\n    tools: weather\n", "max_tokens is required"},
		{"tools with response_format", "  - id: a\n" + base + "    tools: weather\n    response_format: { type: json_object }\n", "a case cannot send both"},
		{"then without results", "  - id: a\n" + base + "    tools: weather\n    then: { expect: { finish: stop } }\n", "then needs tool_results"},
		{"an expectation naming an undefined function", "  - id: a\n" + base + "    tools: weather\n    expect: { names: { only: [nope] } }\n", `names: "nope" is not in the toolset`},
		{"a regular expression that does not compile", "  - id: a\n" + base + "    tools: weather\n    expect: { content_matches: \"(\" }\n", "content_matches:"},
		{"a duplicate id", "  - id: a\n" + base + "    tools: weather\n  - id: a\n" + base + "    tools: weather\n", `case id "a" is used twice`},
		{"a bad finish", "  - id: a\n" + base + "    tools: weather\n    expect: { finish: length }\n", `finish "length" is not stop or tool_calls`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := LoadSuite(miniSuite(t, tc.body))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want an error mentioning %q, got %v", tc.want, err)
			}
		})
	}
}

// The suite must not rely on keywords the runtime ignores and the gateway
// refuses: a case or a tool definition that uses one does not load.
func TestLoadSuiteRejectsUnreliableSchemaKeywords(t *testing.T) {
	for keyword, schema := range map[string]string{
		"`not`":               `{ type: object, properties: { a: { not: { type: string } } } }`,
		"`patternProperties`": `{ type: object, patternProperties: { "^x_": { type: integer } } }`,
		"only a local `$ref`": `{ type: object, properties: { a: { $ref: "https://example.com/s.json" } } }`,
		"the schema is empty": `{}`,
	} {
		root := miniSuite(t, "")
		path := filepath.Join(root, "certification/cases/structured_output.yaml")
		body, _ := os.ReadFile(path)
		edited := strings.Replace(string(body), "{ type: object, properties: { city: { type: string } }, required: [city], additionalProperties: false }", schema, 1)
		if edited == string(body) {
			t.Fatal("fixture schema not found")
		}
		if err := os.WriteFile(path, []byte(edited), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadSuite(root); err == nil || !strings.Contains(err.Error(), keyword) {
			t.Errorf("%s in a response schema must not load, got %v", keyword, err)
		}
	}
	root := miniSuite(t, "")
	path := filepath.Join(root, "certification/toolsets.yaml")
	body, _ := os.ReadFile(path)
	if err := os.WriteFile(path, []byte(strings.Replace(string(body), "required: [city] }\n    - name: get_time", "required: [city], patternProperties: { x: {} } }\n    - name: get_time", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadSuite(root); err == nil || !strings.Contains(err.Error(), "weather.get_weather: parameters/patternProperties") {
		t.Errorf("patternProperties in tool parameters must not load, got %v", err)
	}
}
