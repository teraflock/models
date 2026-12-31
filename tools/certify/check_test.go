package main

import (
	"strings"
	"testing"

	"github.com/santhosh-tekuri/jsonschema/v6"
	"gopkg.in/yaml.v3"
)

// testCase builds a loaded Case from YAML against the repository's own
// toolsets, the way LoadSuite does.
func testCase(t *testing.T, group, src string) *Case {
	t.Helper()
	var ts toolsetsDoc
	if _, err := readStrict("../../certification/toolsets.yaml", &ts); err != nil {
		t.Fatal(err)
	}
	params := map[string]map[string]*jsonschema.Schema{}
	for name, defs := range ts.Toolsets {
		params[name] = map[string]*jsonschema.Schema{}
		for _, d := range defs {
			params[name][d.Name] = nil
			if d.Parameters != nil {
				s, err := CompileSchema(d.Parameters)
				if err != nil {
					t.Fatal(err)
				}
				params[name][d.Name] = s
			}
		}
	}
	var c Case
	if err := yaml.Unmarshal([]byte(src), &c); err != nil {
		t.Fatal(err)
	}
	c.group = group
	if c.MaxTokens == 0 {
		c.MaxTokens = 400
	}
	if len(c.Messages) == 0 {
		c.Messages = []Message{{Role: "user", Content: "hi"}}
	}
	if problems := c.check(ts.Toolsets, params); len(problems) > 0 {
		t.Fatalf("case does not load: %v", problems)
	}
	return &c
}

func requestOf(c *Case) Request {
	return Request{
		Messages: c.Messages, Tools: c.toolset, Choice: c.ToolChoice, ChoiceName: c.ToolName,
		Parallel: c.Parallel == nil || *c.Parallel, ResponseFormat: c.ResponseFormat,
		Reasoning: c.Reasoning, MaxTokens: c.MaxTokens, Stream: c.Stream,
	}
}

func call(id, name, args string) ToolCall { return ToolCall{ID: id, Name: name, Arguments: args} }

func calls(cs ...ToolCall) *Response {
	return &Response{Status: 200, FinishReason: "tool_calls", ToolCalls: cs}
}

func text(s string) *Response { return &Response{Status: 200, FinishReason: "stop", Content: s} }

func TestEvaluate(t *testing.T) {
	weather := call("c1", "get_weather", `{"city":"Paris"}`)
	clock := call("c2", "get_time", `{"city":"Paris"}`)
	for _, tc := range []struct {
		name  string
		group string
		yaml  string
		resp  *Response
		want  []string // substrings, one per expected reason; none = pass
	}{
		// auto
		{"a valid call", "tools", `{tools: weather_time, expect: {finish: tool_calls, calls: {min: 1, max: 1}, names: {only: [get_weather]}}}`, calls(weather), nil},
		{"text where a call was expected", "tools", `{tools: weather_time, expect: {finish: tool_calls, calls: {min: 1}}}`, text("It is sunny."),
			[]string{`finish_reason is "stop", expected "tool_calls"`, "0 call(s), expected at least 1"}},
		{"a call where none was expected", "tools", `{tools: weather_time, expect: {finish: stop, calls: {max: 0}}}`, calls(weather),
			[]string{`finish_reason is "tool_calls", expected "stop"`, "1 call(s), expected at most 0"}},
		{"a call to the wrong function", "tools", `{tools: weather_time, expect: {names: {only: [get_weather]}}}`, calls(clock), []string{"get_time was called; expected only get_weather"}},
		{"a needed function not called", "tools", `{tools: weather_time, expect: {names: {include: [get_weather, get_time]}}}`, calls(weather), []string{"get_time was not called"}},
		{"a call to a function the request does not define", "tools", `{tools: weather_time}`, calls(call("c1", "get_forecast", `{}`)), []string{`"get_forecast", which the request does not define`}},
		{"arguments that are not JSON", "tools", `{tools: weather_time}`, calls(call("c1", "get_weather", `{"city":"Par`)), []string{"arguments are not valid JSON"}},
		{"arguments outside the enum", "tools", `{tools: weather_time}`, calls(call("c1", "get_weather", `{"city":"Paris","unit":"kelvin"}`)), []string{"arguments does not match the schema"}},
		{"arguments missing a required key", "tools", `{tools: weather_time}`, calls(call("c1", "get_weather", `{"unit":"c"}`)), []string{"arguments does not match the schema"}},
		{"a call without an id", "tools", `{tools: weather_time}`, calls(call("", "get_weather", `{"city":"Paris"}`)), []string{"call 0 (get_weather) has no id"}},
		{"two calls with one id", "tools", `{tools: weather_time}`, calls(weather, call("c1", "get_time", `{"city":"Paris"}`)), []string{`repeats id "c1"`}},
		{"calls with finish_reason stop", "tools", `{tools: weather_time}`, &Response{Status: 200, FinishReason: "stop", ToolCalls: []ToolCall{weather}}, []string{"finish_reason is stop but the answer has 1 call(s)"}},
		{"tool_calls with no call", "tools", `{tools: weather_time}`, &Response{Status: 200, FinishReason: "tool_calls"}, []string{"finish_reason is tool_calls but the answer has no call"}},
		{"cut off", "tools", `{tools: weather_time}`, &Response{Status: 200, FinishReason: "length", Reasoning: "thinking"}, []string{"cut off at max_tokens=400"}},
		{"an HTTP error", "tools", `{tools: weather_time}`, &Response{Status: 500, ErrorBody: "JSON schema error"}, []string{"HTTP 500: JSON schema error"}},
		{"an argument that matches", "tools", `{tools: notes, expect: {args: [{name: save_note, pointer: /title, pattern: "東京"}, {name: save_note, pointer: /tags/1, pattern: "^日本$"}]}}`,
			calls(call("c1", "save_note", `{"title":"Zoë — 東京","text":"x","tags":["voyage","日本"]}`)), nil},
		{"non-ASCII lost on the way", "tools", `{tools: notes, expect: {args: [{name: save_note, pointer: /title, pattern: "東京"}]}}`,
			calls(call("c1", "save_note", `{"title":"Zo? ? ??","text":"x"}`)), []string{`argument /title is "Zo? ? ??", which does not match /東京/`}},
		{"an argument that is absent", "tools", `{tools: weather_time, expect: {args: [{name: get_weather, pointer: /unit, pattern: "^f$"}]}}`, calls(weather), []string{"arguments have nothing at /unit"}},
		{"an argument check on a function not called", "tools", `{tools: weather_time, expect: {args: [{name: get_weather, pointer: /city, pattern: "."}]}}`, calls(clock), []string{"get_weather was not called"}},
		{"no parameters: an empty object", "tools", `{tools: session}`, calls(call("c1", "end_session", `{}`)), nil},
		{"no parameters: not an object", "tools", `{tools: session}`, calls(call("c1", "end_session", `""`)), []string{"arguments are not a JSON object"}},

		// parallel false
		{"parallel false, one call", "tools", `{tools: weather_time, parallel: false}`, calls(weather), nil},
		{"parallel false, two calls", "tools", `{tools: weather_time, parallel: false}`, calls(weather, clock), []string{"parallel_tool_calls false: 2 calls"}},

		// none
		{"none, clean text", "tools", `{tools: weather_time, tool_choice: none, expect: {content: nonempty}}`, text("I cannot check the weather."), nil},
		{"none, a call", "tools", `{tools: weather_time, tool_choice: none}`, &Response{Status: 200, FinishReason: "tool_calls", Content: "Checking.", ToolCalls: []ToolCall{weather}}, []string{"tool_choice none: the answer has 1 call(s)"}},
		{"none, markup leaked as text", "tools", `{tools: weather_time, tool_choice: none}`, text("<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>"), []string{`markup "<tool_call>" in the text`}},
		{"none, no text at all, whatever the case asks", "tools", `{tools: weather_time, tool_choice: none}`, text("  \n"), []string{"tool_choice none: no answer in text"}},
		{"none, nothing but brackets", "tools", `{tools: weather_time, tool_choice: none}`, text("[]"), []string{"tool_choice none: no answer in text"}},
		{"none, another family's markup", "tools", `{tools: weather_time, tool_choice: none}`, text(`<function_calls><invoke name="get_weather">`), []string{`markup "<function_calls>" in the text`}},
		{"none, a made-up system notice", "tools", `{tools: weather_time, tool_choice: none}`, text("[System: Empty message content sanitised to satisfy protocol]"), []string{`tool_choice none: "[System:" in the text`}},
		{"none, cut off is reported once", "tools", `{tools: weather_time, tool_choice: none}`, &Response{Status: 200, FinishReason: "length"}, []string{"cut off at max_tokens"}},
		{"auto, a system notice is not none's business", "tools", `{tools: weather_time}`, text("[System: maintenance at noon]"), nil},
		{"reasoning markup in the text", "tools", `{tools: weather_time}`, text("</think>\n\nBonjour"), []string{`markup "</think>" in the text`}},

		// forced
		{"required, a call", "tool_choice_forced", `{tools: weather_time, tool_choice: required}`, calls(clock), nil},
		{"required, prose instead", "tool_choice_forced", `{tools: weather_time, tool_choice: required}`, text("Bonjour !"), []string{"tool_choice required: no call (Bonjour !)"}},
		{"named, exactly that call", "tool_choice_forced", `{tools: weather_time, tool_choice: named, tool_name: get_time}`, calls(clock), nil},
		{"named, another function", "tool_choice_forced", `{tools: weather_time, tool_choice: named, tool_name: get_time}`, calls(weather), []string{"tool_choice names get_time: get_weather was called"}},
		{"named, called twice", "tool_choice_forced", `{tools: weather_time, tool_choice: named, tool_name: get_time}`, calls(clock, call("c3", "get_time", `{"city":"Paris"}`)),
			[]string{"tool_choice names get_time: 2 calls, expected exactly one"}},
		{"strict, argument out of range", "tool_choice_forced", `{tools: booking, tool_choice: required}`, calls(call("c1", "book", `{"people":12,"when":"dinner","name":"Zoë"}`)), []string{"arguments does not match the schema"}},
		{"strict, enum not respected", "tool_choice_forced", `{tools: booking, tool_choice: required}`, calls(call("c1", "book", `{"people":8,"when":"brunch","name":"Zoë"}`)), []string{"arguments does not match the schema"}},
		{"strict, inside the bounds", "tool_choice_forced", `{tools: booking, tool_choice: required}`, calls(call("c1", "book", `{"people":8,"when":"lunch","name":"Zoë"}`)), nil},

		// structured output
		{"json_object", "structured_output", `{response_format: {type: json_object}}`, text(`{"city":"Tokyo"}`), nil},
		{"json_object, fenced", "structured_output", `{response_format: {type: json_object}}`, text("```json\n{\"city\":\"Tokyo\"}\n```"), []string{"json_object: the text is not valid JSON"}},
		{"json_object, an array", "structured_output", `{response_format: {type: json_object}}`, text(`["Tokyo"]`), []string{"JSON but not an object"}},
		{"json_schema, matching", "structured_output", `{response_format: {type: json_schema, schema: {type: object, properties: {opened: {type: string, format: date}}, required: [opened], additionalProperties: false}}}`, text(`{"opened":"1889-03-31"}`), nil},
		{"json_schema, format not kept", "structured_output", `{response_format: {type: json_schema, schema: {type: object, properties: {opened: {type: string, format: date}}, required: [opened]}}}`, text(`{"opened":"March 1889"}`), []string{"json_schema: the text is does not match the schema"}},
		{"json_schema, prose", "structured_output", `{response_format: {type: json_schema, schema: {type: object, required: [a]}}}`, text("Sure! Here you go."), []string{"json_schema: the text is not valid JSON"}},
		{"a call with no tools in the request", "structured_output", `{response_format: {type: json_object}}`, calls(weather), []string{"1 call(s) in an answer to a request with no tools", "which the request does not define", "json_object"}},

		// content checks
		{"content_matches on tool data", "tools", `{tools: weather_time, expect: {content_matches: "37"}}`, text("It is 37 °C."), nil},
		{"content_matches missed", "tools", `{tools: weather_time, expect: {content_matches: "37"}}`, text("It is warm."), []string{"does not match /37/"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := testCase(t, tc.group, tc.yaml)
			got := Evaluate(c, &c.Expect, requestOf(c), tc.resp, genericMarkup)
			if len(got) != len(tc.want) {
				t.Fatalf("got %d reason(s) %q, want %d", len(got), got, len(tc.want))
			}
			for i, w := range tc.want {
				if !strings.Contains(got[i], w) {
					t.Errorf("reason %q does not mention %q", got[i], w)
				}
			}
		})
	}
}

func TestEvaluateChecksTheStream(t *testing.T) {
	c := testCase(t, "tools", `{tools: weather_time, stream: true}`)
	tr := trace(t, goodStream)
	a, _ := CheckStream(tr)
	resp := &Response{Status: 200, FinishReason: a.FinishReason, ToolCalls: a.ToolCalls, Stream: tr}
	if got := Evaluate(c, &c.Expect, requestOf(c), resp, genericMarkup); len(got) != 0 {
		t.Fatalf("a well-formed stream must pass: %v", got)
	}
	broken := trace(t, strings.Replace(goodStream, `"id":"call_a",`, "", 1))
	a, _ = CheckStream(broken)
	resp = &Response{Status: 200, FinishReason: a.FinishReason, ToolCalls: a.ToolCalls, Stream: broken}
	got := Evaluate(c, &c.Expect, requestOf(c), resp, genericMarkup)
	if len(got) != 2 || !strings.Contains(got[0], "stream: event 1: first delta of call 0 has no id") || !strings.Contains(got[1], "has no id") {
		t.Fatalf("a stream that drops the id must fail on the stream and on the call: %v", got)
	}
}

func TestPointer(t *testing.T) {
	doc := map[string]any{"a": []any{map[string]any{"b/c": "x", "~": 1.0}}}
	for p, want := range map[string]any{"/a/0/b~1c": "x", "/a/0/~0": 1.0} {
		if got, ok := pointer(doc, p); !ok || got != want {
			t.Errorf("pointer(%q) = %v, %v", p, got, ok)
		}
	}
	for _, p := range []string{"/a/1", "/a/x", "/b", "/a/0/b~1c/d"} {
		if _, ok := pointer(doc, p); ok {
			t.Errorf("pointer(%q) must not resolve", p)
		}
	}
}
