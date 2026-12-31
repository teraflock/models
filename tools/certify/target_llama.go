package main

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"time"
)

// llamaTarget talks straight to a llama-server holding the model.
//
// MIRRORS FLOCKD. A node answers a tool request in two ways (proto design
// note 2026-12-31-tool-calling-structured-output, "How flockd keeps them
// on llama.cpp"), and certification has to test what a customer will get,
// so this target builds each request the way the daemon does:
//
//	auto      llama-server's own `tools` (and its parallel_tool_calls)
//	none      `tools` stay in the prompt and the template family's
//	          call-opening token is forbidden with logit_bias
//	required  no `tools`: the functions are described in a system message
//	named     and the answer is schema-constrained output of the form
//	          {"tool_calls":[{"name","arguments"}]}, turned back into calls
//
// The runtime alone keeps none of the last three (the spike in that
// note). If flockd's construction changes, this file changes with it;
// the "openai" target against a flockd that serves tools is the check
// that the two still agree.
type llamaTarget struct {
	c *client
	// callOpenToken is the family's call-opening token ("" = unknown
	// family); callOpenID is its token id once Preflight has resolved it.
	family string
	// modelFile, when set, is the file name the server must be holding.
	modelFile     string
	callOpenToken string
	callOpenID    int
	callOpenErr   string
}

func newLlamaTarget(base, family string, fam Family, timeout time.Duration) *llamaTarget {
	return &llamaTarget{c: newClient(base, timeout, nil), family: family, callOpenToken: fam.CallOpenToken, callOpenID: -1}
}

// expectModelFile makes Preflight refuse a server whose /props names a
// model file other than name.
func (t *llamaTarget) expectModelFile(name string) *llamaTarget {
	t.modelFile = name
	return t
}

func (t *llamaTarget) Kind() string { return "llama-server" }

// Preflight checks the server is up and resolves the call-opening token.
// The token must be exactly one token in this model's vocabulary: that is
// the "checked by the certification suite" the design note asks of the
// per-family table. A family with no entry, or a token that is not single,
// does not stop the run; every `tool_choice: none` case then fails with
// that reason, and the tools flag with them.
func (t *llamaTarget) Preflight(ctx context.Context) (map[string]any, error) {
	status, body, err := t.c.get(ctx, "/health")
	if err != nil {
		return nil, err
	}
	if status != 200 {
		return nil, fmt.Errorf("GET /health: HTTP %d: %s", status, excerpt(string(body)))
	}
	info := map[string]any{"mirrors_flockd": true, "family": t.family}
	if status, body, err := t.c.get(ctx, "/props"); err == nil && status == 200 {
		var props struct {
			BuildInfo string `json:"build_info"`
			ModelPath string `json:"model_path"`
		}
		if json.Unmarshal(body, &props) == nil {
			if props.BuildInfo != "" {
				info["llama_server_build_info"] = props.BuildInfo
			}
			// The report is filed under the catalog's hash for this
			// quant. The suite cannot hash what a running server loaded,
			// but it can refuse a server that says it loaded another
			// file: the cheap guard against certifying the wrong model.
			if held := basename(filepath.ToSlash(props.ModelPath)); t.modelFile != "" && held != "" {
				if held != t.modelFile {
					return nil, fmt.Errorf("the server holds %s, but the catalog's file for this quant is %s", held, t.modelFile)
				}
				info["model_file"] = held
			}
		}
	}
	if t.callOpenToken == "" {
		t.callOpenErr = fmt.Sprintf("families.yaml has no call_open_token for family %q, so tool_choice none cannot be kept", t.family)
		info["call_open_token_error"] = t.callOpenErr
		return info, nil
	}
	status, raw, _, err := t.c.post(ctx, "/tokenize", map[string]any{"content": t.callOpenToken, "parse_special": true}, false)
	if err != nil {
		return nil, err
	}
	var tok struct {
		Tokens []int `json:"tokens"`
	}
	if status != 200 || json.Unmarshal(raw, &tok) != nil {
		return nil, fmt.Errorf("POST /tokenize: HTTP %d: %s", status, excerpt(string(raw)))
	}
	info["call_open_token"] = t.callOpenToken
	if len(tok.Tokens) != 1 {
		t.callOpenErr = fmt.Sprintf("%q is %d tokens in this model, not one: families.yaml is wrong for family %q", t.callOpenToken, len(tok.Tokens), t.family)
		info["call_open_token_error"] = t.callOpenErr
		return info, nil
	}
	t.callOpenID = tok.Tokens[0]
	info["call_open_token_id"] = t.callOpenID
	return info, nil
}

func (t *llamaTarget) Do(ctx context.Context, req Request) (*Response, error) {
	body := baseBody("certify", req)
	if req.Reasoning == ReasoningOff {
		// The Qwen switch, alone. flockd's templateKwargs for effort
		// "none" also sends reasoning_effort "low" (for templates that
		// only take a level, gpt-oss); the Qwen4 template refuses the
		// pair with "Conflicting thinking settings" (HTTP 500, seen on
		// llamacpp-b13368-1, 2026-12-31), so it is not sent here. A
		// family whose template has no enable_thinking switch needs its
		// own entry before it can be certified with reasoning off.
		body["chat_template_kwargs"] = map[string]any{"enable_thinking": false}
	}
	switch req.Choice {
	case ChoiceAuto:
		body["tools"] = wireTools(req.Tools)
		if !req.Parallel {
			body["parallel_tool_calls"] = false
		}
	case ChoiceNone:
		if t.callOpenID < 0 {
			return &Response{Status: 0, ErrorBody: t.callOpenErr}, nil
		}
		body["tools"] = wireTools(req.Tools)
		body["tool_choice"] = "none"
		body["logit_bias"] = []any{[]any{t.callOpenID, false}}
	case ChoiceRequired, ChoiceNamed:
		return t.forced(ctx, body, req)
	}
	if req.ResponseFormat != nil {
		body["response_format"] = req.ResponseFormat.wire()
	}
	return t.c.chat(ctx, body, req.Stream)
}

// forcedInstruction is the system text that describes the functions under
// a forced choice. The schema, not this sentence, is what holds the model
// to it.
const forcedInstruction = "You must respond by calling one or more of these functions. " +
	"Answer only with JSON of the form {\"tool_calls\":[{\"name\":...,\"arguments\":{...}}]}.\n\nFunctions:\n"

// ForcedSchema is the JSON Schema a forced choice is served under: an
// object holding a `tool_calls` array of {name, arguments}, one branch per
// callable function, with `arguments` held to that function's parameters.
// At least one call; at most one for a named choice or parallel = false.
func ForcedSchema(defs []ToolDef, single bool) map[string]any {
	branches := make([]any, len(defs))
	for i, d := range defs {
		var args any = map[string]any{"type": "object"}
		if d.Parameters != nil {
			args = d.Parameters
		}
		branches[i] = map[string]any{
			"type":                 "object",
			"properties":           map[string]any{"name": map[string]any{"const": d.Name}, "arguments": args},
			"required":             []any{"name", "arguments"},
			"additionalProperties": false,
		}
	}
	calls := map[string]any{"type": "array", "items": map[string]any{"anyOf": branches}, "minItems": 1}
	if single {
		calls["maxItems"] = 1
	}
	return map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"tool_calls": calls},
		"required":             []any{"tool_calls"},
		"additionalProperties": false,
	}
}

// forcedMessages puts the function descriptions in the system message:
// the conversation's own, when it opens with one (a template takes one
// system message), else a new first message.
func forcedMessages(msgs []Message, defs []ToolDef) ([]Message, error) {
	described := make([]map[string]any, len(defs))
	for i, d := range defs {
		described[i] = d.wire()["function"].(map[string]any)
	}
	raw, err := json.Marshal(described)
	if err != nil {
		return nil, err
	}
	text := forcedInstruction + string(raw)
	out := make([]Message, 0, len(msgs)+1)
	if len(msgs) > 0 && msgs[0].Role == "system" {
		first := msgs[0]
		first.Content = first.Content + "\n\n" + text
		return append(append(out, first), msgs[1:]...), nil
	}
	return append(append(out, Message{Role: "system", Content: text}), msgs...), nil
}

func (t *llamaTarget) forced(ctx context.Context, body map[string]any, req Request) (*Response, error) {
	defs := req.Tools
	if req.Choice == ChoiceNamed {
		defs = nil
		for _, d := range req.Tools {
			if d.Name == req.ChoiceName {
				defs = append(defs, d)
			}
		}
	}
	msgs, err := forcedMessages(req.Messages, defs)
	if err != nil {
		return nil, err
	}
	body["messages"] = msgs
	single := req.Choice == ChoiceNamed || !req.Parallel
	body["response_format"] = (&ResponseFormat{Type: "json_schema", Name: "tool_calls", Schema: ForcedSchema(defs, single)}).wire()

	resp, err := t.c.chat(ctx, body, req.Stream)
	if err != nil || resp.Status != 200 {
		return resp, err
	}
	resp.SynthesizedCalls = true
	if resp.FinishReason != "stop" {
		// Cut off (usually while reasoning): a node reports that as
		// length, with no call.
		resp.Content = ""
		return resp, nil
	}
	calls, err := ParseForcedCalls(resp.Content)
	if err != nil {
		// A node that cannot keep the promise ends the request with an
		// error (502 at the gateway); it never returns the text.
		return &Response{Status: 502, ErrorBody: fmt.Sprintf("forced choice produced no usable call (%v): %s", err, excerpt(resp.Content))}, nil
	}
	resp.ToolCalls = calls
	resp.Content = ""
	resp.FinishReason = "tool_calls"
	return resp, nil
}

// ParseForcedCalls turns the constrained output of a forced choice back
// into calls. The ids are made here, as a node makes them: opaque, and
// nothing compares them.
func ParseForcedCalls(content string) ([]ToolCall, error) {
	var doc struct {
		ToolCalls []struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"tool_calls"`
	}
	dec := json.NewDecoder(strings.NewReader(content))
	if err := dec.Decode(&doc); err != nil {
		return nil, err
	}
	if len(doc.ToolCalls) == 0 {
		return nil, fmt.Errorf("no tool_calls")
	}
	out := make([]ToolCall, len(doc.ToolCalls))
	for i, c := range doc.ToolCalls {
		if c.Name == "" || len(c.Arguments) == 0 {
			return nil, fmt.Errorf("call %d has no name or no arguments", i)
		}
		out[i] = ToolCall{ID: fmt.Sprintf("call_certify_%d", i), Name: c.Name, Arguments: string(c.Arguments)}
	}
	return out, nil
}
