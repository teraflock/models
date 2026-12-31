package main

import (
	"bytes"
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
//	none      no `tools`: the definitions are system text that says they
//	          cannot be called in this reply; the family's call-opening
//	          and call-closing tokens are forbidden with logit_bias; and
//	          a marker the model still spells out is taken out of the
//	          text (flockd PR 84)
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
	// callCloseToken is the family's call-closing token ("" = the family
	// has none); callCloseID is its id, or -1 when it is not one token,
	// in which case it is not forbidden but still taken out of the text.
	callCloseToken string
	callCloseID    int
	// rendersToolCalls is what /props says of the template: whether the
	// earlier calls of a conversation can go to it without `tools`.
	rendersToolCalls bool
}

func newLlamaTarget(base, family string, fam Family, timeout time.Duration) *llamaTarget {
	return &llamaTarget{c: newClient(base, timeout, nil), family: family, callOpenToken: fam.CallOpenToken, callOpenID: -1,
		callCloseToken: fam.CallCloseToken, callCloseID: -1, rendersToolCalls: true}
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
			Caps      *struct {
				ToolCalls bool `json:"supports_tool_calls"`
			} `json:"chat_template_caps"`
		}
		if json.Unmarshal(body, &props) == nil {
			// flockd's toolSupport.rendersToolCalls: the template's own
			// word, and "no" when it does not say.
			t.rendersToolCalls = props.Caps != nil && props.Caps.ToolCalls
			info["template_renders_tool_calls"] = t.rendersToolCalls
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
	tokens, err := t.tokenize(ctx, t.callOpenToken)
	if err != nil {
		return nil, err
	}
	info["call_open_token"] = t.callOpenToken
	if len(tokens) != 1 {
		t.callOpenErr = fmt.Sprintf("%q is %d tokens in this model, not one: families.yaml is wrong for family %q", t.callOpenToken, len(tokens), t.family)
		info["call_open_token_error"] = t.callOpenErr
		return info, nil
	}
	t.callOpenID = tokens[0]
	info["call_open_token_id"] = t.callOpenID

	// The closer is the cheap half of the guard: forbidden when it is one
	// token, and otherwise only taken out of the text, as in flockd.
	if t.callCloseToken != "" {
		tokens, err := t.tokenize(ctx, t.callCloseToken)
		if err != nil {
			return nil, err
		}
		info["call_close_token"] = t.callCloseToken
		if len(tokens) == 1 {
			t.callCloseID = tokens[0]
			info["call_close_token_id"] = t.callCloseID
		}
	}
	return info, nil
}

// tokenize asks the model for the token ids of a marker.
func (t *llamaTarget) tokenize(ctx context.Context, marker string) ([]int, error) {
	status, raw, _, err := t.c.post(ctx, "/tokenize", map[string]any{"content": marker, "parse_special": true}, false)
	if err != nil {
		return nil, err
	}
	var tok struct {
		Tokens []int `json:"tokens"`
	}
	if status != 200 || json.Unmarshal(raw, &tok) != nil {
		return nil, fmt.Errorf("POST /tokenize: HTTP %d: %s", status, excerpt(string(raw)))
	}
	return tok.Tokens, nil
}

// reasoningKwargs is the chat-template arguments a node sends for the
// request's reasoning effort (flockd's effectiveReasoningEffort and
// templateKwargs, for the families in families.yaml):
//
//   - an effort of "none", and a forced tool choice (required, or a named
//     function) that names no effort: reasoning off. The answer to a
//     forced choice is a call whose shape is already fixed, and a model
//     that reasons at length can use up the token cap before the call
//     begins (decided 2026-12-31, flockd PR 85).
//   - "low": the level, as the request gave it.
//   - no effort, under any other choice: nothing; the template's default.
//
// Off is the Qwen switch alone. flockd also sends a level beside it to
// templates that list an off level or take only a level (gpt-oss); the
// Qwen4 template refuses the switch with reasoning_effort "low"
// ("Conflicting thinking settings", HTTP 500), so nothing goes with it
// here. A family whose template has no enable_thinking switch needs its
// own handling before it can be certified.
func reasoningKwargs(req Request) map[string]any {
	forced := req.Choice == ChoiceRequired || req.Choice == ChoiceNamed
	switch {
	case req.Reasoning == ReasoningOff, req.Reasoning == ReasoningDefault && forced:
		return map[string]any{"enable_thinking": false}
	case req.Reasoning == ReasoningLow:
		return map[string]any{"reasoning_effort": "low"}
	}
	return nil
}

func (t *llamaTarget) Do(ctx context.Context, req Request) (*Response, error) {
	body := baseBody("certify", req)
	if kwargs := reasoningKwargs(req); kwargs != nil {
		body["chat_template_kwargs"] = kwargs
	}
	switch req.Choice {
	case ChoiceAuto:
		body["tools"] = wireTools(req.Tools)
		if !req.Parallel {
			body["parallel_tool_calls"] = false
		}
	case ChoiceNone:
		return t.none(ctx, body, req)
	case ChoiceRequired, ChoiceNamed:
		return t.forced(ctx, body, req)
	}
	if req.ResponseFormat != nil {
		body["response_format"] = req.ResponseFormat.wire()
	}
	resp, err := t.c.chat(ctx, body, req.Stream)
	if err != nil {
		return nil, err
	}
	return firstCallOnly(req, resp), nil
}

// firstCallOnly is flockd's hold on `parallel_tool_calls: false` under
// auto (internal/runtime/llamacpp/tools.go, toolShaper.one): the runtime
// is told, but not every template keeps the model to one call, so a node
// passes on the first call and leaves out the rest. Without this the
// suite failed models for answers no customer would have received
// (qwen3-4b made four calls where a node returns one).
func firstCallOnly(req Request, resp *Response) *Response {
	if resp != nil && req.Choice == ChoiceAuto && len(req.Tools) > 0 && !req.Parallel && len(resp.ToolCalls) > 1 {
		resp.ToolCalls = resp.ToolCalls[:1]
	}
	return resp
}

// noneInstruction opens the system text of tool_choice none; the
// definitions follow as JSON. flockd's noneInstructions, word for word.
const noneInstruction = "Functions that exist in this conversation (you cannot call them in this reply; answer in plain text):\n"

// noParameters is what flockd writes for a function that takes none.
const noParameters = `{"type":"object","properties":{},"additionalProperties":false}`

// NoneInstructions is the system text a node sends under tool_choice
// none: the request's functions as context the model cannot act on. Each
// is {name, description, parameters} in that order, description left out
// when empty, written without HTML escaping.
func NoneInstructions(defs []ToolDef) (string, error) {
	type function struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters"`
	}
	fns := make([]function, len(defs))
	for i, d := range defs {
		params := json.RawMessage(noParameters)
		if d.Parameters != nil {
			raw, err := marshalPlain(d.Parameters)
			if err != nil {
				return "", err
			}
			params = raw
		}
		fns[i] = function{Name: d.Name, Description: d.Description, Parameters: params}
	}
	raw, err := marshalPlain(fns)
	if err != nil {
		return "", err
	}
	return noneInstruction + string(raw), nil
}

// marshalPlain is json.Marshal without HTML escaping: the text goes into
// a prompt, where "\u003c" for "<" is only noise.
func marshalPlain(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// withSystem adds text as system instructions: appended to the
// conversation's own system message when it opens with one (a template
// takes one system message, first), else as a new first message.
func withSystem(msgs []Message, text string) []Message {
	out := make([]Message, 0, len(msgs)+1)
	if len(msgs) > 0 && msgs[0].Role == "system" {
		first := msgs[0]
		first.Content = strings.TrimRight(first.Content, "\n") + "\n\n" + text
		return append(append(out, first), msgs[1:]...)
	}
	return append(append(out, Message{Role: "system", Content: text}), msgs...)
}

// StripMarkers takes every occurrence of the markers out of a text, again
// while taking one out joins the text around it into another. It is what
// flockd's markupFilter leaves of a whole answer: a model whose marker
// token is forbidden can still spell the marker with ordinary tokens, and
// the customer never sees it.
func StripMarkers(text string, markers ...string) string {
	for again := true; again; {
		again = false
		for _, m := range markers {
			if m != "" && strings.Contains(text, m) {
				text, again = strings.ReplaceAll(text, m, ""), true
			}
		}
	}
	return text
}

// none serves tool_choice none as flockd does.
func (t *llamaTarget) none(ctx context.Context, body map[string]any, req Request) (*Response, error) {
	if t.callOpenID < 0 {
		// flockd answers a model with no known opener too (definitions
		// left out, earlier calls as prose), but nothing then stops a
		// call being written, and such a family cannot be certified.
		return &Response{Status: 0, ErrorBody: t.callOpenErr}, nil
	}
	if !t.rendersToolCalls {
		for _, m := range req.Messages {
			if len(m.ToolCalls) > 0 || m.Role == "tool" {
				// flockd rewrites such a conversation as prose
				// (flattenToolMessages). That rewrite is not mirrored
				// here, so the case fails rather than test another
				// request than the daemon's.
				return &Response{Status: 0, ErrorBody: "the template does not render tool calls without `tools` (/props chat_template_caps); flockd's prose rewrite of earlier calls is not mirrored by this target"}, nil
			}
		}
	}
	text, err := NoneInstructions(req.Tools)
	if err != nil {
		return nil, err
	}
	// No `tools` and no `tool_choice`: with them the template tells the
	// model how to write a call, and a model that sets out to call with
	// the opener forbidden writes one some other way or writes nothing.
	body["messages"] = withSystem(req.Messages, text)
	bias := []any{[]any{t.callOpenID, false}}
	if t.callCloseID >= 0 {
		bias = append(bias, []any{t.callCloseID, false})
	}
	body["logit_bias"] = bias

	resp, err := t.c.chat(ctx, body, req.Stream)
	if err != nil || resp.Status != 200 {
		return resp, err
	}
	resp.Content = StripMarkers(resp.Content, t.callOpenToken, t.callCloseToken)
	return resp, nil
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

// forcedMessages puts the function descriptions in the system message
// (withSystem).
func forcedMessages(msgs []Message, defs []ToolDef) ([]Message, error) {
	described := make([]map[string]any, len(defs))
	for i, d := range defs {
		described[i] = d.wire()["function"].(map[string]any)
	}
	raw, err := json.Marshal(described)
	if err != nil {
		return nil, err
	}
	return withSystem(msgs, forcedInstruction+string(raw)), nil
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
