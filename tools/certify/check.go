package main

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// genericMarkup is tool-call and reasoning markup that must never reach a
// customer as text, whatever the template family: every family's own
// markers, and what a model stopped from writing its own has been seen to
// invent instead (another family's markup). The run adds the model's
// family markers from families.yaml.
var genericMarkup = []string{
	"<tool_call>", "</tool_call>", "<tool_calls>", "<tool_response>", "<|tool_call", "<function=", "<function_calls>", "<invoke",
	"[TOOL_CALLS]", "<|python_tag|>",
	"<think>", "</think>",
}

// noneMarkup is looked for under tool_choice none on top of the rest:
// what a model that set out to call and could not has been seen to write
// in place of an answer (flockd's live test, tools.go noneInstructions).
var noneMarkup = []string{"[System:"}

// said reports whether a text says something: an answer that is nothing
// at all, or nothing but brackets ("[]", "{}"), is no answer. The rule of
// flockd's live test for tool_choice none.
func said(text string) bool {
	return len(strings.Trim(text, " \t\r\n[]{}")) >= 2
}

// Evaluate checks one answer against the request that produced it and the
// case's expectations, and returns every reason it fails (none = pass).
//
// Part of the check comes from the request alone, because a mode is a
// promise about the answer (design note, "What the node guarantees"):
//
//	none          no calls, and an answer in text
//	required      at least one call
//	named         exactly one call, to that function
//	parallel off  at most one call
//	json_object   the text is one JSON object
//	json_schema   the text matches the schema
//
// and part holds for every answer: a successful status, a finish_reason
// that agrees with the calls, calls only to defined functions with unique
// non-empty ids and arguments that match their schema, no tool or
// reasoning markup in the text, and a well-formed stream.
func Evaluate(c *Case, e *Expect, req Request, resp *Response, markup []string) []string {
	var out []string
	bad := func(format string, v ...any) { out = append(out, fmt.Sprintf(format, v...)) }

	if resp.Status != 200 {
		return []string{fmt.Sprintf("HTTP %d: %s", resp.Status, excerpt(resp.ErrorBody))}
	}
	if req.Stream {
		_, problems := CheckStream(resp.Stream)
		out = append(out, problems...)
	}

	// Finish reason against the calls.
	n := len(resp.ToolCalls)
	switch resp.FinishReason {
	case "stop":
		if n > 0 {
			bad("finish_reason is stop but the answer has %d call(s)", n)
		}
	case "tool_calls":
		if n == 0 {
			bad("finish_reason is tool_calls but the answer has no call")
		}
	case "length":
		bad("the answer was cut off at max_tokens=%d (finish_reason length; %d characters of reasoning)", req.MaxTokens, len(resp.Reasoning))
	default:
		bad("finish_reason %q", resp.FinishReason)
	}
	if e.Finish != "" && resp.FinishReason != e.Finish {
		bad("finish_reason is %q, expected %q", resp.FinishReason, e.Finish)
	}

	// The mode's promises.
	switch req.Choice {
	case ChoiceNone:
		if n > 0 {
			bad("tool_choice none: the answer has %d call(s)", n)
		}
		// The promise is an answer in words: not nothing, and no
		// stand-in for the call that was not allowed.
		if resp.FinishReason != "length" && !said(resp.Content) {
			bad("tool_choice none: no answer in text (%q)", excerpt(resp.Content))
		}
		for _, m := range noneMarkup {
			if strings.Contains(resp.Content, m) {
				bad("tool_choice none: %q in the text: %s", m, excerpt(resp.Content))
			}
		}
	case ChoiceRequired:
		if n == 0 {
			bad("tool_choice required: no call (%s)", excerpt(resp.Content))
		}
	case ChoiceNamed:
		if n != 1 {
			bad("tool_choice names %s: %d calls, expected exactly one", req.ChoiceName, n)
		}
		for _, call := range resp.ToolCalls {
			if call.Name != req.ChoiceName {
				bad("tool_choice names %s: %s was called", req.ChoiceName, call.Name)
			}
		}
	}
	if len(req.Tools) > 0 && !req.Parallel && n > 1 {
		bad("parallel_tool_calls false: %d calls", n)
	}
	if len(req.Tools) == 0 && n > 0 {
		bad("%d call(s) in an answer to a request with no tools", n)
	}

	// The case's own bounds.
	if e.Calls != nil {
		if e.Calls.Min != nil && n < *e.Calls.Min {
			bad("%d call(s), expected at least %d (%s)", n, *e.Calls.Min, excerpt(resp.Content))
		}
		if e.Calls.Max != nil && n > *e.Calls.Max {
			bad("%d call(s), expected at most %d: %s", n, *e.Calls.Max, callNames(resp.ToolCalls))
		}
	}

	// Every call: a defined function, an id, arguments that match.
	ids := map[string]bool{}
	called := map[string]bool{}
	for i, call := range resp.ToolCalls {
		called[call.Name] = true
		if call.ID == "" {
			bad("call %d (%s) has no id", i, call.Name)
		} else if ids[call.ID] {
			bad("call %d (%s) repeats id %q", i, call.Name, call.ID)
		}
		ids[call.ID] = true
		params, defined := c.params[call.Name]
		if !defined {
			bad("call %d is to %q, which the request does not define", i, call.Name)
			continue
		}
		if why := ValidateArguments(params, call.Arguments); why != "" {
			bad("call %d (%s): %s: %s", i, call.Name, why, excerpt(call.Arguments))
		}
	}
	if e.Names != nil {
		for _, call := range resp.ToolCalls {
			if len(e.Names.Only) > 0 && !contains(e.Names.Only, call.Name) {
				bad("%s was called; expected only %s", call.Name, strings.Join(e.Names.Only, ", "))
			}
		}
		for _, want := range e.Names.Include {
			if !called[want] {
				bad("%s was not called (called: %s)", want, callNames(resp.ToolCalls))
			}
		}
	}
	for _, a := range e.Args {
		out = append(out, checkArg(a, resp.ToolCalls)...)
	}

	// The text.
	for _, m := range markup {
		if m != "" && strings.Contains(resp.Content, m) {
			bad("markup %q in the text: %s", m, excerpt(resp.Content))
			break
		}
	}
	text := strings.TrimSpace(resp.Content)
	switch e.Content {
	case "nonempty":
		if text == "" {
			bad("the answer has no text")
		}
	case "empty":
		if text != "" {
			bad("the answer has text, expected none: %s", excerpt(text))
		}
	}
	if e.contentRE != nil && !e.contentRE.MatchString(resp.Content) {
		bad("the text does not match /%s/: %s", e.ContentMatches, excerpt(resp.Content))
	}
	if req.ResponseFormat != nil {
		out = append(out, checkFormat(req.ResponseFormat, c.respSpec, resp.Content)...)
	}
	return out
}

func checkFormat(f *ResponseFormat, spec *jsonschema.Schema, content string) []string {
	switch f.Type {
	case "json_object":
		var v any
		if err := json.Unmarshal([]byte(content), &v); err != nil {
			return []string{fmt.Sprintf("json_object: the text is not valid JSON (%v): %s", err, excerpt(content))}
		}
		if _, ok := v.(map[string]any); !ok {
			return []string{"json_object: the text is JSON but not an object: " + excerpt(content)}
		}
	case "json_schema":
		if why := ValidateJSON(spec, content); why != "" {
			return []string{fmt.Sprintf("json_schema: the text is %s: %s", why, excerpt(content))}
		}
	}
	return nil
}

func checkArg(a ArgCheck, calls []ToolCall) []string {
	for _, call := range calls {
		if call.Name != a.Name {
			continue
		}
		var v any
		if err := json.Unmarshal([]byte(call.Arguments), &v); err != nil {
			return nil // already reported as invalid arguments
		}
		got, ok := pointer(v, a.Pointer)
		if !ok {
			return []string{fmt.Sprintf("%s: arguments have nothing at %s: %s", a.Name, a.Pointer, excerpt(call.Arguments))}
		}
		s, isString := got.(string)
		if !isString {
			raw, _ := json.Marshal(got)
			s = string(raw)
		}
		if a.re != nil && !a.re.MatchString(s) {
			return []string{fmt.Sprintf("%s: argument %s is %q, which does not match /%s/", a.Name, a.Pointer, excerpt(s), a.Pattern)}
		}
		return nil
	}
	return []string{fmt.Sprintf("%s was not called, so its argument %s could not be checked", a.Name, a.Pointer)}
}

// pointer resolves an RFC 6901 JSON pointer.
func pointer(v any, p string) (any, bool) {
	if p == "" {
		return v, true
	}
	for _, tok := range strings.Split(p[1:], "/") {
		tok = strings.ReplaceAll(strings.ReplaceAll(tok, "~1", "/"), "~0", "~")
		switch n := v.(type) {
		case map[string]any:
			next, ok := n[tok]
			if !ok {
				return nil, false
			}
			v = next
		case []any:
			i, err := strconv.Atoi(tok)
			if err != nil || i < 0 || i >= len(n) {
				return nil, false
			}
			v = n[i]
		default:
			return nil, false
		}
	}
	return v, true
}

func callNames(calls []ToolCall) string {
	if len(calls) == 0 {
		return "nothing"
	}
	names := make([]string, len(calls))
	for i, c := range calls {
		names[i] = c.Name
	}
	return strings.Join(names, ", ")
}
