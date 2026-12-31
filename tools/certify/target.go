package main

import (
	"context"
	"encoding/json"
)

// A Target is something that answers chat requests: the thing under test.
// The suite describes each request once, in neutral terms (Request), and
// the target turns it into HTTP. Same cases, same checks, every target.
//
//   - "llama-server" talks straight to a llama-server and builds each
//     request the way flockd does (target_llama.go).
//   - "openai" sends the request as a customer would write it to any
//     OpenAI-compatible base URL: a flockd local API or the mesh
//     (target_openai.go). Once flockd serves tools this is the
//     authoritative path, because it tests the daemon's own code.
type Target interface {
	Kind() string
	// Preflight checks the target is reachable and usable, and returns
	// facts worth recording in the report.
	Preflight(ctx context.Context) (map[string]any, error)
	// Do sends one request. An error means the target could not be asked
	// (transport failure, overloaded): the run stops, since that says
	// nothing about the model. An HTTP status the server chose (400, 500)
	// is a Response.
	Do(ctx context.Context, req Request) (*Response, error)
}

// Tool choice modes, as in flock.types.v1.ToolChoiceMode.
const (
	ChoiceAuto     = "auto"
	ChoiceNone     = "none"
	ChoiceRequired = "required"
	ChoiceNamed    = "named"
)

// Reasoning settings: what the customer's request says about reasoning
// effort.
const (
	// ReasoningOff is `reasoning_effort: "none"`.
	ReasoningOff = "off"
	// ReasoningDefault is a request that names no effort. The model then
	// reasons as its template defaults to, except under a forced tool
	// choice, which a node serves with reasoning off (flockd PR 85).
	ReasoningDefault = "default"
	// ReasoningLow is `reasoning_effort: "low"`: an effort the customer
	// asked for, kept under every tool choice.
	ReasoningLow = "low"
)

// Request is one chat request in neutral terms.
type Request struct {
	Messages []Message
	Tools    []ToolDef
	// Choice is "" (no tools), auto, none, required or named.
	Choice     string
	ChoiceName string
	// Parallel false is `parallel_tool_calls: false`.
	Parallel       bool
	ResponseFormat *ResponseFormat
	Reasoning      string
	Temperature    float64
	Seed           int
	MaxTokens      int
	Stream         bool
}

// Message is an OpenAI chat message.
type Message struct {
	Role       string     `yaml:"role" json:"role"`
	Content    string     `yaml:"content" json:"-"`
	ToolCalls  []ToolCall `yaml:"tool_calls" json:"-"`
	ToolCallID string     `yaml:"tool_call_id" json:"-"`
}

// MarshalJSON writes the OpenAI wire shape: an assistant message that
// only called tools has null content.
func (m Message) MarshalJSON() ([]byte, error) {
	out := map[string]any{"role": m.Role}
	if len(m.ToolCalls) > 0 {
		calls := make([]map[string]any, len(m.ToolCalls))
		for i, c := range m.ToolCalls {
			calls[i] = map[string]any{
				"id":       c.ID,
				"type":     "function",
				"function": map[string]any{"name": c.Name, "arguments": c.Arguments},
			}
		}
		out["tool_calls"] = calls
		if m.Content == "" {
			out["content"] = nil
		} else {
			out["content"] = m.Content
		}
	} else {
		out["content"] = m.Content
	}
	if m.ToolCallID != "" {
		out["tool_call_id"] = m.ToolCallID
	}
	return json.Marshal(out)
}

// ToolCall is one call, whole.
type ToolCall struct {
	ID        string `yaml:"id" json:"id"`
	Name      string `yaml:"name" json:"name"`
	Arguments string `yaml:"arguments" json:"arguments"` // JSON text, as written
}

// ToolDef is one function definition.
type ToolDef struct {
	Name        string `yaml:"name"`
	Description string `yaml:"description"`
	// Parameters is the JSON Schema of the arguments; nil = no parameters.
	Parameters map[string]any `yaml:"parameters"`
	Strict     bool           `yaml:"strict"`
}

// wire is the OpenAI `tools[]` entry.
func (t ToolDef) wire() map[string]any {
	fn := map[string]any{"name": t.Name}
	if t.Description != "" {
		fn["description"] = t.Description
	}
	if t.Parameters != nil {
		fn["parameters"] = t.Parameters
	}
	if t.Strict {
		fn["strict"] = true
	}
	return map[string]any{"type": "function", "function": fn}
}

// ResponseFormat is `response_format`.
type ResponseFormat struct {
	Type   string `yaml:"type"` // json_object | json_schema
	Name   string `yaml:"name"`
	Schema any    `yaml:"schema"`
}

func (f *ResponseFormat) wire() map[string]any {
	if f.Type == "json_schema" {
		name := f.Name
		if name == "" {
			name = "answer"
		}
		return map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": name, "strict": true, "schema": f.Schema}}
	}
	return map[string]any{"type": f.Type}
}

// Response is what came back, assembled: for a streamed request the
// deltas are already joined, and Stream holds the raw events for the
// well-formedness check.
type Response struct {
	Status       int // HTTP status
	ErrorBody    string
	Content      string
	Reasoning    string
	ToolCalls    []ToolCall
	FinishReason string
	Stream       *StreamTrace
	// SynthesizedCalls is set when the target itself turned constrained
	// output into ToolCalls (the llama-server target under a forced
	// choice). The stream then carried text, not tool-call deltas, so
	// there is no delta shape to check.
	SynthesizedCalls bool
}
