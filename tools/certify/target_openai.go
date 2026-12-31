package main

import (
	"context"
	"fmt"
	"time"
)

// openaiTarget sends each request the way a customer writes it, to any
// OpenAI-compatible base URL: a flockd local API (http://127.0.0.1:<port>)
// or the mesh. Nothing about tool_choice is worked around here: whatever
// serves the URL has to keep the promises itself, which is the point.
type openaiTarget struct {
	c     *client
	model string
}

func newOpenAITarget(base, model, apiKey string, timeout time.Duration) *openaiTarget {
	headers := map[string]string{}
	if apiKey != "" {
		headers["Authorization"] = "Bearer " + apiKey
	}
	return &openaiTarget{c: newClient(base, timeout, headers), model: model}
}

func (t *openaiTarget) Kind() string { return "openai" }

func (t *openaiTarget) Preflight(ctx context.Context) (map[string]any, error) {
	status, body, err := t.c.get(ctx, "/v1/models")
	if err != nil {
		return nil, err
	}
	if status != 200 {
		return nil, fmt.Errorf("GET /v1/models: HTTP %d: %s", status, excerpt(string(body)))
	}
	return map[string]any{"api_model": t.model}, nil
}

func (t *openaiTarget) Do(ctx context.Context, req Request) (*Response, error) {
	body := baseBody(t.model, req)
	// What the customer writes, and nothing for a request that names no
	// effort: the default for a forced tool choice is the daemon's to
	// apply, and this target is how that is checked.
	switch req.Reasoning {
	case ReasoningOff:
		body["reasoning_effort"] = "none"
	case ReasoningLow:
		body["reasoning_effort"] = "low"
	}
	if len(req.Tools) > 0 {
		body["tools"] = wireTools(req.Tools)
		switch req.Choice {
		case ChoiceNamed:
			body["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": req.ChoiceName}}
		case ChoiceNone, ChoiceRequired:
			body["tool_choice"] = req.Choice
		}
		// ChoiceAuto is sent as an absent tool_choice: what most clients do.
		if !req.Parallel {
			body["parallel_tool_calls"] = false
		}
	}
	if req.ResponseFormat != nil {
		body["response_format"] = req.ResponseFormat.wire()
	}
	return t.c.chat(ctx, body, req.Stream)
}
