package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// client posts JSON and reads the answer, streamed or whole.
type client struct {
	base    string
	headers map[string]string
	http    *http.Client
	// retryWait is the first back-off; tests shorten it.
	retryWait time.Duration
}

func newClient(base string, timeout time.Duration, headers map[string]string) *client {
	return &client{
		base:      strings.TrimRight(base, "/"),
		headers:   headers,
		http:      &http.Client{Timeout: timeout},
		retryWait: 2 * time.Second,
	}
}

// busy are the statuses that mean "ask again", not "this is the answer":
// rate limited, or a server that is still loading or has no slot. A 502 is
// not one of them: it is what the gateway returns when a node could not
// keep a tool_choice promise, and that is a result.
func busy(status int) bool {
	return status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable || status == http.StatusGatewayTimeout
}

// post sends body to path. It returns the status and the body (the SSE
// trace when stream is set and the status is 200). Transport failures and
// busy statuses are retried twice; after that they are an error, which
// stops the run: they say nothing about the model.
func (c *client) post(ctx context.Context, path string, body any, stream bool) (int, []byte, *StreamTrace, error) {
	raw, err := json.Marshal(body)
	if err != nil {
		return 0, nil, nil, err
	}
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return 0, nil, nil, ctx.Err()
			case <-time.After(c.retryWait * time.Duration(attempt)):
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base+path, bytes.NewReader(raw))
		if err != nil {
			return 0, nil, nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		for k, v := range c.headers {
			req.Header.Set(k, v)
		}
		resp, err := c.http.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		if busy(resp.StatusCode) {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			resp.Body.Close()
			lastErr = fmt.Errorf("HTTP %d: %s", resp.StatusCode, excerpt(string(b)))
			continue
		}
		if stream && resp.StatusCode == http.StatusOK {
			trace, err := ReadSSE(resp.Body)
			resp.Body.Close()
			if err != nil {
				lastErr = fmt.Errorf("reading the stream: %w", err)
				continue
			}
			return resp.StatusCode, nil, trace, nil
		}
		b, err := io.ReadAll(io.LimitReader(resp.Body, 32*1024*1024))
		resp.Body.Close()
		if err != nil {
			lastErr = err
			continue
		}
		return resp.StatusCode, b, nil, nil
	}
	return 0, nil, nil, fmt.Errorf("POST %s: %w", path, lastErr)
}

func (c *client) get(ctx context.Context, path string) (int, []byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.base+path, nil)
	if err != nil {
		return 0, nil, err
	}
	for k, v := range c.headers {
		req.Header.Set(k, v)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 8*1024*1024))
	return resp.StatusCode, b, err
}

// completion is the part of a chat.completion the suite reads.
type completion struct {
	Choices []struct {
		Message struct {
			Content          *string `json:"content"`
			ReasoningContent *string `json:"reasoning_content"`
			ToolCalls        []struct {
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
}

// chat posts an OpenAI chat request and assembles the answer, streamed or
// not, into a Response.
func (c *client) chat(ctx context.Context, body map[string]any, stream bool) (*Response, error) {
	if stream {
		body["stream"] = true
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	status, raw, trace, err := c.post(ctx, "/v1/chat/completions", body, stream)
	if err != nil {
		return nil, err
	}
	resp := &Response{Status: status}
	if status != http.StatusOK {
		resp.ErrorBody = string(raw)
		return resp, nil
	}
	if stream {
		a, _ := CheckStream(trace) // problems are reported by Evaluate
		resp.Stream = trace
		resp.Content, resp.Reasoning, resp.ToolCalls, resp.FinishReason = a.Content, a.Reasoning, a.ToolCalls, a.FinishReason
		return resp, nil
	}
	var comp completion
	if err := json.Unmarshal(raw, &comp); err != nil || len(comp.Choices) == 0 {
		// A 200 that is not a completion is the server's answer, and a
		// wrong one: report it against the case.
		resp.Status = 0
		resp.ErrorBody = "200 with a body that is not a chat completion: " + excerpt(string(raw))
		return resp, nil
	}
	ch := comp.Choices[0]
	if ch.Message.Content != nil {
		resp.Content = *ch.Message.Content
	}
	if ch.Message.ReasoningContent != nil {
		resp.Reasoning = *ch.Message.ReasoningContent
	}
	for _, tc := range ch.Message.ToolCalls {
		resp.ToolCalls = append(resp.ToolCalls, ToolCall{ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments})
	}
	resp.FinishReason = ch.FinishReason
	return resp, nil
}

// baseBody is what every chat request carries.
func baseBody(model string, req Request) map[string]any {
	body := map[string]any{
		"model":       model,
		"messages":    req.Messages,
		"temperature": req.Temperature,
		"seed":        req.Seed,
		"max_tokens":  req.MaxTokens,
	}
	return body
}

func wireTools(defs []ToolDef) []map[string]any {
	out := make([]map[string]any, len(defs))
	for i, d := range defs {
		out[i] = d.wire()
	}
	return out
}
