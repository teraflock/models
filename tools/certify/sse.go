package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// StreamTrace is a streamed answer as it arrived: the `data:` payloads in
// order, and whether the `[DONE]` terminator came.
type StreamTrace struct {
	Events []string
	Done   bool
	// Malformed holds lines that were neither blank, a comment, a known
	// field nor `data:`.
	Malformed []string
}

// ReadSSE reads a server-sent event stream to its end.
func ReadSSE(r io.Reader) (*StreamTrace, error) {
	t := &StreamTrace{}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r")
		switch {
		case line == "", strings.HasPrefix(line, ":"),
			strings.HasPrefix(line, "event:"), strings.HasPrefix(line, "id:"), strings.HasPrefix(line, "retry:"):
			continue
		case strings.HasPrefix(line, "data:"):
			data := strings.TrimPrefix(strings.TrimPrefix(line, "data:"), " ")
			if data == "[DONE]" {
				t.Done = true
				continue
			}
			if t.Done {
				t.Malformed = append(t.Malformed, "data after [DONE]: "+excerpt(data))
				continue
			}
			t.Events = append(t.Events, data)
		default:
			t.Malformed = append(t.Malformed, excerpt(line))
		}
	}
	return t, sc.Err()
}

// streamChunk is the part of a chat.completion.chunk the suite reads.
type streamChunk struct {
	Choices *[]struct {
		Delta *struct {
			Content          *string          `json:"content"`
			ReasoningContent *string          `json:"reasoning_content"`
			ToolCalls        []streamCallPart `json:"tool_calls"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     *int `json:"prompt_tokens"`
		CompletionTokens *int `json:"completion_tokens"`
	} `json:"usage"`
	Error json.RawMessage `json:"error"`
}

type streamCallPart struct {
	Index    *int    `json:"index"`
	ID       *string `json:"id"`
	Function *struct {
		Name      *string `json:"name"`
		Arguments *string `json:"arguments"`
	} `json:"function"`
}

// Assembled is a stream joined back into one answer.
type Assembled struct {
	Content      string
	Reasoning    string
	ToolCalls    []ToolCall
	FinishReason string
}

// CheckStream reports everything that is malformed about a streamed
// answer, and returns the answer joined from its deltas. The rules are
// those a client written against OpenAI's streaming relies on:
//
//   - every event is a JSON object, and the stream ends with `[DONE]`;
//   - a chunk has `choices`; one with no choice carries `usage`;
//   - exactly one chunk carries a finish_reason, and no content or call
//     delta follows it;
//   - a usage chunk arrives (the suite always asks for one), with integer
//     prompt_tokens and completion_tokens;
//   - a tool-call delta has an integer `index`; indexes first appear in
//     order from 0 with no gap; the first delta for an index carries a
//     non-empty `id` and `function.name`; later ones do not change them;
//     `function.arguments` is a string fragment;
//   - call deltas only come in an answer that finishes with "tool_calls"
//     or is cut off with "length".
func CheckStream(t *StreamTrace) (Assembled, []string) {
	var (
		a        Assembled
		problems []string
		content  strings.Builder
		reason   strings.Builder
		args     []*strings.Builder
		finished bool
		usage    bool
	)
	bad := func(format string, v ...any) {
		// A stream that is wrong in one way is usually wrong in every
		// chunk; a handful of lines is enough to act on.
		if len(problems) < 8 {
			problems = append(problems, "stream: "+fmt.Sprintf(format, v...))
		}
	}
	if t == nil {
		return a, []string{"stream: no stream was read"}
	}
	for _, m := range t.Malformed {
		bad("unexpected line %q", m)
	}
	if !t.Done {
		bad("no [DONE] terminator")
	}
	if len(t.Events) == 0 {
		bad("no events")
	}
	for i, ev := range t.Events {
		var c streamChunk
		if err := json.Unmarshal([]byte(ev), &c); err != nil {
			bad("event %d is not a JSON object: %v", i, err)
			continue
		}
		if len(c.Error) > 0 && string(c.Error) != "null" {
			bad("event %d is an error: %s", i, excerpt(string(c.Error)))
			continue
		}
		if c.Usage != nil {
			if c.Usage.PromptTokens == nil || c.Usage.CompletionTokens == nil {
				bad("event %d: usage without prompt_tokens and completion_tokens", i)
			} else {
				usage = true
			}
		}
		if c.Choices == nil {
			bad("event %d has no choices", i)
			continue
		}
		if len(*c.Choices) == 0 {
			if c.Usage == nil {
				bad("event %d has neither a choice nor usage", i)
			}
			continue
		}
		if len(*c.Choices) > 1 {
			bad("event %d has %d choices", i, len(*c.Choices))
		}
		ch := (*c.Choices)[0]
		if ch.Delta != nil {
			d := ch.Delta
			carries := (d.Content != nil && *d.Content != "") || len(d.ToolCalls) > 0 ||
				(d.ReasoningContent != nil && *d.ReasoningContent != "")
			if finished && carries {
				bad("event %d carries a delta after the finish_reason", i)
			}
			if d.Content != nil {
				content.WriteString(*d.Content)
			}
			if d.ReasoningContent != nil {
				reason.WriteString(*d.ReasoningContent)
			}
			for _, p := range d.ToolCalls {
				if p.Index == nil {
					bad("event %d: tool-call delta without an index", i)
					continue
				}
				idx := *p.Index
				switch {
				case idx < 0 || idx > len(a.ToolCalls):
					bad("event %d: tool-call index %d, expected at most %d (indexes start at 0 with no gap)", i, idx, len(a.ToolCalls))
					continue
				case idx == len(a.ToolCalls):
					// First delta for this call.
					call := ToolCall{}
					if p.ID != nil {
						call.ID = *p.ID
					}
					if p.Function != nil && p.Function.Name != nil {
						call.Name = *p.Function.Name
					}
					if call.ID == "" {
						bad("event %d: first delta of call %d has no id", i, idx)
					}
					if call.Name == "" {
						bad("event %d: first delta of call %d has no function name", i, idx)
					}
					a.ToolCalls = append(a.ToolCalls, call)
					args = append(args, &strings.Builder{})
				default:
					if p.ID != nil && *p.ID != "" && *p.ID != a.ToolCalls[idx].ID {
						bad("event %d: call %d changes id from %q to %q", i, idx, a.ToolCalls[idx].ID, *p.ID)
					}
					if p.Function != nil && p.Function.Name != nil && *p.Function.Name != "" && *p.Function.Name != a.ToolCalls[idx].Name {
						bad("event %d: call %d changes name from %q to %q", i, idx, a.ToolCalls[idx].Name, *p.Function.Name)
					}
				}
				if p.Function != nil && p.Function.Arguments != nil {
					args[idx].WriteString(*p.Function.Arguments)
				}
			}
		} else if ch.FinishReason == nil {
			bad("event %d: choice with neither delta nor finish_reason", i)
		}
		if ch.FinishReason != nil {
			if finished {
				bad("event %d: a second finish_reason (%q)", i, *ch.FinishReason)
			}
			finished = true
			a.FinishReason = *ch.FinishReason
		}
	}
	if !finished {
		bad("no finish_reason")
	}
	if !usage {
		bad("no usage chunk (stream_options.include_usage was set)")
	}
	for i := range a.ToolCalls {
		a.ToolCalls[i].Arguments = args[i].String()
	}
	if len(a.ToolCalls) > 0 && finished && a.FinishReason != "tool_calls" && a.FinishReason != "length" {
		bad("tool-call deltas in an answer that finished with %q", a.FinishReason)
	}
	a.Content = content.String()
	a.Reasoning = reason.String()
	return a, problems
}

// excerpt shortens model or server output for a failure line.
func excerpt(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	const max = 240
	r := []rune(s)
	if len(r) > max {
		return string(r[:max]) + "…"
	}
	return s
}
