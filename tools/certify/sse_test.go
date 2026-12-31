package main

import (
	"strings"
	"testing"
)

// A streamed answer with two calls, as llama-server writes one: a role
// chunk, each call opened with index, id and name, arguments in
// fragments, the finish_reason, then usage with no choice.
const goodStream = `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"get_time","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: {"choices":[],"usage":{"prompt_tokens":218,"completion_tokens":41,"total_tokens":259}}

data: [DONE]

`

func trace(t *testing.T, s string) *StreamTrace {
	t.Helper()
	tr, err := ReadSSE(strings.NewReader(s))
	if err != nil {
		t.Fatalf("ReadSSE: %v", err)
	}
	return tr
}

func TestWellFormedStreamAssembles(t *testing.T) {
	a, problems := CheckStream(trace(t, goodStream))
	if len(problems) != 0 {
		t.Fatalf("unexpected problems: %v", problems)
	}
	if a.FinishReason != "tool_calls" || len(a.ToolCalls) != 2 {
		t.Fatalf("assembled %+v", a)
	}
	if a.ToolCalls[0] != (ToolCall{ID: "call_a", Name: "get_weather", Arguments: `{"city":"Paris"}`}) {
		t.Errorf("call 0 = %+v", a.ToolCalls[0])
	}
	if a.ToolCalls[1] != (ToolCall{ID: "call_b", Name: "get_time", Arguments: `{"city":"Paris"}`}) {
		t.Errorf("call 1 = %+v", a.ToolCalls[1])
	}
}

func TestTextStreamWithReasoningAssembles(t *testing.T) {
	a, problems := CheckStream(trace(t, `: keep-alive
data: {"choices":[{"delta":{"reasoning_content":"The user "},"finish_reason":null}]}
data: {"choices":[{"delta":{"reasoning_content":"greets."},"finish_reason":null}]}
data: {"choices":[{"delta":{"content":"Bon"},"finish_reason":null}]}
data: {"choices":[{"delta":{"content":"jour"},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":4}}
data: [DONE]
`))
	if len(problems) != 0 {
		t.Fatalf("unexpected problems: %v", problems)
	}
	if a.Content != "Bonjour" || a.Reasoning != "The user greets." || a.FinishReason != "stop" || len(a.ToolCalls) != 0 {
		t.Fatalf("assembled %+v", a)
	}
}

// Each defect is one edit to the good stream and must be named.
func TestStreamDefects(t *testing.T) {
	for _, tc := range []struct {
		name, old, new, want string
	}{
		{"no terminator", "data: [DONE]\n", "", "no [DONE] terminator"},
		{"event is not JSON", `data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}`, "is not a JSON object"},
		{"no index", `{"index":1,"id":"call_b"`, `{"id":"call_b"`, "tool-call delta without an index"},
		{"index gap", `{"index":1,"id":"call_b"`, `{"index":2,"id":"call_b"`, "tool-call index 2, expected at most 1"},
		{"no id on the first delta", `"id":"call_a",`, ``, "first delta of call 0 has no id"},
		{"empty id on the first delta", `"id":"call_a"`, `"id":""`, "first delta of call 0 has no id"},
		{"no name on the first delta", `"function":{"name":"get_weather","arguments":""}`, `"function":{"arguments":""}`, "first delta of call 0 has no function name"},
		{"id changes mid-call", `{"index":0,"function":{"arguments":"{\"city\":"}}`, `{"index":0,"id":"call_z","function":{"arguments":"{\"city\":"}}`, `call 0 changes id from "call_a" to "call_z"`},
		{"name changes mid-call", `{"index":0,"function":{"arguments":"{\"city\":"}}`, `{"index":0,"function":{"name":"get_time","arguments":"{\"city\":"}}`, `call 0 changes name from "get_weather" to "get_time"`},
		{"no finish_reason", `"delta":{},"finish_reason":"tool_calls"`, `"delta":{},"finish_reason":null`, "no finish_reason"},
		{"calls but finished with stop", `"delta":{},"finish_reason":"tool_calls"`, `"delta":{},"finish_reason":"stop"`, `tool-call deltas in an answer that finished with "stop"`},
		{"no usage", `data: {"choices":[],"usage":{"prompt_tokens":218,"completion_tokens":41,"total_tokens":259}}`, ``, "no usage chunk"},
		{"usage without counts", `"usage":{"prompt_tokens":218,"completion_tokens":41,"total_tokens":259}`, `"usage":{}`, "usage without prompt_tokens and completion_tokens"},
		{"chunk with neither choice nor usage", `data: {"choices":[],"usage":{"prompt_tokens":218,"completion_tokens":41,"total_tokens":259}}`, `data: {"choices":[]}`, "neither a choice nor usage"},
		{"chunk without choices", `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null},"finish_reason":null}]}`, `data: {"object":"chat.completion.chunk"}`, "has no choices"},
		{"an error event", `data: {"choices":[],"usage":`, `data: {"error":{"message":"slot failed"}}` + "\n\ndata: {\"choices\":[],\"usage\":", "is an error"},
		{"delta after the finish", "data: {\"choices\":[],\"usage\"", `data: {"choices":[{"index":0,"delta":{"content":"more"},"finish_reason":null}]}` + "\n\ndata: {\"choices\":[],\"usage\"", "carries a delta after the finish_reason"},
		{"a second finish_reason", "data: {\"choices\":[],\"usage\"", `data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: {\"choices\":[],\"usage\"", "a second finish_reason"},
		{"a line that is not SSE", "data: [DONE]", "oops\ndata: [DONE]", `unexpected line "oops"`},
		{"data after the terminator", "data: [DONE]\n", "data: [DONE]\ndata: {}\n", "data after [DONE]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if !strings.Contains(goodStream, tc.old) {
				t.Fatalf("fixture does not contain %q", tc.old)
			}
			_, problems := CheckStream(trace(t, strings.Replace(goodStream, tc.old, tc.new, 1)))
			for _, p := range problems {
				if strings.Contains(p, tc.want) {
					return
				}
			}
			t.Fatalf("no problem mentions %q: %v", tc.want, problems)
		})
	}
}

func TestEmptyAndMissingStreams(t *testing.T) {
	if _, problems := CheckStream(nil); len(problems) == 0 {
		t.Error("a missing stream must be a problem")
	}
	_, problems := CheckStream(trace(t, ""))
	if len(problems) < 3 {
		t.Errorf("an empty stream lacks events, a finish and [DONE]: %v", problems)
	}
}

func TestCutOffCallIsWellFormed(t *testing.T) {
	// finish_reason "length" mid-call: the framing is fine; that the
	// arguments are incomplete is for the argument check to say.
	cut := strings.Replace(goodStream, `"delta":{},"finish_reason":"tool_calls"`, `"delta":{},"finish_reason":"length"`, 1)
	if _, problems := CheckStream(trace(t, cut)); len(problems) != 0 {
		t.Fatalf("unexpected problems: %v", problems)
	}
}
