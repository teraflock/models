package main

import "testing"

func TestFirstCallOnlyHoldsParallelFalseUnderAuto(t *testing.T) {
	two := func() *Response {
		return &Response{ToolCalls: []ToolCall{{Name: "get_weather"}, {Name: "get_time"}}}
	}
	defs := []ToolDef{{Name: "get_weather"}, {Name: "get_time"}}
	cases := []struct {
		name string
		req  Request
		want int
	}{
		{"auto, parallel off: the first call", Request{Choice: ChoiceAuto, Tools: defs, Parallel: false}, 1},
		{"auto, parallel on: untouched", Request{Choice: ChoiceAuto, Tools: defs, Parallel: true}, 2},
		{"no tools: untouched", Request{Choice: ChoiceAuto, Parallel: false}, 2},
	}
	for _, c := range cases {
		got := firstCallOnly(c.req, two())
		if len(got.ToolCalls) != c.want {
			t.Errorf("%s: %d calls, want %d", c.name, len(got.ToolCalls), c.want)
		}
		if got.ToolCalls[0].Name != "get_weather" {
			t.Errorf("%s: first call is %q", c.name, got.ToolCalls[0].Name)
		}
	}
	if firstCallOnly(Request{}, nil) != nil {
		t.Error("a nil response must stay nil")
	}
}
