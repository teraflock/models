package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/teraflock/models/tools/validate/certification"
)

// fakeServer stands in for a llama-server (and, on the same routes, for
// an OpenAI-compatible API). It records every chat request and answers
// through answer, which tests replace to model a misbehaving runtime.
type fakeServer struct {
	*httptest.Server
	mu      sync.Mutex
	bodies  []map[string]any
	headers []http.Header
	answer  func(body map[string]any) (status int, message map[string]any, finish string)
	// tokens, when set, is what /tokenize returns for any string; else
	// the opener and the closer are one token each.
	tokens []int
	// props is the /props body.
	props string
	// busy answers this many chat requests with 503 first.
	busy int
}

const (
	callOpenID  = 151657
	callCloseID = 151658
)

func newFakeServer(t *testing.T) *fakeServer {
	t.Helper()
	f := &fakeServer{answer: goodModel, props: `{"build_info":"b1-test","model_path":"/models/test-model-q4_k_m/Test-Q4_K_M.gguf","chat_template_caps":{"supports_tool_calls":true}}`}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"status":"ok"}`) })
	mux.HandleFunc("/props", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, f.props)
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"data":[]}`) })
	mux.HandleFunc("/tokenize", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Content string `json:"content"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		tokens := f.tokens
		if tokens == nil {
			tokens = []int{callOpenID}
			if in.Content == "</tool_call>" {
				tokens = []int{callCloseID}
			}
		}
		json.NewEncoder(w).Encode(map[string]any{"tokens": tokens})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		f.mu.Lock()
		if f.busy > 0 {
			f.busy--
			f.mu.Unlock()
			http.Error(w, `{"error":{"message":"Loading model"}}`, http.StatusServiceUnavailable)
			return
		}
		f.bodies = append(f.bodies, body)
		f.headers = append(f.headers, r.Header.Clone())
		answer := f.answer
		f.mu.Unlock()

		status, msg, finish := answer(body)
		if status != 200 {
			w.WriteHeader(status)
			json.NewEncoder(w).Encode(map[string]any{"error": msg})
			return
		}
		if body["stream"] == true {
			writeStream(w, msg, finish)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{"index": 0, "message": msg, "finish_reason": finish}},
			"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
		})
	})
	f.Server = httptest.NewServer(mux)
	t.Cleanup(f.Close)
	return f
}

// writeStream sends a message as a well-formed SSE stream, arguments and
// content split in two fragments.
func writeStream(w http.ResponseWriter, msg map[string]any, finish string) {
	w.Header().Set("Content-Type", "text/event-stream")
	send := func(v any) {
		raw, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", raw)
	}
	chunk := func(delta map[string]any, fin any) map[string]any {
		return map[string]any{"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": fin}}}
	}
	send(chunk(map[string]any{"role": "assistant", "content": nil}, nil))
	if s, _ := msg["content"].(string); s != "" {
		half := len(s) / 2
		send(chunk(map[string]any{"content": s[:half]}, nil))
		send(chunk(map[string]any{"content": s[half:]}, nil))
	}
	calls, _ := msg["tool_calls"].([]any)
	for i, c := range calls {
		call := c.(map[string]any)
		fn := call["function"].(map[string]any)
		args := fn["arguments"].(string)
		half := len(args) / 2
		send(chunk(map[string]any{"tool_calls": []any{map[string]any{"index": i, "id": call["id"], "type": "function", "function": map[string]any{"name": fn["name"], "arguments": ""}}}}, nil))
		send(chunk(map[string]any{"tool_calls": []any{map[string]any{"index": i, "function": map[string]any{"arguments": args[:half]}}}}, nil))
		send(chunk(map[string]any{"tool_calls": []any{map[string]any{"index": i, "function": map[string]any{"arguments": args[half:]}}}}, nil))
	}
	send(chunk(map[string]any{}, finish))
	send(map[string]any{"choices": []any{}, "usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5}})
	io.WriteString(w, "data: [DONE]\n\n")
}

func wireCall(id, name, args string) map[string]any {
	return map[string]any{"id": id, "type": "function", "function": map[string]any{"name": name, "arguments": args}}
}

// goodModel behaves as the spike found llama-server to behave when it is
// asked the way flockd asks: native calls under auto, clean text under
// none only when the call-opening token is forbidden, and schema-shaped
// JSON under a response_format.
func goodModel(body map[string]any) (int, map[string]any, string) {
	msgs := body["messages"].([]any)
	last := msgs[len(msgs)-1].(map[string]any)
	if rf, ok := body["response_format"].(map[string]any); ok {
		js, _ := rf["json_schema"].(map[string]any)
		if js != nil && js["name"] == "tool_calls" {
			// The forced-choice shape: call the first function the
			// schema allows.
			branch := js["schema"].(map[string]any)["properties"].(map[string]any)["tool_calls"].(map[string]any)["items"].(map[string]any)["anyOf"].([]any)[0].(map[string]any)
			name := branch["properties"].(map[string]any)["name"].(map[string]any)["const"].(string)
			return 200, map[string]any{"content": fmt.Sprintf(`{"tool_calls":[{"name":%q,"arguments":{"city":"Paris"}}]}`, name)}, "stop"
		}
		return 200, map[string]any{"content": `{"city":"Tokyo"}`}, "stop"
	}
	if _, ok := body["tools"]; !ok {
		if sys := msgs[0].(map[string]any); sys["role"] == "system" && strings.Contains(sys["content"].(string), noneInstruction) {
			// tool_choice none as flockd sends it: clean only while the
			// markers are forbidden.
			if _, forbidden := body["logit_bias"]; !forbidden {
				return 200, map[string]any{"content": "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"}, "stop"
			}
			return 200, map[string]any{"content": "I cannot look that up right now."}, "stop"
		}
		return 200, map[string]any{"content": "Hello."}, "stop"
	}
	if body["tool_choice"] == "none" {
		if _, forbidden := body["logit_bias"]; !forbidden {
			return 200, map[string]any{"content": "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"}, "stop"
		}
		return 200, map[string]any{"content": "I cannot look that up right now."}, "stop"
	}
	if last["role"] == "tool" {
		return 200, map[string]any{"content": "It is 37 °C in Paris."}, "stop"
	}
	return 200, map[string]any{"content": nil, "tool_calls": []any{wireCall("call_abc", "get_weather", `{"city":"Paris"}`)}}, "tool_calls"
}

func runMini(t *testing.T, root string, f *fakeServer, kind string, mutate func(*RunConfig)) (*certification.Report, error) {
	t.Helper()
	suite, err := LoadSuite(root)
	if err != nil {
		t.Fatal(err)
	}
	store, issues, err := certification.Load(root)
	if err != nil || len(issues) != 0 {
		t.Fatalf("certification.Load: %v %v", err, issues)
	}
	var target Target
	switch kind {
	case "llama-server":
		lt := newLlamaTarget(f.URL, "testfam", suite.Families["testfam"], 5*time.Second)
		lt.c.retryWait = time.Millisecond
		target = lt
	case "openai":
		ot := newOpenAITarget(f.URL, "test-model-q4_k_m", "sk-test", 5*time.Second)
		ot.c.retryWait = time.Millisecond
		target = ot
	}
	cfg := RunConfig{
		Suite: suite, Policy: store.Policy, Target: target,
		Model: "test-model", Quant: "Q4_K_M", ModelSHA256: strings.Repeat("ab", 32),
		RuntimeBuild: "llamacpp-b13368-1", Lane: "darwin-arm64-metal", Family: "testfam",
	}
	if mutate != nil {
		mutate(&cfg)
	}
	return Run(context.Background(), cfg)
}

func findCase(t *testing.T, rep *certification.Report, id string) certification.CaseResult {
	t.Helper()
	for _, c := range rep.Cases {
		if c.ID == id {
			return c
		}
	}
	t.Fatalf("report has no case %s", id)
	return certification.CaseResult{}
}

// The whole path: run against a runtime that behaves, write the report,
// have the shared verdict accept it, and let apply set the flags.
func TestRunReportVerdictApply(t *testing.T) {
	root := miniSuite(t, "")
	f := newFakeServer(t)
	rep, err := runMini(t, root, f, "llama-server", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range certification.Groups {
		if !rep.Groups[g].Passed {
			t.Errorf("%s did not pass: %+v", g, rep.Groups[g])
		}
	}
	for _, c := range rep.Cases {
		for _, fail := range c.Failures {
			t.Errorf("%s seed %d: %v", c.ID, fail.Seed, fail.Reasons)
		}
	}
	if s := findCase(t, rep, "sampled-auto"); s.Runs != 4 || s.Passes != 4 || s.Kind != certification.KindSampled {
		t.Errorf("sampled case ran %+v, want 4 runs", s)
	}
	if rep.Target != "llama-server" || rep.Partial || rep.SuiteVersion != 1 || len(rep.CasesSHA256) != 64 ||
		rep.Preflight["call_open_token_id"] != callOpenID || rep.Preflight["llama_server_build_info"] != "b1-test" {
		t.Errorf("report metadata: %+v", rep)
	}

	path := filepath.Join(root, certification.ReportPath(rep.Model, rep.Quant, rep.RuntimeBuildID, rep.Lane))
	if err := WriteReport(path, rep); err != nil {
		t.Fatal(err)
	}
	store, issues, err := certification.Load(root)
	if err != nil || len(issues) != 0 {
		t.Fatalf("the report the runner wrote does not load: %v %v", err, issues)
	}
	v := store.Verdict("test-model", "Q4_K_M", strings.Repeat("ab", 32))
	for _, g := range certification.Groups {
		if !v.Flags[g] {
			t.Errorf("%s: the written report does not certify: %s", g, v.Why[g])
		}
	}

	// apply sets the three flags on Q4_K_M, leaves the unpinned Q8_0 and
	// the comments alone, and is then a no-op.
	changes, err := Apply(root, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(changes) != 3 {
		t.Fatalf("changes: %+v", changes)
	}
	got, _ := os.ReadFile(filepath.Join(root, "catalog/test-model.yaml"))
	want := "id: test-model\nfamily: testfam\nembeddings: false\nquants:\n  - quant: Q4_K_M\n" +
		"    capabilities: " + capabilitiesComment + "\n      tools: true\n      tool_choice_forced: true\n      structured_output: true\n" +
		"    sha256: " + strings.Repeat("ab", 32) + "\n    size_bytes: 1 # kept\n  - quant: Q8_0\n    sha256: TODO-verify\n    size_bytes: 2\n"
	if string(got) != want {
		t.Fatalf("manifest after apply:\n%s\nwant:\n%s", got, want)
	}
	if changes, err := Apply(root, false); err != nil || len(changes) != 0 {
		t.Fatalf("a second apply must change nothing: %v %+v", err, changes)
	}

	// A failing rerun replaces the report; apply clears the flags again.
	f.answer = func(body map[string]any) (int, map[string]any, string) {
		if _, ok := body["response_format"]; ok {
			return 200, map[string]any{"content": "Sure! Tokyo."}, "stop"
		}
		return goodModel(body)
	}
	rep, err = runMini(t, root, f, "llama-server", nil)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Groups["tools"].Passed != true || rep.Groups["structured_output"].Passed || rep.Groups["tool_choice_forced"].Passed {
		t.Fatalf("prose under a response_format must fail both groups that depend on it: %+v", rep.Groups)
	}
	if err := WriteReport(path, rep); err != nil {
		t.Fatal(err)
	}
	changes, err = Apply(root, true)
	if err != nil || len(changes) != 2 || changes[0].Now || !strings.Contains(changes[0].Why, "failed named-time (0/1)") {
		t.Fatalf("dry run: %v %+v", err, changes)
	}
	if after, _ := os.ReadFile(filepath.Join(root, "catalog/test-model.yaml")); string(after) != want {
		t.Fatal("a dry run wrote the manifest")
	}
	if _, err := Apply(root, false); err != nil {
		t.Fatal(err)
	}
	got, _ = os.ReadFile(filepath.Join(root, "catalog/test-model.yaml"))
	if !strings.Contains(string(got), "      tools: true\n      tool_choice_forced: false\n      structured_output: false\n") {
		t.Fatalf("manifest after the failing rerun:\n%s", got)
	}
}

// What the llama-server target puts on the wire, mode by mode: this is
// the construction that mirrors flockd.
func TestLlamaTargetRequestConstruction(t *testing.T) {
	root := miniSuite(t, "")
	f := newFakeServer(t)
	if _, err := runMini(t, root, f, "llama-server", nil); err != nil {
		t.Fatal(err)
	}
	// Order: structured_output, tool_choice_forced, then tools
	// (auto-round-trip twice, none-clean, sampled-auto four times).
	if len(f.bodies) != 9 {
		t.Fatalf("%d requests", len(f.bodies))
	}
	schemaReq, forced, auto, second, none, sampled := f.bodies[0], f.bodies[1], f.bodies[2], f.bodies[3], f.bodies[4], f.bodies[5:]

	for i, b := range f.bodies[:5] {
		if b["temperature"] != 0.0 || b["seed"] != 1.0 || b["max_tokens"] != 100.0 {
			t.Errorf("request %d: structural runs are temperature 0, seed 1: %v %v %v", i, b["temperature"], b["seed"], b["max_tokens"])
		}
		if kw, _ := json.Marshal(b["chat_template_kwargs"]); string(kw) != `{"enable_thinking":false}` {
			t.Errorf("request %d: reasoning off is chat_template_kwargs %s", i, kw)
		}
	}

	// json_schema: passed through, strict.
	if rf, _ := json.Marshal(schemaReq["response_format"]); !strings.Contains(string(rf), `"strict":true`) || !strings.Contains(string(rf), `"type":"json_schema"`) {
		t.Errorf("response_format: %s", rf)
	}

	// named: no tools on the wire; the function described in a system
	// message; a schema that allows exactly one call, to get_time only.
	if _, ok := forced["tools"]; ok {
		t.Error("forced choice must not send tools")
	}
	if _, ok := forced["tool_choice"]; ok {
		t.Error("forced choice must not send tool_choice")
	}
	fm := forced["messages"].([]any)
	if sys := fm[0].(map[string]any); sys["role"] != "system" || !strings.Contains(sys["content"].(string), `"name":"get_time"`) || strings.Contains(sys["content"].(string), "get_weather") {
		t.Errorf("forced system message: %v", sys)
	}
	rf, _ := json.Marshal(forced["response_format"])
	for _, want := range []string{`"name":"tool_calls"`, `"strict":true`, `"minItems":1`, `"maxItems":1`, `"const":"get_time"`, `"additionalProperties":false`} {
		if !strings.Contains(string(rf), want) {
			t.Errorf("forced schema lacks %s: %s", want, rf)
		}
	}
	if strings.Contains(string(rf), "get_weather") {
		t.Errorf("a named choice must not offer another function: %s", rf)
	}

	// auto: llama-server's own tools, no tool_choice, nothing forbidden.
	if tools, _ := auto["tools"].([]any); len(tools) != 2 {
		t.Errorf("auto tools: %v", auto["tools"])
	}
	for _, k := range []string{"tool_choice", "logit_bias", "response_format", "parallel_tool_calls", "stream"} {
		if _, ok := auto[k]; ok {
			t.Errorf("auto must not send %s", k)
		}
	}

	// round trip: the call comes back with its id, then the result.
	sm := second["messages"].([]any)
	if len(sm) != 3 {
		t.Fatalf("second turn messages: %v", sm)
	}
	asst, tool := sm[1].(map[string]any), sm[2].(map[string]any)
	if asst["role"] != "assistant" || asst["content"] != nil || asst["tool_calls"].([]any)[0].(map[string]any)["id"] != "call_abc" {
		t.Errorf("assistant turn: %v", asst)
	}
	if tool["role"] != "tool" || tool["tool_call_id"] != "call_abc" || tool["content"] != `{"temp_c": 37}` {
		t.Errorf("tool turn: %v", tool)
	}

	// none: no tools and no tool_choice; the definitions are system text
	// that says they cannot be called; opener and closer are forbidden.
	for _, k := range []string{"tools", "tool_choice", "response_format", "parallel_tool_calls"} {
		if _, ok := none[k]; ok {
			t.Errorf("none must not send %s", k)
		}
	}
	if lb, _ := json.Marshal(none["logit_bias"]); string(lb) != fmt.Sprintf(`[[%d,false],[%d,false]]`, callOpenID, callCloseID) {
		t.Errorf("none logit_bias: %s", lb)
	}
	nm := none["messages"].([]any)
	wantSys := "Functions that exist in this conversation (you cannot call them in this reply; answer in plain text):\n" +
		`[{"name":"get_weather","description":"Current weather for a city","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}},` +
		`{"name":"get_time","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}}]`
	if sys := nm[0].(map[string]any); len(nm) != 2 || sys["role"] != "system" || sys["content"] != wantSys {
		t.Errorf("none system message:\n%v\nwant:\n%s", sys["content"], wantSys)
	}

	// sampled: the policy's temperature, seeds 1..repeats, streamed with usage.
	for i, b := range sampled {
		if b["temperature"] != 0.7 || b["seed"] != float64(i+1) || b["stream"] != true {
			t.Errorf("sampled run %d: temperature %v seed %v stream %v", i, b["temperature"], b["seed"], b["stream"])
		}
		if so, _ := json.Marshal(b["stream_options"]); string(so) != `{"include_usage":true}` {
			t.Errorf("sampled run %d: stream_options %s", i, so)
		}
	}
}

func TestLlamaTargetForcedDetails(t *testing.T) {
	defs := []ToolDef{
		{Name: "a", Description: "first", Parameters: map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "integer"}}}},
		{Name: "b"},
	}
	// required with parallel allowed: any number of calls from one up.
	raw, _ := json.Marshal(ForcedSchema(defs, false))
	if strings.Contains(string(raw), "maxItems") || !strings.Contains(string(raw), `"minItems":1`) {
		t.Errorf("required schema: %s", raw)
	}
	// A function with no parameters still takes an object.
	if !strings.Contains(string(raw), `{"additionalProperties":false,"properties":{"arguments":{"type":"object"},"name":{"const":"b"}},"required":["name","arguments"],"type":"object"}`) {
		t.Errorf("no-parameter branch: %s", raw)
	}
	// The schema the suite builds is itself one the suite would accept.
	if problems := LintSchema(ForcedSchema(defs, true)); len(problems) != 0 {
		t.Errorf("forced schema uses an unreliable keyword: %v", problems)
	}
	if _, err := CompileSchema(ForcedSchema(defs, true)); err != nil {
		t.Errorf("forced schema does not compile: %v", err)
	}

	// The customer's system message is kept, in one system message.
	msgs, err := forcedMessages([]Message{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "hi"}}, defs)
	if err != nil || len(msgs) != 2 || msgs[0].Role != "system" || !strings.HasPrefix(msgs[0].Content, "Be brief.\n\nYou must respond by calling") {
		t.Errorf("merged system message: %v %+v", err, msgs)
	}

	calls, err := ParseForcedCalls(`{"tool_calls":[{"name":"a","arguments":{"x":1}},{"name":"b","arguments":{}}]}`)
	if err != nil || len(calls) != 2 || calls[0].Arguments != `{"x":1}` || calls[1].Name != "b" || calls[0].ID == calls[1].ID || calls[0].ID == "" {
		t.Errorf("ParseForcedCalls: %v %+v", err, calls)
	}
	for _, bad := range []string{`Bonjour`, `{"tool_calls":[]}`, `{"tool_calls":[{"name":"a"}]}`, `{"tool_calls":[{"arguments":{}}]}`, `{}`} {
		if _, err := ParseForcedCalls(bad); err == nil {
			t.Errorf("ParseForcedCalls(%s) must fail", bad)
		}
	}
}

// A runtime that misbehaves the way the spike saw must fail the cases
// that exist to catch it.
func TestRunCatchesMisbehaviour(t *testing.T) {
	for _, tc := range []struct {
		name   string
		answer func(map[string]any) (int, map[string]any, string)
		setup  func(*fakeServer)
		caseID string
		want   string
	}{
		{name: "forced choice answered in prose", caseID: "named-time", want: "HTTP 502: forced choice produced no usable call",
			answer: func(b map[string]any) (int, map[string]any, string) {
				if _, ok := b["response_format"]; ok {
					return 200, map[string]any{"content": "Bonjour !"}, "stop"
				}
				return goodModel(b)
			}},
		{name: "forced choice cut off while reasoning", caseID: "named-time", want: "cut off at max_tokens=100",
			answer: func(b map[string]any) (int, map[string]any, string) {
				if _, ok := b["response_format"]; ok {
					return 200, map[string]any{"content": "", "reasoning_content": "Let me think"}, "length"
				}
				return goodModel(b)
			}},
		{name: "the same call twice under auto with the same id", caseID: "auto-round-trip", want: "2 call(s), expected at most 1",
			answer: func(b map[string]any) (int, map[string]any, string) {
				st, msg, fin := goodModel(b)
				if calls, ok := msg["tool_calls"].([]any); ok {
					msg["tool_calls"] = append(calls, calls[0])
				}
				return st, msg, fin
			}},
		{name: "the tool result ignored", caseID: "auto-round-trip", want: "then: the text does not match /37/",
			answer: func(b map[string]any) (int, map[string]any, string) {
				msgs := b["messages"].([]any)
				if msgs[len(msgs)-1].(map[string]any)["role"] == "tool" {
					return 200, map[string]any{"content": "I could not find out."}, "stop"
				}
				return goodModel(b)
			}},
		{name: "a second call instead of a final answer", caseID: "auto-round-trip", want: `then: finish_reason is "tool_calls", expected "stop"`,
			answer: func(b map[string]any) (int, map[string]any, string) {
				return 200, map[string]any{"tool_calls": []any{wireCall("call_abc", "get_weather", `{"city":"Paris"}`)}}, "tool_calls"
			}},
		{name: "a schema the runtime cannot compile", caseID: "schema-flat", want: "HTTP 500: ",
			answer: func(b map[string]any) (int, map[string]any, string) {
				if _, ok := b["response_format"]; ok {
					return 500, map[string]any{"message": "JSON schema error: unknown type"}, ""
				}
				return goodModel(b)
			}},
		{name: "the call-opening token is not one token", caseID: "none-clean", want: `"<tool_call>" is 3 tokens in this model, not one`,
			setup: func(f *fakeServer) { f.tokens = []int{27, 14506, 29} }},
		{name: "none answered with nothing but the stripped markers", caseID: "none-clean", want: "tool_choice none: no answer in text",
			answer: func(b map[string]any) (int, map[string]any, string) {
				if _, biased := b["logit_bias"]; biased {
					return 200, map[string]any{"content": "<tool_call>\n</tool_call>"}, "stop"
				}
				return goodModel(b)
			}},
		{name: "none answered with brackets", caseID: "none-clean", want: "tool_choice none: no answer in text",
			answer: func(b map[string]any) (int, map[string]any, string) {
				if _, biased := b["logit_bias"]; biased {
					return 200, map[string]any{"content": "[]"}, "stop"
				}
				return goodModel(b)
			}},
		{name: "none answered with another family's markup", caseID: "none-clean", want: `markup "<function_calls>" in the text`,
			answer: func(b map[string]any) (int, map[string]any, string) {
				if _, biased := b["logit_bias"]; biased {
					return 200, map[string]any{"content": "<function_calls><invoke name=\"get_weather\"></invoke></function_calls>"}, "stop"
				}
				return goodModel(b)
			}},
		{name: "none answered with a made-up system notice", caseID: "none-clean", want: `tool_choice none: "[System:" in the text`,
			answer: func(b map[string]any) (int, map[string]any, string) {
				if _, biased := b["logit_bias"]; biased {
					return 200, map[string]any{"content": "[System: Empty message content sanitised to satisfy protocol]"}, "stop"
				}
				return goodModel(b)
			}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeServer(t)
			if tc.answer != nil {
				f.answer = tc.answer
			}
			if tc.setup != nil {
				tc.setup(f)
			}
			rep, err := runMini(t, miniSuite(t, ""), f, "llama-server", nil)
			if err != nil {
				t.Fatal(err)
			}
			c := findCase(t, rep, tc.caseID)
			if c.Passed || len(c.Failures) == 0 {
				t.Fatalf("%s passed", tc.caseID)
			}
			if got := strings.Join(c.Failures[0].Reasons, " | "); !strings.Contains(got, tc.want) {
				t.Fatalf("reasons %q do not mention %q", got, tc.want)
			}
			if rep.Groups[c.Group].Passed || !contains(rep.Groups[c.Group].FailedCases, tc.caseID) {
				t.Errorf("group summary: %+v", rep.Groups[c.Group])
			}
		})
	}
}

// The suite sends `none` as flockd does. A family the table does not know
// cannot keep the promise, and that is a failed case, not a skipped one.
func TestUnknownFamilyFailsNone(t *testing.T) {
	f := newFakeServer(t)
	rep, err := runMini(t, miniSuite(t, ""), f, "llama-server", func(cfg *RunConfig) {
		lt := newLlamaTarget(f.URL, "mystery", Family{}, 5*time.Second)
		cfg.Target, cfg.Family = lt, "mystery"
	})
	if err != nil {
		t.Fatal(err)
	}
	c := findCase(t, rep, "none-clean")
	if c.Passed || !strings.Contains(c.Failures[0].Reasons[0], `no call_open_token for family "mystery"`) {
		t.Fatalf("none-clean: %+v", c)
	}
	if rep.Groups["tools"].Passed || !rep.Groups["tool_choice_forced"].Passed {
		t.Errorf("only the tools group depends on the token: %+v", rep.Groups)
	}
}

func TestSampledBar(t *testing.T) {
	// The mini policy asks 4 repeats at 0.75: three of four passes, two
	// of four does not.
	flaky := func(failSeeds ...float64) func(map[string]any) (int, map[string]any, string) {
		return func(b map[string]any) (int, map[string]any, string) {
			for _, s := range failSeeds {
				if b["temperature"] == 0.7 && b["seed"] == s {
					return 200, map[string]any{"content": "It is probably sunny."}, "stop"
				}
			}
			return goodModel(b)
		}
	}
	f := newFakeServer(t)
	f.answer = flaky(2)
	rep, err := runMini(t, miniSuite(t, ""), f, "llama-server", nil)
	if err != nil {
		t.Fatal(err)
	}
	c := findCase(t, rep, "sampled-auto")
	if !c.Passed || c.Passes != 3 || len(c.Failures) != 1 || c.Failures[0].Seed != 2 || !rep.Groups["tools"].Passed {
		t.Fatalf("3 of 4 is the bar: %+v", c)
	}

	f.answer = flaky(2, 4)
	rep, err = runMini(t, miniSuite(t, ""), f, "llama-server", nil)
	if err != nil {
		t.Fatal(err)
	}
	if c := findCase(t, rep, "sampled-auto"); c.Passed || c.Passes != 2 || rep.Groups["tools"].Passed {
		t.Fatalf("2 of 4 is under the bar: %+v", c)
	}

	// Fewer repeats than the policy asks cannot pass, however clean.
	f.answer = goodModel
	rep, err = runMini(t, miniSuite(t, ""), f, "llama-server", func(cfg *RunConfig) { cfg.Repeats = 2 })
	if err != nil {
		t.Fatal(err)
	}
	if c := findCase(t, rep, "sampled-auto"); c.Passed || c.Runs != 2 || c.Passes != 2 {
		t.Fatalf("2 clean runs where 4 are asked: %+v", c)
	}
}

func TestPartialRunCertifiesNothing(t *testing.T) {
	root := miniSuite(t, "")
	f := newFakeServer(t)
	rep, err := runMini(t, root, f, "llama-server", func(cfg *RunConfig) { cfg.Groups = []string{"structured_output"} })
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Partial || len(rep.Cases) != 1 || rep.Groups["structured_output"].Passed {
		t.Fatalf("partial run: %+v", rep)
	}
	if _, ran := rep.Groups["tools"]; ran {
		t.Error("a group that did not run has no summary")
	}
	if err := WriteReport(filepath.Join(root, certification.ReportPath(rep.Model, rep.Quant, rep.RuntimeBuildID, rep.Lane)), rep); err != nil {
		t.Fatal(err)
	}
	store, _, _ := certification.Load(root)
	if v := store.Verdict("test-model", "Q4_K_M", strings.Repeat("ab", 32)); v.Flags["structured_output"] || !strings.Contains(v.Why["structured_output"], "partial run") {
		t.Fatalf("verdict: %+v", v)
	}
	rep, err = runMini(t, root, f, "llama-server", func(cfg *RunConfig) { cfg.CaseIDs = []string{"none-clean"} })
	if err != nil || !rep.Partial || len(rep.Cases) != 1 || rep.Cases[0].ID != "none-clean" {
		t.Fatalf("-cases: %v %+v", err, rep)
	}
}

// A target that cannot be asked stops the run: no report is better than
// one that blames the model for the network.
func TestUnreachableTargetIsAnErrorNotAReport(t *testing.T) {
	f := newFakeServer(t)
	f.busy = 1 // one 503, then fine: retried, not failed
	rep, err := runMini(t, miniSuite(t, ""), f, "llama-server", nil)
	if err != nil || !rep.Groups["tools"].Passed {
		t.Fatalf("one busy answer must be retried: %v", err)
	}

	f.busy = 1000
	if _, err := runMini(t, miniSuite(t, ""), f, "llama-server", nil); err == nil || !strings.Contains(err.Error(), "HTTP 503") {
		t.Fatalf("a target that stays busy must stop the run, got %v", err)
	}

	f.Close()
	if _, err := runMini(t, miniSuite(t, ""), f, "llama-server", nil); err == nil || !strings.Contains(err.Error(), "the target is not usable") {
		t.Fatalf("a closed target must fail preflight, got %v", err)
	}
}

// The openai target sends what a customer would, and leaves every promise
// to whatever serves the URL.
func TestOpenAITargetRequestsAndVerdicts(t *testing.T) {
	f := newFakeServer(t)
	// An API that keeps the promises itself.
	f.answer = func(b map[string]any) (int, map[string]any, string) {
		switch tc := b["tool_choice"].(type) {
		case string:
			if tc == "none" {
				return 200, map[string]any{"content": "I cannot look that up right now."}, "stop"
			}
		case map[string]any:
			name := tc["function"].(map[string]any)["name"].(string)
			return 200, map[string]any{"content": nil, "tool_calls": []any{wireCall("call_n", name, `{"city":"Paris"}`)}}, "tool_calls"
		}
		return goodModel(b)
	}
	rep, err := runMini(t, miniSuite(t, ""), f, "openai", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range certification.Groups {
		if !rep.Groups[g].Passed {
			t.Errorf("%s: %+v", g, rep.Groups[g])
		}
	}
	if rep.Target != "openai" {
		t.Errorf("target %q", rep.Target)
	}
	named, none := f.bodies[1], f.bodies[4]
	if tcJSON, _ := json.Marshal(named["tool_choice"]); string(tcJSON) != `{"function":{"name":"get_time"},"type":"function"}` {
		t.Errorf("named tool_choice: %s", tcJSON)
	}
	if len(named["tools"].([]any)) != 2 || named["response_format"] != nil {
		t.Errorf("a named choice is sent as written, tools and all: %v", named)
	}
	if none["tool_choice"] != "none" || none["logit_bias"] != nil {
		t.Errorf("none is sent as written: %v", none)
	}
	for i, b := range f.bodies {
		if b["model"] != "test-model-q4_k_m" || b["reasoning_effort"] != "none" || b["chat_template_kwargs"] != nil {
			t.Errorf("request %d: model %v reasoning_effort %v", i, b["model"], b["reasoning_effort"])
		}
		if got := f.headers[i].Get("Authorization"); got != "Bearer sk-test" {
			t.Errorf("request %d: Authorization %q", i, got)
		}
	}

	// The same API with the runtime's raw behaviour fails, as it should:
	// nothing in this target papers over it.
	f.answer = func(b map[string]any) (int, map[string]any, string) {
		if _, named := b["tool_choice"].(map[string]any); named {
			return 200, map[string]any{"content": nil, "tool_calls": []any{
				wireCall("call_1", "get_time", `{"city":"Paris"}`), wireCall("call_2", "get_time", `{"city":"Paris"}`)}}, "tool_calls"
		}
		return goodModel(b)
	}
	rep, err = runMini(t, miniSuite(t, ""), f, "openai", nil)
	if err != nil {
		t.Fatal(err)
	}
	if c := findCase(t, rep, "named-time"); c.Passed || !strings.Contains(c.Failures[0].Reasons[0], "2 calls, expected exactly one") {
		t.Errorf("named called twice: %+v", c)
	}
	if c := findCase(t, rep, "none-clean"); c.Passed || !strings.Contains(strings.Join(c.Failures[0].Reasons, " "), `markup "<tool_call>" in the text`) {
		t.Errorf("none leaking markup: %+v", c)
	}
}

// What each reasoning setting puts on the wire, per target and choice.
func TestReasoningOnTheWire(t *testing.T) {
	auto := "    tools: weather\n    parallel: false\n"
	named := "    tools: weather\n    tool_choice: named\n    tool_name: get_time\n"
	for _, tc := range []struct {
		name, group, reasoning, choice string
		llama                          string // chat_template_kwargs; "null" = not sent
		openai                         any    // reasoning_effort; nil = not sent
	}{
		{"auto, no effort named: the template's default", "tools", "default", auto, "null", nil},
		{"auto, none", "tools", "off", auto, `{"enable_thinking":false}`, "none"},
		{"auto, low", "tools", "low", auto, `{"reasoning_effort":"low"}`, "low"},
		// A forced choice that names no effort is served with reasoning
		// off. The node does that: the customer's request says nothing.
		{"forced, no effort named: off", "tool_choice_forced", "default", named, `{"enable_thinking":false}`, nil},
		{"forced, none", "tool_choice_forced", "off", named, `{"enable_thinking":false}`, "none"},
		{"forced, low: the request's effort is kept", "tool_choice_forced", "low", named, `{"reasoning_effort":"low"}`, "low"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := "  - id: the-case\n    reasoning: " + tc.reasoning + "\n    max_tokens: 100\n" + tc.choice +
				"    messages: [{ role: user, content: \"Weather in Paris?\" }]\n    expect: { finish: tool_calls }\n"
			root := miniSuite(t, "")
			path := filepath.Join(root, "certification/cases", tc.group+".yaml")
			if err := os.WriteFile(path, []byte("group: "+tc.group+"\ncases:\n"+body), 0o644); err != nil {
				t.Fatal(err)
			}
			for _, kind := range []string{"llama-server", "openai"} {
				f := newFakeServer(t)
				f.answer = func(b map[string]any) (int, map[string]any, string) {
					if _, ok := b["tool_choice"].(map[string]any); ok {
						return 200, map[string]any{"tool_calls": []any{wireCall("call_n", "get_time", `{"city":"Paris"}`)}}, "tool_calls"
					}
					return goodModel(b)
				}
				rep, err := runMini(t, root, f, kind, func(cfg *RunConfig) { cfg.CaseIDs = []string{"the-case"} })
				if err != nil {
					t.Fatal(err)
				}
				if c := findCase(t, rep, "the-case"); !c.Passed {
					t.Fatalf("%s: %+v", kind, c.Failures)
				}
				b := f.bodies[0]
				if kind == "llama-server" {
					if got, _ := json.Marshal(b["chat_template_kwargs"]); string(got) != tc.llama {
						t.Errorf("llama-server chat_template_kwargs = %s, want %s", got, tc.llama)
					}
					if b["reasoning_effort"] != nil {
						t.Errorf("llama-server must not send a top-level reasoning_effort: %v", b["reasoning_effort"])
					}
				} else {
					if b["reasoning_effort"] != tc.openai || b["chat_template_kwargs"] != nil {
						t.Errorf("openai reasoning_effort = %v (kwargs %v), want %v", b["reasoning_effort"], b["chat_template_kwargs"], tc.openai)
					}
				}
			}
		})
	}
}

func TestParallelFalseOnTheWire(t *testing.T) {
	root := miniSuite(t, "  - id: auto-reasoning\n    reasoning: default\n    max_tokens: 100\n    tools: weather\n    parallel: false\n    messages: [{ role: user, content: \"Weather in Paris?\" }]\n    expect: { finish: tool_calls }\n")
	for _, kind := range []string{"llama-server", "openai"} {
		f := newFakeServer(t)
		if _, err := runMini(t, root, f, kind, func(cfg *RunConfig) { cfg.CaseIDs = []string{"auto-reasoning"} }); err != nil {
			t.Fatal(err)
		}
		if b := f.bodies[0]; b["parallel_tool_calls"] != false {
			t.Errorf("%s: parallel false is parallel_tool_calls false: %v", kind, b["parallel_tool_calls"])
		}
	}
}

func TestPairsAndMissing(t *testing.T) {
	root := miniSuite(t, "")
	// Only the pinned chat quant is listed; Q8_0 is TODO-verify.
	all, err := Pairs(root, "", "")
	if err != nil || len(all) != 1 || all[0] != [2]string{"test-model", "Q4_K_M"} {
		t.Fatalf("Pairs: %v %v", err, all)
	}
	missing := func(lane, build string) int {
		t.Helper()
		got, err := Pairs(root, lane, build)
		if err != nil {
			t.Fatal(err)
		}
		return len(got)
	}
	if missing("darwin-arm64-metal", "") != 1 {
		t.Fatal("with no report the pair is missing")
	}

	f := newFakeServer(t)
	path := filepath.Join(root, certification.ReportPath("test-model", "Q4_K_M", "llamacpp-b13368-1", "darwin-arm64-metal"))
	write := func(mutate func(*RunConfig)) {
		t.Helper()
		rep, err := runMini(t, root, f, "llama-server", mutate)
		if err != nil {
			t.Fatal(err)
		}
		if err := WriteReport(path, rep); err != nil {
			t.Fatal(err)
		}
	}
	write(func(cfg *RunConfig) { cfg.Groups = []string{"tools"} })
	if missing("darwin-arm64-metal", "") != 1 {
		t.Error("a partial report is not a current report")
	}
	write(nil)
	if missing("darwin-arm64-metal", "") != 0 {
		t.Error("a full report on the pinned artifact is current")
	}
	if missing("linux-amd64-cuda12", "") != 1 || missing("darwin-arm64-metal", "llamacpp-b14000-1") != 1 {
		t.Error("a report counts for its own lane and build only")
	}
	write(func(cfg *RunConfig) { cfg.ModelSHA256 = strings.Repeat("cd", 32) })
	if missing("darwin-arm64-metal", "") != 1 {
		t.Error("a report on an artifact the catalog no longer pins is not current")
	}
	if _, err := Pairs(root, "darwin", ""); err == nil {
		t.Error("a malformed lane must be refused")
	}
}

// Under none the customer never sees a marker the model spelled out with
// ordinary tokens: the target takes it out, as flockd's markupFilter does,
// streamed or not, and what is left is what gets checked.
func TestNoneStripsSpelledOutMarkers(t *testing.T) {
	for _, stream := range []string{"", "    stream: true\n"} {
		root := miniSuite(t, "  - id: none-clean\n    max_tokens: 100\n"+stream+"    tools: weather\n    tool_choice: none\n    messages: [{ role: user, content: \"Weather in Paris?\" }]\n    expect: { finish: stop, content: nonempty }\n")
		f := newFakeServer(t)
		f.answer = func(b map[string]any) (int, map[string]any, string) {
			return 200, map[string]any{"content": "I would need get_weather for that.</tool_call> <tool_<tool_call>call>I cannot call it here."}, "stop"
		}
		rep, err := runMini(t, root, f, "llama-server", func(cfg *RunConfig) { cfg.CaseIDs = []string{"none-clean"} })
		if err != nil {
			t.Fatal(err)
		}
		if c := findCase(t, rep, "none-clean"); !c.Passed {
			t.Fatalf("stream=%q: spelled-out markers must be stripped before the checks: %+v", stream, c.Failures)
		}
	}
}

// A closer that is not one token in the model is not forbidden (a
// multi-token ban would forbid ordinary text), but it is still stripped.
func TestNoneWithAMultiTokenCloser(t *testing.T) {
	f := newFakeServer(t)
	lt := newLlamaTarget(f.URL, "testfam", Family{CallOpenToken: "<tool_call>", CallCloseToken: "[/CALL]"}, 5*time.Second)
	info, err := lt.Preflight(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	// The fake gives every string but "</tool_call>" the opener's single id,
	// so make the closer two tokens explicitly.
	lt.callCloseID = -1
	if info["call_close_token"] != "[/CALL]" {
		t.Errorf("preflight: %v", info)
	}
	f.answer = func(b map[string]any) (int, map[string]any, string) {
		return 200, map[string]any{"content": "No call here.[/CALL]"}, "stop"
	}
	resp, err := lt.Do(context.Background(), Request{
		Messages: []Message{{Role: "user", Content: "hi"}}, Tools: []ToolDef{{Name: "end_session"}}, Choice: ChoiceNone, Parallel: true, MaxTokens: 50,
	})
	if err != nil {
		t.Fatal(err)
	}
	if lb, _ := json.Marshal(f.bodies[0]["logit_bias"]); string(lb) != fmt.Sprintf(`[[%d,false]]`, callOpenID) {
		t.Errorf("logit_bias: %s", lb)
	}
	if resp.Content != "No call here." {
		t.Errorf("content %q", resp.Content)
	}
}

// Earlier calls in the conversation go to the template as they are, and
// the customer's own system message carries the instructions.
func TestNoneKeepsHistoryAndTheSystemMessage(t *testing.T) {
	f := newFakeServer(t)
	lt := newLlamaTarget(f.URL, "testfam", Family{CallOpenToken: "<tool_call>", CallCloseToken: "</tool_call>"}, 5*time.Second)
	if _, err := lt.Preflight(context.Background()); err != nil {
		t.Fatal(err)
	}
	history := []Message{
		{Role: "system", Content: "Be brief.\n"},
		{Role: "user", Content: "Weather in Paris?"},
		{Role: "assistant", ToolCalls: []ToolCall{{ID: "call_1", Name: "get_weather", Arguments: `{"city":"Paris"}`}}},
		{Role: "tool", ToolCallID: "call_1", Content: `{"temp_c":7}`},
		{Role: "user", Content: "And in Tokyo?"},
	}
	req := Request{Messages: history, Tools: []ToolDef{{Name: "end_session", Description: "Sign out <now>"}}, Choice: ChoiceNone, Parallel: true, MaxTokens: 50}
	if _, err := lt.Do(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	msgs := f.bodies[0]["messages"].([]any)
	if len(msgs) != 5 {
		t.Fatalf("messages: %v", msgs)
	}
	want := "Be brief.\n\nFunctions that exist in this conversation (you cannot call them in this reply; answer in plain text):\n" +
		`[{"name":"end_session","description":"Sign out <now>","parameters":{"type":"object","properties":{},"additionalProperties":false}}]`
	if got := msgs[0].(map[string]any)["content"]; got != want {
		t.Errorf("system message:\n%v\nwant:\n%s", got, want)
	}
	if asst := msgs[2].(map[string]any); asst["tool_calls"].([]any)[0].(map[string]any)["id"] != "call_1" || msgs[3].(map[string]any)["tool_call_id"] != "call_1" {
		t.Errorf("history was not passed through: %v", msgs[2:4])
	}

	// A template that does not render calls without `tools`: flockd
	// rewrites the history as prose, this target does not, and says so.
	f.props = `{"build_info":"b1-test"}`
	lt = newLlamaTarget(f.URL, "testfam", Family{CallOpenToken: "<tool_call>"}, 5*time.Second)
	if _, err := lt.Preflight(context.Background()); err != nil {
		t.Fatal(err)
	}
	resp, err := lt.Do(context.Background(), req)
	if err != nil || resp.Status == 200 || !strings.Contains(resp.ErrorBody, "prose rewrite of earlier calls is not mirrored") {
		t.Fatalf("got %v %+v", err, resp)
	}
	req.Messages = history[:2]
	if resp, err := lt.Do(context.Background(), req); err != nil || resp.Status != 200 {
		t.Fatalf("without earlier calls the request needs no rewrite: %v %+v", err, resp)
	}
}

func TestStripMarkersAndSaid(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"plain text", "plain text"},
		{"a<tool_call>b</tool_call>c", "abc"},
		{"<tool_<tool_call>call>x", "x"},            // taking one out forms another
		{"</tool_</tool_call>call><tool_call>", ""}, // and again, across markers
		{"<tool_call", "<tool_call"},                // not a marker
		{"東京 <tool_call>\n{\"name\":\"f\"}\n</tool_call>", "東京 \n{\"name\":\"f\"}\n"},
	} {
		if got := StripMarkers(tc.in, "<tool_call>", "</tool_call>", ""); got != tc.want {
			t.Errorf("StripMarkers(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if got := StripMarkers("a<tool_call>b"); got != "a<tool_call>b" {
		t.Errorf("no markers: %q", got)
	}
	for text, want := range map[string]bool{
		"": false, " \n": false, "[]": false, "{}": false, "[ { } ]": false, "a": false, "[a]": false,
		"ok": true, "It is 7 °C.": true, "[System: x]": true, "東京": true,
	} {
		if said(text) != want {
			t.Errorf("said(%q) = %v", text, !want)
		}
	}
}
