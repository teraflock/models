package certification

import (
	"strings"
	"testing"
)

// A report that passes the forced-choice cases and fails a tools case
// earns neither flag: the control plane refuses a catalog with
// tool_choice_forced and no tools.
func TestForcedNeedsTools(t *testing.T) {
	root := scratch(t, testPolicy)
	r := passing(macLane)
	r.Cases[0].Passes = 0 // t-structural, group tools
	put(t, root, r)
	s, _ := load(t, root)
	v := s.Verdict("m", "Q4_K_M", testSHA)
	if v.Flags[GroupTools] || v.Flags[GroupToolChoiceForced] {
		t.Fatalf("tools=%v forced=%v, want both false", v.Flags[GroupTools], v.Flags[GroupToolChoiceForced])
	}
	if !v.Flags[GroupStructuredOutput] {
		t.Error("structured_output does not depend on tools and must stay certified")
	}
}

// A model whose cases all pass against the runtime earns nothing when a
// node would not offer it to the mesh: no opener to forbid, or a template
// that cannot render tool calls.
func TestFlagsNeedAModelANodeWouldOffer(t *testing.T) {
	for name, mutate := range map[string]func(*Report){
		"no opener":              func(r *Report) { delete(r.Preflight, "call_open_token_id") },
		"template cannot render": func(r *Report) { r.Preflight["template_renders_tool_calls"] = false },
	} {
		t.Run(name, func(t *testing.T) {
			root := scratch(t, testPolicy)
			r := passing(macLane)
			mutate(&r)
			put(t, root, r)
			s, _ := load(t, root)
			v := s.Verdict("m", "Q4_K_M", testSHA)
			for _, g := range Groups {
				if v.Flags[g] {
					t.Errorf("%s certified", g)
				}
				if g != GroupToolChoiceForced && !strings.Contains(v.Why[g], "a node would not offer") {
					t.Errorf("%s: reason %q", g, v.Why[g])
				}
			}
		})
	}
	// A report made through a flockd went through the node's own gate.
	root := scratch(t, testPolicy)
	r := passing(macLane)
	r.Target, r.Preflight = "openai", nil
	put(t, root, r)
	s, _ := load(t, root)
	if v := s.Verdict("m", "Q4_K_M", testSHA); !v.Flags[GroupStructuredOutput] {
		t.Errorf("an openai-target report must not need a preflight: %s", v.Why[GroupStructuredOutput])
	}
}
