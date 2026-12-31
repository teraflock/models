package certification

import "testing"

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
