package certification

import (
	"strings"
	"testing"
)

const advisoryCases = "group: tool_choice_forced\ncases:\n  - id: f-structural\n  - id: f-reasoning\n"

func advisoryRoot(t *testing.T, policy string) string {
	t.Helper()
	root := scratch(t, policy)
	write(t, root+"/"+Dir+"/cases/tool_choice_forced.yaml", advisoryCases)
	return root
}

func withReasoningCase(passes int) Report {
	r := passing(macLane)
	r.Cases = append(r.Cases, CaseResult{ID: "f-reasoning", Group: GroupToolChoiceForced, Kind: KindStructural, Runs: 1, Passes: passes})
	return r
}

// A failed advisory case does not keep the flag; the same failure on a
// case the policy does not list still does.
func TestAdvisoryCaseDoesNotGate(t *testing.T) {
	for name, tc := range map[string]struct {
		policy string
		want   bool
	}{
		"advisory":     {testPolicy + "advisory_cases: [f-reasoning]\n", true},
		"not advisory": {testPolicy, false},
	} {
		t.Run(name, func(t *testing.T) {
			root := advisoryRoot(t, tc.policy)
			put(t, root, withReasoningCase(0))
			s, issues := load(t, root)
			if len(issues) > 0 {
				t.Fatalf("issues: %v", issues)
			}
			v := s.Verdict("m", "Q4_K_M", testSHA)
			if v.Flags[GroupToolChoiceForced] != tc.want {
				t.Errorf("tool_choice_forced=%v, want %v (%s)", v.Flags[GroupToolChoiceForced], tc.want, v.Why[GroupToolChoiceForced])
			}
		})
	}
}

// Advisory means "need not pass", not "need not run".
func TestAdvisoryCaseMustStillBeRun(t *testing.T) {
	root := advisoryRoot(t, testPolicy+"advisory_cases: [f-reasoning]\n")
	put(t, root, passing(macLane)) // has no f-reasoning result
	s, _ := load(t, root)
	v := s.Verdict("m", "Q4_K_M", testSHA)
	if v.Flags[GroupToolChoiceForced] || !strings.Contains(v.Why[GroupToolChoiceForced], "does not cover f-reasoning") {
		t.Errorf("forced=%v why=%q", v.Flags[GroupToolChoiceForced], v.Why[GroupToolChoiceForced])
	}
}

func TestAdvisoryListIsHeldToTheSuite(t *testing.T) {
	for name, tc := range map[string]struct{ list, want string }{
		"unknown id":  {"[nope]", `advisory case "nope" is not a case in the suite`},
		"twice":       {"[f-reasoning, f-reasoning]", "listed twice"},
		"whole group": {"[s-structural]", "every case in group structured_output is advisory"},
	} {
		t.Run(name, func(t *testing.T) {
			root := advisoryRoot(t, testPolicy+"advisory_cases: "+tc.list+"\n")
			_, issues := load(t, root)
			if !strings.Contains(strings.Join(issues, "\n"), tc.want) {
				t.Errorf("issues %v, want one containing %q", issues, tc.want)
			}
		})
	}
}
