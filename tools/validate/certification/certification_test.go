package certification

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	testSHA   = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	otherSHA  = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	testBuild = "llamacpp-b13368-1"
	macLane   = "darwin-arm64-metal"
)

const testPolicy = `suite_version: 3
runtime_build: llamacpp-b13368-1
required_lanes: [darwin-arm64-metal]
targets: [llama-server, openai]
sampled: { temperature: 0.7, repeats: 20, min_pass_rate: 0.95 }
`

// testCases is a three-group suite: tools has a structural and a sampled
// case, the other groups one structural case each.
var testCases = map[string]string{
	"tools.yaml":              "group: tools\ncases:\n  - id: t-structural\n  - id: t-sampled\n    kind: sampled\n",
	"tool_choice_forced.yaml": "group: tool_choice_forced\ncases:\n  - id: f-structural\n",
	"structured_output.yaml":  "group: structured_output\ncases:\n  - id: s-structural\n",
}

func write(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func scratch(t *testing.T, policy string) string {
	t.Helper()
	root := t.TempDir()
	write(t, filepath.Join(root, Dir, "policy.yaml"), policy)
	for name, body := range testCases {
		write(t, filepath.Join(root, Dir, "cases", name), body)
	}
	return root
}

// passing is a report in which every case of the test suite passes.
func passing(lane string) Report {
	return Report{
		SchemaVersion: ReportSchemaVersion, SuiteVersion: 3,
		Model: "m", Quant: "Q4_K_M", ModelSHA256: testSHA, RuntimeBuildID: testBuild, Lane: lane, Target: "llama-server",
		Preflight: map[string]any{"call_open_token_id": float64(7), "template_renders_tool_calls": true},
		Cases: []CaseResult{
			{ID: "t-structural", Group: GroupTools, Kind: KindStructural, Runs: 1, Passes: 1},
			{ID: "t-sampled", Group: GroupTools, Kind: KindSampled, Runs: 20, Passes: 19},
			{ID: "f-structural", Group: GroupToolChoiceForced, Kind: KindStructural, Runs: 1, Passes: 1},
			{ID: "s-structural", Group: GroupStructuredOutput, Kind: KindStructural, Runs: 1, Passes: 1},
		},
	}
}

func put(t *testing.T, root string, r Report) {
	t.Helper()
	raw, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	write(t, filepath.Join(root, ReportPath(r.Model, r.Quant, r.RuntimeBuildID, r.Lane)), string(raw))
}

func load(t *testing.T, root string) (*Store, []string) {
	t.Helper()
	s, issues, err := Load(root)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	return s, issues
}

func TestCasePassed(t *testing.T) {
	bar := Sampled{Temperature: 0.7, Repeats: 20, MinPassRate: 0.95}
	for _, tc := range []struct {
		name string
		c    CaseResult
		want bool
	}{
		{"structural pass", CaseResult{Kind: KindStructural, Runs: 1, Passes: 1}, true},
		{"structural fail", CaseResult{Kind: KindStructural, Runs: 1, Passes: 0}, false},
		{"never ran", CaseResult{Kind: KindStructural}, false},
		{"sampled 20/20", CaseResult{Kind: KindSampled, Runs: 20, Passes: 20}, true},
		{"sampled 19/20 is exactly the bar", CaseResult{Kind: KindSampled, Runs: 20, Passes: 19}, true},
		{"sampled 18/20", CaseResult{Kind: KindSampled, Runs: 20, Passes: 18}, false},
		{"sampled too few repeats", CaseResult{Kind: KindSampled, Runs: 10, Passes: 10}, false},
		{"sampled 38/40", CaseResult{Kind: KindSampled, Runs: 40, Passes: 38}, true},
		{"more passes than runs", CaseResult{Kind: KindStructural, Runs: 1, Passes: 2}, false},
	} {
		if got := CasePassed(tc.c, bar); got != tc.want {
			t.Errorf("%s: got %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestNoCertificationDirectoryCertifiesNothing(t *testing.T) {
	s, issues := load(t, t.TempDir())
	if s.Present || len(issues) != 0 {
		t.Fatalf("an absent directory is an empty store, got present=%v issues=%v", s.Present, issues)
	}
	v := s.Verdict("m", "Q4_K_M", testSHA)
	for _, g := range Groups {
		if v.Flags[g] || v.Why[g] == "" {
			t.Errorf("%s: want false with a reason, got %v %q", g, v.Flags[g], v.Why[g])
		}
	}
}

func TestPassingReportCertifiesEveryGroup(t *testing.T) {
	root := scratch(t, testPolicy)
	put(t, root, passing(macLane))
	s, issues := load(t, root)
	if len(issues) != 0 {
		t.Fatalf("issues: %v", issues)
	}
	v := s.Verdict("m", "Q4_K_M", testSHA)
	for _, g := range Groups {
		if !v.Flags[g] {
			t.Errorf("%s: not certified: %s", g, v.Why[g])
		}
	}
}

// Each mutation must leave the named group uncertified, for the reason
// given, and must not touch the groups it does not concern.
func TestWhatAReportDoesNotCertify(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*Report)
		sha    string
		group  string
		why    string
		others bool // the other groups stay certified
	}{
		{name: "another artifact", sha: otherSHA, group: GroupTools, why: "the catalog pins bbbbbbbbbbbb"},
		{name: "partial run", mutate: func(r *Report) { r.Partial = true }, group: GroupTools, why: "partial run"},
		{name: "older suite", mutate: func(r *Report) { r.SuiteVersion = 2 }, group: GroupTools, why: "suite version 2, the suite is at 3"},
		{name: "unaccepted target", mutate: func(r *Report) { r.Target = "by-hand" }, group: GroupTools, why: "not one the policy accepts"},
		{name: "structural failure", mutate: func(r *Report) { r.Cases[0].Passes = 0 }, group: GroupTools, why: "failed t-structural (0/1)", others: true},
		{name: "sampled below the bar", mutate: func(r *Report) { r.Cases[1].Passes = 18 }, group: GroupTools, why: "failed t-sampled (18/20)", others: true},
		{name: "sampled with too few repeats", mutate: func(r *Report) { r.Cases[1].Runs, r.Cases[1].Passes = 5, 5 }, group: GroupTools, why: "failed t-sampled (5/5)", others: true},
		{name: "case missing", mutate: func(r *Report) { r.Cases = r.Cases[:3] }, group: GroupStructuredOutput, why: "does not cover s-structural", others: true},
		{name: "case filed under another group", mutate: func(r *Report) { r.Cases[2].Group = GroupTools }, group: GroupToolChoiceForced, why: "f-structural (recorded as tools/structural)", others: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := scratch(t, testPolicy)
			r := passing(macLane)
			if tc.mutate != nil {
				tc.mutate(&r)
			}
			put(t, root, r)
			s, _ := load(t, root)
			sha := tc.sha
			if sha == "" {
				sha = testSHA
			}
			v := s.Verdict("m", "Q4_K_M", sha)
			if v.Flags[tc.group] {
				t.Fatalf("%s must not be certified", tc.group)
			}
			if !strings.Contains(v.Why[tc.group], tc.why) {
				t.Errorf("reason %q does not mention %q", v.Why[tc.group], tc.why)
			}
			for _, g := range Groups {
				want := tc.others
				// The forced flag needs the tools flag: when tools fails,
				// forced is cleared with it.
				if g == GroupToolChoiceForced && tc.group == GroupTools {
					want = false
				}
				if g != tc.group && v.Flags[g] != want {
					t.Errorf("%s: certified=%v, want %v (%s)", g, v.Flags[g], want, v.Why[g])
				}
			}
		})
	}
}

func TestReportForAnotherBuildOrQuantDoesNotCount(t *testing.T) {
	root := scratch(t, testPolicy)
	old := passing(macLane)
	old.RuntimeBuildID = "llamacpp-b12887-4"
	put(t, root, old)
	s, issues := load(t, root)
	if len(issues) != 0 {
		t.Fatalf("a report for an older build is history, not an issue: %v", issues)
	}
	v := s.Verdict("m", "Q4_K_M", testSHA)
	if v.Flags[GroupTools] || !strings.Contains(v.Why[GroupTools], "no report for runtime build llamacpp-b13368-1 on lane darwin-arm64-metal") {
		t.Fatalf("got %v %q", v.Flags[GroupTools], v.Why[GroupTools])
	}
	if v := s.Verdict("m", "Q8_0", testSHA); v.Flags[GroupTools] {
		t.Fatal("a Q4_K_M report must not certify Q8_0")
	}
}

func TestEveryRequiredLaneNeedsAReport(t *testing.T) {
	policy := strings.Replace(testPolicy, "[darwin-arm64-metal]", "[darwin-arm64-metal, linux-amd64-cpu-avx2]", 1)
	root := scratch(t, policy)
	put(t, root, passing(macLane))
	s, issues := load(t, root)
	if len(issues) != 0 {
		t.Fatalf("issues: %v", issues)
	}
	v := s.Verdict("m", "Q4_K_M", testSHA)
	if v.Flags[GroupTools] || !strings.Contains(v.Why[GroupTools], "lane linux-amd64-cpu-avx2") {
		t.Fatalf("one lane of two must not certify: %v %q", v.Flags[GroupTools], v.Why[GroupTools])
	}

	put(t, root, passing("linux-amd64-cpu-avx2"))
	s, issues = load(t, root)
	if len(issues) != 0 {
		t.Fatalf("issues: %v", issues)
	}
	if v := s.Verdict("m", "Q4_K_M", testSHA); !v.Flags[GroupTools] {
		t.Fatalf("both lanes passed: %s", v.Why[GroupTools])
	}

	// A failure on the second lane clears the flag though the first passed.
	bad := passing("linux-amd64-cpu-avx2")
	bad.Cases[0].Passes = 0
	put(t, root, bad)
	s, _ = load(t, root)
	if v := s.Verdict("m", "Q4_K_M", testSHA); v.Flags[GroupTools] || !v.Flags[GroupStructuredOutput] {
		t.Fatalf("tools must fail on the second lane only: %+v", v)
	}
}

func TestMalformedReportsAreIssuesAndCertifyNothing(t *testing.T) {
	root := scratch(t, testPolicy)
	// Filed under another model's directory.
	r := passing(macLane)
	raw, _ := json.Marshal(r)
	write(t, filepath.Join(root, ReportPath("other", "Q4_K_M", testBuild, macLane)), string(raw))
	// Not a report at all, and one with a field the format does not have.
	write(t, filepath.Join(root, Dir, "reports", "m", "q8_0", testBuild+"-"+macLane+".json"), "{")
	write(t, filepath.Join(root, Dir, "reports", "m", "q5_k_m", testBuild+"-"+macLane+".json"), `{"schema_version":1,"passed":true}`)

	s, issues := load(t, root)
	for _, want := range []string{
		"the report says it belongs at certification/reports/m/q4_k_m/llamacpp-b13368-1-darwin-arm64-metal.json",
		"q8_0/llamacpp-b13368-1-darwin-arm64-metal.json: ",
		`unknown field "passed"`,
	} {
		if !containsSub(issues, want) {
			t.Errorf("no issue mentions %q in %v", want, issues)
		}
	}
	if len(s.Reports) != 0 {
		t.Errorf("malformed reports must not load: %v", s.Reports)
	}
	if v := s.Verdict("other", "Q4_K_M", testSHA); v.Flags[GroupTools] {
		t.Error("a misfiled report certified the model it was filed under")
	}
}

func TestPolicyAndCaseIndexProblemsAreIssues(t *testing.T) {
	root := scratch(t, "suite_version: 0\nruntime_build: latest\nrequired_lanes: []\ntargets: []\nsampled: { temperature: 0, repeats: 0, min_pass_rate: 2 }\n")
	write(t, filepath.Join(root, Dir, "cases", "tools.yaml"), "group: tools\ncases:\n  - id: dup\n  - id: dup\n  - id: Bad_ID\n  - id: k\n    kind: flaky\n")
	write(t, filepath.Join(root, Dir, "cases", "extras.yaml"), "group: extras\ncases: []\n")
	_, issues := load(t, root)
	for _, want := range []string{
		"suite_version must be 1 or more", `runtime_build "latest"`, "required_lanes is empty", "targets is empty",
		"sampled.repeats", "sampled.min_pass_rate", "sampled.temperature",
		`case id "dup" is already used`, `case id "Bad_ID"`, `kind "flaky"`, `group "extras" is not one of`,
	} {
		if !containsSub(issues, want) {
			t.Errorf("no issue mentions %q in %v", want, issues)
		}
	}
}

func TestUnknownPolicyKeyIsAnError(t *testing.T) {
	root := scratch(t, testPolicy+"required_lane: [x]\n")
	if _, _, err := Load(root); err == nil || !strings.Contains(err.Error(), "required_lane") {
		t.Fatalf("a misspelt policy key must not be ignored, got %v", err)
	}
}

func TestStaleReports(t *testing.T) {
	root := scratch(t, testPolicy)
	put(t, root, passing(macLane))
	gone := passing(macLane)
	gone.Model = "gone"
	put(t, root, gone)
	s, _ := load(t, root)

	stale := s.StaleReports(func(model, quant string) (string, bool) {
		if model == "m" {
			return otherSHA, true // re-pinned since the run
		}
		return "", false
	})
	if len(stale) != 2 || !containsSub(stale, "the catalog has no gone Q4_K_M") || !containsSub(stale, "the catalog now pins bbbbbbbbbbbb") {
		t.Fatalf("got %v", stale)
	}
	if got := s.StaleReports(func(string, string) (string, bool) { return testSHA, true }); len(got) != 0 {
		t.Fatalf("nothing is stale, got %v", got)
	}
}

func TestReportPathAndNames(t *testing.T) {
	if got := filepath.ToSlash(ReportPath("qwen4-35b-a3b", "Q4_K_M", testBuild, macLane)); got != "certification/reports/qwen4-35b-a3b/q4_k_m/llamacpp-b13368-1-darwin-arm64-metal.json" {
		t.Errorf("ReportPath = %s", got)
	}
	for lane, want := range map[string]bool{
		"darwin-arm64-metal": true, "linux-amd64-cpu-avx2": true, "windows-amd64-cuda12": true,
		"darwin-arm64": false, "Darwin-arm64-metal": false, "darwin/arm64/metal": false, "": false,
	} {
		if ValidLane(lane) != want {
			t.Errorf("ValidLane(%q) = %v", lane, !want)
		}
	}
	for build, want := range map[string]bool{"llamacpp-b13368-1": true, "sdcpp-b412-2": true, "b13368": false, "llamacpp-13368-1": false} {
		if ValidRuntimeBuild(build) != want {
			t.Errorf("ValidRuntimeBuild(%q) = %v", build, !want)
		}
	}
}

func TestCompositeSHA256(t *testing.T) {
	// sha256("aaaa…a" + "bbbb…b"), the definition in the sharded-artifacts
	// design note: the hex part hashes concatenated, no separator.
	const want = "fa0dafbf43f1f551e536353e9d1a942a8e86e41a0b58dfeaf264ef217f6b862a"
	if got := CompositeSHA256([]string{testSHA, otherSHA}); got != want {
		t.Fatalf("CompositeSHA256 = %s, want %s", got, want)
	}
	if CompositeSHA256([]string{otherSHA, testSHA}) == want {
		t.Fatal("the composite must depend on part order")
	}
}

func containsSub(xs []string, sub string) bool {
	for _, x := range xs {
		if strings.Contains(x, sub) {
			return true
		}
	}
	return false
}
