// Package certification reads the certification policy, the case index and
// the reports under certification/, and answers one question: which
// capability flags has a (model, quant) earned?
//
// Two programs share it so they can never disagree: the catalog validator
// (a true flag with no matching passing report is an error) and
// tools/certify (which writes the reports and sets or clears the flags).
//
// The rule, from the proto design note 2026-12-31-tool-calling-structured-
// output ("Certification"): a flag is true only when every case in its
// group passes on every lane the runtime build ships. "Every lane" is the
// explicit list policy.yaml carries (required_lanes), and a report matches
// a quant by the key fingerprints use: (model sha256, quant, runtime build
// id).
package certification

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

// The capability flags, which are also the case groups that gate them.
const (
	GroupTools            = "tools"              // AUTO, NONE, parallel
	GroupToolChoiceForced = "tool_choice_forced" // REQUIRED and NAMED
	GroupStructuredOutput = "structured_output"  // json_object and json_schema
)

// Groups lists the flags in the order they are written everywhere.
var Groups = []string{GroupTools, GroupToolChoiceForced, GroupStructuredOutput}

// Case kinds.
const (
	KindStructural = "structural" // once, temperature 0: must pass
	KindSampled    = "sampled"    // repeated across seeds: min_pass_rate
)

// ReportSchemaVersion is the report document's own format version.
const ReportSchemaVersion = 1

// Dir is the directory, under the repo root, that holds everything here.
const Dir = "certification"

// Policy is certification/policy.yaml.
type Policy struct {
	// SuiteVersion is bumped whenever a change to the cases changes what
	// passing means. A report from another version certifies nothing.
	SuiteVersion int `yaml:"suite_version"`
	// RuntimeBuild is the runtime build the catalog's flags are certified
	// on: the one nodes run. Changing it resets every flag that has no
	// report on the new build.
	RuntimeBuild string `yaml:"runtime_build"`
	// RequiredLanes are the lanes (os-arch-accel, as the runtimes repo
	// names them) a group must pass on before its flag may be true.
	RequiredLanes []string `yaml:"required_lanes"`
	// AdvisoryCases are case ids that every report must still run and
	// record, but whose failure does not keep the group's flag from being
	// true. The list is a decision about what a flag promises, written
	// down with its reason in policy.yaml.
	AdvisoryCases []string `yaml:"advisory_cases"`
	// Targets are the target kinds whose reports count.
	Targets []string `yaml:"targets"`
	Sampled Sampled  `yaml:"sampled"`
}

// Sampled is how the sampled cases run and what they must reach.
type Sampled struct {
	Temperature float64 `yaml:"temperature" json:"temperature"`
	Repeats     int     `yaml:"repeats" json:"repeats"`
	MinPassRate float64 `yaml:"min_pass_rate" json:"min_pass_rate"`
}

// CaseRef is what this package needs to know about a case: enough to tell
// whether a report covers the suite as it stands.
type CaseRef struct {
	ID    string
	Group string
	Kind  string
}

// Report is one run of the suite against one model on one lane.
type Report struct {
	SchemaVersion  int    `json:"schema_version"`
	SuiteVersion   int    `json:"suite_version"`
	CasesSHA256    string `json:"cases_sha256"`
	Model          string `json:"model"`
	Quant          string `json:"quant"`
	ModelSHA256    string `json:"model_sha256"`
	RuntimeBuildID string `json:"runtime_build_id"`
	Lane           string `json:"lane"`
	// Target is the kind of target the suite talked to: "llama-server"
	// (the suite built each request the way flockd does) or "openai" (a
	// flockd local API or the mesh did).
	Target string `json:"target"`
	// Partial marks a run that was told to skip cases. It certifies
	// nothing.
	Partial    bool                    `json:"partial,omitempty"`
	StartedAt  string                  `json:"started_at"`
	FinishedAt string                  `json:"finished_at"`
	Platform   Platform                `json:"platform"`
	Sampling   Sampled                 `json:"sampling"`
	Preflight  map[string]any          `json:"preflight,omitempty"`
	Groups     map[string]GroupSummary `json:"groups"`
	Cases      []CaseResult            `json:"cases"`
}

// Platform is the machine the suite itself ran on. The lane is what the
// report is filed under; this is only there to help reproduce a run.
type Platform struct {
	OS   string `json:"os"`
	Arch string `json:"arch"`
}

// GroupSummary is the verdict the run reached for a group. Readers of a
// report recompute it from Cases (Store.Verdict); it is written for people.
type GroupSummary struct {
	Passed      bool     `json:"passed"`
	Cases       int      `json:"cases"`
	FailedCases []string `json:"failed_cases"`
}

// CaseResult is one case's outcome: one run for a structural case, one
// per seed for a sampled case.
type CaseResult struct {
	ID         string    `json:"id"`
	Group      string    `json:"group"`
	Kind       string    `json:"kind"`
	Passed     bool      `json:"passed"`
	Runs       int       `json:"runs"`
	Passes     int       `json:"passes"`
	DurationMS int64     `json:"duration_ms"`
	Failures   []Failure `json:"failures,omitempty"`
}

// Failure is one failed run and why.
type Failure struct {
	Seed    int      `json:"seed"`
	Reasons []string `json:"reasons"`
}

// CasePassed applies the bar to one case result: a structural case passes
// when every run did; a sampled case when it ran at least the policy's
// repeats and reached the pass rate.
func CasePassed(c CaseResult, s Sampled) bool {
	if c.Runs < 1 || c.Passes > c.Runs {
		return false
	}
	if c.Kind == KindSampled {
		if c.Runs < s.Repeats {
			return false
		}
		// Integer arithmetic is not possible with a fractional rate; the
		// epsilon keeps 19/20 at 0.95 from failing on rounding.
		return float64(c.Passes)+1e-9 >= s.MinPassRate*float64(c.Runs)
	}
	return c.Passes == c.Runs
}

// LoadedReport is a report and where it was read from (relative to root).
type LoadedReport struct {
	Path string
	Report
}

// Store is everything under certification/ that bears on flags.
type Store struct {
	// Present is false when the repo has no certification/policy.yaml at
	// all: then no flag can be true.
	Present bool
	Policy  Policy
	Cases   []CaseRef
	Reports []LoadedReport
}

var (
	// os-arch-accel; the accel may itself hold a dash (cpu-avx2).
	laneRE  = regexp.MustCompile(`^[a-z0-9]+-[a-z0-9]+-[a-z0-9]+(-[a-z0-9]+)*$`)
	buildRE = regexp.MustCompile(`^[a-z0-9]+-b[0-9]+-[0-9]+$`)
	shaRE   = regexp.MustCompile(`^[0-9a-f]{64}$`)
	// A build id has a fixed shape (<family>-b<tag>-<n>), so where it
	// ends and the lane begins is unambiguous.
	reportNameRE = regexp.MustCompile(`^([a-z0-9]+-b[0-9]+-[0-9]+)-([a-z0-9]+-[a-z0-9]+-[a-z0-9]+(-[a-z0-9]+)*)\.json$`)
	caseIDRE     = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)
)

// CompositeSHA256 is the artifact hash of a sharded quant: the hex sha256
// over the concatenation of the lowercase-hex part hashes in series order
// (proto design note 2026-09-08-sharded-artifacts). It is the key a report
// carries for such a quant, and the `sha256` the flat catalog writes.
func CompositeSHA256(partHashes []string) string {
	h := sha256.New()
	for _, p := range partHashes {
		h.Write([]byte(p))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// ValidLane reports whether s has the os-arch-accel shape
// (darwin-arm64-metal, linux-amd64-cpu-avx2).
func ValidLane(s string) bool { return laneRE.MatchString(s) }

// ValidRuntimeBuild reports whether s looks like a runtime build id
// (llamacpp-b13368-1).
func ValidRuntimeBuild(s string) bool { return buildRE.MatchString(s) }

// ReportPath is where the report for a key and lane lives, relative to the
// repo root: certification/reports/<model>/<quant lowercased>/<runtime
// build id>-<lane>.json.
func ReportPath(model, quant, runtimeBuild, lane string) string {
	return filepath.Join(Dir, "reports", model, strings.ToLower(quant), runtimeBuild+"-"+lane+".json")
}

// Load reads policy, case index and reports. Issues are problems with the
// content (a malformed report, a duplicate case id); an error means the
// directory could not be read at all. A repo with no certification/
// directory loads as an empty, not-Present store.
func Load(root string) (*Store, []string, error) {
	s := &Store{}
	var issues []string

	policyPath := filepath.Join(root, Dir, "policy.yaml")
	raw, err := os.ReadFile(policyPath)
	if os.IsNotExist(err) {
		return s, nil, nil
	}
	if err != nil {
		return nil, nil, err
	}
	s.Present = true
	dec := yaml.NewDecoder(strings.NewReader(string(raw)))
	dec.KnownFields(true)
	if err := dec.Decode(&s.Policy); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", policyPath, err)
	}
	issues = append(issues, prefix(filepath.Join(Dir, "policy.yaml"), checkPolicy(s.Policy))...)

	cases, caseIssues, err := loadCaseIndex(root)
	if err != nil {
		return nil, nil, err
	}
	s.Cases = cases
	issues = append(issues, caseIssues...)
	issues = append(issues, prefix(filepath.Join(Dir, "policy.yaml"), checkAdvisory(s.Policy.AdvisoryCases, cases))...)

	reports, reportIssues, err := loadReports(root)
	if err != nil {
		return nil, nil, err
	}
	s.Reports = reports
	issues = append(issues, reportIssues...)
	return s, issues, nil
}

// checkAdvisory holds the advisory list to the suite: an id that names no
// case would silently stop meaning anything after a rename, and a group
// whose every case is advisory would be certified by nothing.
func checkAdvisory(ids []string, cases []CaseRef) []string {
	var out []string
	group := map[string]string{}
	total := map[string]int{}
	for _, c := range cases {
		group[c.ID] = c.Group
		total[c.Group]++
	}
	seen := map[string]bool{}
	advisory := map[string]int{}
	for _, id := range ids {
		g, ok := group[id]
		switch {
		case !ok:
			out = append(out, fmt.Sprintf("advisory case %q is not a case in the suite", id))
		case seen[id]:
			out = append(out, fmt.Sprintf("advisory case %q is listed twice", id))
		default:
			advisory[g]++
		}
		seen[id] = true
	}
	for g, n := range advisory {
		if n == total[g] {
			out = append(out, fmt.Sprintf("every case in group %s is advisory: nothing would certify it", g))
		}
	}
	sort.Strings(out)
	return out
}

func checkPolicy(p Policy) []string {
	var out []string
	if p.SuiteVersion < 1 {
		out = append(out, "suite_version must be 1 or more")
	}
	if !ValidRuntimeBuild(p.RuntimeBuild) {
		out = append(out, fmt.Sprintf("runtime_build %q is not a runtime build id", p.RuntimeBuild))
	}
	if len(p.RequiredLanes) == 0 {
		out = append(out, "required_lanes is empty: a flag would need no report at all")
	}
	seen := map[string]bool{}
	for _, l := range p.RequiredLanes {
		if !ValidLane(l) {
			out = append(out, fmt.Sprintf("required lane %q is not os-arch-accel", l))
		}
		if seen[l] {
			out = append(out, fmt.Sprintf("required lane %q is listed twice", l))
		}
		seen[l] = true
	}
	if len(p.Targets) == 0 {
		out = append(out, "targets is empty")
	}
	if p.Sampled.Repeats < 1 {
		out = append(out, "sampled.repeats must be 1 or more")
	}
	if p.Sampled.MinPassRate <= 0 || p.Sampled.MinPassRate > 1 {
		out = append(out, "sampled.min_pass_rate must be in (0, 1]")
	}
	if p.Sampled.Temperature <= 0 {
		out = append(out, "sampled.temperature must be above 0 (temperature 0 is what the structural cases run at)")
	}
	return out
}

// caseFile is the part of a case file this package reads. tools/certify
// reads the rest.
type caseFile struct {
	Group string `yaml:"group"`
	Cases []struct {
		ID   string `yaml:"id"`
		Kind string `yaml:"kind"`
	} `yaml:"cases"`
}

func loadCaseIndex(root string) ([]CaseRef, []string, error) {
	files, err := filepath.Glob(filepath.Join(root, Dir, "cases", "*.yaml"))
	if err != nil {
		return nil, nil, err
	}
	sort.Strings(files)
	var (
		out    []CaseRef
		issues []string
		seen   = map[string]string{}
	)
	for _, f := range files {
		rel := relTo(root, f)
		raw, err := os.ReadFile(f)
		if err != nil {
			return nil, nil, err
		}
		var cf caseFile
		if err := yaml.Unmarshal(raw, &cf); err != nil {
			issues = append(issues, fmt.Sprintf("%s: %v", rel, err))
			continue
		}
		if !isGroup(cf.Group) {
			issues = append(issues, fmt.Sprintf("%s: group %q is not one of %s", rel, cf.Group, strings.Join(Groups, ", ")))
			continue
		}
		if want := strings.TrimSuffix(filepath.Base(f), ".yaml"); cf.Group != want {
			issues = append(issues, fmt.Sprintf("%s: group %q does not match the filename", rel, cf.Group))
		}
		for _, c := range cf.Cases {
			kind := c.Kind
			if kind == "" {
				kind = KindStructural
			}
			switch {
			case !caseIDRE.MatchString(c.ID):
				issues = append(issues, fmt.Sprintf("%s: case id %q must be lowercase letters, digits and dashes", rel, c.ID))
				continue
			case kind != KindStructural && kind != KindSampled:
				issues = append(issues, fmt.Sprintf("%s: case %s: kind %q is not structural or sampled", rel, c.ID, c.Kind))
				continue
			}
			if prev, dup := seen[c.ID]; dup {
				issues = append(issues, fmt.Sprintf("%s: case id %q is already used in %s", rel, c.ID, prev))
				continue
			}
			seen[c.ID] = rel
			out = append(out, CaseRef{ID: c.ID, Group: cf.Group, Kind: kind})
		}
	}
	return out, issues, nil
}

func loadReports(root string) ([]LoadedReport, []string, error) {
	base := filepath.Join(root, Dir, "reports")
	var (
		out    []LoadedReport
		issues []string
	)
	err := filepath.WalkDir(base, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			if os.IsNotExist(err) && path == base {
				return filepath.SkipAll
			}
			return err
		}
		if d.IsDir() || !strings.HasSuffix(path, ".json") {
			return nil
		}
		rel := relTo(root, path)
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		var r Report
		dec := json.NewDecoder(strings.NewReader(string(raw)))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&r); err != nil {
			issues = append(issues, fmt.Sprintf("%s: %v", rel, err))
			return nil
		}
		if is := checkReportShape(rel, r); len(is) > 0 {
			issues = append(issues, prefix(rel, is)...)
			return nil
		}
		out = append(out, LoadedReport{Path: rel, Report: r})
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Path < out[j].Path })
	return out, issues, nil
}

// checkReportShape rejects a report that is not what its path says, so a
// renamed or hand-edited file cannot certify a different model.
func checkReportShape(rel string, r Report) []string {
	var out []string
	if r.SchemaVersion != ReportSchemaVersion {
		out = append(out, fmt.Sprintf("schema_version %d is not %d", r.SchemaVersion, ReportSchemaVersion))
	}
	if !shaRE.MatchString(r.ModelSHA256) {
		out = append(out, "model_sha256 is not a sha256")
	}
	if !ValidRuntimeBuild(r.RuntimeBuildID) {
		out = append(out, fmt.Sprintf("runtime_build_id %q is not a runtime build id", r.RuntimeBuildID))
	}
	if !ValidLane(r.Lane) {
		out = append(out, fmt.Sprintf("lane %q is not os-arch-accel", r.Lane))
	}
	if len(out) > 0 {
		return out
	}
	if want := filepath.ToSlash(ReportPath(r.Model, r.Quant, r.RuntimeBuildID, r.Lane)); filepath.ToSlash(rel) != want {
		out = append(out, fmt.Sprintf("the report says it belongs at %s", want))
	}
	if m := reportNameRE.FindStringSubmatch(filepath.Base(rel)); m == nil {
		out = append(out, "filename is not <runtime build id>-<lane>.json")
	}
	seen := map[string]bool{}
	for _, c := range r.Cases {
		if seen[c.ID] {
			out = append(out, fmt.Sprintf("case %q appears twice", c.ID))
		}
		seen[c.ID] = true
		if c.Passes > c.Runs || c.Runs < 0 || c.Passes < 0 {
			out = append(out, fmt.Sprintf("case %q: %d passes of %d runs", c.ID, c.Passes, c.Runs))
		}
	}
	return out
}

// Verdict is what the reports say about one (model, quant).
type Verdict struct {
	// Flags holds every group; true means certified.
	Flags map[string]bool
	// Why says, for each group that is not certified, what is missing.
	Why map[string]string
}

// Verdict decides each flag for the quant whose artifact hash is sha (the
// sha256 of a single file, or the composite id of a sharded one).
func (s *Store) Verdict(model, quant, sha string) Verdict {
	v := Verdict{Flags: map[string]bool{}, Why: map[string]string{}}
	for _, g := range Groups {
		ok, why := s.groupVerdict(g, model, quant, sha)
		v.Flags[g] = ok
		if !ok {
			v.Why[g] = why
		}
	}
	// A forced choice is a kind of tool calling: the control plane refuses
	// a catalog with tool_choice_forced and no tools (registry
	// catalogfile.go), and a customer cannot send a forced choice to a
	// model that takes no tools. So the forced group alone earns nothing.
	if v.Flags[GroupToolChoiceForced] && !v.Flags[GroupTools] {
		v.Flags[GroupToolChoiceForced] = false
		v.Why[GroupToolChoiceForced] = "the forced-choice cases pass, but tool_choice_forced needs tools: " + v.Why[GroupTools]
	}
	return v
}

func (s *Store) groupVerdict(group, model, quant, sha string) (bool, string) {
	if !s.Present {
		return false, "the repository has no certification/policy.yaml"
	}
	var want []CaseRef
	for _, c := range s.Cases {
		if c.Group == group {
			want = append(want, c)
		}
	}
	if len(want) == 0 {
		return false, fmt.Sprintf("the suite has no cases in group %s", group)
	}
	if len(s.Policy.RequiredLanes) == 0 {
		return false, "the policy requires no lane"
	}
	for _, lane := range s.Policy.RequiredLanes {
		path := filepath.ToSlash(ReportPath(model, quant, s.Policy.RuntimeBuild, lane))
		r := s.find(model, quant, s.Policy.RuntimeBuild, lane)
		if r == nil {
			return false, fmt.Sprintf("no report for runtime build %s on lane %s (%s)", s.Policy.RuntimeBuild, lane, path)
		}
		if why := s.reportCertifies(r, group, want, sha); why != "" {
			return false, fmt.Sprintf("%s: %s", path, why)
		}
		if why := nodeWouldOffer(r); why != "" {
			return false, fmt.Sprintf("%s: %s", path, why)
		}
	}
	return true, ""
}

func (s *Store) find(model, quant, build, lane string) *LoadedReport {
	for i := range s.Reports {
		r := &s.Reports[i]
		if r.Model == model && r.Quant == quant && r.RuntimeBuildID == build && r.Lane == lane {
			return r
		}
	}
	return nil
}

// reportCertifies returns "" when r certifies group, else the reason.
func (s *Store) reportCertifies(r *LoadedReport, group string, want []CaseRef, sha string) string {
	switch {
	case r.ModelSHA256 != sha:
		return fmt.Sprintf("it tested artifact %s, the catalog pins %s", short(r.ModelSHA256), short(sha))
	case r.Partial:
		return "it is a partial run"
	case r.SuiteVersion != s.Policy.SuiteVersion:
		return fmt.Sprintf("it ran suite version %d, the suite is at %d", r.SuiteVersion, s.Policy.SuiteVersion)
	case !contains(s.Policy.Targets, r.Target):
		return fmt.Sprintf("target %q is not one the policy accepts", r.Target)
	}
	got := map[string]CaseResult{}
	for _, c := range r.Cases {
		got[c.ID] = c
	}
	var missing, failed []string
	for _, c := range want {
		res, ok := got[c.ID]
		switch {
		case !ok:
			missing = append(missing, c.ID)
		case res.Group != c.Group || res.Kind != c.Kind:
			failed = append(failed, c.ID+" (recorded as "+res.Group+"/"+res.Kind+")")
		case contains(s.Policy.AdvisoryCases, c.ID):
			// Run and recorded, which is all an advisory case owes.
		case !CasePassed(res, s.Policy.Sampled):
			failed = append(failed, fmt.Sprintf("%s (%d/%d)", c.ID, res.Passes, res.Runs))
		}
	}
	switch {
	case len(missing) > 0:
		return "it does not cover " + list(missing)
	case len(failed) > 0:
		return "failed " + list(failed)
	}
	return ""
}

// StaleReports lists reports that no longer describe the catalog: the
// model or quant is gone, or the artifact was re-pinned since the run.
// lookup returns the artifact hash the catalog pins for a (model, quant).
// Reports for a runtime build other than the policy's are history and are
// not stale by that alone.
func (s *Store) StaleReports(lookup func(model, quant string) (sha string, ok bool)) []string {
	var out []string
	for _, r := range s.Reports {
		sha, ok := lookup(r.Model, r.Quant)
		switch {
		case !ok:
			out = append(out, fmt.Sprintf("%s: the catalog has no %s %s; delete the report", r.Path, r.Model, r.Quant))
		case sha != r.ModelSHA256:
			out = append(out, fmt.Sprintf("%s: it tested artifact %s, the catalog now pins %s; rerun or delete the report", r.Path, short(r.ModelSHA256), short(sha)))
		}
	}
	return out
}

func isGroup(g string) bool { return contains(Groups, g) }

func contains(xs []string, x string) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func short(sha string) string {
	if len(sha) > 12 {
		return sha[:12]
	}
	return sha
}

func list(xs []string) string {
	const max = 6
	if len(xs) > max {
		return strings.Join(xs[:max], ", ") + fmt.Sprintf(" and %d more", len(xs)-max)
	}
	return strings.Join(xs, ", ")
}

func prefix(p string, in []string) []string {
	out := make([]string, len(in))
	for i, s := range in {
		out[i] = p + ": " + s
	}
	return out
}

func relTo(root, path string) string {
	if rel, err := filepath.Rel(root, path); err == nil {
		return rel
	}
	return path
}

// nodeWouldOffer says why a node would not offer this model's tool calling
// or structured output to the mesh, or "" when it would. flockd offers
// both, or neither: only for a chat model whose template renders tool
// calls and has a call-opening token it can forbid
// (internal/runtime/llamacpp/tools.go, ServesTools), and the coordinator
// routes a request with tools or a response_format only to such a node.
// So a model can pass every structured-output case against the runtime
// and still be a flag no customer could use (llama-3.2 and mistral-small,
// 2026-12-31).
//
// Only a llama-server report can be judged this way: its preflight is the
// suite's own reading of the template. A report made through a flockd
// (target openai) already went through the node's own gate.
func nodeWouldOffer(r *LoadedReport) string {
	if r.Target != "llama-server" {
		return ""
	}
	if _, ok := r.Preflight["call_open_token_id"]; !ok {
		return "a node would not offer this model to the mesh for tools or structured output: its template family has no call-opening token the node can forbid"
	}
	if renders, _ := r.Preflight["template_renders_tool_calls"].(bool); !renders {
		return "a node would not offer this model to the mesh for tools or structured output: its chat template does not render tool calls"
	}
	return ""
}
