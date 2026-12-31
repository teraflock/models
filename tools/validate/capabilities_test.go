package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/teraflock/models/tools/validate/certification"
)

// Capability flags are set by a certification run, never by hand: the
// validator holds every true flag against the reports in the repository.

const capPolicy = `suite_version: 1
runtime_build: llamacpp-b13368-1
required_lanes: [darwin-arm64-metal]
targets: [llama-server, openai]
sampled: { temperature: 0.7, repeats: 20, min_pass_rate: 0.95 }
`

func capManifest(capabilities string) string {
	return shardedManifest("    capabilities: " + capabilities + "\n")
}

// capSHA is the composite id of the fixture's three parts: the key a
// report for it carries.
func capSHA() string {
	return CompositeSHA256([]Part{{SHA256: fakeSHA(0xa1)}, {SHA256: fakeSHA(0xb2)}, {SHA256: fakeSHA(0xc3)}})
}

// capRepo is a scratch repo with a certification directory: one case per
// group, and a report for the fixture model in which the groups named in
// failing do not pass.
func capRepo(t *testing.T, manifests map[string]string, withReport bool, failing ...string) string {
	t.Helper()
	root := scratchRepo(t, manifests)
	put := func(rel, body string) {
		t.Helper()
		path := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	put(filepath.Join(certification.Dir, "policy.yaml"), capPolicy)
	rep := certification.Report{
		SchemaVersion: certification.ReportSchemaVersion, SuiteVersion: 1,
		Model: "big-vl-70b", Quant: "Q4_K_M", ModelSHA256: capSHA(),
		RuntimeBuildID: "llamacpp-b13368-1", Lane: "darwin-arm64-metal", Target: "llama-server",
		Preflight: map[string]any{"call_open_token_id": float64(7), "template_renders_tool_calls": true},
	}
	for _, g := range certification.Groups {
		put(filepath.Join(certification.Dir, "cases", g+".yaml"), "group: "+g+"\ncases:\n  - id: "+strings.ReplaceAll(g, "_", "-")+"-case\n")
		res := certification.CaseResult{ID: strings.ReplaceAll(g, "_", "-") + "-case", Group: g, Kind: certification.KindStructural, Runs: 1, Passes: 1}
		for _, f := range failing {
			if f == g {
				res.Passes = 0
			}
		}
		rep.Cases = append(rep.Cases, res)
	}
	if withReport {
		raw, err := json.Marshal(rep)
		if err != nil {
			t.Fatal(err)
		}
		put(certification.ReportPath(rep.Model, rep.Quant, rep.RuntimeBuildID, rep.Lane), string(raw))
	}
	return root
}

func TestCapabilitiesWithPassingReportValidateAndEmit(t *testing.T) {
	root := capRepo(t, map[string]string{
		"big-vl-70b": capManifest("{ tools: true, tool_choice_forced: true, structured_output: true }"),
	}, true)
	for _, opts := range []Options{{}, {Release: true}} {
		issues, err := RunWith(root, opts)
		if err != nil {
			t.Fatalf("RunWith(%+v): %v", opts, err)
		}
		if len(issues) != 0 {
			t.Fatalf("RunWith(%+v): certified flags must validate, got %v", opts, issues)
		}
	}
	buf, err := EmitFlat(root)
	if err != nil {
		t.Fatalf("EmitFlat: %v", err)
	}
	var doc struct {
		Models []map[string]json.RawMessage `json:"models"`
	}
	if err := json.Unmarshal(buf, &doc); err != nil || len(doc.Models) != 1 {
		t.Fatalf("flat catalog: %v %s", err, buf)
	}
	if got, want := string(compact(t, doc.Models[0]["capabilities"])), `{"tools":true,"tool_choice_forced":true,"structured_output":true}`; got != want {
		t.Fatalf("flat capabilities = %s, want %s", got, want)
	}
}

func TestFlatCatalogCarriesAllThreeFlagsOrNone(t *testing.T) {
	// One flag certified: the record carries all three, two of them false.
	root := capRepo(t, map[string]string{"big-vl-70b": capManifest("{ structured_output: true }")}, true, certification.GroupTools, certification.GroupToolChoiceForced)
	if issues, err := Run(root); err != nil || len(issues) != 0 {
		t.Fatalf("err=%v issues=%v", err, issues)
	}
	buf, err := EmitFlat(root)
	if err != nil {
		t.Fatal(err)
	}
	if want := `"capabilities": {
        "tools": false,
        "tool_choice_forced": false,
        "structured_output": true
      }`; !strings.Contains(string(buf), want) {
		t.Fatalf("flat catalog lacks %s:\n%s", want, buf)
	}

	// No flag set (absent, or all false): the key is absent, so the record
	// is byte for byte what a catalog that predates capabilities wrote.
	for _, m := range []string{shardedManifest(""), capManifest("{ tools: false }"), capManifest("{}")} {
		root := scratchRepo(t, map[string]string{"big-vl-70b": m})
		if issues, err := Run(root); err != nil || len(issues) != 0 {
			t.Fatalf("err=%v issues=%v", err, issues)
		}
		buf, err := EmitFlat(root)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(buf), "capabilities") {
			t.Fatalf("no flag set must emit no capabilities key:\n%s", buf)
		}
	}
}

func TestTrueFlagWithoutPassingReportIsRejected(t *testing.T) {
	all := "{ tools: true, tool_choice_forced: true, structured_output: true }"
	t.Run("no certification directory", func(t *testing.T) {
		root := scratchRepo(t, map[string]string{"big-vl-70b": capManifest("{ tools: true }")})
		issues, err := Run(root)
		if err != nil {
			t.Fatal(err)
		}
		assertIssue(t, issues, "quant Q4_K_M: capabilities.tools is true but not certified: the repository has no certification/policy.yaml")
	})
	t.Run("no report", func(t *testing.T) {
		root := capRepo(t, map[string]string{"big-vl-70b": capManifest(all)}, false)
		issues, err := Run(root)
		if err != nil {
			t.Fatal(err)
		}
		if len(issues) != 3 {
			t.Fatalf("want one issue per flag, got %v", issues)
		}
		assertIssue(t, issues, "capabilities.tool_choice_forced is true but not certified: no report for runtime build llamacpp-b13368-1 on lane darwin-arm64-metal")
	})
	t.Run("a group failed", func(t *testing.T) {
		root := capRepo(t, map[string]string{"big-vl-70b": capManifest(all)}, true, certification.GroupToolChoiceForced)
		issues, err := Run(root)
		if err != nil {
			t.Fatal(err)
		}
		if len(issues) != 1 {
			t.Fatalf("only the failed group's flag is wrong, got %v", issues)
		}
		assertIssue(t, issues, "capabilities.tool_choice_forced is true but not certified")
		assertIssue(t, issues, "failed tool-choice-forced-case (0/1)")
	})
	t.Run("the artifact was re-pinned after the run", func(t *testing.T) {
		repinned := strings.Replace(capManifest(all), fakeSHA(0xb2), fakeSHA(0xee), 1)
		root := capRepo(t, map[string]string{"big-vl-70b": repinned}, true)
		issues, err := Run(root)
		if err != nil {
			t.Fatal(err)
		}
		assertIssue(t, issues, "capabilities.tools is true but not certified")
		assertIssue(t, issues, "rerun or delete the report")
	})
	t.Run("an unpinned artifact", func(t *testing.T) {
		placeholder := strings.Replace(capManifest("{ tools: true }"), fakeSHA(0xb2), shaPlaceholder, 1)
		root := capRepo(t, map[string]string{"big-vl-70b": placeholder}, false)
		issues, err := Run(root)
		if err != nil {
			t.Fatal(err)
		}
		assertIssue(t, issues, "capabilities need a pinned artifact")
	})
}

func TestCapabilitiesAreForChatModelsOnly(t *testing.T) {
	embedding := strings.Replace(capManifest("{ tools: false }"), "embeddings: false", "embeddings: true", 1)
	root := capRepo(t, map[string]string{"big-vl-70b": embedding}, false)
	issues, err := Run(root)
	if err != nil {
		t.Fatal(err)
	}
	assertIssue(t, issues, "capabilities are for chat models; this is a embedding model")
}

func TestSchemaRejectsUnknownCapability(t *testing.T) {
	for _, bad := range []string{"{ vision: true }", "{ tools: yes-please }", "true"} {
		root := scratchRepo(t, map[string]string{"big-vl-70b": capManifest(bad)})
		issues, err := Run(root)
		if err != nil {
			t.Fatal(err)
		}
		assertIssue(t, issues, "schema:")
	}
}

func TestReportForAModelNotInTheCatalogIsAnIssue(t *testing.T) {
	root := capRepo(t, map[string]string{"big-vl-70b": shardedManifest("")}, true)
	if err := os.Rename(filepath.Join(root, "catalog", "big-vl-70b.yaml"), filepath.Join(root, "catalog", "renamed-70b.yaml")); err != nil {
		t.Fatal(err)
	}
	body, _ := os.ReadFile(filepath.Join(root, "catalog", "renamed-70b.yaml"))
	if err := os.WriteFile(filepath.Join(root, "catalog", "renamed-70b.yaml"), []byte(strings.Replace(string(body), "id: big-vl-70b", "id: renamed-70b", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	issues, err := Run(root)
	if err != nil {
		t.Fatal(err)
	}
	assertIssue(t, issues, "the catalog has no big-vl-70b Q4_K_M; delete the report")
}

func compact(t *testing.T, raw json.RawMessage) []byte {
	t.Helper()
	var v Capabilities
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("capabilities %s: %v", raw, err)
	}
	out, _ := json.Marshal(v)
	return out
}
