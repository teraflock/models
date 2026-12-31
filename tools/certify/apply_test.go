package main

import (
	"os"
	"strings"
	"testing"
)

const applyFixture = `# header comment
id: m
quants:
  - quant: Q4_K_M
    parts:
      - url: https://example.com/a-00001-of-00002.gguf
        sha256: aa
    size_bytes: 10 # sum of the parts
    tok_s_estimates: # estimates
      m2-max: { min: 1, max: 2 }
  - quant: Q8_0
    artifact_url: https://example.com/b.gguf

    size_bytes: 20
`

func flagsOf(tools, forced, structured bool) map[string]bool {
	return map[string]bool{"tools": tools, "tool_choice_forced": forced, "structured_output": structured}
}

func TestSetCapabilities(t *testing.T) {
	block := func(a, b, c string) string {
		return "    capabilities: " + capabilitiesComment + "\n      tools: " + a + "\n      tool_choice_forced: " + b + "\n      structured_output: " + c + "\n"
	}

	// Set on the first quant: written right under its `- quant:` line.
	got, err := SetCapabilities(applyFixture, "Q4_K_M", flagsOf(true, false, true))
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Replace(applyFixture, "  - quant: Q4_K_M\n", "  - quant: Q4_K_M\n"+block("true", "false", "true"), 1)
	if got != want {
		t.Fatalf("set:\n%s\nwant:\n%s", got, want)
	}

	// Change: the old block is replaced, not stacked.
	got2, err := SetCapabilities(got, "Q4_K_M", flagsOf(true, true, true))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(got2, "capabilities:") != 1 || !strings.Contains(got2, block("true", "true", "true")) {
		t.Fatalf("change:\n%s", got2)
	}

	// Set on the last quant leaves the first alone.
	got3, err := SetCapabilities(got2, "Q8_0", flagsOf(false, false, true))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got3, "  - quant: Q8_0\n"+block("false", "false", "true")+"    artifact_url") || !strings.Contains(got3, block("true", "true", "true")+"    parts:") {
		t.Fatalf("second quant:\n%s", got3)
	}

	// Clear both: the file is byte for byte the original.
	cleared, err := SetCapabilities(got3, "Q4_K_M", flagsOf(false, false, false))
	if err != nil {
		t.Fatal(err)
	}
	cleared, err = SetCapabilities(cleared, "Q8_0", flagsOf(false, false, false))
	if err != nil {
		t.Fatal(err)
	}
	if cleared != applyFixture {
		t.Fatalf("clearing must restore the file:\n%s", cleared)
	}

	// Clearing where there is nothing to clear changes nothing.
	if same, err := SetCapabilities(applyFixture, "Q8_0", flagsOf(false, false, false)); err != nil || same != applyFixture {
		t.Fatalf("no-op clear: %v\n%s", err, same)
	}
}

func TestSetCapabilitiesReplacesAHandWrittenBlock(t *testing.T) {
	for _, existing := range []string{
		"    capabilities: { tools: true, structured_output: true }\n",
		"    capabilities:\n      tools: true\n      # a stray comment\n      structured_output: true\n",
	} {
		in := strings.Replace(applyFixture, "    size_bytes: 10 # sum of the parts\n", "    size_bytes: 10 # sum of the parts\n"+existing, 1)
		got, err := SetCapabilities(in, "Q4_K_M", flagsOf(false, false, false))
		if err != nil {
			t.Fatal(err)
		}
		if got != applyFixture {
			t.Errorf("a block written as %q was not removed whole:\n%s", existing, got)
		}
		got, err = SetCapabilities(in, "Q4_K_M", flagsOf(false, true, false))
		if err != nil || strings.Count(got, "capabilities:") != 1 || !strings.Contains(got, "tool_choice_forced: true") || strings.Contains(got, "stray") {
			t.Errorf("a block written as %q was not replaced: %v\n%s", existing, err, got)
		}
	}
}

func TestSetCapabilitiesRefusesWhatItCannotEdit(t *testing.T) {
	if _, err := SetCapabilities(applyFixture, "Q5_K_M", flagsOf(true, false, false)); err == nil || !strings.Contains(err.Error(), "no `- quant: Q5_K_M` line") {
		t.Errorf("unknown quant: %v", err)
	}
	twice := applyFixture + "  - quant: Q8_0\n    size_bytes: 30\n"
	if _, err := SetCapabilities(twice, "Q8_0", flagsOf(true, false, false)); err == nil || !strings.Contains(err.Error(), "appears twice") {
		t.Errorf("duplicate quant: %v", err)
	}
}

// Every manifest in the repository can be edited and restored: the text
// edit holds for the catalog as it is really written.
func TestSetCapabilitiesRoundTripsTheRealCatalog(t *testing.T) {
	manifests, err := loadCatalog("../..")
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, m := range manifests {
		if !m.chat() {
			continue
		}
		raw, err := os.ReadFile("../../catalog/" + m.ID + ".yaml")
		if err != nil {
			t.Fatal(err)
		}
		for _, q := range m.Quants {
			had := flagsOf(q.Capabilities["tools"], q.Capabilities["tool_choice_forced"], q.Capabilities["structured_output"])
			set, err := SetCapabilities(string(raw), q.Quant, flagsOf(true, true, true))
			if err != nil {
				t.Errorf("%s %s: %v", m.ID, q.Quant, err)
				continue
			}
			cleared, err := SetCapabilities(set, q.Quant, flagsOf(false, false, false))
			if err != nil {
				t.Errorf("%s %s: clear: %v", m.ID, q.Quant, err)
				continue
			}
			if !had["tools"] && !had["tool_choice_forced"] && !had["structured_output"] && cleared != string(raw) {
				t.Errorf("%s %s: set then clear did not restore the file", m.ID, q.Quant)
			}
			n++
		}
	}
	if n < 20 {
		t.Fatalf("only %d chat quants were exercised", n)
	}
}

func TestApplyNeedsACleanCertificationDirectory(t *testing.T) {
	root := miniSuite(t, "")
	if err := os.WriteFile(root+"/certification/policy.yaml", []byte("suite_version: 0\nruntime_build: llamacpp-b13368-1\nrequired_lanes: [darwin-arm64-metal]\ntargets: [openai]\nsampled: { temperature: 0.7, repeats: 4, min_pass_rate: 0.75 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Apply(root, false); err == nil || !strings.Contains(err.Error(), "suite_version must be 1 or more") {
		t.Fatalf("apply on a broken policy: %v", err)
	}
	if _, err := Apply(t.TempDir(), false); err == nil {
		t.Fatal("apply with no certification directory must fail")
	}
}
