package main

import (
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/teraflock/models/tools/validate/certification"
	"gopkg.in/yaml.v3"
)

// capabilitiesComment marks the block as machine-written.
const capabilitiesComment = "# set by `certify apply` from certification/reports, never by hand"

var quantLineRE = regexp.MustCompile(`^(\s*)- quant:\s*["']?([A-Za-z0-9_-]+)["']?\s*(#.*)?$`)

// SetCapabilities rewrites the `capabilities` block of one quant in a
// manifest's text and returns the new text. With no flag true the block
// is removed (absent means false); otherwise it is written directly under
// the `- quant:` line with all three flags. Everything else in the file,
// comments included, is left byte for byte as it was: the manifests are
// written for people, and a YAML round trip would reflow them.
func SetCapabilities(text, quantName string, flags map[string]bool) (string, error) {
	lines := strings.Split(text, "\n")
	start, dash := -1, ""
	for i, l := range lines {
		if m := quantLineRE.FindStringSubmatch(l); m != nil && m[2] == quantName {
			if start >= 0 {
				return "", fmt.Errorf("quant %s appears twice", quantName)
			}
			start, dash = i, m[1]
		}
	}
	if start < 0 {
		return "", fmt.Errorf("no `- quant: %s` line", quantName)
	}
	key := dash + "  " // the indentation of the quant's keys

	// The quant's block runs to the next line indented no deeper than
	// its dash (the next quant, or the end of the list).
	end := len(lines)
	for i := start + 1; i < len(lines); i++ {
		l := lines[i]
		if strings.TrimSpace(l) == "" {
			continue
		}
		if indentOf(l) <= len(dash) {
			end = i
			break
		}
	}

	// Drop an existing block: the key line and everything deeper.
	out := append([]string{}, lines[:start+1]...)
	for i := start + 1; i < end; i++ {
		l := lines[i]
		if strings.HasPrefix(l, key+"capabilities:") {
			j := i + 1
			for j < end && strings.TrimSpace(lines[j]) != "" && indentOf(lines[j]) > len(key) {
				j++
			}
			i = j - 1
			continue
		}
		out = append(out, l)
	}
	out = append(out, lines[end:]...)

	any := false
	for _, g := range certification.Groups {
		any = any || flags[g]
	}
	if any {
		block := []string{key + "capabilities: " + capabilitiesComment}
		for _, g := range certification.Groups {
			block = append(block, fmt.Sprintf("%s  %s: %t", key, g, flags[g]))
		}
		out = append(out[:start+1], append(block, out[start+1:]...)...)
	}
	result := strings.Join(out, "\n")

	// Read it back: the edit is textual, the check is not.
	var m manifest
	if err := yaml.Unmarshal([]byte(result), &m); err != nil {
		return "", fmt.Errorf("the edited manifest does not parse: %w", err)
	}
	q, ok := m.findQuant(quantName)
	if !ok {
		return "", fmt.Errorf("the edited manifest lost quant %s", quantName)
	}
	for _, g := range certification.Groups {
		if q.Capabilities[g] != flags[g] {
			return "", fmt.Errorf("the edit did not take: %s reads %t, wanted %t", g, q.Capabilities[g], flags[g])
		}
	}
	return result, nil
}

func indentOf(l string) int { return len(l) - len(strings.TrimLeft(l, " ")) }

// Change is one flag that Apply set or cleared.
type Change struct {
	Model, Quant, Flag string
	Now                bool
	Why                string // for a cleared flag
}

// Apply makes every chat quant's capability flags say what the reports
// say: a flag is set when its group is certified, and cleared when it is
// not. With dryRun nothing is written.
func Apply(root string, dryRun bool) ([]Change, error) {
	store, issues, err := certification.Load(root)
	if err != nil {
		return nil, err
	}
	if !store.Present {
		return nil, fmt.Errorf("%s has no certification/policy.yaml", root)
	}
	if len(issues) > 0 {
		return nil, fmt.Errorf("certification/ has problems; fix them first:\n  %s", strings.Join(issues, "\n  "))
	}
	manifests, err := loadCatalog(root)
	if err != nil {
		return nil, err
	}
	var changes []Change
	for _, m := range manifests {
		if !m.chat() {
			continue
		}
		_, path, _ := loadManifest(root, m.ID)
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		text, changed := string(raw), false
		for _, q := range m.Quants {
			v := store.Verdict(m.ID, q.Quant, q.sha())
			differs := false
			for _, g := range certification.Groups {
				if q.Capabilities[g] != v.Flags[g] {
					differs = true
					changes = append(changes, Change{Model: m.ID, Quant: q.Quant, Flag: g, Now: v.Flags[g], Why: v.Why[g]})
				}
			}
			if !differs {
				continue
			}
			if text, err = SetCapabilities(text, q.Quant, v.Flags); err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			changed = true
		}
		if changed && !dryRun {
			if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
				return nil, err
			}
		}
	}
	return changes, nil
}
