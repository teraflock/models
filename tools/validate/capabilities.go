package main

import (
	"fmt"

	"github.com/teraflock/models/tools/validate/certification"
)

// Capabilities are a quant's certified capability flags (proto design note
// 2026-12-31-tool-calling-structured-output, "Catalog capability"). The
// names are the catalog's, the flat catalog's and the certification
// groups', so nothing is renamed on the way to a node.
type Capabilities struct {
	Tools            bool `yaml:"tools" json:"tools"`                           // AUTO, NONE, parallel
	ToolChoiceForced bool `yaml:"tool_choice_forced" json:"tool_choice_forced"` // REQUIRED and NAMED
	StructuredOutput bool `yaml:"structured_output" json:"structured_output"`   // json_object and json_schema
}

// any reports whether at least one flag is set. Safe on nil.
func (c *Capabilities) any() bool {
	return c != nil && (c.Tools || c.ToolChoiceForced || c.StructuredOutput)
}

// flags returns the flags keyed by certification group. Safe on nil.
func (c *Capabilities) flags() map[string]bool {
	if c == nil {
		c = &Capabilities{}
	}
	return map[string]bool{
		certification.GroupTools:            c.Tools,
		certification.GroupToolChoiceForced: c.ToolChoiceForced,
		certification.GroupStructuredOutput: c.StructuredOutput,
	}
}

// loadedManifest is a manifest and the path it was read from.
type loadedManifest struct {
	Path string
	Manifest
}

// quantSHA is the artifact hash certification reports are keyed by: the
// single file's sha256, or the composite id of a sharded quant. It is the
// "sha256" the flat catalog writes for the quant.
func quantSHA(q Quant) string {
	if len(q.Parts) > 0 {
		return CompositeSHA256(q.Parts)
	}
	return q.SHA256
}

// CheckCapabilities holds every capability flag in the catalog against the
// certification reports. It runs in every mode, not only -release: unlike
// a TODO-verify hash, a flag has no draft state. It is true because a
// report in this repository says so, or it is wrong, and a wrong flag
// reaches the staging catalog on the next merge to main.
//
// It reports:
//   - a flag on anything but a chat model;
//   - a true flag whose group has no passing report for the quant's
//     artifact on the policy's runtime build and every required lane;
//   - problems in certification/ itself (policy, case index, a malformed
//     report);
//   - a report that no longer describes the catalog (model gone, artifact
//     re-pinned).
//
// A passing report with the flag still false is not an issue: setting it
// is a reviewed change (`certify apply`).
func CheckCapabilities(root string, manifests []loadedManifest) ([]string, error) {
	store, issues, err := certification.Load(root)
	if err != nil {
		return nil, err
	}
	pinned := map[[2]string]string{}
	for _, m := range manifests {
		chat := m.effectiveKind() == kindChat
		for _, q := range m.Quants {
			if quantVerified(q) {
				pinned[[2]string{m.ID, q.Quant}] = quantSHA(q)
			}
			if q.Capabilities == nil {
				continue
			}
			if !chat {
				issues = append(issues, fmt.Sprintf("%s: quant %s: capabilities are for chat models; this is a %s model", m.Path, q.Quant, m.effectiveKind()))
				continue
			}
			if !q.Capabilities.any() {
				continue
			}
			if !quantVerified(q) {
				issues = append(issues, fmt.Sprintf("%s: quant %s: capabilities need a pinned artifact: a report is keyed by its sha256", m.Path, q.Quant))
				continue
			}
			v := store.Verdict(m.ID, q.Quant, quantSHA(q))
			set := q.Capabilities.flags()
			for _, g := range certification.Groups {
				if set[g] && !v.Flags[g] {
					issues = append(issues, fmt.Sprintf("%s: quant %s: capabilities.%s is true but not certified: %s", m.Path, q.Quant, g, v.Why[g]))
				}
			}
		}
	}
	issues = append(issues, store.StaleReports(func(model, quant string) (string, bool) {
		sha, ok := pinned[[2]string{model, quant}]
		return sha, ok
	})...)
	return issues, nil
}
