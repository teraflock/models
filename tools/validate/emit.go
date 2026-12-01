package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"gopkg.in/yaml.v3"
)

// flatModel is one entry of the catalog flockd consumes
// (flockd/internal/models/manifest.go CatalogModel): every (model, quant)
// pair flattened to a single record keyed `<id>-<quant lowercased>` — the
// same key the coordinator derives (control-plane registry.LoadCatalogDir),
// so a node, the scheduler and this repo always name a servable artifact
// identically.
type flatModel struct {
	ID            string  `json:"id"`
	DisplayName   string  `json:"display_name"`
	Family        string  `json:"family"`
	ParamsB       float64 `json:"params_b"`
	Quant         string  `json:"quant"`
	SHA256        string  `json:"sha256"`
	MinVRAMMB     int64   `json:"min_vram_mb"`
	MinRAMMB      int64   `json:"min_ram_mb"`
	License       string  `json:"license"`
	ArtifactURL   string  `json:"artifact_url"`
	SizeBytes     int64   `json:"size_bytes"`
	PayoutClass   string  `json:"payout_class"`
	ContextLength int     `json:"context_length"`
	Embeddings    bool    `json:"embeddings"`
	// Decision is always written (true or false, like Embeddings): the
	// entry is a typed decision model served via /v1/systemone. Mirrors
	// flock.types.v1.ModelSpec.decision.
	Decision bool `json:"decision"`
	// Parts is set for sharded artifacts (then ArtifactURL is empty and
	// SHA256 is the composite id, CompositeSHA256); Mmproj is the optional
	// vision projector sidecar. Both mirror flock.types.v1.ModelSpec.
	Parts  []Part `json:"parts,omitempty"`
	Mmproj *Part  `json:"mmproj,omitempty"`
	// The fields below are written only when the manifest sets them, so an
	// entry of a manifest that predates them is byte-for-byte what it was.
	// Kind and Runtime are the manifest's kind / runtime; Files, Speech and
	// Image exist on speech and image models only (proto design note
	// 2026-11-30-media-output). Speech and Image carry what a daemon needs
	// to validate a local request, not the price: like the token prices,
	// that is the control plane's.
	Kind    string      `json:"kind,omitempty"`
	Runtime string      `json:"runtime,omitempty"`
	Files   []File      `json:"files,omitempty"`
	Speech  *flatSpeech `json:"speech,omitempty"`
	Image   *flatImage  `json:"image,omitempty"`
}

// flatSpeech is a speech model's request limits in the flat catalog.
type flatSpeech struct {
	Voices     []string `json:"voices"`
	Formats    []string `json:"formats"`
	SampleRate int      `json:"sample_rate"`
}

// flatImage is an image model's request limits and fixed sampling
// settings in the flat catalog.
type flatImage struct {
	Sizes       []string `json:"sizes"`
	DefaultSize string   `json:"default_size"`
	Steps       int      `json:"steps"`
	Guidance    float64  `json:"guidance"`
	Formats     []string `json:"formats"`
}

// EmitFlat renders catalog/*.yaml as the flat JSON document published to
// the downloads bucket for nodes (models.manifest_url). Quants whose
// sha256 is still TODO-verify are skipped — a node must never be handed an
// artifact it cannot verify. For sharded quants that means every part (and
// the mmproj sidecar, if declared) must be pinned; a quant with one
// unverified part is skipped whole rather than emitted without it. The
// files of a speech or image model count the same way.
func EmitFlat(root string) ([]byte, error) { return EmitFlatWith(root, Options{}) }

// EmitFlatWith is EmitFlat with Options. In release mode an unverified
// quant is not skipped but fatal: the release catalog is all-or-nothing,
// so a placeholder can never silently shrink what production serves. (Run
// in release mode already reports the same placeholders; this is the
// second lock on the same door.)
func EmitFlatWith(root string, opts Options) ([]byte, error) {
	files, err := filepath.Glob(filepath.Join(root, "catalog", "*.yaml"))
	if err != nil {
		return nil, err
	}
	sort.Strings(files)
	var out []flatModel
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			return nil, err
		}
		var m Manifest
		if err := yaml.Unmarshal(raw, &m); err != nil {
			return nil, fmt.Errorf("%s: %w", f, err)
		}
		for _, q := range m.Quants {
			if !quantVerified(q) {
				if opts.Release {
					return nil, fmt.Errorf("%s: quant %s has an unverified hash — a release catalog cannot carry %s", f, q.Quant, shaPlaceholder)
				}
				continue
			}
			fm := flatModel{
				ID:            m.ID + "-" + lowerQuant(q.Quant),
				DisplayName:   m.DisplayName + " · " + q.Quant,
				Family:        m.Family,
				ParamsB:       m.ParamsB,
				Quant:         q.Quant,
				SHA256:        q.SHA256,
				MinVRAMMB:     q.MinVRAMMB,
				MinRAMMB:      q.MinRAMMB,
				License:       m.License.Name,
				ArtifactURL:   q.ArtifactURL,
				SizeBytes:     q.SizeBytes,
				PayoutClass:   m.PayoutClass,
				ContextLength: m.ContextLength,
				Embeddings:    m.Embeddings,
				Decision:      m.Decision,
				Mmproj:        q.Mmproj,
				Kind:          m.Kind,
				Runtime:       m.Runtime,
				Files:         q.Files,
			}
			if m.Speech != nil {
				fm.Speech = &flatSpeech{Voices: m.Speech.Voices, Formats: m.Speech.Formats, SampleRate: m.Speech.SampleRate}
			}
			if m.Image != nil {
				fm.Image = &flatImage{Sizes: m.Image.Sizes, DefaultSize: m.Image.DefaultSize, Steps: m.Image.Steps, Guidance: m.Image.Guidance, Formats: m.Image.Formats}
			}
			if len(q.Parts) > 0 {
				fm.Parts = q.Parts
				fm.SHA256 = CompositeSHA256(q.Parts)
			}
			out = append(out, fm)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no verifiable quants found under %s/catalog", root)
	}
	return json.MarshalIndent(map[string]any{"models": out}, "", "  ")
}

// quantVerified reports whether every hash a node would need to check is
// real: the single-file sha256, or every part's, plus the mmproj's if one
// is declared and that of every further file of a media model.
func quantVerified(q Quant) bool {
	if len(q.Parts) == 0 {
		if !sha256RE.MatchString(q.SHA256) {
			return false
		}
	} else {
		for _, p := range q.Parts {
			if !sha256RE.MatchString(p.SHA256) {
				return false
			}
		}
	}
	if q.Mmproj != nil && !sha256RE.MatchString(q.Mmproj.SHA256) {
		return false
	}
	for _, f := range q.Files {
		if !sha256RE.MatchString(f.SHA256) {
			return false
		}
	}
	return true
}

func lowerQuant(q string) string {
	b := []byte(q)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 32
		}
	}
	return string(b)
}
