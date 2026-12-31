package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"gopkg.in/yaml.v3"
)

// flatCatalog is the document -emit-flat writes.
//
// Models is the list every daemon reads, and it holds token models only
// (chat, embedding, decision). MediaModels holds the speech and image
// models, in the same entry shape: a daemon that predates media output
// reads `models` alone and would list a speech or image entry found there
// as a chat model, so those entries live under a key it does not read.
// The key is absent while the catalog has no media model, which keeps
// that document byte-for-byte what it was. The format has no version
// field and gains none: the separate key is the whole compatibility
// story, and an old daemon would not have checked a version anyway.
type flatCatalog struct {
	Models      []flatModel `json:"models"`
	MediaModels []flatModel `json:"media_models,omitempty"`
}

// flatModel is one entry of the catalog flockd consumes
// (flockd/internal/models/manifest.go CatalogModel): every (model, quant)
// pair flattened to a single record keyed `<id>-<quant lowercased>` — the
// same key the coordinator derives (control-plane registry.LoadCatalogDir),
// so a node, the scheduler and this repo always name a servable artifact
// identically.
type flatModel struct {
	ID          string  `json:"id"`
	DisplayName string  `json:"display_name"`
	Family      string  `json:"family"`
	ParamsB     float64 `json:"params_b"`
	Quant       string  `json:"quant"`
	SHA256      string  `json:"sha256"`
	MinVRAMMB   int64   `json:"min_vram_mb"`
	MinRAMMB    int64   `json:"min_ram_mb"`
	License     string  `json:"license"`
	ArtifactURL string  `json:"artifact_url"`
	SizeBytes   int64   `json:"size_bytes"`
	// OnDemandBytes is written only for a quant that declares it, so the
	// record of every other model is byte-for-byte what it was.
	OnDemandBytes int64  `json:"on_demand_bytes,omitempty"`
	PayoutClass   string `json:"payout_class"`
	ContextLength int    `json:"context_length"`
	Embeddings    bool   `json:"embeddings"`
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
	// Kind and Runtime are the manifest's kind / runtime; Speech and Image
	// exist on speech and image models only, Files on image models only
	// (proto design note 2026-11-30-media-output). A speech model's second
	// GGUF is its Mmproj. Speech and Image carry what a daemon needs to
	// validate a local request, not the price: like the token prices, that
	// is the control plane's.
	Kind    string      `json:"kind,omitempty"`
	Runtime string      `json:"runtime,omitempty"`
	Files   []File      `json:"files,omitempty"`
	Speech  *flatSpeech `json:"speech,omitempty"`
	Image   *flatImage  `json:"image,omitempty"`
	// Capabilities is written only for a quant with at least one certified
	// capability, and then carries all three flags (proto design note
	// 2026-12-31-tool-calling-structured-output, "Catalog capability").
	// Absent means none, which is what a reader that predates it assumes.
	Capabilities *Capabilities `json:"capabilities,omitempty"`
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
	// DistilledGuidance is present only when the manifest sets it (0 is a
	// value, hence the pointer).
	DistilledGuidance *float64 `json:"distilled_guidance,omitempty"`
	Formats           []string `json:"formats"`
}

// EmitFlat renders catalog/*.yaml as the flat JSON document published to
// the downloads bucket for nodes (models.manifest_url). Quants whose
// sha256 is still TODO-verify are skipped — a node must never be handed an
// artifact it cannot verify. For sharded quants that means every part (and
// the mmproj sidecar, if declared) must be pinned; a quant with one
// unverified part is skipped whole rather than emitted without it. The
// files of an image model count the same way.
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
	out := flatCatalog{Models: []flatModel{}}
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
				OnDemandBytes: q.OnDemandBytes,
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
				fm.Image = &flatImage{Sizes: m.Image.Sizes, DefaultSize: m.Image.DefaultSize, Steps: m.Image.Steps,
					Guidance: m.Image.Guidance, DistilledGuidance: m.Image.DistilledGuidance, Formats: m.Image.Formats}
			}
			if q.Capabilities.any() {
				c := *q.Capabilities
				fm.Capabilities = &c
			}
			if len(q.Parts) > 0 {
				fm.Parts = q.Parts
				fm.SHA256 = CompositeSHA256(q.Parts)
			}
			if m.isMedia() {
				out.MediaModels = append(out.MediaModels, fm)
			} else {
				out.Models = append(out.Models, fm)
			}
		}
	}
	if len(out.Models)+len(out.MediaModels) == 0 {
		return nil, fmt.Errorf("no verifiable quants found under %s/catalog", root)
	}
	return json.MarshalIndent(out, "", "  ")
}

// quantVerified reports whether every hash a node would need to check is
// real: the single-file sha256, or every part's, plus the mmproj's if one
// is declared (a speech model's second GGUF included) and that of every
// further file of an image model.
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
