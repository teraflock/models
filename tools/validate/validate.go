package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
	"github.com/teraflock/models/tools/validate/certification"
	"gopkg.in/yaml.v3"
)

// Manifest mirrors schema/manifest.schema.json for cross-checks.
type Manifest struct {
	ID            string  `yaml:"id"`
	DisplayName   string  `yaml:"display_name"`
	Family        string  `yaml:"family"`
	ParamsB       float64 `yaml:"params_b"`
	ActiveParamsB float64 `yaml:"active_params_b"`
	Architecture  string  `yaml:"architecture"` // dense|moe|"" (see moeNameRE)
	License       License `yaml:"license"`
	PayoutClass   string  `yaml:"payout_class"`
	ContextLength int     `yaml:"context_length"`
	Embeddings    bool    `yaml:"embeddings"`
	// Decision marks a typed decision model served via /v1/systemone (no
	// generated tokens). Optional in YAML, default false; mutually exclusive
	// with Embeddings. Mirrors flock.types.v1.ModelSpec.decision.
	Decision bool `yaml:"decision"`
	// Kind says what the model is for (chat|embedding|decision|speech|image;
	// "" means "as Embeddings / Decision say"). Runtime is the runtime
	// family that serves it ("" means llamacpp; see runtimeKinds). Speech
	// and Image are the request limits and unit price of a media model.
	// All four mirror flock.types.v1.ModelSpec and are checked in media.go.
	Kind          string  `yaml:"kind"`
	Runtime       string  `yaml:"runtime"`
	Speech        *Speech `yaml:"speech"`
	Image         *Image  `yaml:"image"`
	FingerprintID string  `yaml:"fingerprint_set_id"`
	// Pricing is USD per million tokens, split input/output, plus the share
	// of the charge paid to the node — all fixed per class by SPEC §7.
	PriceIn     float64 `yaml:"price_in_per_mtok"`
	PriceOut    float64 `yaml:"price_out_per_mtok"`
	PayoutShare float64 `yaml:"payout_share"`
	SourceRepo  string  `yaml:"source_repo"`
	Quants      []Quant `yaml:"quants"`
}

type License struct {
	Name  string `yaml:"name"`
	URL   string `yaml:"url"`
	Notes string `yaml:"notes"`
}

type Quant struct {
	Quant       string `yaml:"quant"`
	ArtifactURL string `yaml:"artifact_url"` // single-file quants only
	SHA256      string `yaml:"sha256"`       // single-file quants only
	// SizeBytes is the total download: the single file or the sum of Parts
	// (mmproj excluded). Readers that predate Parts keep budgeting on it.
	SizeBytes int64 `yaml:"size_bytes"`
	// OnDemandBytes is the part of SizeBytes the runtime reads from disk
	// as it needs it and never holds whole in memory (a row-lookup table
	// such as Qwen4's per_layer_token_embd). The memory floors are judged
	// against the rest. 0 = the whole artifact is held in memory.
	OnDemandBytes int64 `yaml:"on_demand_bytes"`
	// Parts is the sharded alternative to ArtifactURL/SHA256: every
	// -NNNNN-of-NNNNN shard, in series order, each pinned.
	Parts []Part `yaml:"parts"`
	// Mmproj is the optional vision projector sidecar (llama-server
	// --mmproj), pinned like a part, not counted in SizeBytes.
	Mmproj *Part `yaml:"mmproj"`
	// Files are the further files an image model needs (the VAE and its
	// text encoders), each pinned, not counted in SizeBytes.
	Files     []File              `yaml:"files"`
	MinVRAMMB int64               `yaml:"min_vram_mb"`
	MinRAMMB  int64               `yaml:"min_ram_mb"`
	TokS      map[string]Envelope `yaml:"tok_s_estimates"`
	// Capabilities are the certified capability flags of this quant
	// (capabilities.go). Absent means none.
	Capabilities *Capabilities `yaml:"capabilities"`
	Notes        string        `yaml:"notes"`
}

// Part is one pinned file of a multi-file artifact. Field names match
// flock.types.v1.ArtifactPart so nothing is renamed between YAML, the
// flat JSON and the wire.
type Part struct {
	URL       string `yaml:"url" json:"url"`
	SHA256    string `yaml:"sha256" json:"sha256"`
	SizeBytes int64  `yaml:"size_bytes" json:"size_bytes"`
}

type Envelope struct {
	Min float64 `yaml:"min"`
	Max float64 `yaml:"max"`
}

// FingerprintSet mirrors schema/fingerprint-prompts.schema.json.
type FingerprintSet struct {
	ID          string      `yaml:"id"`
	Kind        string      `yaml:"kind"`
	Description string      `yaml:"description"`
	Defaults    *FPDefaults `yaml:"defaults"`
	Prompts     []FPPrompt  `yaml:"prompts"`
}

type FPDefaults struct {
	Temperature float64 `yaml:"temperature"`
	TopP        float64 `yaml:"top_p"`
	Seed        int     `yaml:"seed"`
	MaxTokens   int     `yaml:"max_tokens"`
}

type FPPrompt struct {
	ID        string `yaml:"id"`
	Category  string `yaml:"category"`
	Prompt    string `yaml:"prompt"`
	Input     string `yaml:"input"`
	MaxTokens int    `yaml:"max_tokens"`
	// State and Questions are the decision-probe payload, in the public
	// /v1/systemone request shape. They stay yaml.Nodes because key order is
	// part of that contract (questions and options reach the model in the
	// order written) and a Go map would lose it.
	State     yaml.Node `yaml:"state"`
	Questions yaml.Node `yaml:"questions"`
}

// Limits on a decision probe. The first four are the public /v1/systemone
// contract (proto design note 2026-10-03-decision-models); the last is
// tighter than the contract's 255 on purpose: one probe set has to run on
// every decision model in the catalog, and the smallest native option
// limit among them is Julia-1's 20.
const (
	decisionMaxQuestions    = 64
	decisionMinOptions      = 2
	decisionMinScoreLevels  = 2
	decisionMaxScoreLevels  = 10
	decisionMaxProbeOptions = 20
)

// pricing is one SPEC §7 row: interactive USD per million input and
// output tokens, and the share of the charge paid to the node. Batch is
// 0.5× of both prices and is not a manifest field.
type pricing struct {
	In, Out float64
	Share   float64
}

// classPricing is the SPEC §7 table (2026-09-12) keyed by payout_class.
var classPricing = map[string]pricing{
	"nano":  {0.014, 0.030, 0.40},
	"small": {0.018, 0.036, 0.45},
	"mid":   {0.075, 0.29, 0.65},
	"large": {0.105, 0.34, 0.72},
	"xl":    {0.30, 0.97, 0.75},
}

// embeddingPricing overrides the class table for embeddings-flagged models
// (SPEC §7: embeddings are priced on input tokens; they produce none).
//
// Decision models have NO override (SPEC §7 "Decision models"): they are
// billed on input tokens at their class's input rate and payout share, so a
// decision manifest carries its class row unchanged, output price included
// even though it never applies.
var embeddingPricing = pricing{0.004, 0.004, 0.50}

// classParamBounds validates payout_class against params_b (billions):
// nano ≤3.5, small (3.5,9], mid (9,40], large (40,150], xl >150.
// Bounds are on TOTAL params — MoE models class (and price) by total, not
// active: what the customer buys is the big model's quality, and what the
// operator must provision is the big model's memory.
var classParamBounds = map[string][2]float64{
	"nano":  {0, 3.5},
	"small": {3.5, 9},
	"mid":   {9, 40},
	"large": {40, 150},
	"xl":    {150, math.MaxFloat64},
}

var (
	// MXFP4 is gpt-oss's native (and only meaningful) quantization.
	// UD-* are unsloth's dynamic quants, accepted per model where no
	// reputable standard-named quant exists (docs#38): the manifest must
	// then source from unsloth and sit at UD-Q4 or above (see CheckManifest).
	quantNameRE = regexp.MustCompile(`^(Q[2-8]_(0|1|K_S|K_M|K_L)|IQ[1-4]_(XXS|XS|S|M|NL)|UD-Q[2-8]_K_(S|M|L|XL)|MXFP4|F16|BF16|F32)$`)
	// udQuantRE splits an accepted UD-* name into its bit width.
	udQuantRE = regexp.MustCompile(`^UD-Q([2-8])_K_`)
	sha256RE  = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

const shaPlaceholder = "TODO-verify"

// seriesRE matches the basename of one shard of a llama.cpp sharded GGUF:
// <prefix>-<index>-of-<count>.gguf with five-digit zero-padded numbers.
// llama.cpp derives the sibling names from exactly this pattern, so the
// catalog must preserve it verbatim.
var seriesRE = regexp.MustCompile(`^(.+)-(\d{5})-of-(\d{5})\.gguf$`)

// mmprojRE matches the basename of a vision projector sidecar.
var mmprojRE = regexp.MustCompile(`^mmproj.*\.gguf$`)

// CompositeSHA256 is the single "quant sha" of a multi-part artifact: the
// hex sha256 over the concatenation of the lowercase-hex part hashes in
// series order, with no separators. The proto design note
// (proto/docs/design-notes/2026-09-08-sharded-artifacts.md) fixes this
// definition; the control-plane registry and flockd compute the same value
// so DispatchRequest.quant_sha256 pinning keeps meaning for sharded
// models. It is derived, never hand-written into a manifest, and is only
// meaningful when every part hash is real (no TODO-verify).
func CompositeSHA256(parts []Part) string {
	hashes := make([]string, len(parts))
	for i, p := range parts {
		hashes[i] = p.SHA256
	}
	// One definition, shared with the certification suite, whose reports
	// are keyed by this value.
	return certification.CompositeSHA256(hashes)
}

// moeNameRE is the naming convention every Mixture-of-Experts release in
// the catalog follows: a "-a<N>b" active-parameter suffix (30b-a3b,
// 80b-a3b, 26b-a4b, 35b-a3b). gpt-oss-style names carry no such hint,
// which is what the explicit `architecture: moe` field is for.
var moeNameRE = regexp.MustCompile(`(?i)-a\d+(\.\d+)?b\b`)

// looksMoE reports whether the id or upstream repo name signals a
// Mixture-of-Experts model.
func looksMoE(m Manifest) bool {
	for _, s := range []string{m.ID, m.SourceRepo} {
		if moeNameRE.MatchString(s) || strings.Contains(strings.ToLower(s), "moe") {
			return true
		}
	}
	return false
}

// Run validates the whole repo rooted at root and returns human-readable
// issues. A non-nil error means the repo could not be validated at all
// (missing schema, unreadable dirs); issues mean the content is wrong.
func Run(root string) ([]string, error) { return RunWith(root, Options{}) }

// Options selects what RunWith enforces beyond the always-on checks.
type Options struct {
	// Release additionally rejects every TODO-verify placeholder. Branch
	// validation accepts the placeholder because a hash must never be
	// invented (a real one comes from the artifact host or not at all);
	// the release catalog — catalog/catalog.json, read by every fresh
	// install — must only carry artifacts a node can verify, so a
	// placeholder anywhere is a hard failure there.
	Release bool
}

// RunWith is Run with Options; see Options.Release for the release gate.
func RunWith(root string, opts Options) ([]string, error) {
	var issues []string

	manifestSchema, err := compileSchema(filepath.Join(root, "schema", "manifest.schema.json"))
	if err != nil {
		return nil, fmt.Errorf("compile manifest schema: %w", err)
	}
	fpSchema, err := compileSchema(filepath.Join(root, "schema", "fingerprint-prompts.schema.json"))
	if err != nil {
		return nil, fmt.Errorf("compile fingerprint schema: %w", err)
	}

	// Fingerprint sets first: manifests reference them.
	sets := map[string]FingerprintSet{}
	fpDir := filepath.Join(root, "fingerprints", "prompts")
	fpFiles, err := filepath.Glob(filepath.Join(fpDir, "*.yaml"))
	if err != nil {
		return nil, err
	}
	if len(fpFiles) == 0 {
		issues = append(issues, fmt.Sprintf("%s: no fingerprint prompt sets found", fpDir))
	}
	for _, path := range fpFiles {
		raw, generic, err := loadYAML(path)
		if err != nil {
			issues = append(issues, fmt.Sprintf("%s: %v", path, err))
			continue
		}
		if err := fpSchema.Validate(generic); err != nil {
			issues = append(issues, fmt.Sprintf("%s: schema: %v", path, err))
			continue
		}
		var set FingerprintSet
		if err := yaml.Unmarshal(raw, &set); err != nil {
			issues = append(issues, fmt.Sprintf("%s: %v", path, err))
			continue
		}
		for _, is := range CheckFingerprintSet(set) {
			issues = append(issues, fmt.Sprintf("%s: %s", path, is))
		}
		if want := strings.TrimSuffix(filepath.Base(path), ".yaml"); set.ID != want {
			issues = append(issues, fmt.Sprintf("%s: set id %q does not match filename (want %q)", path, set.ID, want))
		}
		sets[set.ID] = set
	}

	// Catalog manifests.
	catDir := filepath.Join(root, "catalog")
	catFiles, err := filepath.Glob(filepath.Join(catDir, "*.yaml"))
	if err != nil {
		return nil, err
	}
	if len(catFiles) == 0 {
		issues = append(issues, fmt.Sprintf("%s: no catalog manifests found", catDir))
	}
	seen := map[string]string{}
	var loaded []loadedManifest
	for _, path := range catFiles {
		raw, generic, err := loadYAML(path)
		if err != nil {
			issues = append(issues, fmt.Sprintf("%s: %v", path, err))
			continue
		}
		if err := manifestSchema.Validate(generic); err != nil {
			issues = append(issues, fmt.Sprintf("%s: schema: %v", path, err))
			continue
		}
		var m Manifest
		if err := yaml.Unmarshal(raw, &m); err != nil {
			issues = append(issues, fmt.Sprintf("%s: %v", path, err))
			continue
		}
		if prev, dup := seen[m.ID]; dup {
			issues = append(issues, fmt.Sprintf("%s: duplicate model id %q (also in %s)", path, m.ID, prev))
		}
		seen[m.ID] = path
		if want := strings.TrimSuffix(filepath.Base(path), ".yaml"); m.ID != want {
			issues = append(issues, fmt.Sprintf("%s: model id %q does not match filename (want %q)", path, m.ID, want))
		}
		for _, is := range CheckManifest(m, sets) {
			issues = append(issues, fmt.Sprintf("%s: %s", path, is))
		}
		loaded = append(loaded, loadedManifest{Path: path, Manifest: m})
		if opts.Release {
			rel := ReleaseIssues(m)
			// Catch-all for a placeholder the struct walk cannot see (a
			// field the Manifest type does not decode): the literal must
			// not survive into a release in any position.
			if len(rel) == 0 && strings.Contains(string(raw), shaPlaceholder) {
				rel = append(rel, fmt.Sprintf("release: %q appears outside a sha256 field", shaPlaceholder))
			}
			for _, is := range rel {
				issues = append(issues, fmt.Sprintf("%s: %s", path, is))
			}
		}
	}

	// Capability flags against the certification reports (capabilities.go).
	capIssues, err := CheckCapabilities(root, loaded)
	if err != nil {
		return nil, fmt.Errorf("certification: %w", err)
	}
	issues = append(issues, capIssues...)
	return issues, nil
}

// ReleaseIssues lists every placeholder that keeps a manifest out of a
// release: a TODO-verify sha256 on a single-file quant, on any part, on
// an mmproj sidecar, or on any of a media model's files. It reports
// position, never the surrounding data, so a failing release run tells
// the author exactly which hashes to fetch from the artifact host.
func ReleaseIssues(m Manifest) []string {
	var issues []string
	for _, q := range m.Quants {
		pfx := fmt.Sprintf("release: quant %s", q.Quant)
		if len(q.Parts) == 0 && q.SHA256 == shaPlaceholder {
			issues = append(issues, fmt.Sprintf("%s: sha256 is %q — fetch the real hash before releasing", pfx, shaPlaceholder))
		}
		for i, p := range q.Parts {
			if p.SHA256 == shaPlaceholder {
				issues = append(issues, fmt.Sprintf("%s: parts[%d] (%s) sha256 is %q — fetch the real hash before releasing", pfx, i, path.Base(p.URL), shaPlaceholder))
			}
		}
		if q.Mmproj != nil && q.Mmproj.SHA256 == shaPlaceholder {
			issues = append(issues, fmt.Sprintf("%s: mmproj sha256 is %q — fetch the real hash before releasing", pfx, shaPlaceholder))
		}
		for i, f := range q.Files {
			if f.SHA256 == shaPlaceholder {
				issues = append(issues, fmt.Sprintf("%s: files[%d] (%s) sha256 is %q — fetch the real hash before releasing", pfx, i, f.Role, shaPlaceholder))
			}
		}
	}
	return issues
}

// CheckManifest runs all cross-checks that the JSON Schema cannot express.
// sets maps fingerprint set id -> set (pass nil to skip reference checks).
func CheckManifest(m Manifest, sets map[string]FingerprintSet) []string {
	var issues []string

	// payout_class vs params_b.
	if b, ok := classParamBounds[m.PayoutClass]; !ok {
		issues = append(issues, fmt.Sprintf("unknown payout_class %q", m.PayoutClass))
	} else if m.ParamsB <= b[0] || m.ParamsB > b[1] {
		issues = append(issues, fmt.Sprintf("payout_class %q does not fit params_b=%.3g (expected (%g, %g])",
			m.PayoutClass, m.ParamsB, b[0], b[1]))
	}

	// MoE sanity: active params, when declared, must be a strict subset of
	// total. (The trust engine's timing envelopes key on this — see the
	// schema's active_params_b description.)
	if m.ActiveParamsB > 0 && m.ActiveParamsB >= m.ParamsB {
		issues = append(issues, fmt.Sprintf("active_params_b=%.3g must be < params_b=%.3g",
			m.ActiveParamsB, m.ParamsB))
	}

	// MoE manifests must declare active_params_b (models#1): without it
	// the trust engine judges an MoE by its total size, reads every honest
	// node serving it as impossibly fast, and five consecutive timing
	// flags slash. Two signals catch the omission — the explicit
	// `architecture` field, and the -a<N>b naming convention.
	switch m.Architecture {
	case "", "dense", "moe":
	default:
		issues = append(issues, fmt.Sprintf("architecture %q must be dense or moe", m.Architecture))
	}
	switch {
	case m.Architecture == "moe" && m.ActiveParamsB <= 0:
		issues = append(issues, "architecture: moe requires active_params_b (parameters active per token); "+
			"the trust engine's timing envelopes will misjudge honest nodes without it")
	case m.Architecture == "dense" && m.ActiveParamsB > 0:
		issues = append(issues, fmt.Sprintf("architecture: dense must not set active_params_b=%.3g "+
			"(drop the field, or set architecture: moe)", m.ActiveParamsB))
	case m.Architecture == "" && m.ActiveParamsB <= 0 && looksMoE(m):
		issues = append(issues, "looks like a Mixture-of-Experts model (id suffix -aNb) but has no active_params_b; "+
			"the trust engine's timing envelopes will misjudge honest nodes — add active_params_b (and architecture: moe)")
	}

	// A model is served from exactly one endpoint family: chat/completions,
	// /v1/embeddings or /v1/systemone (ModelSpec.embeddings and .decision
	// are mutually exclusive on the wire too).
	if m.Embeddings && m.Decision {
		issues = append(issues, "embeddings and decision are mutually exclusive — a model is served via /v1/embeddings or /v1/systemone, not both")
	}

	// kind, runtime and the speech / image blocks (media.go). A speech or
	// image model takes its own pricing, fingerprint and quant rules from
	// there; everything below that is per-token or llama.cpp-specific is
	// skipped for it.
	issues = append(issues, checkKind(m)...)
	media := m.isMedia()
	if media {
		issues = append(issues, checkMediaManifest(m)...)
	}

	// Pricing table (SPEC §7): input and output price and the payout share
	// are fixed per class; a manifest copies them, never sets them. Decision
	// models take the class row as it stands (see embeddingPricing).
	want := classPricing[m.PayoutClass]
	if m.Embeddings {
		want = embeddingPricing
	}
	if !media && (!almostEq(m.PriceIn, want.In) || !almostEq(m.PriceOut, want.Out) || !almostEq(m.PayoutShare, want.Share)) {
		issues = append(issues, fmt.Sprintf(
			"pricing (in=%g, out=%g, payout_share=%g) does not match §7 table for class %q embeddings=%v decision=%v (want in=%g, out=%g, payout_share=%g)",
			m.PriceIn, m.PriceOut, m.PayoutShare, m.PayoutClass, m.Embeddings, m.Decision, want.In, want.Out, want.Share))
	}
	if m.PayoutShare <= 0 || m.PayoutShare >= 1 {
		issues = append(issues, fmt.Sprintf("payout_share %g must be strictly between 0 and 1", m.PayoutShare))
	}

	// unsloth UD-* dynamic quants (docs#38): a per-model exception where no
	// reputable standard-named quant exists — sourced from unsloth, and at
	// UD-Q4 or above so the class price buys class quality.
	for _, q := range m.Quants {
		ud := udQuantRE.FindStringSubmatch(q.Quant)
		if ud == nil {
			continue
		}
		if !strings.HasPrefix(strings.ToLower(m.SourceRepo), "https://huggingface.co/unsloth/") {
			issues = append(issues, fmt.Sprintf("quant %s: UD-* dynamic quants must come from an unsloth/* source_repo (got %q)", q.Quant, m.SourceRepo))
		}
		if bits, _ := strconv.Atoi(ud[1]); bits < 4 {
			issues = append(issues, fmt.Sprintf("quant %s: below the UD-Q4 quality floor — sub-Q4 dynamic quants are not sold at the class price", q.Quant))
		}
	}

	// Fingerprint set reference + kind match. Speech and image models have
	// no fingerprint set (checkMediaManifest refuses one).
	if sets != nil && !media {
		set, ok := sets[m.FingerprintID]
		if !ok {
			issues = append(issues, fmt.Sprintf("fingerprint_set_id %q has no file in fingerprints/prompts/", m.FingerprintID))
		} else {
			wantKind := "generation"
			switch {
			case m.Embeddings:
				wantKind = "embedding"
			case m.Decision:
				wantKind = "decision"
			}
			if set.Kind != wantKind {
				issues = append(issues, fmt.Sprintf("fingerprint set %q has kind %q, model requires %q", m.FingerprintID, set.Kind, wantKind))
			}
		}
	}

	// Per-quant checks.
	quantSeen := map[string]bool{}
	for _, q := range m.Quants {
		prefix := fmt.Sprintf("quant %s", q.Quant)
		if quantSeen[q.Quant] {
			issues = append(issues, fmt.Sprintf("%s: duplicate quant entry", prefix))
		}
		quantSeen[q.Quant] = true
		if media {
			issues = append(issues, prefixAll(prefix, CheckMediaQuant(q, m.Kind))...)
			continue
		}
		issues = append(issues, prefixAll(prefix, CheckQuant(q))...)
		if len(q.Files) > 0 {
			issues = append(issues, fmt.Sprintf("%s: files are the further files of an image model — %s models have none (a vision projector goes in mmproj)", prefix, m.effectiveKind()))
		}
	}
	return issues
}

// CheckQuant validates one quant entry: naming, URL consistency, sha256
// shape, and min_vram/min_ram sanity relative to the artifact size.
func CheckQuant(q Quant) []string {
	var issues []string

	if !quantNameRE.MatchString(q.Quant) {
		issues = append(issues, fmt.Sprintf("quant name %q is not a canonical llama.cpp quant name", q.Quant))
	}
	if len(q.Parts) == 0 {
		issues = append(issues, checkSingleFile(q)...)
	} else {
		issues = append(issues, checkParts(q)...)
	}
	if q.Mmproj != nil {
		issues = append(issues, prefixAll("mmproj", checkMmproj(*q.Mmproj))...)
	}

	// min_vram sanity: the artifact must fit, with headroom for KV cache, and
	// must not be absurdly padded (>4x artifact size suggests a typo).
	// size_bytes is the total across parts (checkParts enforces the sum), so
	// a sharded model is judged on what it actually occupies in memory.
	//
	// on_demand_bytes is the one exception to "the artifact must fit": the
	// bytes a runtime reads from disk as it needs them are not held in
	// memory, so the floors are judged against the rest. The figure has to
	// leave something to load.
	sizeMB := (q.SizeBytes + (1 << 20) - 1) >> 20
	heldMB, held := sizeMB, "artifact size"
	switch {
	case q.OnDemandBytes < 0:
		issues = append(issues, fmt.Sprintf("on_demand_bytes %d is negative", q.OnDemandBytes))
	case q.OnDemandBytes > 0 && q.OnDemandBytes >= q.SizeBytes:
		issues = append(issues, fmt.Sprintf("on_demand_bytes %d is not smaller than size_bytes %d — nothing would be left to load", q.OnDemandBytes, q.SizeBytes))
	case q.OnDemandBytes > 0:
		heldMB = (q.SizeBytes - q.OnDemandBytes + (1 << 20) - 1) >> 20
		held = "artifact size less on_demand_bytes"
	}
	if q.MinVRAMMB < heldMB {
		issues = append(issues, fmt.Sprintf("min_vram_mb %d is below the %s (%d MB) — model cannot fit", q.MinVRAMMB, held, heldMB))
	}
	if q.MinVRAMMB > sizeMB*4 {
		issues = append(issues, fmt.Sprintf("min_vram_mb %d is more than 4x the artifact size (%d MB) — suspicious", q.MinVRAMMB, sizeMB))
	}
	if q.MinRAMMB < heldMB {
		issues = append(issues, fmt.Sprintf("min_ram_mb %d is below the %s (%d MB) — CPU/unified serving cannot fit", q.MinRAMMB, held, heldMB))
	}

	for hw, env := range q.TokS {
		if env.Min <= 0 || env.Max <= 0 || env.Min > env.Max {
			issues = append(issues, fmt.Sprintf("tok_s_estimates[%s]: invalid envelope min=%g max=%g", hw, env.Min, env.Max))
		}
	}
	return issues
}

// checkSingleFile validates the artifact_url/sha256 pair of a quant that
// has no parts.
func checkSingleFile(q Quant) []string {
	var issues []string
	if !strings.Contains(strings.ToLower(q.ArtifactURL), strings.ToLower(q.Quant)) {
		issues = append(issues, fmt.Sprintf("artifact_url %q does not contain quant name %q", q.ArtifactURL, q.Quant))
	}
	if !strings.HasSuffix(q.ArtifactURL, ".gguf") {
		issues = append(issues, fmt.Sprintf("artifact_url %q is not a .gguf file", q.ArtifactURL))
	}
	// Someone catalogued shard 1 of a sharded release alone: llama.cpp
	// would look for the siblings and flockd would never download them.
	if seriesRE.MatchString(path.Base(q.ArtifactURL)) {
		issues = append(issues, fmt.Sprintf("artifact_url %q is one shard of a sharded GGUF — list every shard under parts instead", q.ArtifactURL))
	}
	if q.SHA256 != shaPlaceholder && !sha256RE.MatchString(q.SHA256) {
		issues = append(issues, fmt.Sprintf("sha256 %q is neither 64 lowercase hex chars nor %q", q.SHA256, shaPlaceholder))
	}
	if msg := checkPinnedRev(q.ArtifactURL); msg != "" {
		issues = append(issues, "artifact_url "+msg)
	}
	return issues
}

// commitRevRE is a full Hugging Face commit id.
var commitRevRE = regexp.MustCompile(`^[0-9a-f]{40}$`)

// checkPinnedRev returns a message when a Hugging Face download URL
// follows a branch or tag instead of naming a commit. Publishers re-upload
// a GGUF under the same name, and resolve/main then serves a file the
// pinned sha256 no longer matches, so every fresh download fails
// verification until someone re-pins. A commit URL keeps serving the file
// that was hashed. URLs on other hosts are not judged here.
func checkPinnedRev(raw string) string {
	loc, ok := parseHFResolve(raw)
	if !ok || commitRevRE.MatchString(loc.Rev) {
		return ""
	}
	return fmt.Sprintf("%q follows the moving revision %q: name the 40-hex commit instead (the sha field of https://huggingface.co/api/models/%s/revision/%s), so an upstream re-upload cannot change the file under the pinned sha256",
		raw, loc.Rev, loc.Repo, loc.Rev)
}

// checkParts validates a sharded quant: no single-file fields, every part
// pinned, the -NNNNN-of-NNNNN series complete and in order in one
// directory, and size_bytes equal to the sum of the parts.
func checkParts(q Quant) []string {
	var issues []string
	if q.ArtifactURL != "" || q.SHA256 != "" {
		issues = append(issues, "parts and artifact_url/sha256 are mutually exclusive — a sharded quant carries only parts")
	}
	if len(q.Parts) < 2 {
		issues = append(issues, "parts needs at least 2 entries — a single file belongs in artifact_url")
	}

	var (
		sum        int64
		wantN      int
		wantPrefix string
		wantDir    string
	)
	for i, p := range q.Parts {
		pfx := fmt.Sprintf("parts[%d]", i)
		sum += p.SizeBytes
		if p.SizeBytes <= 0 {
			issues = append(issues, fmt.Sprintf("%s: size_bytes must be positive", pfx))
		}
		if p.SHA256 != shaPlaceholder && !sha256RE.MatchString(p.SHA256) {
			issues = append(issues, fmt.Sprintf("%s: sha256 %q is neither 64 lowercase hex chars nor %q", pfx, p.SHA256, shaPlaceholder))
		}
		if !strings.Contains(strings.ToLower(p.URL), strings.ToLower(q.Quant)) {
			issues = append(issues, fmt.Sprintf("%s: url %q does not contain quant name %q", pfx, p.URL, q.Quant))
		}
		if msg := checkPinnedRev(p.URL); msg != "" {
			issues = append(issues, fmt.Sprintf("%s: url %s", pfx, msg))
		}
		dir, base := splitURL(p.URL)
		m := seriesRE.FindStringSubmatch(base)
		if m == nil {
			issues = append(issues, fmt.Sprintf("%s: url basename %q is not of the form <name>-NNNNN-of-NNNNN.gguf", pfx, base))
			continue
		}
		idx, _ := strconv.Atoi(m[2])
		n, _ := strconv.Atoi(m[3])
		if i == 0 {
			wantN, wantPrefix, wantDir = n, m[1], dir
			if n != len(q.Parts) {
				issues = append(issues, fmt.Sprintf("series says %d parts (-of-%s) but %d are listed", n, m[3], len(q.Parts)))
			}
		} else {
			if n != wantN {
				issues = append(issues, fmt.Sprintf("%s: series count -of-%s differs from parts[0] (-of-%05d)", pfx, m[3], wantN))
			}
			if m[1] != wantPrefix {
				issues = append(issues, fmt.Sprintf("%s: basename prefix %q differs from parts[0] (%q)", pfx, m[1], wantPrefix))
			}
			if dir != wantDir {
				issues = append(issues, fmt.Sprintf("%s: %q is not in the same directory as parts[0] (%q)", pfx, p.URL, wantDir))
			}
		}
		if idx != i+1 {
			issues = append(issues, fmt.Sprintf("%s: expected shard %05d, got %s — parts must be listed in series order with no gaps", pfx, i+1, m[2]))
		}
	}
	if sum != q.SizeBytes {
		issues = append(issues, fmt.Sprintf("size_bytes %d is not the sum of parts (%d)", q.SizeBytes, sum))
	}
	return issues
}

// checkMmproj validates the vision projector sidecar's shape and pin.
func checkMmproj(p Part) []string {
	var issues []string
	_, base := splitURL(p.URL)
	if !mmprojRE.MatchString(base) {
		issues = append(issues, fmt.Sprintf("url basename %q is not an mmproj*.gguf projector file", base))
	}
	if p.SHA256 != shaPlaceholder && !sha256RE.MatchString(p.SHA256) {
		issues = append(issues, fmt.Sprintf("sha256 %q is neither 64 lowercase hex chars nor %q", p.SHA256, shaPlaceholder))
	}
	if p.SizeBytes <= 0 {
		issues = append(issues, "size_bytes must be positive")
	}
	if msg := checkPinnedRev(p.URL); msg != "" {
		issues = append(issues, "url "+msg)
	}
	return issues
}

// splitURL returns the URL with its last path element removed and that
// last element, so two parts can be compared for "same directory".
func splitURL(raw string) (dir, base string) {
	u, err := url.Parse(raw)
	if err != nil || u.Path == "" {
		return path.Dir(raw), path.Base(raw)
	}
	dir = u.Scheme + "://" + u.Host + path.Dir(u.Path)
	return dir, path.Base(u.Path)
}

// CheckFingerprintSet validates determinism requirements and prompt shape
// beyond what the schema enforces.
func CheckFingerprintSet(s FingerprintSet) []string {
	var issues []string
	if s.Kind == "generation" {
		if s.Defaults == nil {
			issues = append(issues, "generation set missing defaults")
		} else {
			if s.Defaults.Temperature != 0 {
				issues = append(issues, fmt.Sprintf("generation set must use temperature 0, got %g", s.Defaults.Temperature))
			}
			if s.Defaults.MaxTokens <= 0 || s.Defaults.MaxTokens > 128 {
				issues = append(issues, fmt.Sprintf("defaults.max_tokens %d out of (0,128]", s.Defaults.MaxTokens))
			}
		}
	}
	if s.Kind == "decision" && s.Defaults != nil {
		issues = append(issues, "decision set must not set defaults — nothing is decoded, so there are no decode parameters")
	}
	ids := map[string]bool{}
	for _, p := range s.Prompts {
		if ids[p.ID] {
			issues = append(issues, fmt.Sprintf("duplicate prompt id %q", p.ID))
		}
		ids[p.ID] = true
		if s.Kind != "decision" && (p.State.Kind != 0 || p.Questions.Kind != 0) {
			issues = append(issues, fmt.Sprintf("prompt %q: %s prompts must not set 'state'/'questions'", p.ID, s.Kind))
		}
		switch s.Kind {
		case "decision":
			if p.Prompt != "" || p.Input != "" || p.MaxTokens != 0 {
				issues = append(issues, fmt.Sprintf("prompt %q: decision probes carry only 'state' and 'questions' (no prompt/input/max_tokens)", p.ID))
			}
			issues = append(issues, prefixAll(fmt.Sprintf("prompt %q", p.ID), checkDecisionProbe(p))...)
		case "generation":
			if p.Prompt == "" {
				issues = append(issues, fmt.Sprintf("prompt %q: generation prompts need a non-empty 'prompt'", p.ID))
			}
			if p.Input != "" {
				issues = append(issues, fmt.Sprintf("prompt %q: generation prompts must not set 'input'", p.ID))
			}
		case "embedding":
			if p.Input == "" {
				issues = append(issues, fmt.Sprintf("prompt %q: embedding probes need a non-empty 'input'", p.ID))
			}
			if p.Prompt != "" {
				issues = append(issues, fmt.Sprintf("prompt %q: embedding probes must not set 'prompt'", p.ID))
			}
		}
	}
	return issues
}

// checkDecisionProbe validates a decision probe against the public
// /v1/systemone request contract, reading the YAML in document order: a
// non-empty state, 1..64 uniquely named questions, and per type the
// criteria the gateway would accept. A probe the gateway would reject can
// never be replayed, so it must not get into a set.
func checkDecisionProbe(p FPPrompt) []string {
	var issues []string

	switch st := &p.State; {
	case st.Kind == 0:
		issues = append(issues, "decision probes need a 'state'")
	case st.Kind == yaml.ScalarNode && (st.Tag != "!!str" || strings.TrimSpace(st.Value) == ""):
		issues = append(issues, "state must be a non-empty string, object or array")
	case st.Kind != yaml.ScalarNode && len(st.Content) == 0:
		issues = append(issues, "state must not be an empty object or array")
	}

	qs := &p.Questions
	if qs.Kind != yaml.MappingNode {
		return append(issues, "decision probes need 'questions': a mapping of question id to question")
	}
	n := len(qs.Content) / 2
	if n < 1 || n > decisionMaxQuestions {
		issues = append(issues, fmt.Sprintf("questions has %d entries, want 1..%d", n, decisionMaxQuestions))
	}
	seen := map[string]bool{}
	for i := 0; i+1 < len(qs.Content); i += 2 {
		id, q := qs.Content[i].Value, qs.Content[i+1]
		pfx := "questions." + id
		if id == "" {
			issues = append(issues, "questions: empty question id")
		}
		if seen[id] {
			issues = append(issues, fmt.Sprintf("%s: duplicate question id", pfx))
		}
		seen[id] = true
		issues = append(issues, prefixAll(pfx, checkDecisionQuestion(q))...)
	}
	return issues
}

// checkDecisionQuestion validates one question node: type, instructions,
// and the criteria shape its type requires.
func checkDecisionQuestion(q *yaml.Node) []string {
	if q.Kind != yaml.MappingNode {
		return []string{"must be a mapping with type, instructions and criteria"}
	}
	var (
		issues       []string
		typ          string
		instructions *yaml.Node
		criteria     *yaml.Node
	)
	for i := 0; i+1 < len(q.Content); i += 2 {
		switch k, v := q.Content[i].Value, q.Content[i+1]; k {
		case "type":
			typ = v.Value
		case "instructions":
			instructions = v
		case "criteria":
			criteria = v
		default:
			issues = append(issues, fmt.Sprintf("unknown field %q (a probe carries the request only — never expected answers)", k))
		}
	}
	if instructions == nil || !isDescription(instructions) {
		issues = append(issues, "instructions must be a non-empty string, object or array")
	}
	switch typ {
	case "choice":
		if criteria == nil || criteria.Kind != yaml.MappingNode {
			return append(issues, "choice needs criteria: a mapping of option to description (or null)")
		}
		n := len(criteria.Content) / 2
		if n < decisionMinOptions || n > decisionMaxProbeOptions {
			issues = append(issues, fmt.Sprintf("choice has %d options, want %d..%d (the probe-set cap: every catalog decision model must accept it)",
				n, decisionMinOptions, decisionMaxProbeOptions))
		}
		seen := map[string]bool{}
		for i := 0; i+1 < len(criteria.Content); i += 2 {
			k, v := criteria.Content[i], criteria.Content[i+1]
			if k.Value == "" {
				issues = append(issues, "criteria: empty option key")
			}
			if seen[k.Value] {
				issues = append(issues, fmt.Sprintf("criteria: duplicate option %q", k.Value))
			}
			seen[k.Value] = true
			if !isNull(v) && !isDescription(v) {
				issues = append(issues, fmt.Sprintf("criteria.%s: description must be a non-empty string, object, array or null", k.Value))
			}
		}
	case "score":
		if criteria == nil || criteria.Kind != yaml.SequenceNode {
			return append(issues, "score needs criteria: a list of level descriptions, lowest first")
		}
		if n := len(criteria.Content); n < decisionMinScoreLevels || n > decisionMaxScoreLevels {
			issues = append(issues, fmt.Sprintf("score has %d levels, want %d..%d", n, decisionMinScoreLevels, decisionMaxScoreLevels))
		}
		for i, v := range criteria.Content {
			if !isDescription(v) {
				issues = append(issues, fmt.Sprintf("criteria[%d]: level description must be a non-empty string, object or array", i))
			}
		}
	case "noul":
		if criteria == nil {
			break
		}
		if criteria.Kind != yaml.MappingNode {
			return append(issues, `noul criteria, when present, is a mapping with exactly "true" and "false"`)
		}
		got := map[string]bool{}
		for i := 0; i+1 < len(criteria.Content); i += 2 {
			k, v := criteria.Content[i], criteria.Content[i+1]
			// An unquoted YAML true/false key is a boolean, which has no
			// JSON object-key form; the public shape needs the strings.
			if k.Tag != "!!str" || (k.Value != "true" && k.Value != "false") {
				issues = append(issues, fmt.Sprintf(`noul criteria key %q must be the quoted string "true" or "false"`, k.Value))
				continue
			}
			got[k.Value] = true
			if !isDescription(v) {
				issues = append(issues, fmt.Sprintf("criteria.%s: description must be a non-empty string, object or array", k.Value))
			}
		}
		if !got["true"] || !got["false"] || len(criteria.Content) != 4 {
			issues = append(issues, `noul criteria needs exactly a "true" and a "false" description`)
		}
	default:
		issues = append(issues, fmt.Sprintf("type %q must be choice, score or noul", typ))
	}
	return issues
}

// isDescription reports whether n is usable description text in the
// public contract: a non-empty string, or structured JSON.
func isDescription(n *yaml.Node) bool {
	switch n.Kind {
	case yaml.ScalarNode:
		return n.Tag == "!!str" && strings.TrimSpace(n.Value) != ""
	case yaml.MappingNode, yaml.SequenceNode:
		return true
	}
	return false
}

func isNull(n *yaml.Node) bool { return n.Kind == yaml.ScalarNode && n.Tag == "!!null" }

func compileSchema(path string) (*jsonschema.Schema, error) {
	c := jsonschema.NewCompiler()
	return c.Compile(path)
}

// loadYAML returns the raw bytes and a generic JSON-typed value (via a
// YAML→JSON round-trip) suitable for jsonschema validation.
func loadYAML(path string) ([]byte, any, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var v any
	if err := yaml.Unmarshal(raw, &v); err != nil {
		return nil, nil, fmt.Errorf("yaml: %w", err)
	}
	jb, err := json.Marshal(v)
	if err != nil {
		return nil, nil, fmt.Errorf("yaml->json: %w", err)
	}
	generic, err := jsonschema.UnmarshalJSON(bytes.NewReader(jb))
	if err != nil {
		return nil, nil, err
	}
	return raw, generic, nil
}

func almostEq(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func prefixAll(prefix string, in []string) []string {
	out := make([]string, 0, len(in))
	for _, s := range in {
		out = append(out, prefix+": "+s)
	}
	return out
}
