package main

import (
	"fmt"
	"path"
	"regexp"
	"strconv"
	"strings"
)

// Media models: text-to-speech (kind speech) and image generation (kind
// image). The contract is the proto design note 2026-11-30-media-output,
// section "Catalog (teraflock/models)". They differ from every other
// manifest in three ways, and each has its rule set here:
//
//   - they run under a runtime family other than llama.cpp, from artifacts
//     that need not be GGUF, with further files beside the main one;
//   - they are priced per unit of work (input characters, output
//     megapixels), per model, not per token and per class;
//   - they have no context window, no tok/s and no fingerprint set.

// Model kinds, the values of a manifest's `kind`
// (flock.types.v1.ModelKind).
const (
	kindChat      = "chat"
	kindEmbedding = "embedding"
	kindDecision  = "decision"
	kindSpeech    = "speech"
	kindImage     = "image"
)

// runtimeLlamaCpp is the runtime family of every chat, embedding and
// decision model, and what an omitted `runtime` means.
const runtimeLlamaCpp = "llamacpp"

// Speech is a speech model's request limits and unit price: what the
// gateway needs to validate a POST /v1/audio/speech request.
type Speech struct {
	Voices     []string `yaml:"voices"`
	Formats    []string `yaml:"formats"`
	SampleRate int      `yaml:"sample_rate"`
	// PricePerMchar is credits per million input characters (SPEC §7).
	PricePerMchar float64 `yaml:"price_per_mchar"`
}

// Image is an image model's request limits, fixed sampling settings and
// unit price: what the gateway needs to validate a POST
// /v1/images/generations request.
type Image struct {
	Sizes       []string `yaml:"sizes"`
	DefaultSize string   `yaml:"default_size"`
	Steps       int      `yaml:"steps"`
	Guidance    float64  `yaml:"guidance"`
	Formats     []string `yaml:"formats"`
	// PricePerMegapixel is credits per output megapixel (SPEC §7).
	PricePerMegapixel float64 `yaml:"price_per_megapixel"`
}

// File is one further file of a speech or image model (a quant's `files`).
// Field names match flock.types.v1.ArtifactFile so nothing is renamed
// between YAML, the flat JSON and the wire.
type File struct {
	Role      string `yaml:"role" json:"role"`
	URL       string `yaml:"url" json:"url"`
	SHA256    string `yaml:"sha256" json:"sha256"`
	SizeBytes int64  `yaml:"size_bytes" json:"size_bytes"`
}

// mediaPricing is the SPEC §7 per-model table for speech and image models:
// model id -> unit price in credits, per million input characters for a
// speech model (speech.price_per_mchar) and per output megapixel for an
// image model (image.price_per_megapixel).
//
// It is EMPTY on purpose. The rates are not decided (teraflock/docs#48),
// and a media manifest whose model has no row here fails validation, so no
// speech or image model can enter the catalog before its rate is in the
// SPEC. Once SPEC §7 carries the rate, adding the model is one line:
//
//	"<model-id>": <rate from SPEC §7>,
//
// The payout share is not in this table: a media model copies the share
// of its payout_class row (classPricing), like every other model.
var mediaPricing = map[string]float64{}

// fileRoles maps each role a quant's `files` entry may carry to the kind
// of model that uses it.
var fileRoles = map[string]string{
	"voices":         kindSpeech,
	"vae":            kindImage,
	"text_encoder":   kindImage,
	"text_encoder_2": kindImage,
	"llm":            kindImage,
}

// Formats a media model may list, and the one(s) the public endpoint
// falls back to when a request names none: /v1/audio/speech answers mp3
// when the model serves it, else wav; /v1/images/generations answers png.
// A model that lists neither default would refuse every request that
// leaves the format out.
var (
	speechFormats = map[string]bool{"wav": true, "pcm": true, "mp3": true, "opus": true, "flac": true}
	imageFormats  = map[string]bool{"png": true, "jpeg": true}
)

var (
	// mediaQuantRE is the precision label of a media artifact (f32, fp16,
	// q8_0). Lower-case only: ModelSpec.id is <id>-<quant lowercased>, so
	// two labels differing in case would name the same model.
	mediaQuantRE = regexp.MustCompile(`^[a-z0-9][a-z0-9_]*$`)
	// imageSizeRE is "<width>x<height>" in pixels.
	imageSizeRE = regexp.MustCompile(`^([1-9][0-9]{1,4})x([1-9][0-9]{1,4})$`)
)

// mediaArtifactExts are the file types a media model's main artifact and
// files may have.
var mediaArtifactExts = map[string]bool{".gguf": true, ".safetensors": true, ".onnx": true, ".bin": true}

// isMedia reports whether the manifest declares a speech or image model.
// Only an explicit kind makes one: there is no boolean for these kinds.
func (m Manifest) isMedia() bool { return m.Kind == kindSpeech || m.Kind == kindImage }

// effectiveKind is the manifest's kind, or what the embeddings / decision
// booleans say when it is omitted (ModelSpec.kind unspecified).
func (m Manifest) effectiveKind() string {
	switch {
	case m.Kind != "":
		return m.Kind
	case m.Embeddings:
		return kindEmbedding
	case m.Decision:
		return kindDecision
	}
	return kindChat
}

// checkKind validates what applies to every manifest once `kind` exists:
// the value, its agreement with the embeddings / decision booleans (which
// stay for daemons that predate the field), the runtime family, and that
// the speech / image blocks sit only on their own kind.
func checkKind(m Manifest) []string {
	var issues []string

	// kind -> the booleans it implies.
	type flags struct{ embeddings, decision bool }
	want, known := map[string]flags{
		"":            {m.Embeddings, m.Decision}, // omitted: the booleans decide
		kindChat:      {false, false},
		kindEmbedding: {true, false},
		kindDecision:  {false, true},
		kindSpeech:    {false, false},
		kindImage:     {false, false},
	}[m.Kind]
	switch {
	case !known:
		issues = append(issues, fmt.Sprintf("kind %q must be chat, embedding, decision, speech or image", m.Kind))
	case want.embeddings != m.Embeddings || want.decision != m.Decision:
		issues = append(issues, fmt.Sprintf("kind %q disagrees with embeddings=%v decision=%v (kind %s means embeddings: %v, decision: %v)",
			m.Kind, m.Embeddings, m.Decision, m.Kind, want.embeddings, want.decision))
	}

	// Runtime family. Everything a chat, embedding or decision manifest is
	// checked for (GGUF, llama.cpp quant names, mmproj) is llama.cpp's.
	if !m.isMedia() && m.Runtime != "" && m.Runtime != runtimeLlamaCpp {
		issues = append(issues, fmt.Sprintf("runtime %q: %s models are served by %s — omit runtime or set it to %q",
			m.Runtime, m.effectiveKind(), runtimeLlamaCpp, runtimeLlamaCpp))
	}

	if m.Speech != nil && m.Kind != kindSpeech {
		issues = append(issues, fmt.Sprintf("speech block on kind %s — it belongs to kind: speech only", m.effectiveKind()))
	}
	if m.Image != nil && m.Kind != kindImage {
		issues = append(issues, fmt.Sprintf("image block on kind %s — it belongs to kind: image only", m.effectiveKind()))
	}
	return issues
}

// checkMediaManifest runs the manifest-level rules of a speech or image
// model: runtime, its block, pricing, and the fields these kinds do not
// have. Per-quant rules are CheckMediaQuant.
func checkMediaManifest(m Manifest) []string {
	var issues []string

	// A node is given a model only when it lists the model's runtime, and
	// an omitted runtime means llama.cpp, which serves neither kind.
	switch m.Runtime {
	case "":
		issues = append(issues, fmt.Sprintf("%s models must name their runtime family (omitted means %s, which does not serve them)", m.Kind, runtimeLlamaCpp))
	case runtimeLlamaCpp:
		issues = append(issues, fmt.Sprintf("runtime %q does not serve %s models — name the runtime family that does", runtimeLlamaCpp, m.Kind))
	}

	switch m.Kind {
	case kindSpeech:
		if m.Speech == nil {
			issues = append(issues, "kind: speech requires a speech block (voices, formats, sample_rate, price_per_mchar)")
		} else {
			issues = append(issues, prefixAll("speech", checkSpeech(*m.Speech))...)
		}
	case kindImage:
		if m.Image == nil {
			issues = append(issues, "kind: image requires an image block (sizes, default_size, steps, guidance, formats, price_per_megapixel)")
		} else {
			issues = append(issues, prefixAll("image", checkImage(*m.Image))...)
		}
	}

	issues = append(issues, checkMediaPricing(m)...)

	// No context window and no fingerprints for these kinds.
	if m.ContextLength != 0 {
		issues = append(issues, fmt.Sprintf("context_length %d: %s models have no context window — set 0 or omit it", m.ContextLength, m.Kind))
	}
	if m.FingerprintID != "" {
		issues = append(issues, fmt.Sprintf("fingerprint_set_id %q: %s models are not fingerprinted — drop the field", m.FingerprintID, m.Kind))
	}
	return issues
}

// checkMediaPricing enforces SPEC §7 for a speech or image model: token
// prices of 0, the unit price of its kind equal to the model's row in
// mediaPricing, and the payout share of its class. A model without a row
// is rejected whatever price it carries.
func checkMediaPricing(m Manifest) []string {
	var issues []string
	if m.PriceIn != 0 || m.PriceOut != 0 {
		issues = append(issues, fmt.Sprintf("pricing: %s models are not priced per token — price_in_per_mtok and price_out_per_mtok must be 0 (got in=%g, out=%g)",
			m.Kind, m.PriceIn, m.PriceOut))
	}

	var (
		field string
		got   float64
		have  bool
	)
	switch {
	case m.Kind == kindSpeech:
		field = "speech.price_per_mchar"
		if m.Speech != nil {
			got, have = m.Speech.PricePerMchar, true
		}
	case m.Kind == kindImage:
		field = "image.price_per_megapixel"
		if m.Image != nil {
			got, have = m.Image.PricePerMegapixel, true
		}
	}
	want, ok := mediaPricing[m.ID]
	switch {
	case !ok:
		issues = append(issues, fmt.Sprintf("pricing: %s model %q has no row in the SPEC §7 media price table — the rate must be added to SPEC §7 first, then as one line to mediaPricing in tools/validate/media.go",
			m.Kind, m.ID))
	case have && !almostEq(got, want):
		issues = append(issues, fmt.Sprintf("pricing: %s=%g does not match the §7 media price table for %q (want %g)", field, got, m.ID, want))
	}

	if class, ok := classPricing[m.PayoutClass]; ok && !almostEq(m.PayoutShare, class.Share) {
		issues = append(issues, fmt.Sprintf("pricing: payout_share=%g does not match §7 table for class %q (want %g)", m.PayoutShare, m.PayoutClass, class.Share))
	}
	return issues
}

// checkSpeech validates a speech block beyond the schema: voices and
// formats non-empty and unique, formats the endpoint knows and one it can
// default to.
func checkSpeech(s Speech) []string {
	var issues []string
	if len(s.Voices) == 0 {
		issues = append(issues, "voices must list at least one voice")
	}
	seen := map[string]bool{}
	for i, v := range s.Voices {
		if v == "" || strings.ContainsAny(v, " \t\r\n") {
			issues = append(issues, fmt.Sprintf("voices[%d] %q must be a non-empty voice id without whitespace", i, v))
		}
		if seen[v] {
			issues = append(issues, fmt.Sprintf("voices: duplicate voice %q", v))
		}
		seen[v] = true
	}
	issues = append(issues, checkFormats(s.Formats, speechFormats, "wav, pcm, mp3, opus or flac")...)
	if len(s.Formats) > 0 && !contains(s.Formats, "mp3") && !contains(s.Formats, "wav") {
		issues = append(issues, "formats must include mp3 or wav — a request without response_format gets mp3 when the model serves it, else wav")
	}
	if s.SampleRate <= 0 {
		issues = append(issues, fmt.Sprintf("sample_rate %d must be positive (Hz)", s.SampleRate))
	}
	if s.PricePerMchar < 0 {
		issues = append(issues, fmt.Sprintf("price_per_mchar %g must not be negative", s.PricePerMchar))
	}
	return issues
}

// checkImage validates an image block beyond the schema: sizes well
// formed, non-empty and unique, default_size one of them, formats the
// endpoint knows including its default.
func checkImage(im Image) []string {
	var issues []string
	if len(im.Sizes) == 0 {
		issues = append(issues, "sizes must list at least one size")
	}
	// Uniqueness is on the parsed pair, so the spelling cannot hide a
	// repeat.
	seen := map[[2]int]bool{}
	for i, s := range im.Sizes {
		w, h, ok := parseImageSize(s)
		if !ok {
			issues = append(issues, fmt.Sprintf("sizes[%d] %q is not \"<width>x<height>\" in pixels", i, s))
			continue
		}
		if seen[[2]int{w, h}] {
			issues = append(issues, fmt.Sprintf("sizes: duplicate size %q", s))
		}
		seen[[2]int{w, h}] = true
	}
	if _, _, ok := parseImageSize(im.DefaultSize); !ok {
		issues = append(issues, fmt.Sprintf("default_size %q is not \"<width>x<height>\" in pixels", im.DefaultSize))
	} else if !contains(im.Sizes, im.DefaultSize) {
		issues = append(issues, fmt.Sprintf("default_size %q is not one of sizes %v", im.DefaultSize, im.Sizes))
	}
	if im.Steps < 1 {
		issues = append(issues, fmt.Sprintf("steps %d must be at least 1", im.Steps))
	}
	if im.Guidance < 0 {
		issues = append(issues, fmt.Sprintf("guidance %g must not be negative", im.Guidance))
	}
	issues = append(issues, checkFormats(im.Formats, imageFormats, "png or jpeg")...)
	if len(im.Formats) > 0 && !contains(im.Formats, "png") {
		issues = append(issues, "formats must include png — a request without output_format gets png")
	}
	if im.PricePerMegapixel < 0 {
		issues = append(issues, fmt.Sprintf("price_per_megapixel %g must not be negative", im.PricePerMegapixel))
	}
	return issues
}

// checkFormats validates a formats list: non-empty, unique, every entry
// one the endpoint accepts.
func checkFormats(formats []string, allowed map[string]bool, list string) []string {
	var issues []string
	if len(formats) == 0 {
		issues = append(issues, "formats must list at least one format")
	}
	seen := map[string]bool{}
	for _, f := range formats {
		if !allowed[f] {
			issues = append(issues, fmt.Sprintf("formats: %q must be %s", f, list))
		}
		if seen[f] {
			issues = append(issues, fmt.Sprintf("formats: duplicate format %q", f))
		}
		seen[f] = true
	}
	return issues
}

// parseImageSize splits "<width>x<height>".
func parseImageSize(s string) (w, h int, ok bool) {
	m := imageSizeRE.FindStringSubmatch(s)
	if m == nil {
		return 0, 0, false
	}
	w, _ = strconv.Atoi(m[1])
	h, _ = strconv.Atoi(m[2])
	return w, h, true
}

// CheckMediaQuant validates one quant of a speech (kind "speech") or image
// (kind "image") model. It replaces CheckQuant for these kinds: the
// llama.cpp quant names, the quant-name-in-URL rule, GGUF-only artifacts
// and the size-derived memory bounds do not apply. What does: a label, a
// main artifact and files of a known type, every one of them pinned by a
// sha256 from the artifact host (or the TODO-verify placeholder, exactly
// as for a GGUF), and a declared footprint.
func CheckMediaQuant(q Quant, kind string) []string {
	var issues []string

	if !mediaQuantRE.MatchString(q.Quant) {
		issues = append(issues, fmt.Sprintf("quant label %q must be lower-case letters, digits and underscores (e.g. f32, fp16, q8_0)", q.Quant))
	}

	// llama.cpp-only fields.
	if len(q.Parts) > 0 {
		issues = append(issues, fmt.Sprintf("parts is llama.cpp's sharded GGUF series — %s models have one main artifact (artifact_url) and files", kind))
	}
	if q.Mmproj != nil {
		issues = append(issues, fmt.Sprintf("mmproj is llama.cpp's vision projector — %s models list their further files under files", kind))
	}
	if len(q.TokS) > 0 {
		issues = append(issues, fmt.Sprintf("tok_s_estimates: %s models have no tokens per second — drop the field", kind))
	}

	// Main artifact.
	issues = append(issues, prefixAll("artifact_url", checkMediaURL(q.ArtifactURL))...)
	issues = append(issues, checkPin(q.SHA256, q.SizeBytes)...)

	// Further files: a role the kind uses, once each, and no two files
	// (main artifact included) with the same basename, because flockd
	// stores them in one directory under their upstream names.
	_, mainBase := splitURL(q.ArtifactURL)
	bases := map[string]string{mainBase: "artifact_url"}
	roles := map[string]bool{}
	for i, f := range q.Files {
		pfx := fmt.Sprintf("files[%d]", i)
		switch owner, ok := fileRoles[f.Role]; {
		case !ok:
			issues = append(issues, fmt.Sprintf("%s: role %q must be voices, vae, text_encoder, text_encoder_2 or llm", pfx, f.Role))
		case owner != kind:
			issues = append(issues, fmt.Sprintf("%s: role %q belongs to %s models, not %s", pfx, f.Role, owner, kind))
		}
		if roles[f.Role] {
			issues = append(issues, fmt.Sprintf("%s: duplicate role %q — one file per role", pfx, f.Role))
		}
		roles[f.Role] = true

		issues = append(issues, prefixAll(pfx+": url", checkMediaURL(f.URL))...)
		issues = append(issues, prefixAll(pfx, checkPin(f.SHA256, f.SizeBytes))...)

		_, base := splitURL(f.URL)
		if prev, dup := bases[base]; dup {
			issues = append(issues, fmt.Sprintf("%s: basename %q is also that of %s — files are stored in one directory under their upstream names", pfx, base, prev))
		} else {
			bases[base] = pfx
		}
	}

	// The loaded footprint is declared, measured: nothing is derived from
	// params_b, context_length or the artifact size for these kinds (files
	// load too, and a runtime may hold weights at another precision).
	if q.MinVRAMMB <= 0 {
		issues = append(issues, "min_vram_mb is required: the measured loaded footprint in VRAM (or unified memory)")
	}
	if q.MinRAMMB <= 0 {
		issues = append(issues, "min_ram_mb is required: the measured loaded footprint in system RAM")
	}
	return issues
}

// checkMediaURL validates the download URL of a media artifact or file:
// present, a known file type, and (on Hugging Face) naming a commit.
func checkMediaURL(raw string) []string {
	if raw == "" {
		return []string{"is required"}
	}
	var issues []string
	_, base := splitURL(raw)
	if !mediaArtifactExts[path.Ext(base)] {
		issues = append(issues, fmt.Sprintf("%q is not a .gguf, .safetensors, .onnx or .bin file", raw))
	}
	if msg := checkPinnedRev(raw); msg != "" {
		issues = append(issues, msg)
	}
	return issues
}

// checkPin validates the sha256 / size_bytes pair that pins one file: a
// real hash or the explicit placeholder, never anything else.
func checkPin(sha string, size int64) []string {
	var issues []string
	if sha != shaPlaceholder && !sha256RE.MatchString(sha) {
		issues = append(issues, fmt.Sprintf("sha256 %q is neither 64 lowercase hex chars nor %q", sha, shaPlaceholder))
	}
	if size <= 0 {
		issues = append(issues, "size_bytes must be positive")
	}
	return issues
}

func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}
