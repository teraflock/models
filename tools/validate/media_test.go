package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// Speech and image models (proto design note 2026-11-30-media-output,
// "Catalog (teraflock/models)"). Three layers are tested:
//
//   - fixtures under testdata/media, each a whole manifest run through Run
//     (schema, then cross-checks) in a scratch repo;
//   - the cross-checks on their own, table-driven on structs, because the
//     schema refuses most bad manifests before a cross-check can speak;
//   - the examples under examples/, which must stay valid as the schema
//     moves.
//
// SPEC §7 has no speech or image rate yet, so mediaPricing is empty and no
// test may depend on a real row. Fixtures are priced from testMediaPrices,
// a made-up table for made-up model ids.

// testMediaPrices stands in for the SPEC §7 media table in tests. The ids
// are fixture ids, not catalog models, and the numbers mean nothing.
var testMediaPrices = map[string]float64{
	"test-voice-82m": 0.75,
	"test-pixel-12b": 2.5,
}

// useMediaPrices swaps the SPEC §7 media table for the duration of a test.
func useMediaPrices(t *testing.T, table map[string]float64) {
	t.Helper()
	prev := mediaPricing
	mediaPricing = table
	t.Cleanup(func() { mediaPricing = prev })
}

// mediaSets is the fingerprint set index fixtures are checked against.
var mediaSets = decisionSets

// runFixture validates one manifest file the way the CLI does: copied into
// a scratch repo as catalog/<id>.yaml, then Run.
func runFixture(t *testing.T, file string, opts Options) []string {
	t.Helper()
	body, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	var head struct {
		ID string `yaml:"id"`
	}
	if err := yaml.Unmarshal(body, &head); err != nil || head.ID == "" {
		t.Fatalf("%s: cannot read id (err=%v)", file, err)
	}
	root := scratchRepo(t, map[string]string{head.ID: string(body)})
	issues, err := RunWith(root, opts)
	if err != nil {
		t.Fatalf("%s: Run: %v", file, err)
	}
	return issues
}

// fixtures lists testdata/media/<dir>/*.yaml and fails if there are none,
// so a moved directory cannot turn the tests into a no-op.
func fixtures(t *testing.T, dir string) []string {
	t.Helper()
	files, err := filepath.Glob(filepath.Join("testdata", "media", dir, "*.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatalf("no fixtures under testdata/media/%s", dir)
	}
	return files
}

func TestMediaValidFixtures(t *testing.T) {
	useMediaPrices(t, testMediaPrices)
	for _, file := range fixtures(t, "valid") {
		t.Run(filepath.Base(file), func(t *testing.T) {
			if issues := runFixture(t, file, Options{}); len(issues) != 0 {
				t.Fatalf("unexpected issues: %v", issues)
			}
		})
	}
}

// Every fixture under testdata/media/invalid breaks one rule and says
// which in its header: each "# want: <text>" line must appear in an issue,
// and every issue must carry one of them, so a fixture cannot pass by
// failing for some other reason. A fixture whose first want is "schema" is
// refused by the JSON Schema; the rest pass the schema and are refused by
// a cross-check.
func TestMediaInvalidFixtures(t *testing.T) {
	useMediaPrices(t, testMediaPrices)
	for _, file := range fixtures(t, "invalid") {
		t.Run(filepath.Base(file), func(t *testing.T) {
			body, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			var wants []string
			for _, line := range strings.Split(string(body), "\n") {
				if w, ok := strings.CutPrefix(line, "# want: "); ok {
					wants = append(wants, w)
				}
			}
			if len(wants) == 0 {
				t.Fatal("fixture has no '# want: ' line")
			}
			issues := runFixture(t, file, Options{})
			if len(issues) == 0 {
				t.Fatal("fixture validated cleanly, want it refused")
			}
			for _, w := range wants {
				assertIssue(t, issues, w)
			}
			for _, is := range issues {
				matched := false
				for _, w := range wants {
					matched = matched || strings.Contains(is, w)
				}
				if !matched {
					t.Errorf("unexpected extra issue: %s", is)
				}
			}
			if (wants[0] == "schema") != strings.Contains(issues[0], ": schema: ") {
				t.Errorf("want[0]=%q but the first issue is %q — the fixture is refused by the other layer", wants[0], issues[0])
			}
		})
	}
}

// The table that ships is the SPEC's, and the SPEC has no row for a model
// nobody priced: the valid fixtures, sound in every other respect, are
// refused on the real table with the message that says what to do.
func TestMediaModelWithoutSpecRowIsRefused(t *testing.T) {
	for _, name := range []string{"speech", "image"} {
		issues := runFixture(t, filepath.Join("testdata", "media", "valid", name+".yaml"), Options{})
		if len(issues) != 1 {
			t.Fatalf("%s: want exactly the missing-rate issue, got %v", name, issues)
		}
		assertIssue(t, issues, "has no row in the SPEC §7 media price table")
		assertIssue(t, issues, "the rate must be added to SPEC §7 first")
		assertIssue(t, issues, "mediaPricing in tools/validate/media.go")
	}
}

// --- struct fixtures --------------------------------------------------------

func speechManifest() Manifest {
	return Manifest{
		ID:          "test-voice-82m",
		DisplayName: "Test Voice 82M",
		Family:      "test-voice",
		ParamsB:     0.082,
		License:     License{Name: "Apache-2.0", URL: "https://example.com/LICENSE"},
		PayoutClass: "nano",
		Kind:        kindSpeech,
		Runtime:     "test-tts",
		PayoutShare: 0.40,
		Speech: &Speech{
			Voices:        []string{"alto", "tenor", "bass"},
			Formats:       []string{"wav", "pcm"},
			SampleRate:    24000,
			PricePerMchar: 0.75,
		},
		SourceRepo: "https://example.com/test-voice",
		Quants: []Quant{{
			Quant:       "f32",
			ArtifactURL: "https://example.com/test-voice/test-voice-82m.onnx",
			SHA256:      fakeSHA(0xa1),
			SizeBytes:   325_532_387,
			Files: []File{
				{Role: "voices", URL: "https://example.com/test-voice/voices.bin", SHA256: fakeSHA(0xb2), SizeBytes: 28_214_398},
			},
			MinVRAMMB: 1024,
			MinRAMMB:  1024,
		}},
	}
}

const pixelBase = "https://huggingface.co/acme/test-pixel/resolve/0123456789abcdef0123456789abcdef01234567"

func imageManifest() Manifest {
	return Manifest{
		ID:          "test-pixel-12b",
		DisplayName: "Test Pixel 12B",
		Family:      "test-pixel",
		ParamsB:     12,
		License:     License{Name: "Apache-2.0", URL: "https://example.com/LICENSE"},
		PayoutClass: "mid",
		Kind:        kindImage,
		Runtime:     "test-diffusion",
		PayoutShare: 0.65,
		Image: &Image{
			Sizes:             []string{"512x512", "768x768", "1024x1024"},
			DefaultSize:       "1024x1024",
			Steps:             4,
			Guidance:          1,
			Formats:           []string{"png", "jpeg"},
			PricePerMegapixel: 2.5,
		},
		SourceRepo: "https://huggingface.co/acme/test-pixel",
		Quants: []Quant{{
			Quant:       "fp16",
			ArtifactURL: pixelBase + "/test-pixel-12b.safetensors",
			SHA256:      fakeSHA(0xa1),
			SizeBytes:   23_782_506_688,
			Files: []File{
				{Role: "vae", URL: pixelBase + "/ae.safetensors", SHA256: fakeSHA(0xb2), SizeBytes: 335_304_388},
				{Role: "text_encoder", URL: pixelBase + "/clip_l.safetensors", SHA256: fakeSHA(0xc3), SizeBytes: 246_144_152},
				{Role: "text_encoder_2", URL: pixelBase + "/t5xxl_fp16.safetensors", SHA256: shaPlaceholder, SizeBytes: 9_787_841_024},
			},
			MinVRAMMB: 36864,
			MinRAMMB:  49152,
		}},
	}
}

func TestMediaManifestsPass(t *testing.T) {
	useMediaPrices(t, testMediaPrices)
	for name, m := range map[string]Manifest{"speech": speechManifest(), "image": imageManifest()} {
		if issues := CheckManifest(m, mediaSets); len(issues) != 0 {
			t.Errorf("%s: unexpected issues: %v", name, issues)
		}
	}
}

// mutation is one row of the cross-check tables: a change to a sound
// manifest and the issue it must raise. An empty want means the change
// must be accepted.
type mutation struct {
	name string
	mut  func(m *Manifest)
	want string
}

func runMutations(t *testing.T, base func() Manifest, cases []mutation) {
	t.Helper()
	useMediaPrices(t, testMediaPrices)
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := base()
			c.mut(&m)
			issues := CheckManifest(m, mediaSets)
			if c.want == "" {
				if len(issues) != 0 {
					t.Fatalf("unexpected issues: %v", issues)
				}
				return
			}
			assertIssue(t, issues, c.want)
		})
	}
}

// kind has to agree with the embeddings / decision booleans, on every kind.
func TestKindAgreesWithBooleans(t *testing.T) {
	chat := func() Manifest { return validManifest() }
	runMutations(t, chat, []mutation{
		{"kind omitted", func(m *Manifest) {}, ""},
		{"chat", func(m *Manifest) { m.Kind = "chat" }, ""},
		{"chat with runtime llamacpp", func(m *Manifest) { m.Kind, m.Runtime = "chat", "llamacpp" }, ""},
		{"chat but embeddings", func(m *Manifest) { m.Kind, m.Embeddings = "chat", true },
			`kind "chat" disagrees with embeddings=true decision=false`},
		{"chat but decision", func(m *Manifest) { m.Kind, m.Decision = "chat", true },
			`kind "chat" disagrees with embeddings=false decision=true`},
		{"embedding without the boolean", func(m *Manifest) { m.Kind = "embedding" },
			`kind "embedding" disagrees with embeddings=false decision=false (kind embedding means embeddings: true, decision: false)`},
		{"embedding", func(m *Manifest) {
			m.Kind, m.Embeddings, m.FingerprintID = "embedding", true, "fp-embed-v1"
			m.PriceIn, m.PriceOut, m.PayoutShare = embeddingPricing.In, embeddingPricing.Out, embeddingPricing.Share
		}, ""},
		{"decision without the boolean", func(m *Manifest) { m.Kind = "decision" },
			`kind "decision" disagrees with embeddings=false decision=false`},
		{"decision but embeddings", func(m *Manifest) { m.Kind, m.Embeddings = "decision", true },
			`kind "decision" disagrees with embeddings=true decision=false`},
		{"decision", func(m *Manifest) { m.Kind, m.Decision, m.FingerprintID = "decision", true, "fp-decision-v1" }, ""},
		{"unknown", func(m *Manifest) { m.Kind = "video" },
			`kind "video" must be chat, embedding, decision, speech or image`},
		{"runtime other than llamacpp", func(m *Manifest) { m.Runtime = "test-tts" },
			`runtime "test-tts": chat models are served by llamacpp`},
		{"speech block on chat", func(m *Manifest) { m.Speech = speechManifest().Speech },
			"speech block on kind chat"},
		{"image block on an embedding model", func(m *Manifest) {
			m.Embeddings, m.FingerprintID = true, "fp-embed-v1"
			m.Image = imageManifest().Image
		}, "image block on kind embedding"},
		{"files on a chat quant", func(m *Manifest) { m.Quants[0].Files = speechManifest().Quants[0].Files },
			"quant Q4_K_M: files are the further files of a speech or image model"},
	})

	media := func() Manifest { return speechManifest() }
	runMutations(t, media, []mutation{
		{"speech sets embeddings", func(m *Manifest) { m.Embeddings = true },
			`kind "speech" disagrees with embeddings=true decision=false`},
		{"speech sets decision", func(m *Manifest) { m.Decision = true },
			`kind "speech" disagrees with embeddings=false decision=true`},
	})
	runMutations(t, imageManifest, []mutation{
		{"image sets embeddings", func(m *Manifest) { m.Embeddings = true },
			`kind "image" disagrees with embeddings=true decision=false`},
		{"image sets decision", func(m *Manifest) { m.Decision = true },
			`kind "image" disagrees with embeddings=false decision=true`},
	})
}

func TestMediaManifestRules(t *testing.T) {
	runMutations(t, speechManifest, []mutation{
		// Runtime.
		{"runtime omitted", func(m *Manifest) { m.Runtime = "" }, "speech models must name their runtime family"},
		{"runtime llamacpp", func(m *Manifest) { m.Runtime = "llamacpp" }, `runtime "llamacpp" does not serve speech models`},
		// Blocks.
		{"speech block missing", func(m *Manifest) { m.Speech = nil }, "kind: speech requires a speech block"},
		{"image block on speech", func(m *Manifest) { m.Image = imageManifest().Image }, "image block on kind speech"},
		// Token prices are 0.
		{"input token price", func(m *Manifest) { m.PriceIn = 0.014 }, "price_in_per_mtok and price_out_per_mtok must be 0 (got in=0.014, out=0)"},
		{"output token price", func(m *Manifest) { m.PriceOut = 0.03 }, "price_in_per_mtok and price_out_per_mtok must be 0 (got in=0, out=0.03)"},
		{"class token prices", func(m *Manifest) { priceAs(m, "nano") }, "speech models are not priced per token"},
		// Unit price is the model's SPEC §7 row.
		{"unit price off the table", func(m *Manifest) { m.Speech.PricePerMchar = 0.5 },
			`speech.price_per_mchar=0.5 does not match the §7 media price table for "test-voice-82m" (want 0.75)`},
		{"unit price zero", func(m *Manifest) { m.Speech.PricePerMchar = 0 },
			`speech.price_per_mchar=0 does not match the §7 media price table`},
		{"model without a row", func(m *Manifest) { m.ID = "test-unpriced" },
			`speech model "test-unpriced" has no row in the SPEC §7 media price table — the rate must be added to SPEC §7 first`},
		{"model without a row and no block", func(m *Manifest) { m.ID, m.Speech = "test-unpriced", nil },
			"the rate must be added to SPEC §7 first"},
		// Payout share is the class row's.
		{"payout share off the class", func(m *Manifest) { m.PayoutShare = 0.65 },
			`payout_share=0.65 does not match §7 table for class "nano" (want 0.4)`},
		{"payout class does not fit params", func(m *Manifest) { m.PayoutClass, m.PayoutShare = "mid", 0.65 },
			`payout_class "mid" does not fit params_b=0.082`},
		// Fields these kinds do not have.
		{"context length", func(m *Manifest) { m.ContextLength = 4096 }, "context_length 4096: speech models have no context window"},
		{"fingerprint set", func(m *Manifest) { m.FingerprintID = "fp-gen-v1" }, `fingerprint_set_id "fp-gen-v1": speech models are not fingerprinted`},
		// Voices.
		{"no voices", func(m *Manifest) { m.Speech.Voices = nil }, "speech: voices must list at least one voice"},
		{"duplicate voice", func(m *Manifest) { m.Speech.Voices = []string{"alto", "bass", "alto"} }, `speech: voices: duplicate voice "alto"`},
		{"blank voice", func(m *Manifest) { m.Speech.Voices = []string{"alto", ""} }, `speech: voices[1] "" must be a non-empty voice id`},
		{"voice with a space", func(m *Manifest) { m.Speech.Voices = []string{"alto one"} }, `speech: voices[0] "alto one" must be a non-empty voice id without whitespace`},
		// Formats.
		{"no formats", func(m *Manifest) { m.Speech.Formats = nil }, "speech: formats must list at least one format"},
		{"duplicate format", func(m *Manifest) { m.Speech.Formats = []string{"wav", "wav"} }, `speech: formats: duplicate format "wav"`},
		{"unknown format", func(m *Manifest) { m.Speech.Formats = []string{"wav", "aac"} }, `speech: formats: "aac" must be wav, pcm, mp3, opus or flac`},
		{"image format on speech", func(m *Manifest) { m.Speech.Formats = []string{"wav", "png"} }, `speech: formats: "png" must be wav`},
		{"no default format", func(m *Manifest) { m.Speech.Formats = []string{"pcm", "opus", "flac"} }, "speech: formats must include mp3 or wav"},
		{"mp3 alone", func(m *Manifest) { m.Speech.Formats = []string{"mp3"} }, ""},
		{"every format", func(m *Manifest) { m.Speech.Formats = []string{"wav", "pcm", "mp3", "opus", "flac"} }, ""},
		{"sample rate", func(m *Manifest) { m.Speech.SampleRate = 0 }, "speech: sample_rate 0 must be positive"},
		{"negative unit price", func(m *Manifest) { m.Speech.PricePerMchar = -1 }, "speech: price_per_mchar -1 must not be negative"},
	})

	runMutations(t, imageManifest, []mutation{
		{"runtime omitted", func(m *Manifest) { m.Runtime = "" }, "image models must name their runtime family"},
		{"image block missing", func(m *Manifest) { m.Image = nil }, "kind: image requires an image block"},
		{"speech block on image", func(m *Manifest) { m.Speech = speechManifest().Speech }, "speech block on kind image"},
		{"token price", func(m *Manifest) { priceAs(m, "mid") }, "image models are not priced per token"},
		{"unit price off the table", func(m *Manifest) { m.Image.PricePerMegapixel = 3 },
			`image.price_per_megapixel=3 does not match the §7 media price table for "test-pixel-12b" (want 2.5)`},
		{"model without a row", func(m *Manifest) { m.ID = "test-unpriced" },
			`image model "test-unpriced" has no row in the SPEC §7 media price table`},
		{"the row is looked up by model id", func(m *Manifest) { m.ID = "test-voice-82m" },
			`image.price_per_megapixel=2.5 does not match the §7 media price table for "test-voice-82m" (want 0.75)`},
		{"payout share off the class", func(m *Manifest) { m.PayoutShare = 0.40 },
			`payout_share=0.4 does not match §7 table for class "mid" (want 0.65)`},
		{"context length", func(m *Manifest) { m.ContextLength = 512 }, "context_length 512: image models have no context window"},
		{"fingerprint set", func(m *Manifest) { m.FingerprintID = "fp-gen-v1" }, "image models are not fingerprinted"},
		// Sizes.
		{"no sizes", func(m *Manifest) { m.Image.Sizes = nil }, "image: sizes must list at least one size"},
		{"duplicate size", func(m *Manifest) { m.Image.Sizes = []string{"512x512", "1024x1024", "512x512"} }, `image: sizes: duplicate size "512x512"`},
		{"malformed size", func(m *Manifest) { m.Image.Sizes = []string{"1024x1024", "1024*768"} }, `image: sizes[1] "1024*768" is not "<width>x<height>"`},
		{"size with a zero side", func(m *Manifest) { m.Image.Sizes = []string{"1024x1024", "0x768"} }, `image: sizes[1] "0x768" is not`},
		{"upper-case separator", func(m *Manifest) { m.Image.Sizes = []string{"1024x1024", "512X512"} }, `image: sizes[1] "512X512" is not`},
		{"default size not listed", func(m *Manifest) { m.Image.DefaultSize = "2048x2048" }, `image: default_size "2048x2048" is not one of sizes`},
		{"default size malformed", func(m *Manifest) { m.Image.DefaultSize = "large" }, `image: default_size "large" is not "<width>x<height>"`},
		{"default size missing", func(m *Manifest) { m.Image.DefaultSize = "" }, `image: default_size "" is not`},
		{"non-square sizes", func(m *Manifest) {
			m.Image.Sizes, m.Image.DefaultSize = []string{"1344x768", "768x1344"}, "768x1344"
		}, ""},
		{"steps", func(m *Manifest) { m.Image.Steps = 0 }, "image: steps 0 must be at least 1"},
		{"guidance", func(m *Manifest) { m.Image.Guidance = -0.5 }, "image: guidance -0.5 must not be negative"},
		{"guidance zero", func(m *Manifest) { m.Image.Guidance = 0 }, ""},
		// Formats.
		{"no formats", func(m *Manifest) { m.Image.Formats = nil }, "image: formats must list at least one format"},
		{"duplicate format", func(m *Manifest) { m.Image.Formats = []string{"png", "png"} }, `image: formats: duplicate format "png"`},
		{"unknown format", func(m *Manifest) { m.Image.Formats = []string{"png", "webp"} }, `image: formats: "webp" must be png or jpeg`},
		{"no default format", func(m *Manifest) { m.Image.Formats = []string{"jpeg"} }, "image: formats must include png"},
		{"png alone", func(m *Manifest) { m.Image.Formats = []string{"png"} }, ""},
		{"negative unit price", func(m *Manifest) { m.Image.PricePerMegapixel = -2.5 }, "image: price_per_megapixel -2.5 must not be negative"},
	})
}

func TestMediaQuantRules(t *testing.T) {
	q0 := func(m *Manifest) *Quant { return &m.Quants[0] }

	runMutations(t, speechManifest, []mutation{
		// The label: not a llama.cpp quant name, but still a label.
		{"label fp16", func(m *Manifest) { q0(m).Quant = "fp16" }, ""},
		{"label q8_0", func(m *Manifest) { q0(m).Quant = "q8_0" }, ""},
		{"label missing", func(m *Manifest) { q0(m).Quant = "" }, `quant label "" must be lower-case`},
		{"label upper-case", func(m *Manifest) { q0(m).Quant = "F32" }, `quant label "F32" must be lower-case`},
		{"label with a dash", func(m *Manifest) { q0(m).Quant = "fp-16" }, `quant label "fp-16" must be lower-case`},
		{"duplicate label", func(m *Manifest) { m.Quants = append(m.Quants, m.Quants[0]) }, "quant f32: duplicate quant entry"},
		// The URL need not carry the label, and the artifact need not be GGUF.
		{"gguf artifact", func(m *Manifest) { q0(m).ArtifactURL = "https://example.com/test-voice/model.gguf" }, ""},
		{"safetensors artifact", func(m *Manifest) { q0(m).ArtifactURL = "https://example.com/test-voice/model.safetensors" }, ""},
		{"bin artifact", func(m *Manifest) { q0(m).ArtifactURL = "https://example.com/test-voice/model.bin" }, ""},
		{"artifact with a query", func(m *Manifest) { q0(m).ArtifactURL = "https://example.com/test-voice/model.onnx?download=true" }, ""},
		{"pth artifact", func(m *Manifest) { q0(m).ArtifactURL = "https://example.com/test-voice/model.pth" },
			`quant f32: artifact_url: "https://example.com/test-voice/model.pth" is not a .gguf, .safetensors, .onnx or .bin file`},
		{"artifact missing", func(m *Manifest) { q0(m).ArtifactURL = "" }, "quant f32: artifact_url: is required"},
		{"artifact on a branch", func(m *Manifest) {
			q0(m).ArtifactURL = "https://huggingface.co/acme/test-voice/resolve/main/model.onnx"
		}, `quant f32: artifact_url: "https://huggingface.co/acme/test-voice/resolve/main/model.onnx" follows the moving revision "main"`},
		// Every file is pinned: a real sha256 or the placeholder.
		{"artifact placeholder", func(m *Manifest) { q0(m).SHA256 = shaPlaceholder }, ""},
		{"artifact sha missing", func(m *Manifest) { q0(m).SHA256 = "" }, `quant f32: sha256 "" is neither 64 lowercase hex chars nor "TODO-verify"`},
		{"artifact sha fake", func(m *Manifest) { q0(m).SHA256 = "deadbeef" }, `quant f32: sha256 "deadbeef" is neither`},
		{"artifact sha upper-case", func(m *Manifest) { q0(m).SHA256 = strings.ToUpper(fakeSHA(0xa1)) }, "quant f32: sha256"},
		{"artifact size", func(m *Manifest) { q0(m).SizeBytes = 0 }, "quant f32: size_bytes must be positive"},
		{"file placeholder", func(m *Manifest) { q0(m).Files[0].SHA256 = shaPlaceholder }, ""},
		{"file sha missing", func(m *Manifest) { q0(m).Files[0].SHA256 = "" }, `quant f32: files[0]: sha256 "" is neither`},
		{"file sha fake", func(m *Manifest) { q0(m).Files[0].SHA256 = "todo" }, `quant f32: files[0]: sha256 "todo" is neither`},
		{"file size", func(m *Manifest) { q0(m).Files[0].SizeBytes = 0 }, "quant f32: files[0]: size_bytes must be positive"},
		{"file url missing", func(m *Manifest) { q0(m).Files[0].URL = "" }, "quant f32: files[0]: url: is required"},
		{"file extension", func(m *Manifest) { q0(m).Files[0].URL = "https://example.com/test-voice/voices.pt" },
			`quant f32: files[0]: url: "https://example.com/test-voice/voices.pt" is not a .gguf, .safetensors, .onnx or .bin file`},
		{"file on a branch", func(m *Manifest) {
			q0(m).Files[0].URL = "https://huggingface.co/acme/test-voice/resolve/v1.0/voices.bin"
		}, `quant f32: files[0]: url: "https://huggingface.co/acme/test-voice/resolve/v1.0/voices.bin" follows the moving revision "v1.0"`},
		// Roles.
		{"no files", func(m *Manifest) { q0(m).Files = nil }, ""},
		{"unknown role", func(m *Manifest) { q0(m).Files[0].Role = "tokenizer" },
			`quant f32: files[0]: role "tokenizer" must be voices, vae, text_encoder, text_encoder_2 or llm`},
		{"image role on speech", func(m *Manifest) { q0(m).Files[0].Role = "vae" }, `quant f32: files[0]: role "vae" belongs to image models, not speech`},
		{"duplicate role", func(m *Manifest) {
			q0(m).Files = append(q0(m).Files, File{Role: "voices", URL: "https://example.com/test-voice/more-voices.bin", SHA256: fakeSHA(0xc3), SizeBytes: 1})
		}, `quant f32: files[1]: duplicate role "voices"`},
		{"file named like the artifact", func(m *Manifest) { q0(m).Files[0].URL = "https://example.com/elsewhere/test-voice-82m.onnx" },
			`quant f32: files[0]: basename "test-voice-82m.onnx" is also that of artifact_url`},
		// The footprint is declared, not derived from the artifact size.
		{"footprint below the artifact size", func(m *Manifest) { q0(m).MinVRAMMB, q0(m).MinRAMMB = 128, 256 }, ""},
		{"footprint far above the artifact size", func(m *Manifest) { q0(m).MinVRAMMB, q0(m).MinRAMMB = 8192, 16384 }, ""},
		{"min_vram_mb missing", func(m *Manifest) { q0(m).MinVRAMMB = 0 }, "quant f32: min_vram_mb is required"},
		{"min_ram_mb missing", func(m *Manifest) { q0(m).MinRAMMB = 0 }, "quant f32: min_ram_mb is required"},
		// llama.cpp-only fields.
		{"tok_s_estimates", func(m *Manifest) { q0(m).TokS = map[string]Envelope{"rtx-4090": {Min: 1, Max: 2}} },
			"quant f32: tok_s_estimates: speech models have no tokens per second"},
		{"parts", func(m *Manifest) { q0(m).Parts = validParts().Parts }, "quant f32: parts is llama.cpp's sharded GGUF series"},
		{"mmproj", func(m *Manifest) {
			q0(m).Mmproj = &Part{URL: "https://example.com/mmproj-F16.gguf", SHA256: fakeSHA(0xd4), SizeBytes: 1}
		},
			"quant f32: mmproj is llama.cpp's vision projector"},
	})

	runMutations(t, imageManifest, []mutation{
		{"speech role on image", func(m *Manifest) { q0(m).Files[0].Role = "voices" }, `quant fp16: files[0]: role "voices" belongs to speech models, not image`},
		{"llm role", func(m *Manifest) {
			q0(m).Files = append(q0(m).Files, File{Role: "llm", URL: pixelBase + "/prompt-llm.gguf", SHA256: fakeSHA(0xe5), SizeBytes: 1})
		}, ""},
		{"duplicate role", func(m *Manifest) { q0(m).Files[2].Role = "text_encoder" }, `quant fp16: files[2]: duplicate role "text_encoder"`},
		{"two files with one basename", func(m *Manifest) { q0(m).Files[1].URL = pixelBase + "/text_encoder/ae.safetensors" },
			`quant fp16: files[1]: basename "ae.safetensors" is also that of files[0]`},
	})
}

// The relaxation is for speech and image only: a token model is held to
// the llama.cpp rules exactly as before, whatever kind it writes.
func TestTokenModelsKeepTheLlamaCppRules(t *testing.T) {
	runMutations(t, func() Manifest { m := validManifest(); m.Kind = kindChat; return m }, []mutation{
		{"lower-case label", func(m *Manifest) {
			m.Quants[0].Quant, m.Quants[0].ArtifactURL = "fp16", "https://example.com/model-fp16.gguf"
		}, `quant name "fp16" is not a canonical llama.cpp quant name`},
		{"safetensors artifact", func(m *Manifest) { m.Quants[0].ArtifactURL = "https://example.com/model-Q4_K_M.safetensors" }, "is not a .gguf file"},
		{"url without the quant", func(m *Manifest) { m.Quants[0].ArtifactURL = "https://example.com/model.gguf" }, "does not contain quant name"},
		{"footprint below the artifact size", func(m *Manifest) { m.Quants[0].MinVRAMMB = 1024 }, "below the artifact size"},
		{"no fingerprint set", func(m *Manifest) { m.FingerprintID = "" }, "has no file in fingerprints/prompts/"},
		{"zero token prices", func(m *Manifest) { m.PriceIn, m.PriceOut = 0, 0 }, "does not match §7 table"},
	})
}

// --- TODO-verify on files: branch, release, emit ------------------------------

// A file's placeholder is treated like any other: accepted on a branch,
// named by the release gate, and it keeps the whole quant out of the flat
// catalog.
func TestMediaFilePlaceholderFollowsTheReleaseRules(t *testing.T) {
	useMediaPrices(t, testMediaPrices)
	pinned, err := os.ReadFile(filepath.Join("testdata", "media", "valid", "speech.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(pinned), shaPlaceholder) {
		t.Fatal("valid/speech.yaml is expected to be fully pinned")
	}
	draft := strings.Replace(string(pinned), fakeSHA(0xb2), shaPlaceholder, 1) // the voices file
	if draft == string(pinned) {
		t.Fatal("fixture has no voices hash to replace")
	}

	// Pinned: release mode accepts it and the flat entry carries the
	// media fields.
	root := scratchRepo(t, map[string]string{"test-voice-82m": string(pinned)})
	if issues, err := RunWith(root, Options{Release: true}); err != nil || len(issues) != 0 {
		t.Fatalf("pinned manifest in release mode: err=%v issues=%v", err, issues)
	}
	buf, err := EmitFlatWith(root, Options{Release: true})
	if err != nil {
		t.Fatalf("EmitFlatWith: %v", err)
	}
	var doc struct {
		Models []flatModel `json:"models"`
	}
	if err := json.Unmarshal(buf, &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.Models) != 1 {
		t.Fatalf("want 1 flat model, got %d", len(doc.Models))
	}
	fm := doc.Models[0]
	if fm.ID != "test-voice-82m-f32" || fm.Kind != kindSpeech || fm.Runtime != "test-tts" {
		t.Errorf("flat entry id/kind/runtime: %+v", fm)
	}
	if len(fm.Files) != 1 || fm.Files[0].Role != "voices" || fm.Files[0].SHA256 != fakeSHA(0xb2) || fm.Files[0].SizeBytes != 28214398 {
		t.Errorf("files not emitted verbatim: %+v", fm.Files)
	}
	if fm.Speech == nil || len(fm.Speech.Voices) != 3 || fm.Speech.SampleRate != 24000 || fm.Image != nil {
		t.Errorf("speech block not emitted: %+v", fm.Speech)
	}
	if fm.SizeBytes != 325532387 {
		t.Errorf("size_bytes = %d, want the main artifact alone (files are not counted)", fm.SizeBytes)
	}
	if strings.Contains(string(buf), "price_per_mchar") {
		t.Errorf("the flat catalog carries no prices:\n%s", buf)
	}

	// Draft: fine on a branch, refused by the release gate and by emit.
	root = scratchRepo(t, map[string]string{"test-voice-82m": draft})
	if issues, err := Run(root); err != nil || len(issues) != 0 {
		t.Fatalf("branch mode must accept the placeholder: err=%v issues=%v", err, issues)
	}
	issues, err := RunWith(root, Options{Release: true})
	if err != nil {
		t.Fatalf("RunWith: %v", err)
	}
	assertIssue(t, issues, `release: quant f32: files[0] (voices) sha256 is "TODO-verify"`)
	if len(issues) != 1 {
		t.Errorf("want exactly one release issue, got %v", issues)
	}
	if _, err := EmitFlat(root); err == nil || !strings.Contains(err.Error(), "no verifiable quants") {
		t.Fatalf("a quant with a TODO-verify file must not be emitted, got err=%v", err)
	}
	if _, err := EmitFlatWith(root, Options{Release: true}); err == nil || !strings.Contains(err.Error(), "release catalog cannot carry") {
		t.Fatalf("release emit must refuse a placeholder file, got err=%v", err)
	}
}

// A manifest without the new fields emits exactly the keys it always did.
func TestFlatEntryOfATokenModelHasNoMediaKeys(t *testing.T) {
	root := scratchRepo(t, map[string]string{"big-vl-70b": shardedManifest("")})
	buf, err := EmitFlat(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{`"kind"`, `"runtime"`, `"files"`, `"speech"`, `"image"`} {
		if strings.Contains(string(buf), key) {
			t.Errorf("flat entry of a token model carries %s:\n%s", key, buf)
		}
	}
}

// -verify-remote compares a media model's files with the artifact host
// like any other pinned file.
func TestVerifyRemoteCoversMediaFiles(t *testing.T) {
	shaA, shaB, shaC := fakeSHA(0xa1), fakeSHA(0xb2), fakeSHA(0xc3)
	hub := fakeHub(t, map[string][]hfTreeEntry{
		"": {
			{Type: "file", Path: "model.onnx", LFS: lfs(shaA, 100)},
			{Type: "file", Path: "voices.bin", LFS: lfs(shaC, 7)}, // re-uploaded
		},
	})
	m := speechManifest()
	m.Quants[0].ArtifactURL = "https://huggingface.co/acme/Model-GGUF/resolve/main/model.onnx"
	m.Quants[0].SHA256, m.Quants[0].SizeBytes = shaA, 100
	m.Quants[0].Files = []File{{Role: "voices", URL: "https://huggingface.co/acme/Model-GGUF/resolve/main/voices.bin", SHA256: shaB, SizeBytes: 7}}
	raw, err := yaml.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "catalog"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "catalog", "acme.yaml"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	rep, err := VerifyRemote(root, RemoteOptions{BaseURL: hub.URL})
	if err != nil {
		t.Fatalf("VerifyRemote: %v", err)
	}
	if rep.Checked != 1 || len(rep.Issues) != 1 {
		t.Fatalf("checked=%d issues=%v, want the artifact to match and the file to drift", rep.Checked, rep.Issues)
	}
	if want := "quant f32 files[0] (voices): sha256 drift — manifest " + shaB + ", upstream " + shaC; !strings.Contains(rep.Issues[0], want) {
		t.Errorf("issue = %q, want it to contain %q", rep.Issues[0], want)
	}
}

// --- examples/ ----------------------------------------------------------------

// examplePrices prices the two examples for the test. Their unit prices
// are the placeholder 0: SPEC §7 has no rate for either model.
var examplePrices = map[string]float64{
	"kokoro-82m":     0,
	"flux.1-schnell": 0,
}

// The examples are not catalog entries (the validator reads catalog/
// only), so nothing else keeps them in step with the schema. They must
// validate against it with a price row, be refused without one, carry no
// hash, and stay out of what the validator loads.
func TestExamplesValidate(t *testing.T) {
	dir := filepath.Join(repoRoot, "examples")
	files, err := filepath.Glob(filepath.Join(dir, "*.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]bool{}
	for _, f := range files {
		got[strings.TrimSuffix(filepath.Base(f), ".yaml")] = true
	}
	for id := range examplePrices {
		if !got[id] {
			t.Errorf("examples/%s.yaml is missing", id)
		}
	}

	for _, file := range files {
		id := strings.TrimSuffix(filepath.Base(file), ".yaml")
		t.Run(id, func(t *testing.T) {
			raw, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			var m Manifest
			if err := yaml.Unmarshal(raw, &m); err != nil {
				t.Fatal(err)
			}
			if m.ID != id {
				t.Errorf("id %q does not match the filename", m.ID)
			}
			if !m.isMedia() {
				t.Fatalf("kind %q: examples/ holds speech and image manifests", m.Kind)
			}

			// Without a SPEC §7 row: refused, and for that reason only.
			issues := runFixture(t, file, Options{})
			if len(issues) != 1 {
				t.Fatalf("want exactly the missing-rate issue on the real table, got %v", issues)
			}
			assertIssue(t, issues, "the rate must be added to SPEC §7 first")

			// With one: valid.
			useMediaPrices(t, examplePrices)
			if issues := runFixture(t, file, Options{}); len(issues) != 0 {
				t.Fatalf("unexpected issues: %v", issues)
			}

			// No hash in an example: every pin is the placeholder, so the
			// release gate names each of them.
			pins := 0
			for _, q := range m.Quants {
				pins += 1 + len(q.Files)
				if q.SHA256 != shaPlaceholder {
					t.Errorf("quant %s: sha256 must be %q in an example", q.Quant, shaPlaceholder)
				}
				for i, f := range q.Files {
					if f.SHA256 != shaPlaceholder {
						t.Errorf("quant %s files[%d]: sha256 must be %q in an example", q.Quant, i, shaPlaceholder)
					}
				}
			}
			if rel := ReleaseIssues(m); len(rel) != pins {
				t.Errorf("release gate names %d placeholders, want %d: %v", len(rel), pins, rel)
			}
		})
	}
}

// The committed catalog carries no speech or image model: none can until
// SPEC §7 has its rate, and TestRepoIsValid would fail on one. This pins
// the other half: what Run loads is catalog/, never examples/.
func TestRunDoesNotLoadExamples(t *testing.T) {
	useMediaPrices(t, map[string]float64{})
	issues, err := Run(repoRoot)
	if err != nil {
		t.Fatal(err)
	}
	for _, is := range issues {
		if strings.Contains(is, "examples") {
			t.Errorf("Run reported an example manifest: %s", is)
		}
	}
	arts, err := collectRemoteArtifacts(repoRoot)
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range arts {
		if strings.Contains(a.Label, "examples") {
			t.Errorf("verify-remote would fetch an example: %s", a.Label)
		}
	}
}
