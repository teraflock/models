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
// are fixture ids, not catalog models, and the numbers (USD, one of them
// a fraction of a cent) mean nothing.
var testMediaPrices = map[string]float64{
	"test-voice-82m": 0.75,
	"test-pixel-4b":  0.0025,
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
		assertIssue(t, issues, "the rate (USD) must be added to SPEC §7 first")
		assertIssue(t, issues, "mediaPricing in tools/validate/media.go")
	}
}

// --- struct fixtures --------------------------------------------------------

const (
	testCommit = "0123456789abcdef0123456789abcdef01234567"
	voiceBase  = "https://huggingface.co/acme/test-voice-GGUF/resolve/" + testCommit
	pixelBase  = "https://huggingface.co/acme/test-pixel-GGUF/resolve/" + testCommit
)

func speechManifest() Manifest {
	return Manifest{
		ID:          "test-voice-82m",
		DisplayName: "Test Voice 82M",
		Family:      "test-voice",
		ParamsB:     0.082,
		License:     License{Name: "Apache-2.0", URL: "https://example.com/LICENSE"},
		PayoutClass: "nano",
		Kind:        kindSpeech,
		PayoutShare: 0.40,
		Speech: &Speech{
			Voices:        []string{"alto", "tenor", "bass"},
			Formats:       []string{"wav", "pcm"},
			SampleRate:    24000,
			PricePerMchar: 0.75,
		},
		SourceRepo: "https://huggingface.co/acme/test-voice-GGUF",
		Quants: []Quant{{
			Quant:       "F32",
			ArtifactURL: voiceBase + "/test-voice-82m-F32.gguf",
			SHA256:      fakeSHA(0xa1),
			SizeBytes:   61_774_240,
			Mmproj:      &Part{URL: voiceBase + "/mmproj-test-voice-82m-F16.gguf", SHA256: fakeSHA(0xb2), SizeBytes: 208_456_512},
			// Far above 4x the 59 MB artifact: the footprint is declared.
			MinVRAMMB: 820,
			MinRAMMB:  820,
		}},
	}
}

func imageManifest() Manifest {
	distilled := 3.5
	return Manifest{
		ID:          "test-pixel-4b",
		DisplayName: "Test Pixel 4B",
		Family:      "test-pixel",
		ParamsB:     4,
		License:     License{Name: "Apache-2.0", URL: "https://example.com/LICENSE"},
		PayoutClass: "small",
		Kind:        kindImage,
		Runtime:     "sdcpp",
		PayoutShare: 0.45,
		Image: &Image{
			Sizes:             []string{"512x512", "768x768", "1024x1024"},
			DefaultSize:       "1024x1024",
			Steps:             4,
			Guidance:          1,
			DistilledGuidance: &distilled,
			Formats:           []string{"png", "jpeg"},
			PricePerMegapixel: 0.0025,
		},
		SourceRepo: "https://huggingface.co/acme/test-pixel-GGUF",
		Quants: []Quant{{
			Quant:       "q4_0",
			ArtifactURL: pixelBase + "/test-pixel-4b-Q4_0.gguf",
			SHA256:      fakeSHA(0xa1),
			SizeBytes:   2_460_378_560,
			Files: []File{
				{Role: "vae", URL: pixelBase + "/split_files/vae/test-vae.safetensors", SHA256: fakeSHA(0xb2), SizeBytes: 336_211_292},
				{Role: "llm", URL: pixelBase + "/prompt-llm-Q4_K_M.gguf", SHA256: fakeSHA(0xc3), SizeBytes: 2_497_281_312},
				{Role: "clip_l", URL: pixelBase + "/clip_l.safetensors", SHA256: shaPlaceholder, SizeBytes: 246_144_152},
			},
			MinVRAMMB: 11776,
			MinRAMMB:  11776,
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
	runMutations(t, validManifest, []mutation{
		{"kind omitted", func(m *Manifest) {}, ""},
		{"chat", func(m *Manifest) { m.Kind = "chat" }, ""},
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
		{"speech block on chat", func(m *Manifest) { m.Speech = speechManifest().Speech },
			"speech block on kind chat"},
		{"image block on an embedding model", func(m *Manifest) {
			m.Embeddings, m.FingerprintID = true, "fp-embed-v1"
			m.Image = imageManifest().Image
		}, "image block on kind embedding"},
		{"files on a chat quant", func(m *Manifest) { m.Quants[0].Files = imageManifest().Quants[0].Files },
			"quant Q4_K_M: files are the further files of an image model"},
	})
	runMutations(t, speechManifest, []mutation{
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

// A runtime is one of the known families, and one that serves the model's
// kind: llama.cpp everything but images, stable-diffusion.cpp images.
func TestRuntimeFamilies(t *testing.T) {
	runMutations(t, validManifest, []mutation{
		{"chat, omitted", func(m *Manifest) {}, ""},
		{"chat, llamacpp", func(m *Manifest) { m.Runtime = "llamacpp" }, ""},
		{"chat, sdcpp", func(m *Manifest) { m.Runtime = "sdcpp" },
			`runtime "sdcpp" does not serve chat models (served by: llamacpp)`},
		{"chat, unknown", func(m *Manifest) { m.Runtime = "mlx" },
			`runtime "mlx" is not a known runtime family (llamacpp, sdcpp)`},
		{"decision, sdcpp", func(m *Manifest) {
			m.Decision, m.FingerprintID, m.Runtime = true, "fp-decision-v1", "sdcpp"
		}, `runtime "sdcpp" does not serve decision models`},
	})
	runMutations(t, speechManifest, []mutation{
		{"speech, omitted", func(m *Manifest) {}, ""},
		{"speech, llamacpp", func(m *Manifest) { m.Runtime = "llamacpp" }, ""},
		{"speech, sdcpp", func(m *Manifest) { m.Runtime = "sdcpp" },
			`runtime "sdcpp" does not serve speech models (served by: llamacpp)`},
		{"speech, unknown", func(m *Manifest) { m.Runtime = "onnxruntime" },
			`runtime "onnxruntime" is not a known runtime family (llamacpp, sdcpp)`},
	})
	runMutations(t, imageManifest, []mutation{
		{"image, sdcpp", func(m *Manifest) {}, ""},
		{"image, omitted", func(m *Manifest) { m.Runtime = "" },
			"image models must name their runtime family (sdcpp) — omitted means llamacpp, which does not serve them"},
		{"image, llamacpp", func(m *Manifest) { m.Runtime = "llamacpp" },
			`runtime "llamacpp" does not serve image models (served by: sdcpp)`},
		{"image, unknown", func(m *Manifest) { m.Runtime = "comfyui" },
			`runtime "comfyui" is not a known runtime family (llamacpp, sdcpp)`},
	})
}

// Adding a runtime family is one entry in runtimeKinds.
func TestAddingARuntimeFamilyIsOneEntry(t *testing.T) {
	useMediaPrices(t, testMediaPrices)
	m := imageManifest()
	m.Runtime = "test-diffusion"
	assertIssue(t, CheckManifest(m, mediaSets), `runtime "test-diffusion" is not a known runtime family`)

	runtimeKinds["test-diffusion"] = []string{kindImage}
	t.Cleanup(func() { delete(runtimeKinds, "test-diffusion") })
	if issues := CheckManifest(m, mediaSets); len(issues) != 0 {
		t.Fatalf("a listed family must be accepted for the kinds it serves: %v", issues)
	}
	s := speechManifest()
	s.Runtime = "test-diffusion"
	assertIssue(t, CheckManifest(s, mediaSets), `runtime "test-diffusion" does not serve speech models`)
}

func TestMediaManifestRules(t *testing.T) {
	runMutations(t, speechManifest, []mutation{
		// Blocks.
		{"speech block missing", func(m *Manifest) { m.Speech = nil }, "kind: speech requires a speech block"},
		{"image block on speech", func(m *Manifest) { m.Image = imageManifest().Image }, "image block on kind speech"},
		// Token prices are 0.
		{"input token price", func(m *Manifest) { m.PriceIn = 0.014 }, "price_in_per_mtok and price_out_per_mtok must be 0 (got in=0.014, out=0)"},
		{"output token price", func(m *Manifest) { m.PriceOut = 0.03 }, "price_in_per_mtok and price_out_per_mtok must be 0 (got in=0, out=0.03)"},
		{"class token prices", func(m *Manifest) { priceAs(m, "nano") }, "speech models are not priced per token"},
		// Unit price (USD) is the model's SPEC §7 row.
		{"unit price off the table", func(m *Manifest) { m.Speech.PricePerMchar = 0.5 },
			`speech.price_per_mchar=0.5 USD does not match the §7 media price table for "test-voice-82m" (want 0.75 USD)`},
		{"unit price zero", func(m *Manifest) { m.Speech.PricePerMchar = 0 },
			`speech.price_per_mchar=0 USD does not match the §7 media price table`},
		{"model without a row", func(m *Manifest) { m.ID = "test-unpriced" },
			`speech model "test-unpriced" has no row in the SPEC §7 media price table — the rate (USD) must be added to SPEC §7 first`},
		{"model without a row and no block", func(m *Manifest) { m.ID, m.Speech = "test-unpriced", nil },
			"the rate (USD) must be added to SPEC §7 first"},
		// Payout share is the payout_class row's.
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
		// Formats: the vocabulary, and a default the endpoint can fall back to.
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

	f := func(v float64) *float64 { return &v }
	runMutations(t, imageManifest, []mutation{
		{"image block missing", func(m *Manifest) { m.Image = nil }, "kind: image requires an image block"},
		{"speech block on image", func(m *Manifest) { m.Speech = speechManifest().Speech }, "speech block on kind image"},
		{"token price", func(m *Manifest) { priceAs(m, "small") }, "image models are not priced per token"},
		{"unit price off the table", func(m *Manifest) { m.Image.PricePerMegapixel = 0.003 },
			`image.price_per_megapixel=0.003 USD does not match the §7 media price table for "test-pixel-4b" (want 0.0025 USD)`},
		{"model without a row", func(m *Manifest) { m.ID = "test-unpriced" },
			`image model "test-unpriced" has no row in the SPEC §7 media price table`},
		{"the row is looked up by model id", func(m *Manifest) { m.ID = "test-voice-82m" },
			`image.price_per_megapixel=0.0025 USD does not match the §7 media price table for "test-voice-82m" (want 0.75 USD)`},
		{"payout share off the class", func(m *Manifest) { m.PayoutShare = 0.40 },
			`payout_share=0.4 does not match §7 table for class "small" (want 0.45)`},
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
		// Guidance: the classifier-free scale, and the optional distilled one.
		{"guidance", func(m *Manifest) { m.Image.Guidance = -0.5 }, "image: guidance -0.5 must not be negative"},
		{"guidance zero", func(m *Manifest) { m.Image.Guidance = 0 }, ""},
		{"no distilled guidance", func(m *Manifest) { m.Image.DistilledGuidance = nil }, ""},
		{"distilled guidance zero", func(m *Manifest) { m.Image.DistilledGuidance = f(0) }, ""},
		{"distilled guidance negative", func(m *Manifest) { m.Image.DistilledGuidance = f(-3.5) }, "image: distilled_guidance -3.5 must not be negative"},
		// Formats.
		{"no formats", func(m *Manifest) { m.Image.Formats = nil }, "image: formats must list at least one format"},
		{"duplicate format", func(m *Manifest) { m.Image.Formats = []string{"png", "png"} }, `image: formats: duplicate format "png"`},
		{"unknown format", func(m *Manifest) { m.Image.Formats = []string{"png", "webp"} }, `image: formats: "webp" must be png or jpeg`},
		{"no default format", func(m *Manifest) { m.Image.Formats = []string{"jpeg"} }, "image: formats must include png"},
		{"png alone", func(m *Manifest) { m.Image.Formats = []string{"png"} }, ""},
		{"negative unit price", func(m *Manifest) { m.Image.PricePerMegapixel = -2.5 }, "image: price_per_megapixel -2.5 must not be negative"},
	})
}

// A speech model is two llama.cpp GGUFs: the model, and under mmproj the
// decoder and voices. It is named and pinned like any llama.cpp artifact;
// only the memory bounds and the fields it does not have differ.
func TestSpeechQuantRules(t *testing.T) {
	q0 := func(m *Manifest) *Quant { return &m.Quants[0] }
	runMutations(t, speechManifest, []mutation{
		// A canonical llama.cpp quant name, carried by the URL.
		{"Q8_0", func(m *Manifest) { q0(m).Quant, q0(m).ArtifactURL = "Q8_0", voiceBase+"/test-voice-82m-Q8_0.gguf" }, ""},
		{"lower-case label", func(m *Manifest) { q0(m).Quant = "f32" }, `quant f32: quant name "f32" is not a canonical llama.cpp quant name`},
		{"name missing", func(m *Manifest) { q0(m).Quant = "" }, `quant name "" is not a canonical llama.cpp quant name`},
		{"sd.cpp-only name", func(m *Manifest) { q0(m).Quant, q0(m).ArtifactURL = "Q4_K", voiceBase+"/test-voice-82m-Q4_K.gguf" },
			`quant name "Q4_K" is not a canonical llama.cpp quant name`},
		{"url without the quant", func(m *Manifest) { q0(m).ArtifactURL = voiceBase + "/test-voice-82m.gguf" },
			`quant F32: artifact_url "` + voiceBase + `/test-voice-82m.gguf" does not contain quant name "F32"`},
		{"duplicate quant", func(m *Manifest) { m.Quants = append(m.Quants, m.Quants[0]) }, "quant F32: duplicate quant entry"},
		// GGUF only, on Hugging Face, at a commit.
		{"onnx artifact", func(m *Manifest) { q0(m).ArtifactURL = voiceBase + "/test-voice-82m-F32.onnx" }, "is not a .gguf file"},
		{"artifact on another host", func(m *Manifest) {
			q0(m).ArtifactURL = "https://github.com/acme/test-voice/releases/download/v1.0/test-voice-82m-F32.gguf"
		}, `quant F32: artifact_url: "https://github.com/acme/test-voice/releases/download/v1.0/test-voice-82m-F32.gguf" is not a https://huggingface.co/<repo>/resolve/<commit>/<file> URL — speech and image artifacts must come from a host that pins a revision`},
		{"artifact on a branch", func(m *Manifest) {
			q0(m).ArtifactURL = "https://huggingface.co/acme/test-voice-GGUF/resolve/main/test-voice-82m-F32.gguf"
		}, `follows the moving revision "main"`},
		{"artifact missing", func(m *Manifest) { q0(m).ArtifactURL = "" }, "quant F32: artifact_url"},
		// Pinned: a real sha256 or the placeholder.
		{"artifact placeholder", func(m *Manifest) { q0(m).SHA256 = shaPlaceholder }, ""},
		{"artifact sha fake", func(m *Manifest) { q0(m).SHA256 = "deadbeef" }, `quant F32: sha256 "deadbeef" is neither`},
		{"artifact sha missing", func(m *Manifest) { q0(m).SHA256 = "" }, `quant F32: sha256 "" is neither 64 lowercase hex chars nor "TODO-verify"`},
		{"artifact size", func(m *Manifest) { q0(m).SizeBytes = 0 }, "quant F32: size_bytes must be positive"},
		// The second GGUF is required and is an mmproj like any other.
		{"mmproj missing", func(m *Manifest) { q0(m).Mmproj = nil }, "quant F32: mmproj is required on speech models"},
		{"mmproj placeholder", func(m *Manifest) { q0(m).Mmproj.SHA256 = shaPlaceholder }, ""},
		{"mmproj sha fake", func(m *Manifest) { q0(m).Mmproj.SHA256 = "nope" }, `quant F32: mmproj: sha256 "nope" is neither`},
		{"mmproj size", func(m *Manifest) { q0(m).Mmproj.SizeBytes = 0 }, "quant F32: mmproj: size_bytes must be positive"},
		{"mmproj not named mmproj", func(m *Manifest) { q0(m).Mmproj.URL = voiceBase + "/test-voice-82m-decoder-F16.gguf" },
			`quant F32: mmproj: url basename "test-voice-82m-decoder-F16.gguf" is not an mmproj*.gguf projector file`},
		{"mmproj on another host", func(m *Manifest) { q0(m).Mmproj.URL = "https://example.com/mmproj-test-voice-82m-F16.gguf" },
			`quant F32: mmproj: url: "https://example.com/mmproj-test-voice-82m-F16.gguf" is not a https://huggingface.co/<repo>/resolve/<commit>/<file> URL`},
		{"mmproj on a branch", func(m *Manifest) {
			q0(m).Mmproj.URL = "https://huggingface.co/acme/test-voice-GGUF/resolve/v1.0/mmproj-test-voice-82m-F16.gguf"
		}, `quant F32: mmproj: url "https://huggingface.co/acme/test-voice-GGUF/resolve/v1.0/mmproj-test-voice-82m-F16.gguf" follows the moving revision "v1.0"`},
		// What a speech model does not have.
		{"files", func(m *Manifest) { q0(m).Files = imageManifest().Quants[0].Files }, "quant F32: files is not allowed on speech models — the second GGUF (decoder and voices) goes in mmproj"},
		{"parts", func(m *Manifest) { q0(m).Parts = validParts().Parts }, "quant F32: parts is not allowed on speech models"},
		{"tok_s_estimates", func(m *Manifest) { q0(m).TokS = map[string]Envelope{"rtx-4090": {Min: 1, Max: 2}} },
			"quant F32: tok_s_estimates: speech models have no tokens per second"},
		// The footprint is declared, not derived from the artifact size.
		{"footprint below the artifact size", func(m *Manifest) { q0(m).MinVRAMMB, q0(m).MinRAMMB = 32, 32 }, ""},
		{"footprint far above the artifact size", func(m *Manifest) { q0(m).MinVRAMMB, q0(m).MinRAMMB = 4096, 8192 }, ""},
		{"min_vram_mb missing", func(m *Manifest) { q0(m).MinVRAMMB = 0 }, "quant F32: min_vram_mb is required"},
		{"min_ram_mb missing", func(m *Manifest) { q0(m).MinRAMMB = 0 }, "quant F32: min_ram_mb is required"},
	})
}

// An image model is a diffusion model plus files in the runtime's slots.
func TestImageQuantRules(t *testing.T) {
	q0 := func(m *Manifest) *Quant { return &m.Quants[0] }
	other := "https://huggingface.co/acme/elsewhere/resolve/" + testCommit
	runMutations(t, imageManifest, []mutation{
		// The label: not a llama.cpp quant name, but still a label, and the
		// URL need not carry it.
		{"label q4_k", func(m *Manifest) { q0(m).Quant = "q4_k" }, ""},
		{"label fp16", func(m *Manifest) { q0(m).Quant = "fp16" }, ""},
		{"label missing", func(m *Manifest) { q0(m).Quant = "" }, `quant label "" must be lower-case`},
		{"label upper-case", func(m *Manifest) { q0(m).Quant = "Q4_0" }, `quant label "Q4_0" must be lower-case`},
		{"label with a dash", func(m *Manifest) { q0(m).Quant = "fp-16" }, `quant label "fp-16" must be lower-case`},
		{"duplicate label", func(m *Manifest) { m.Quants = append(m.Quants, m.Quants[0]) }, "quant q4_0: duplicate quant entry"},
		// The artifact need not be GGUF, but it is on Hugging Face at a commit.
		{"safetensors artifact", func(m *Manifest) { q0(m).ArtifactURL = pixelBase + "/model.safetensors" }, ""},
		{"onnx artifact", func(m *Manifest) { q0(m).ArtifactURL = pixelBase + "/model.onnx" }, ""},
		{"bin artifact", func(m *Manifest) { q0(m).ArtifactURL = pixelBase + "/model.bin" }, ""},
		{"artifact with a query", func(m *Manifest) { q0(m).ArtifactURL = pixelBase + "/model.gguf?download=true" }, ""},
		{"pth artifact", func(m *Manifest) { q0(m).ArtifactURL = pixelBase + "/model.pth" },
			`quant q4_0: artifact_url: "` + pixelBase + `/model.pth" is not a .gguf, .safetensors, .onnx or .bin file`},
		{"artifact missing", func(m *Manifest) { q0(m).ArtifactURL = "" }, "quant q4_0: artifact_url: is required"},
		{"artifact on another host", func(m *Manifest) { q0(m).ArtifactURL = "https://example.com/test-pixel/model.gguf" },
			`quant q4_0: artifact_url: "https://example.com/test-pixel/model.gguf" is not a https://huggingface.co/<repo>/resolve/<commit>/<file> URL — speech and image artifacts must come from a host that pins a revision`},
		{"artifact over http", func(m *Manifest) {
			q0(m).ArtifactURL = "http://huggingface.co/acme/test-pixel-GGUF/resolve/" + testCommit + "/model.gguf"
		}, "must come from a host that pins a revision"},
		{"artifact on a branch", func(m *Manifest) {
			q0(m).ArtifactURL = "https://huggingface.co/acme/test-pixel-GGUF/resolve/main/model.gguf"
		}, `quant q4_0: artifact_url: "https://huggingface.co/acme/test-pixel-GGUF/resolve/main/model.gguf" follows the moving revision "main"`},
		// Every file is pinned: a real sha256 or the placeholder.
		{"artifact placeholder", func(m *Manifest) { q0(m).SHA256 = shaPlaceholder }, ""},
		{"artifact sha missing", func(m *Manifest) { q0(m).SHA256 = "" }, `quant q4_0: sha256 "" is neither 64 lowercase hex chars nor "TODO-verify"`},
		{"artifact sha fake", func(m *Manifest) { q0(m).SHA256 = "deadbeef" }, `quant q4_0: sha256 "deadbeef" is neither`},
		{"artifact sha upper-case", func(m *Manifest) { q0(m).SHA256 = strings.ToUpper(fakeSHA(0xa1)) }, "quant q4_0: sha256"},
		{"artifact size", func(m *Manifest) { q0(m).SizeBytes = 0 }, "quant q4_0: size_bytes must be positive"},
		{"file placeholder", func(m *Manifest) { q0(m).Files[0].SHA256 = shaPlaceholder }, ""},
		{"file sha missing", func(m *Manifest) { q0(m).Files[0].SHA256 = "" }, `quant q4_0: files[0]: sha256 "" is neither`},
		{"file sha fake", func(m *Manifest) { q0(m).Files[0].SHA256 = "todo" }, `quant q4_0: files[0]: sha256 "todo" is neither`},
		{"file size", func(m *Manifest) { q0(m).Files[0].SizeBytes = 0 }, "quant q4_0: files[0]: size_bytes must be positive"},
		{"file url missing", func(m *Manifest) { q0(m).Files[0].URL = "" }, "quant q4_0: files[0]: url: is required"},
		{"file extension", func(m *Manifest) { q0(m).Files[0].URL = pixelBase + "/vae.pt" },
			`quant q4_0: files[0]: url: "` + pixelBase + `/vae.pt" is not a .gguf, .safetensors, .onnx or .bin file`},
		{"file on another host", func(m *Manifest) { q0(m).Files[0].URL = "https://example.com/vae.safetensors" },
			`quant q4_0: files[0]: url: "https://example.com/vae.safetensors" is not a https://huggingface.co/<repo>/resolve/<commit>/<file> URL`},
		{"file on a branch", func(m *Manifest) {
			q0(m).Files[0].URL = "https://huggingface.co/acme/test-pixel-GGUF/resolve/v1.0/vae.safetensors"
		}, `quant q4_0: files[0]: url: "https://huggingface.co/acme/test-pixel-GGUF/resolve/v1.0/vae.safetensors" follows the moving revision "v1.0"`},
		{"file from another repo", func(m *Manifest) { q0(m).Files[0].URL = other + "/split_files/vae/vae.safetensors" }, ""},
		// Roles: the runtime's slot names, one file each.
		{"no files", func(m *Manifest) { q0(m).Files = nil }, ""},
		{"clip_g and t5xxl", func(m *Manifest) {
			q0(m).Files = append(q0(m).Files,
				File{Role: "clip_g", URL: other + "/clip_g.safetensors", SHA256: fakeSHA(0xd4), SizeBytes: 1},
				File{Role: "t5xxl", URL: other + "/t5xxl_fp16.safetensors", SHA256: fakeSHA(0xe5), SizeBytes: 1})
		}, ""},
		{"unknown role", func(m *Manifest) { q0(m).Files[0].Role = "tokenizer" },
			`quant q4_0: files[0]: role "tokenizer" must be vae, llm, clip_l, clip_g or t5xxl`},
		{"role voices", func(m *Manifest) { q0(m).Files[0].Role = "voices" }, `quant q4_0: files[0]: role "voices" must be vae, llm, clip_l, clip_g or t5xxl`},
		{"role text_encoder", func(m *Manifest) { q0(m).Files[2].Role = "text_encoder" }, `quant q4_0: files[2]: role "text_encoder" must be`},
		{"role text_encoder_2", func(m *Manifest) { q0(m).Files[2].Role = "text_encoder_2" }, `quant q4_0: files[2]: role "text_encoder_2" must be`},
		{"duplicate role", func(m *Manifest) { q0(m).Files[2].Role = "llm" }, `quant q4_0: files[2]: duplicate role "llm" — one file per role`},
		{"two files with one basename", func(m *Manifest) { q0(m).Files[2].URL = other + "/prompt-llm-Q4_K_M.gguf" },
			`quant q4_0: files[2]: basename "prompt-llm-Q4_K_M.gguf" is also that of files[1]`},
		{"file named like the artifact", func(m *Manifest) { q0(m).Files[1].URL = other + "/test-pixel-4b-Q4_0.gguf" },
			`quant q4_0: files[1]: basename "test-pixel-4b-Q4_0.gguf" is also that of artifact_url`},
		// The footprint is declared, not derived from the artifact size.
		{"footprint below the artifact size", func(m *Manifest) { q0(m).MinVRAMMB, q0(m).MinRAMMB = 128, 256 }, ""},
		{"footprint far above the artifact size", func(m *Manifest) { q0(m).MinVRAMMB, q0(m).MinRAMMB = 32768, 65536 }, ""},
		{"min_vram_mb missing", func(m *Manifest) { q0(m).MinVRAMMB = 0 }, "quant q4_0: min_vram_mb is required"},
		{"min_ram_mb missing", func(m *Manifest) { q0(m).MinRAMMB = 0 }, "quant q4_0: min_ram_mb is required"},
		// llama.cpp-only fields.
		{"tok_s_estimates", func(m *Manifest) { q0(m).TokS = map[string]Envelope{"rtx-4090": {Min: 1, Max: 2}} },
			"quant q4_0: tok_s_estimates: image models have no tokens per second"},
		{"parts", func(m *Manifest) { q0(m).Parts = validParts().Parts }, "quant q4_0: parts is llama.cpp's sharded GGUF series"},
		{"mmproj", func(m *Manifest) {
			q0(m).Mmproj = &Part{URL: pixelBase + "/mmproj-F16.gguf", SHA256: fakeSHA(0xd4), SizeBytes: 1}
		}, "quant q4_0: mmproj is llama.cpp's second-file slot"},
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
		{"footprint over 4x the artifact size", func(m *Manifest) { m.Quants[0].MinVRAMMB = 50000 }, "more than 4x"},
		{"no fingerprint set", func(m *Manifest) { m.FingerprintID = "" }, "has no file in fingerprints/prompts/"},
		{"zero token prices", func(m *Manifest) { m.PriceIn, m.PriceOut = 0, 0 }, "does not match §7 table"},
		{"another host is still fine", func(m *Manifest) { m.Quants[0].ArtifactURL = "https://mirror.example.com/model-Q4_K_M.gguf" }, ""},
	})
}

// --- TODO-verify, release, emit ------------------------------------------------

func readFixture(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "media", "valid", name+".yaml"))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func emitDoc(t *testing.T, root string, opts Options) (flatCatalog, string) {
	t.Helper()
	buf, err := EmitFlatWith(root, opts)
	if err != nil {
		t.Fatalf("EmitFlatWith: %v", err)
	}
	var doc flatCatalog
	if err := json.Unmarshal(buf, &doc); err != nil {
		t.Fatal(err)
	}
	return doc, string(buf)
}

// The flat catalog keeps speech and image entries out of `models`, the
// list a daemon that predates media output reads (it would list them as
// chat models), and writes them under `media_models` in the same shape.
func TestFlatCatalogPutsMediaModelsUnderTheirOwnKey(t *testing.T) {
	useMediaPrices(t, testMediaPrices)
	image := strings.Replace(readFixture(t, "image"), shaPlaceholder, fakeSHA(0xf6), 1) // pin the one draft file
	root := scratchRepo(t, map[string]string{
		"big-vl-70b":     singleFileManifest(fakeSHA(0xe5)),
		"test-voice-82m": readFixture(t, "speech"),
		"test-pixel-4b":  image,
	})
	if issues, err := RunWith(root, Options{Release: true}); err != nil || len(issues) != 0 {
		t.Fatalf("pinned catalog in release mode: err=%v issues=%v", err, issues)
	}
	doc, raw := emitDoc(t, root, Options{Release: true})

	if len(doc.Models) != 1 || doc.Models[0].ID != "big-vl-70b-q4_k_m" {
		t.Fatalf("`models` must hold the token model alone, got %+v", doc.Models)
	}
	if len(doc.MediaModels) != 2 {
		t.Fatalf("`media_models` must hold the speech and the image entry, got %+v", doc.MediaModels)
	}
	// What an old daemon decodes: `models`, nothing else.
	var old struct {
		Models []struct {
			ID string `json:"id"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(raw), &old); err != nil {
		t.Fatal(err)
	}
	for _, m := range old.Models {
		if strings.HasPrefix(m.ID, "test-") {
			t.Errorf("a reader of `models` alone sees the media entry %s", m.ID)
		}
	}

	byID := map[string]flatModel{}
	for _, fm := range doc.MediaModels {
		byID[fm.ID] = fm
	}
	sp, ok := byID["test-voice-82m-f32"]
	if !ok {
		t.Fatalf("no speech entry test-voice-82m-f32 in %v", doc.MediaModels)
	}
	if sp.Kind != kindSpeech || sp.Runtime != "" || sp.Quant != "F32" {
		t.Errorf("speech entry kind/runtime/quant: %+v", sp)
	}
	if sp.Mmproj == nil || sp.Mmproj.SHA256 != fakeSHA(0xb2) || sp.Mmproj.SizeBytes != 208456512 || len(sp.Files) != 0 {
		t.Errorf("speech entry must carry its second GGUF under mmproj and no files: %+v", sp)
	}
	if sp.Speech == nil || len(sp.Speech.Voices) != 3 || sp.Speech.SampleRate != 24000 || sp.Image != nil {
		t.Errorf("speech block not emitted: %+v", sp.Speech)
	}
	if sp.SizeBytes != 61774240 {
		t.Errorf("size_bytes = %d, want the model GGUF alone", sp.SizeBytes)
	}

	im, ok := byID["test-pixel-4b-q4_0"]
	if !ok {
		t.Fatalf("no image entry test-pixel-4b-q4_0 in %v", doc.MediaModels)
	}
	if im.Kind != kindImage || im.Runtime != "sdcpp" || im.Mmproj != nil {
		t.Errorf("image entry kind/runtime: %+v", im)
	}
	if len(im.Files) != 5 || im.Files[0].Role != "vae" || im.Files[0].SHA256 != fakeSHA(0xb2) || im.Files[4].Role != "t5xxl" {
		t.Errorf("files not emitted verbatim: %+v", im.Files)
	}
	if im.Image == nil || im.Image.DefaultSize != "1024x1024" || im.Image.Steps != 4 || im.Image.Guidance != 1 ||
		im.Image.DistilledGuidance == nil || *im.Image.DistilledGuidance != 3.5 {
		t.Errorf("image block not emitted: %+v", im.Image)
	}
	if im.SizeBytes != 2460378560 {
		t.Errorf("size_bytes = %d, want the main artifact alone (files are not counted)", im.SizeBytes)
	}
	for _, key := range []string{"price_per_mchar", "price_per_megapixel"} {
		if strings.Contains(raw, key) {
			t.Errorf("the flat catalog carries no prices, found %s", key)
		}
	}
}

// distilled_guidance is written only when the manifest sets it.
func TestFlatImageEntryWithoutDistilledGuidance(t *testing.T) {
	useMediaPrices(t, testMediaPrices)
	root := scratchRepo(t, map[string]string{"test-pixel-4b": readFixture(t, "image-minimal")})
	doc, raw := emitDoc(t, root, Options{})
	if len(doc.Models) != 0 || len(doc.MediaModels) != 1 {
		t.Fatalf("want one media entry and no model, got %+v", doc)
	}
	if strings.Contains(raw, "distilled_guidance") || doc.MediaModels[0].Image.DistilledGuidance != nil {
		t.Errorf("distilled_guidance emitted for a manifest that does not set it:\n%s", raw)
	}
	if !strings.Contains(raw, `"models": []`) {
		t.Errorf("`models` must stay an array when the catalog holds media models only:\n%s", raw)
	}
}

// A catalog without media models emits exactly the document it always
// did: no `media_models` key, no media keys on an entry.
func TestFlatCatalogOfTokenModelsIsUnchanged(t *testing.T) {
	root := scratchRepo(t, map[string]string{"big-vl-70b": shardedManifest("")})
	buf, err := EmitFlat(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{`"media_models"`, `"kind"`, `"runtime"`, `"files"`, `"speech"`, `"image"`} {
		if strings.Contains(string(buf), key) {
			t.Errorf("flat catalog of token models carries %s:\n%s", key, buf)
		}
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(buf, &top); err != nil {
		t.Fatal(err)
	}
	if len(top) != 1 || top["models"] == nil {
		t.Errorf("top-level keys = %v, want models alone", top)
	}
}

// A placeholder on a media model's files is treated like any other:
// accepted on a branch, named by the release gate, and it keeps the whole
// quant out of the flat catalog. A speech model's second GGUF is an
// mmproj and already followed those rules.
func TestMediaPlaceholdersFollowTheReleaseRules(t *testing.T) {
	useMediaPrices(t, testMediaPrices)

	// Image: valid/image.yaml has one file (t5xxl) still to verify.
	root := scratchRepo(t, map[string]string{"test-pixel-4b": readFixture(t, "image")})
	if issues, err := Run(root); err != nil || len(issues) != 0 {
		t.Fatalf("branch mode must accept the placeholder: err=%v issues=%v", err, issues)
	}
	issues, err := RunWith(root, Options{Release: true})
	if err != nil {
		t.Fatalf("RunWith: %v", err)
	}
	assertIssue(t, issues, `release: quant q4_0: files[4] (t5xxl) sha256 is "TODO-verify"`)
	if len(issues) != 1 {
		t.Errorf("want exactly one release issue, got %v", issues)
	}
	if _, err := EmitFlat(root); err == nil || !strings.Contains(err.Error(), "no verifiable quants") {
		t.Fatalf("a quant with a TODO-verify file must not be emitted, got err=%v", err)
	}
	if _, err := EmitFlatWith(root, Options{Release: true}); err == nil || !strings.Contains(err.Error(), "release catalog cannot carry") {
		t.Fatalf("release emit must refuse a placeholder file, got err=%v", err)
	}

	// Speech: the draft fixture has two quants; the first has both hashes
	// to verify, the second its mmproj.
	root = scratchRepo(t, map[string]string{"test-voice-82m": readFixture(t, "speech-draft-explicit")})
	if issues, err := Run(root); err != nil || len(issues) != 0 {
		t.Fatalf("branch mode must accept the placeholders: err=%v issues=%v", err, issues)
	}
	issues, err = RunWith(root, Options{Release: true})
	if err != nil {
		t.Fatalf("RunWith: %v", err)
	}
	assertIssue(t, issues, `release: quant F32: sha256 is "TODO-verify"`)
	assertIssue(t, issues, `release: quant F32: mmproj sha256 is "TODO-verify"`)
	assertIssue(t, issues, `release: quant Q8_0: mmproj sha256 is "TODO-verify"`)
	if len(issues) != 3 {
		t.Errorf("want exactly three release issues, got %v", issues)
	}
	if _, err := EmitFlat(root); err == nil || !strings.Contains(err.Error(), "no verifiable quants") {
		t.Fatalf("a speech quant with an unverified mmproj must not be emitted, got err=%v", err)
	}
}

// -verify-remote compares an image model's files, and a speech model's
// second GGUF, with the artifact host like any other pinned file.
func TestVerifyRemoteCoversMediaFiles(t *testing.T) {
	shaA, shaB, shaC := fakeSHA(0xa1), fakeSHA(0xb2), fakeSHA(0xc3)
	hub := fakeHub(t, map[string][]hfTreeEntry{
		"": {
			{Type: "file", Path: "model-Q4_0.gguf", LFS: lfs(shaA, 100)},
			{Type: "file", Path: "voice-F32.gguf", LFS: lfs(shaA, 50)},
			{Type: "file", Path: "mmproj-voice-F16.gguf", LFS: lfs(shaB, 9)},
		},
		"split_files/vae": {
			{Type: "file", Path: "split_files/vae/vae.safetensors", LFS: lfs(shaC, 7)}, // re-uploaded
		},
	})
	const base = "https://huggingface.co/acme/Model-GGUF/resolve/main"
	im := imageManifest()
	im.Quants[0].ArtifactURL, im.Quants[0].SHA256, im.Quants[0].SizeBytes = base+"/model-Q4_0.gguf", shaA, 100
	im.Quants[0].Files = []File{{Role: "vae", URL: base + "/split_files/vae/vae.safetensors", SHA256: shaB, SizeBytes: 7}}
	sp := speechManifest()
	sp.Quants[0].ArtifactURL, sp.Quants[0].SHA256, sp.Quants[0].SizeBytes = base+"/voice-F32.gguf", shaA, 50
	sp.Quants[0].Mmproj = &Part{URL: base + "/mmproj-voice-F16.gguf", SHA256: shaB, SizeBytes: 9}

	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "catalog"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, m := range map[string]Manifest{"pixel": im, "voice": sp} {
		raw, err := yaml.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "catalog", name+".yaml"), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	rep, err := VerifyRemote(root, RemoteOptions{BaseURL: hub.URL})
	if err != nil {
		t.Fatalf("VerifyRemote: %v", err)
	}
	if rep.Checked != 3 || len(rep.Issues) != 1 {
		t.Fatalf("checked=%d issues=%v, want three matches and the vae to drift", rep.Checked, rep.Issues)
	}
	if want := "quant q4_0 files[0] (vae): sha256 drift — manifest " + shaB + ", upstream " + shaC; !strings.Contains(rep.Issues[0], want) {
		t.Errorf("issue = %q, want it to contain %q", rep.Issues[0], want)
	}
}

// --- examples/ ----------------------------------------------------------------

// examplePrices prices the examples for the test. Their unit prices are
// the placeholder 0: SPEC §7 has no rate for any of them.
var examplePrices = map[string]float64{
	"kokoro-82m":      0,
	"flux.2-klein-4b": 0,
	"z-image-turbo":   0,
}

// The examples are not catalog entries (the validator reads catalog/
// only), so nothing else keeps them in step with the schema. Each must
// validate with a price row, be refused without one for that reason
// alone, carry the placeholder price, and be pinned in full: their
// hashes are real, read from the artifact host, so the release gate has
// nothing to name.
func TestExamplesValidate(t *testing.T) {
	files, err := filepath.Glob(filepath.Join(repoRoot, "examples", "*.yaml"))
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
	for id := range got {
		if _, ok := examplePrices[id]; !ok {
			t.Errorf("examples/%s.yaml has no entry in examplePrices", id)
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
			if (m.Speech != nil && m.Speech.PricePerMchar != 0) || (m.Image != nil && m.Image.PricePerMegapixel != 0) {
				t.Error("an example carries no rate: the unit price is the placeholder 0 until SPEC §7 has one")
			}

			// Without a SPEC §7 row: refused, and for that reason only.
			issues := runFixture(t, file, Options{})
			if len(issues) != 1 {
				t.Fatalf("want exactly the missing-rate issue on the real table, got %v", issues)
			}
			assertIssue(t, issues, "the rate (USD) must be added to SPEC §7 first")

			// With one: valid, release mode included (every hash is real).
			useMediaPrices(t, examplePrices)
			if issues := runFixture(t, file, Options{Release: true}); len(issues) != 0 {
				t.Fatalf("unexpected issues: %v", issues)
			}
			if strings.Contains(string(raw), "sha256: "+shaPlaceholder) {
				t.Errorf("an example is pinned in full; found a %s hash", shaPlaceholder)
			}
		})
	}
}

// The committed catalog carries no speech or image model: none can until
// SPEC §7 has its rate, and TestRepoIsValid would fail on one. This pins
// the other half: what Run and -verify-remote load is catalog/, never
// examples/.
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
