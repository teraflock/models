package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/teraflock/models/tools/validate/certification"
)

// structuralSeed is the seed of every temperature-0 run. Sampled runs use
// seeds 1..repeats.
const structuralSeed = 1

// RunConfig is one certification run.
type RunConfig struct {
	Suite        *Suite
	Policy       certification.Policy
	Target       Target
	Model, Quant string
	ModelSHA256  string
	RuntimeBuild string
	Lane         string
	Family       string
	// Groups and CaseIDs narrow the run; either makes the report partial.
	Groups  []string
	CaseIDs []string
	// Repeats overrides the policy's sampled repeats (0 = the policy's).
	// Fewer than the policy asks makes the sampled cases fail the bar.
	Repeats int
	Log     io.Writer
	Now     func() time.Time
}

// Run executes the suite and returns the report. An error means the run
// could not be completed (the target went away); a model that fails
// cases is a report, not an error.
func Run(ctx context.Context, cfg RunConfig) (*certification.Report, error) {
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.Log == nil {
		cfg.Log = io.Discard
	}
	repeats := cfg.Policy.Sampled.Repeats
	if cfg.Repeats > 0 {
		repeats = cfg.Repeats
	}
	started := cfg.Now()
	pre, err := cfg.Target.Preflight(ctx)
	if err != nil {
		return nil, fmt.Errorf("the target is not usable: %w", err)
	}

	markup := append([]string{}, genericMarkup...)
	if fam, ok := cfg.Suite.Families[cfg.Family]; ok {
		for _, m := range []string{fam.CallOpenToken, fam.CallCloseToken} {
			if m != "" && !contains(markup, m) {
				markup = append(markup, m)
			}
		}
	}

	rep := &certification.Report{
		SchemaVersion:  certification.ReportSchemaVersion,
		SuiteVersion:   cfg.Policy.SuiteVersion,
		CasesSHA256:    cfg.Suite.SHA256,
		Model:          cfg.Model,
		Quant:          cfg.Quant,
		ModelSHA256:    cfg.ModelSHA256,
		RuntimeBuildID: cfg.RuntimeBuild,
		Lane:           cfg.Lane,
		Target:         cfg.Target.Kind(),
		Partial:        len(cfg.Groups) > 0 || len(cfg.CaseIDs) > 0,
		StartedAt:      started.UTC().Format(time.RFC3339),
		Platform:       certification.Platform{OS: runtime.GOOS, Arch: runtime.GOARCH},
		Sampling:       certification.Sampled{Temperature: cfg.Policy.Sampled.Temperature, Repeats: repeats, MinPassRate: cfg.Policy.Sampled.MinPassRate},
		Preflight:      pre,
		Groups:         map[string]certification.GroupSummary{},
	}

	for _, c := range cfg.Suite.Cases {
		if len(cfg.Groups) > 0 && !contains(cfg.Groups, c.group) {
			continue
		}
		if len(cfg.CaseIDs) > 0 && !contains(cfg.CaseIDs, c.ID) {
			continue
		}
		res := certification.CaseResult{ID: c.ID, Group: c.group, Kind: c.Kind}
		runs, temp := 1, 0.0
		if c.Kind == certification.KindSampled {
			runs, temp = repeats, cfg.Policy.Sampled.Temperature
		}
		t0 := cfg.Now()
		for i := 0; i < runs; i++ {
			seed := structuralSeed
			if c.Kind == certification.KindSampled {
				seed = i + 1
			}
			reasons, err := runOnce(ctx, cfg.Target, c, seed, temp, markup)
			if err != nil {
				return nil, fmt.Errorf("case %s (seed %d): %w", c.ID, seed, err)
			}
			res.Runs++
			if len(reasons) == 0 {
				res.Passes++
			} else {
				res.Failures = append(res.Failures, certification.Failure{Seed: seed, Reasons: reasons})
			}
		}
		res.DurationMS = cfg.Now().Sub(t0).Milliseconds()
		res.Passed = certification.CasePassed(res, rep.Sampling)
		// The bar is the policy's: a run with fewer repeats than the
		// policy asks cannot pass a sampled case.
		if !certification.CasePassed(res, cfg.Policy.Sampled) {
			res.Passed = false
		}
		rep.Cases = append(rep.Cases, res)

		verdict := "ok  "
		if !res.Passed {
			verdict = "FAIL"
		}
		fmt.Fprintf(cfg.Log, "%s %-18s %-40s %d/%d  %.1fs\n", verdict, c.group, c.ID, res.Passes, res.Runs, float64(res.DurationMS)/1000)
		for _, f := range res.Failures {
			for _, r := range f.Reasons {
				fmt.Fprintf(cfg.Log, "       seed %d: %s\n", f.Seed, r)
			}
		}
	}

	for _, g := range certification.Groups {
		sum := certification.GroupSummary{Passed: true, FailedCases: []string{}}
		for _, c := range rep.Cases {
			if c.Group != g {
				continue
			}
			sum.Cases++
			if !c.Passed {
				sum.Passed = false
				sum.FailedCases = append(sum.FailedCases, c.ID)
			}
		}
		if sum.Cases == 0 {
			continue
		}
		if rep.Partial {
			// A group that was not run whole is not passed, whatever
			// the cases that did run say.
			sum.Passed = false
		}
		rep.Groups[g] = sum
	}
	rep.FinishedAt = cfg.Now().UTC().Format(time.RFC3339)
	return rep, nil
}

// runOnce plays one case once and returns why it failed (nothing = pass).
func runOnce(ctx context.Context, t Target, c *Case, seed int, temp float64, markup []string) ([]string, error) {
	req := Request{
		Messages:       c.Messages,
		Tools:          c.toolset,
		Choice:         c.ToolChoice,
		ChoiceName:     c.ToolName,
		Parallel:       c.Parallel == nil || *c.Parallel,
		ResponseFormat: c.ResponseFormat,
		Reasoning:      c.Reasoning,
		Temperature:    temp,
		Seed:           seed,
		MaxTokens:      c.MaxTokens,
		Stream:         c.Stream,
	}
	resp, err := t.Do(ctx, req)
	if err != nil {
		return nil, err
	}
	reasons := Evaluate(c, &c.Expect, req, resp, markup)
	if c.Then == nil || len(reasons) > 0 {
		return reasons, nil
	}

	// Second turn: the calls go back with their scripted results.
	if len(resp.ToolCalls) == 0 {
		return []string{"then: the first answer made no call to send back"}, nil
	}
	msgs := append([]Message{}, c.Messages...)
	msgs = append(msgs, Message{Role: "assistant", Content: resp.Content, ToolCalls: resp.ToolCalls})
	for _, call := range resp.ToolCalls {
		result, ok := c.ToolResults[call.Name]
		if !ok {
			return []string{fmt.Sprintf("then: the case scripts no result for %s", call.Name)}, nil
		}
		msgs = append(msgs, Message{Role: "tool", ToolCallID: call.ID, Content: result})
	}
	if c.Then.User != "" {
		msgs = append(msgs, Message{Role: "user", Content: c.Then.User})
	}
	req.Messages = msgs
	resp2, err := t.Do(ctx, req)
	if err != nil {
		return nil, err
	}
	for _, r := range Evaluate(c, &c.Then.Expect, req, resp2, markup) {
		reasons = append(reasons, "then: "+r)
	}
	return reasons, nil
}

// WriteReport writes the report as indented JSON, creating directories.
func WriteReport(path string, rep *certification.Report) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false) // "<tool_call>" should read as itself
	if err := enc.Encode(rep); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}

// Summary renders the per-group verdicts for people.
func Summary(rep *certification.Report) string {
	var b strings.Builder
	for _, g := range certification.Groups {
		sum, ok := rep.Groups[g]
		if !ok {
			fmt.Fprintf(&b, "%-20s not run\n", g)
			continue
		}
		switch {
		case sum.Passed:
			fmt.Fprintf(&b, "%-20s PASS  %d cases\n", g, sum.Cases)
		case len(sum.FailedCases) == 0:
			fmt.Fprintf(&b, "%-20s partial run: %d cases passed, certifies nothing\n", g, sum.Cases)
		default:
			fmt.Fprintf(&b, "%-20s FAIL  %d of %d cases failed: %s\n", g, len(sum.FailedCases), sum.Cases, strings.Join(sum.FailedCases, ", "))
		}
	}
	return b.String()
}
