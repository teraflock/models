// Command certify runs the tool-calling and structured-output
// certification suite against a model and maintains the catalog's
// capability flags from the reports (README, "Certification").
//
//	certify run    run the suite against a target and write a report
//	certify apply  set and clear catalog flags from the reports
//	certify list   print the chat (model, quant) pairs in the catalog
//	certify lint   load the suite and report what is wrong with it
//	certify policy print the certification policy as key=value lines
//
// Usage, from tools/certify:
//
//	go run . run -root ../.. -target llama-server -url http://127.0.0.1:8080 \
//	    -model qwen4-35b-a3b -quant Q4_K_M -lane darwin-arm64-metal
//	go run . apply -root ../..
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"github.com/teraflock/models/tools/validate/certification"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "run":
		err = cmdRun(os.Args[2:])
	case "apply":
		err = cmdApply(os.Args[2:])
	case "list":
		err = cmdList(os.Args[2:])
	case "lint":
		err = cmdLint(os.Args[2:])
	case "policy":
		err = cmdPolicy(os.Args[2:])
	case "-h", "-help", "--help", "help":
		usage()
		return
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "certify: %v\n", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `usage: certify <command> [flags]

  run    run the suite against a target and write a report
  apply  set and clear catalog capability flags from the reports
  list   print the chat (model, quant) pairs in the catalog
  lint   load the suite and report what is wrong with it
  policy print the certification policy as key=value lines

"certify <command> -h" lists a command's flags.
`)
}

func cmdRun(args []string) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	root := fs.String("root", "../..", "path to the models repo root")
	target := fs.String("target", "llama-server", "llama-server (builds requests as flockd does) or openai (any OpenAI-compatible base URL)")
	url := fs.String("url", "", "base URL of the target, e.g. http://127.0.0.1:8080 (or start one: -llama-server and -models-dir)")
	llamaServer := fs.String("llama-server", "", "llama-server target, instead of -url: the llama-server binary to start for the run")
	modelsDir := fs.String("models-dir", "", "with -llama-server: directory holding <model>-<quant>/ as flockd lays it out (~/.teraflock/models)")
	ctxSize := fs.Int("ctx-size", 32768, "with -llama-server: --ctx-size")
	startTimeout := fs.Duration("start-timeout", 15*time.Minute, "with -llama-server: time allowed for the model to load")
	model := fs.String("model", "", "catalog model id, e.g. qwen4-35b-a3b")
	quantName := fs.String("quant", "", "quant, e.g. Q4_K_M")
	build := fs.String("runtime-build", "", "runtime build id the target runs (default: the policy's runtime_build)")
	lane := fs.String("lane", "", "runtime lane the target runs, os-arch-accel, e.g. darwin-arm64-metal")
	out := fs.String("out", "", "report path (default: certification/reports/<model>/<quant>/<runtime build>-<lane>.json under -root)")
	apiModel := fs.String("api-model", "", "openai target: the model name to send (default: <model>-<quant lowercased>)")
	groups := fs.String("groups", "", "run only these groups, comma-separated (the report is then partial and certifies nothing)")
	cases := fs.String("cases", "", "run only these case ids, comma-separated (partial, as -groups)")
	repeats := fs.Int("repeats", 0, "sampled repeats (default: the policy's; fewer cannot pass)")
	timeout := fs.Duration("timeout", 5*time.Minute, "time allowed for one request")
	fs.Parse(args)

	serve := *llamaServer != ""
	switch {
	case *model == "" || *quantName == "" || *lane == "":
		return fmt.Errorf("-model, -quant and -lane are required")
	case serve == (*url != ""):
		return fmt.Errorf("give -url, or -llama-server with -models-dir, not both")
	case serve && (*modelsDir == "" || *target != "llama-server"):
		return fmt.Errorf("-llama-server needs -models-dir and -target llama-server")
	}
	if !certification.ValidLane(*lane) {
		return fmt.Errorf("-lane %q is not os-arch-accel (e.g. darwin-arm64-metal)", *lane)
	}
	store, issues, err := certification.Load(*root)
	if err != nil {
		return err
	}
	if !store.Present {
		return fmt.Errorf("%s has no certification/policy.yaml", *root)
	}
	for _, is := range issues {
		// A stale report elsewhere must not stop a fresh run.
		fmt.Fprintf(os.Stderr, "certify: note: %s\n", is)
	}
	suite, err := LoadSuite(*root)
	if err != nil {
		return err
	}
	m, _, err := loadManifest(*root, *model)
	if err != nil {
		return err
	}
	if !m.chat() {
		return fmt.Errorf("%s is not a chat model", m.ID)
	}
	q, ok := m.findQuant(*quantName)
	if !ok {
		return fmt.Errorf("%s has no quant %s", m.ID, *quantName)
	}
	sha := q.sha()
	if sha == "" {
		return fmt.Errorf("%s %s is not pinned (TODO-verify): a report is keyed by the artifact's sha256", m.ID, q.Quant)
	}
	if *build == "" {
		*build = store.Policy.RuntimeBuild
	}
	if !certification.ValidRuntimeBuild(*build) {
		return fmt.Errorf("-runtime-build %q is not a runtime build id", *build)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if serve {
		fmt.Fprintf(os.Stderr, "certify: verifying the model files and starting %s\n", *llamaServer)
		started, stopServer, err := StartLlamaServer(ctx, ServeConfig{
			Binary: *llamaServer, ModelsDir: *modelsDir, Model: m, Quant: q,
			ContextSize: *ctxSize, StartTimeout: *startTimeout, Log: os.Stderr,
		})
		if err != nil {
			return err
		}
		defer stopServer()
		*url = started
	}

	var t Target
	switch *target {
	case "llama-server":
		t = newLlamaTarget(*url, m.Family, suite.Families[m.Family], *timeout).expectModelFile(basename(q.files()[0].URL))
	case "openai":
		name := *apiModel
		if name == "" {
			name = m.ID + "-" + strings.ToLower(q.Quant)
		}
		// The key comes from the environment only, so it is never in a
		// command line, a shell history or a workflow log.
		t = newOpenAITarget(*url, name, os.Getenv("CERTIFY_API_KEY"), *timeout)
	default:
		return fmt.Errorf("-target %q is not llama-server or openai", *target)
	}

	rep, err := Run(ctx, RunConfig{
		Suite: suite, Policy: store.Policy, Target: t,
		Model: m.ID, Quant: q.Quant, ModelSHA256: sha,
		RuntimeBuild: *build, Lane: *lane, Family: m.Family,
		Groups: splitList(*groups), CaseIDs: splitList(*cases),
		Repeats: *repeats, Log: os.Stderr,
	})
	if err != nil {
		return err
	}
	path := *out
	if path == "" {
		path = filepath.Join(*root, certification.ReportPath(m.ID, q.Quant, *build, *lane))
	}
	if err := WriteReport(path, rep); err != nil {
		return err
	}
	fmt.Printf("%s %s on %s, %s (%s target)\n%swrote %s\n", m.ID, q.Quant, *build, *lane, t.Kind(), Summary(rep), path)
	return nil
}

func cmdApply(args []string) error {
	fs := flag.NewFlagSet("apply", flag.ExitOnError)
	root := fs.String("root", "../..", "path to the models repo root")
	dry := fs.Bool("dry-run", false, "print what would change and write nothing")
	fs.Parse(args)
	changes, err := Apply(*root, *dry)
	if err != nil {
		return err
	}
	if len(changes) == 0 {
		fmt.Println("capability flags already match the reports")
		return nil
	}
	for _, c := range changes {
		if c.Now {
			fmt.Printf("set    %s %s %s\n", c.Model, c.Quant, c.Flag)
		} else {
			fmt.Printf("clear  %s %s %s: %s\n", c.Model, c.Quant, c.Flag, c.Why)
		}
	}
	return nil
}

func cmdList(args []string) error {
	fs := flag.NewFlagSet("list", flag.ExitOnError)
	root := fs.String("root", "../..", "path to the models repo root")
	missing := fs.String("missing", "", "only pairs with no current report on this lane (a full run of this suite version on the pinned artifact)")
	build := fs.String("runtime-build", "", "with -missing: the runtime build (default: the policy's)")
	fs.Parse(args)
	pairs, err := Pairs(*root, *missing, *build)
	if err != nil {
		return err
	}
	for _, p := range pairs {
		fmt.Printf("%s %s\n", p[0], p[1])
	}
	return nil
}

// Pairs lists the (model, quant) pairs that can be certified: chat models
// with a pinned artifact, in catalog order. With a lane it keeps only
// those that have no current report there for the runtime build: no
// report, or one from another suite version, a partial run, or an
// artifact the catalog no longer pins. That is the work a scheduled run
// has left; a report that is current and failing is not redone by it.
func Pairs(root, missingOnLane, build string) ([][2]string, error) {
	manifests, err := loadCatalog(root)
	if err != nil {
		return nil, err
	}
	var store *certification.Store
	if missingOnLane != "" {
		if !certification.ValidLane(missingOnLane) {
			return nil, fmt.Errorf("lane %q is not os-arch-accel", missingOnLane)
		}
		if store, _, err = certification.Load(root); err != nil {
			return nil, err
		}
		if build == "" {
			build = store.Policy.RuntimeBuild
		}
	}
	var out [][2]string
	for _, m := range manifests {
		if !m.chat() {
			continue
		}
		for _, q := range m.Quants {
			sha := q.sha()
			if sha == "" {
				continue
			}
			if store != nil && hasCurrentReport(store, m.ID, q.Quant, sha, build, missingOnLane) {
				continue
			}
			out = append(out, [2]string{m.ID, q.Quant})
		}
	}
	return out, nil
}

func hasCurrentReport(s *certification.Store, model, quantName, sha, build, lane string) bool {
	for _, r := range s.Reports {
		if r.Model == model && r.Quant == quantName && r.RuntimeBuildID == build && r.Lane == lane {
			return r.ModelSHA256 == sha && !r.Partial && r.SuiteVersion == s.Policy.SuiteVersion
		}
	}
	return false
}

// cmdPolicy prints the policy as key=value lines, for scripts.
func cmdPolicy(args []string) error {
	fs := flag.NewFlagSet("policy", flag.ExitOnError)
	root := fs.String("root", "../..", "path to the models repo root")
	fs.Parse(args)
	store, _, err := certification.Load(*root)
	if err != nil {
		return err
	}
	if !store.Present {
		return fmt.Errorf("%s has no certification/policy.yaml", *root)
	}
	fmt.Printf("suite_version=%d\nruntime_build=%s\nrequired_lanes=%s\n", store.Policy.SuiteVersion, store.Policy.RuntimeBuild, strings.Join(store.Policy.RequiredLanes, ","))
	return nil
}

func cmdLint(args []string) error {
	fs := flag.NewFlagSet("lint", flag.ExitOnError)
	root := fs.String("root", "../..", "path to the models repo root")
	fs.Parse(args)
	suite, err := LoadSuite(*root)
	if err != nil {
		return err
	}
	store, issues, err := certification.Load(*root)
	if err != nil {
		return err
	}
	if len(issues) > 0 {
		return fmt.Errorf("certification/ has problems:\n  %s", strings.Join(issues, "\n  "))
	}
	counts := map[string][2]int{}
	for _, c := range suite.Cases {
		n := counts[c.group]
		if c.Kind == certification.KindSampled {
			n[1]++
		} else {
			n[0]++
		}
		counts[c.group] = n
	}
	for _, g := range certification.Groups {
		fmt.Printf("%-20s %d structural, %d sampled\n", g, counts[g][0], counts[g][1])
	}
	fmt.Printf("suite OK: version %d, %d cases, runtime build %s, lanes %s\n",
		store.Policy.SuiteVersion, len(suite.Cases), store.Policy.RuntimeBuild, strings.Join(store.Policy.RequiredLanes, ", "))
	return nil
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}
