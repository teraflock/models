package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestMain lets the test binary stand in for llama-server: StartLlamaServer
// is given a wrapper script that re-runs this binary with
// CERTIFY_FAKE_LLAMA set.
func TestMain(m *testing.M) {
	switch os.Getenv("CERTIFY_FAKE_LLAMA") {
	case "":
		os.Exit(m.Run())
	case "exit":
		fmt.Fprintln(os.Stderr, "error: failed to load model")
		os.Exit(1)
	}
	fakeLlamaServer(os.Args[1:])
}

// fakeLlamaServer records its arguments, answers /health with 503 twice
// (a model still loading) and then 200, and leaves on SIGINT.
func fakeLlamaServer(args []string) {
	port := ""
	for i, a := range args {
		if a == "--port" && i+1 < len(args) {
			port = args[i+1]
		}
	}
	if path := os.Getenv("CERTIFY_FAKE_ARGS"); path != "" {
		_ = os.WriteFile(path, []byte(strings.Join(args, "\n")), 0o644)
	}
	probes := 0
	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		probes++
		if probes <= 2 {
			http.Error(w, `{"error":{"message":"Loading model"}}`, http.StatusServiceUnavailable)
			return
		}
		io.WriteString(w, `{"status":"ok"}`)
	})
	go func() {
		ch := make(chan os.Signal, 1)
		signal.Notify(ch, os.Interrupt)
		<-ch
		os.Exit(0)
	}()
	if err := http.ListenAndServe("127.0.0.1:"+port, nil); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// serveFixture lays out a models directory as flockd does and returns a
// config for the sharded test quant, with the fake llama-server as binary.
func serveFixture(t *testing.T, mode string) (ServeConfig, string) {
	t.Helper()
	dir := t.TempDir()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	argsFile := filepath.Join(dir, "args.txt")
	bin := filepath.Join(dir, "llama-server")
	script := fmt.Sprintf("#!/bin/sh\nCERTIFY_FAKE_LLAMA=%s CERTIFY_FAKE_ARGS=%q exec %q \"$@\"\n", mode, argsFile, self)
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	modelDir := filepath.Join(dir, "models", "test-model-q4_k_m")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	put := func(name, content string) file {
		if err := os.WriteFile(filepath.Join(modelDir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256([]byte(content))
		return file{URL: "https://huggingface.co/x/y/resolve/0123/" + name, SHA256: hex.EncodeToString(sum[:])}
	}
	mm := put("mmproj-Test-F16.gguf", "projector")
	q := quant{Quant: "Q4_K_M", Parts: []file{put("Test-Q4_K_M-00001-of-00002.gguf", "part one"), put("Test-Q4_K_M-00002-of-00002.gguf", "part two")}, Mmproj: &mm}
	return ServeConfig{
		Binary: bin, ModelsDir: filepath.Join(dir, "models"), Model: manifest{ID: "test-model"}, Quant: q,
		ContextSize: 32768, StartTimeout: 20 * time.Second, Log: io.Discard,
	}, argsFile
}

func TestStartLlamaServer(t *testing.T) {
	cfg, argsFile := serveFixture(t, "1")
	url, stop, err := StartLlamaServer(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Get(url + "/health")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("the server must be healthy when StartLlamaServer returns: %v %v", err, resp)
	}
	resp.Body.Close()

	// The arguments flockd gives a chat model, on the port that was picked.
	raw, _ := os.ReadFile(argsFile)
	dir := filepath.Join(cfg.ModelsDir, "test-model-q4_k_m")
	want := []string{
		"-m", filepath.Join(dir, "Test-Q4_K_M-00001-of-00002.gguf"),
		"--host", "127.0.0.1", "--port", url[strings.LastIndex(url, ":")+1:],
		"--parallel", "1", "--no-webui", "--reasoning-format", "deepseek",
		"--ctx-size", "32768", "--n-gpu-layers", "999",
		"--mmproj", filepath.Join(dir, "mmproj-Test-F16.gguf"),
	}
	if string(raw) != strings.Join(want, "\n") {
		t.Errorf("llama-server arguments:\n%s\nwant:\n%s", raw, strings.Join(want, "\n"))
	}

	stop()
	if _, err := (&http.Client{Timeout: time.Second}).Get(url + "/health"); err == nil {
		t.Error("stop must end the server")
	}
}

func TestStartLlamaServerRefusesFilesTheCatalogDoesNotPin(t *testing.T) {
	cfg, argsFile := serveFixture(t, "1")
	// Part two was re-uploaded upstream since the catalog was written.
	if err := os.WriteFile(filepath.Join(cfg.ModelsDir, "test-model-q4_k_m", "Test-Q4_K_M-00002-of-00002.gguf"), []byte("another file"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, _, err := StartLlamaServer(context.Background(), cfg)
	if err == nil || !strings.Contains(err.Error(), "the catalog pins "+cfg.Quant.Parts[1].SHA256) {
		t.Fatalf("a file that is not the pinned one must not be served, got %v", err)
	}
	if _, statErr := os.Stat(argsFile); statErr == nil {
		t.Error("llama-server was started although verification failed")
	}

	cfg, _ = serveFixture(t, "1")
	os.Remove(filepath.Join(cfg.ModelsDir, "test-model-q4_k_m", "mmproj-Test-F16.gguf"))
	if _, _, err := StartLlamaServer(context.Background(), cfg); err == nil || !strings.Contains(err.Error(), "mmproj-Test-F16.gguf") {
		t.Fatalf("a missing projector must be an error, got %v", err)
	}
}

func TestStartLlamaServerReportsAServerThatDies(t *testing.T) {
	cfg, _ := serveFixture(t, "exit")
	if _, _, err := StartLlamaServer(context.Background(), cfg); err == nil || !strings.Contains(err.Error(), "exited before it was ready") {
		t.Fatalf("got %v", err)
	}
}

// A server holding another model's file is refused before any case runs:
// the report would be filed under a hash it never tested.
func TestPreflightRefusesAnotherModelsFile(t *testing.T) {
	f := newFakeServer(t)
	held := newLlamaTarget(f.URL, "testfam", Family{CallOpenToken: "<tool_call>"}, 5*time.Second).expectModelFile("Test-Q4_K_M.gguf")
	info, err := held.Preflight(context.Background())
	if err != nil || info["model_file"] != "Test-Q4_K_M.gguf" {
		t.Fatalf("the right file must pass: %v %v", err, info)
	}
	other := newLlamaTarget(f.URL, "testfam", Family{CallOpenToken: "<tool_call>"}, 5*time.Second).expectModelFile("Other-Q4_K_M.gguf")
	if _, err := other.Preflight(context.Background()); err == nil || !strings.Contains(err.Error(), "the server holds Test-Q4_K_M.gguf, but the catalog's file for this quant is Other-Q4_K_M.gguf") {
		t.Fatalf("got %v", err)
	}
}
