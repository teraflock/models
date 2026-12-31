package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// ServeConfig starts a llama-server for one quant, for a machine that has
// the runtime and the model files on disk but nothing serving them (a
// certification runner).
type ServeConfig struct {
	// Binary is the llama-server executable of the runtime build under
	// test.
	Binary string
	// ModelsDir holds one directory per quant, named as flockd names it,
	// <model id>-<quant lowercased>, with the files under their upstream
	// names (the layout of ~/.teraflock/models).
	ModelsDir    string
	Model        manifest
	Quant        quant
	ContextSize  int
	StartTimeout time.Duration
	Log          io.Writer
}

// StartLlamaServer verifies the model files against the catalog, starts
// llama-server on a free local port with the arguments flockd uses for a
// chat model, and waits until it is healthy. stop ends the server.
func StartLlamaServer(ctx context.Context, cfg ServeConfig) (url string, stop func(), err error) {
	dir := filepath.Join(cfg.ModelsDir, cfg.Model.ID+"-"+strings.ToLower(cfg.Quant.Quant))
	files := cfg.Quant.files()
	// A report is keyed by the catalog's hash, so the files that are
	// about to be tested have to be the ones the catalog pins.
	for _, f := range files {
		if err := verifyFile(filepath.Join(dir, basename(f.URL)), f.SHA256); err != nil {
			return "", nil, err
		}
	}
	port, err := freePort()
	if err != nil {
		return "", nil, err
	}
	args := []string{
		"-m", filepath.Join(dir, basename(files[0].URL)),
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--parallel", "1",
		"--no-webui",
		"--reasoning-format", "deepseek",
		"--ctx-size", strconv.Itoa(cfg.ContextSize),
		"--n-gpu-layers", "999",
	}
	if cfg.Quant.Mmproj != nil {
		mm := filepath.Join(dir, basename(cfg.Quant.Mmproj.URL))
		if err := verifyFile(mm, cfg.Quant.Mmproj.SHA256); err != nil {
			return "", nil, err
		}
		args = append(args, "--mmproj", mm)
	}
	cmd := exec.Command(cfg.Binary, args...)
	cmd.Stdout, cmd.Stderr = cfg.Log, cfg.Log
	if err := cmd.Start(); err != nil {
		return "", nil, fmt.Errorf("starting %s: %w", cfg.Binary, err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	stop = func() {
		_ = cmd.Process.Signal(os.Interrupt)
		select {
		case <-exited:
		case <-time.After(15 * time.Second):
			_ = cmd.Process.Kill()
			<-exited
		}
	}

	url = fmt.Sprintf("http://127.0.0.1:%d", port)
	deadline := time.After(cfg.StartTimeout)
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	probe := &http.Client{Timeout: 5 * time.Second}
	for {
		select {
		case err := <-exited:
			return "", nil, fmt.Errorf("llama-server exited before it was ready: %v", err)
		case <-ctx.Done():
			stop()
			return "", nil, ctx.Err()
		case <-deadline:
			stop()
			return "", nil, fmt.Errorf("llama-server was not healthy after %s", cfg.StartTimeout)
		case <-tick.C:
			// 503 while the model loads, 200 once it can answer.
			resp, err := probe.Get(url + "/health")
			if err != nil {
				continue
			}
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return url, stop, nil
			}
		}
	}
}

func verifyFile(path, want string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("model file: %w", err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		return fmt.Errorf("%s has sha256 %s, the catalog pins %s", path, got, want)
	}
	return nil
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}
