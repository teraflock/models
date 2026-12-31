package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/teraflock/models/tools/validate/certification"
	"gopkg.in/yaml.v3"
)

// manifest is the part of a catalog manifest the suite reads.
type manifest struct {
	ID         string  `yaml:"id"`
	Family     string  `yaml:"family"`
	Kind       string  `yaml:"kind"`
	Embeddings bool    `yaml:"embeddings"`
	Decision   bool    `yaml:"decision"`
	Quants     []quant `yaml:"quants"`
}

type quant struct {
	Quant        string          `yaml:"quant"`
	ArtifactURL  string          `yaml:"artifact_url"`
	SHA256       string          `yaml:"sha256"`
	Parts        []file          `yaml:"parts"`
	Mmproj       *file           `yaml:"mmproj"`
	Capabilities map[string]bool `yaml:"capabilities"`
}

// file is one pinned file of an artifact.
type file struct {
	URL    string `yaml:"url"`
	SHA256 string `yaml:"sha256"`
}

// files lists the quant's model files in load order (llama.cpp is given
// the first and finds the rest of a sharded series beside it).
func (q quant) files() []file {
	if len(q.Parts) > 0 {
		return q.Parts
	}
	return []file{{URL: q.ArtifactURL, SHA256: q.SHA256}}
}

// basename is the file name a URL ends in: the name flockd stores the
// file under.
func basename(url string) string {
	return url[strings.LastIndex(url, "/")+1:]
}

var sha256RE = regexp.MustCompile(`^[0-9a-f]{64}$`)

// chat reports whether the model answers chat requests: the only kind
// that can be certified.
func (m manifest) chat() bool {
	return (m.Kind == "" || m.Kind == "chat") && !m.Embeddings && !m.Decision
}

// sha is the artifact hash reports are keyed by, or "" while any hash is
// still a placeholder.
func (q quant) sha() string {
	if len(q.Parts) == 0 {
		if !sha256RE.MatchString(q.SHA256) {
			return ""
		}
		return q.SHA256
	}
	hashes := make([]string, len(q.Parts))
	for i, p := range q.Parts {
		if !sha256RE.MatchString(p.SHA256) {
			return ""
		}
		hashes[i] = p.SHA256
	}
	return certification.CompositeSHA256(hashes)
}

func loadManifest(root, id string) (manifest, string, error) {
	path := filepath.Join(root, "catalog", id+".yaml")
	raw, err := os.ReadFile(path)
	if err != nil {
		return manifest{}, path, err
	}
	var m manifest
	if err := yaml.Unmarshal(raw, &m); err != nil {
		return manifest{}, path, fmt.Errorf("%s: %w", path, err)
	}
	return m, path, nil
}

func loadCatalog(root string) ([]manifest, error) {
	files, err := filepath.Glob(filepath.Join(root, "catalog", "*.yaml"))
	if err != nil {
		return nil, err
	}
	sort.Strings(files)
	var out []manifest
	for _, f := range files {
		m, _, err := loadManifest(root, strings.TrimSuffix(filepath.Base(f), ".yaml"))
		if err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, nil
}

// findQuant returns the quant named name, matched without regard to case
// (flockd's model ids carry it lowercased).
func (m manifest) findQuant(name string) (quant, bool) {
	for _, q := range m.Quants {
		if strings.EqualFold(q.Quant, name) {
			return q, true
		}
	}
	return quant{}, false
}
