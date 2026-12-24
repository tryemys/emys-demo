package config

import (
	"flag"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"gopkg.in/yaml.v3"
)

type ModelProfile struct {
	Dimensions     int    `yaml:"dimensions"`
	ContextTokens  int    `yaml:"context_tokens"`
	LlamaRevision  string `yaml:"llama_revision"`
	DocumentPrefix string `yaml:"document_prefix"`
	QueryPrefix    string `yaml:"query_prefix"`
}

var modelID = regexp.MustCompile(`^[A-Za-z0-9_-][A-Za-z0-9_.-]*(/[A-Za-z0-9_-][A-Za-z0-9_.-]*)*(:[A-Za-z0-9_.-]+)?$`)

func RegisterFlags(fs *flag.FlagSet) (path, model *string) {
	path = fs.String("config", "", "Emys Demo YAML configuration (overrides EMYS_DEMO_CONFIG)")
	model = new(string)
	fs.Func("model", "Embedding model `ID` from the server's /v1/models", func(name string) error {
		if !modelID.MatchString(name) {
			return fmt.Errorf("invalid model ID %q", name)
		}
		*model = name
		return nil
	})
	return path, model
}

func checkProfileConflicts(data []byte) error {
	// Inspect keys rather than decoded values: even an empty prefix is explicit.
	var raw struct {
		Semantic map[string]any `yaml:"semantic"`
	}
	if err := yaml.Unmarshal(data, &raw); err != nil {
		return err
	}
	var conflicts []string
	for _, field := range []string{"model", "llama_revision", "dimensions", "context_tokens", "document_prefix", "query_prefix"} {
		if _, ok := raw.Semantic[field]; ok {
			conflicts = append(conflicts, "semantic."+field)
		}
	}
	if len(conflicts) > 0 {
		return fmt.Errorf("-model conflicts with %s; use a corpus YAML without model fields (e.g. config/cities.yaml)", strings.Join(conflicts, ", "))
	}
	return nil
}

func loadProfile(configPath, name string) (ModelProfile, error) {
	var profile ModelProfile
	if !modelID.MatchString(name) {
		return profile, fmt.Errorf("invalid model ID %q", name)
	}
	dir := filepath.Join(filepath.Dir(configPath), "models")
	root, err := os.OpenRoot(dir)
	if os.IsNotExist(err) {
		return profile, nil
	}
	if err != nil {
		return profile, fmt.Errorf("open model profiles: %w", err)
	}
	defer root.Close()
	// Server IDs can include a repository namespace and a quantization tag.
	file := url.QueryEscape(name) + ".yaml"
	data, err := root.ReadFile(file)
	if os.IsNotExist(err) {
		return profile, nil
	}
	if err != nil {
		return profile, fmt.Errorf("read -model %q in %s: %w", name, dir, err)
	}
	if err := decodeYAML(data, filepath.Join(dir, file), &profile); err != nil {
		return profile, err
	}
	if profile.LlamaRevision != "" && strings.TrimSpace(profile.LlamaRevision) == "" {
		return profile, fmt.Errorf("profile %q: llama_revision cannot be whitespace", name)
	}
	return profile, nil
}
