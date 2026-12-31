package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// CompileSchema compiles a JSON Schema held as decoded YAML or JSON.
// Formats are asserted (`format: date` is one of the features the suite
// covers), and nothing is ever fetched: a schema is self-contained or it
// does not compile.
func CompileSchema(schema any) (*jsonschema.Schema, error) {
	raw, err := json.Marshal(schema)
	if err != nil {
		return nil, err
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	c := jsonschema.NewCompiler()
	c.AssertFormat()
	c.UseLoader(noLoader{})
	const url = "mem:///schema.json"
	if err := c.AddResource(url, doc); err != nil {
		return nil, err
	}
	return c.Compile(url)
}

// noLoader refuses every reference outside the schema itself.
type noLoader struct{}

func (noLoader) Load(url string) (any, error) {
	return nil, fmt.Errorf("the suite does not fetch schemas (%s)", url)
}

// ValidateJSON checks that text is one JSON value matching the schema. It
// returns "" or what is wrong.
func ValidateJSON(s *jsonschema.Schema, text string) string {
	v, err := jsonschema.UnmarshalJSON(strings.NewReader(text))
	if err != nil {
		return "not valid JSON: " + err.Error()
	}
	if err := s.Validate(v); err != nil {
		return "does not match the schema: " + excerpt(err.Error())
	}
	return ""
}

// ValidateArguments checks a call's arguments against its function's
// parameters schema: they must be a JSON object (OpenAI's contract, even
// for a function with no parameters) and, where there is a schema, match
// it. It returns "" or what is wrong.
func ValidateArguments(params *jsonschema.Schema, arguments string) string {
	var probe any
	if err := json.Unmarshal([]byte(arguments), &probe); err != nil {
		return "arguments are not valid JSON: " + err.Error()
	}
	if _, ok := probe.(map[string]any); !ok {
		return "arguments are not a JSON object"
	}
	if params == nil {
		return ""
	}
	if why := ValidateJSON(params, arguments); why != "" {
		return "arguments " + why
	}
	return ""
}

// unreliableKeywords are the schema keywords the suite must not rely on.
// The runtime accepts `not` and `patternProperties` and does not enforce
// them; the gateway refuses both, and a remote `$ref`, with 400 (proto
// design note 2026-12-31-tool-calling-structured-output, "Gateway rules").
// A case that used one would be testing something no customer can send.
var unreliableKeywords = []string{"not", "patternProperties"}

// LintSchema lists every use of a keyword the suite must not rely on, a
// `$ref` that is not local, and an empty schema (accepted by the runtime
// as "any object", so it checks nothing). Paths are JSON pointers.
func LintSchema(schema any) []string {
	var out []string
	if m, ok := schema.(map[string]any); ok && len(m) == 0 {
		out = append(out, "the schema is empty: it constrains nothing")
	}
	lintSchemaNode(schema, "", false, &out)
	sort.Strings(out)
	return out
}

// lintSchemaNode walks a schema. inNames is true directly under a keyword
// whose keys are names chosen by the author (properties, $defs), where a
// key called "not" is a property, not the keyword.
func lintSchemaNode(node any, path string, inNames bool, out *[]string) {
	switch n := node.(type) {
	case map[string]any:
		for k, v := range n {
			p := path + "/" + k
			if !inNames {
				for _, bad := range unreliableKeywords {
					if k == bad {
						*out = append(*out, fmt.Sprintf("%s: `%s` is not enforced by the runtime and is refused by the gateway", p, k))
					}
				}
				if k == "$ref" {
					if s, ok := v.(string); !ok || !strings.HasPrefix(s, "#") {
						*out = append(*out, fmt.Sprintf("%s: only a local `$ref` (\"#/...\") is accepted", p))
					}
				}
				// Values that are data, not schemas.
				if k == "enum" || k == "const" || k == "default" || k == "examples" || k == "required" {
					continue
				}
			}
			names := !inNames && (k == "properties" || k == "$defs" || k == "definitions" || k == "dependentSchemas")
			lintSchemaNode(v, p, names, out)
		}
	case []any:
		for i, v := range n {
			lintSchemaNode(v, fmt.Sprintf("%s/%d", path, i), false, out)
		}
	}
}
