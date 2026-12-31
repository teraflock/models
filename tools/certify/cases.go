package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
	"github.com/teraflock/models/tools/validate/certification"
	"gopkg.in/yaml.v3"
)

// Case is one scripted conversation and the structure its answer must
// have. Cases never state expected wording: every check is on shape
// (calls, names, arguments against their schema, JSON against its schema,
// stream framing) or on data the conversation itself supplied.
type Case struct {
	ID string `yaml:"id"`
	// Kind is structural (once, temperature 0; the default) or sampled
	// (once per seed at the policy's temperature).
	Kind string `yaml:"kind"`
	// Covers says, for people, what the case is there to show.
	Covers string `yaml:"covers"`
	// Reasoning is what the request says about reasoning effort: off
	// ("none"; what a case gets when it does not say), default (the
	// request names no effort) or low (the request asks for "low").
	Reasoning string    `yaml:"reasoning"`
	Stream    bool      `yaml:"stream"`
	MaxTokens int       `yaml:"max_tokens"`
	Messages  []Message `yaml:"messages"`
	// Tools names a toolset in toolsets.yaml.
	Tools string `yaml:"tools"`
	// ToolChoice is auto (the default with tools), none, required or
	// named; ToolName is the function for named.
	ToolChoice string `yaml:"tool_choice"`
	ToolName   string `yaml:"tool_name"`
	// Parallel false sends parallel_tool_calls: false.
	Parallel       *bool           `yaml:"parallel"`
	ResponseFormat *ResponseFormat `yaml:"response_format"`
	Expect         Expect          `yaml:"expect"`
	// ToolResults scripts what each function returns, by name, for Then.
	ToolResults map[string]string `yaml:"tool_results"`
	// Then continues the conversation: the answer's calls are sent back
	// with their scripted results, and the next answer is checked.
	Then *Then `yaml:"then"`

	group    string
	toolset  []ToolDef
	params   map[string]*jsonschema.Schema // by function name; nil = no schema
	respSpec *jsonschema.Schema
}

// Then is the second turn of a round trip.
type Then struct {
	// User, when set, is a further user message after the tool results.
	User   string `yaml:"user"`
	Expect Expect `yaml:"expect"`
}

// Expect is what an answer must look like, beyond what the request itself
// promises (check.go applies the mode's promises to every answer).
type Expect struct {
	// Finish is the finish_reason: stop or tool_calls.
	Finish string `yaml:"finish"`
	// Calls bounds the number of tool calls.
	Calls *Range `yaml:"calls"`
	// Names constrains which functions are called.
	Names *Names `yaml:"names"`
	// Args are checks on one argument of a call.
	Args []ArgCheck `yaml:"args"`
	// Content is nonempty or empty ("" = either).
	Content string `yaml:"content"`
	// ContentMatches is a regular expression the text must match. Use it
	// only for data the conversation supplied (a value from a tool
	// result), never for wording.
	ContentMatches string `yaml:"content_matches"`

	contentRE *regexp.Regexp
}

// Range is an inclusive bound; a nil side is open.
type Range struct {
	Min *int `yaml:"min"`
	Max *int `yaml:"max"`
}

// Names constrains the functions called: every call is one of Only (when
// set), and every name in Include is called at least once.
type Names struct {
	Only    []string `yaml:"only"`
	Include []string `yaml:"include"`
}

// ArgCheck matches one argument, found by JSON pointer in the arguments
// of the first call to Name, against a regular expression.
type ArgCheck struct {
	Name    string `yaml:"name"`
	Pointer string `yaml:"pointer"`
	Pattern string `yaml:"pattern"`

	re *regexp.Regexp
}

// Suite is the loaded case files.
type Suite struct {
	Cases []*Case
	// SHA256 is over the case files and toolsets, in name order: recorded
	// in a report so a run can be tied to the exact cases it used.
	SHA256 string
	// Families maps a catalog `family` to its template's call-opening
	// token (families.yaml).
	Families map[string]Family
}

// Family is what the suite knows about a chat-template family.
type Family struct {
	// CallOpenToken is the single token that opens a tool call in the
	// template's markup. Forbidding it is how `tool_choice: none` is kept
	// on llama.cpp.
	CallOpenToken string `yaml:"call_open_token"`
	// CallCloseToken is the token that closes a call, for a family that
	// has one. It is forbidden too when it is a single token, and both
	// are taken out of the text under `tool_choice: none`.
	CallCloseToken string `yaml:"call_close_token"`
}

type caseFileDoc struct {
	Group       string  `yaml:"group"`
	Description string  `yaml:"description"`
	Cases       []*Case `yaml:"cases"`
}

type toolsetsDoc struct {
	Toolsets map[string][]ToolDef `yaml:"toolsets"`
}

type familiesDoc struct {
	Families map[string]Family `yaml:"families"`
}

var toolNameRE = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// maxDefinitions is the gateway's cap on tools in one request.
const maxDefinitions = 128

// LoadSuite reads and checks certification/cases, toolsets.yaml and
// families.yaml under root. Every problem is reported at once.
func LoadSuite(root string) (*Suite, error) {
	dir := filepath.Join(root, certification.Dir)
	h := sha256.New()
	var problems []string
	bad := func(format string, v ...any) { problems = append(problems, fmt.Sprintf(format, v...)) }

	var ts toolsetsDoc
	if raw, err := readStrict(filepath.Join(dir, "toolsets.yaml"), &ts); err != nil {
		return nil, err
	} else {
		h.Write(raw)
	}
	var fams familiesDoc
	if raw, err := readStrict(filepath.Join(dir, "families.yaml"), &fams); err != nil {
		return nil, err
	} else {
		h.Write(raw)
	}

	// Toolsets: names, sizes, schemas.
	setParams := map[string]map[string]*jsonschema.Schema{}
	for _, name := range sortedKeys(ts.Toolsets) {
		defs := ts.Toolsets[name]
		if len(defs) == 0 || len(defs) > maxDefinitions {
			bad("toolsets.yaml: %s has %d definitions (1 to %d)", name, len(defs), maxDefinitions)
		}
		seen := map[string]bool{}
		setParams[name] = map[string]*jsonschema.Schema{}
		for _, d := range defs {
			where := fmt.Sprintf("toolsets.yaml: %s.%s", name, d.Name)
			if !toolNameRE.MatchString(d.Name) {
				bad("%s: function names match %s", where, toolNameRE)
			}
			if seen[d.Name] {
				bad("%s: defined twice", where)
			}
			seen[d.Name] = true
			if d.Parameters == nil {
				setParams[name][d.Name] = nil
				continue
			}
			for _, l := range LintSchema(map[string]any(d.Parameters)) {
				bad("%s: parameters%s", where, l)
			}
			s, err := CompileSchema(d.Parameters)
			if err != nil {
				bad("%s: parameters: %v", where, err)
			}
			setParams[name][d.Name] = s
		}
	}

	files, err := filepath.Glob(filepath.Join(dir, "cases", "*.yaml"))
	if err != nil {
		return nil, err
	}
	sort.Strings(files)
	if len(files) == 0 {
		return nil, fmt.Errorf("no case files under %s", filepath.Join(dir, "cases"))
	}
	suite := &Suite{Families: fams.Families}
	ids := map[string]bool{}
	for _, f := range files {
		var doc caseFileDoc
		raw, err := readStrict(f, &doc)
		if err != nil {
			return nil, err
		}
		h.Write(raw)
		base := filepath.Base(f)
		if doc.Group != strings.TrimSuffix(base, ".yaml") || !contains(certification.Groups, doc.Group) {
			bad("%s: group %q must be the filename and one of %s", base, doc.Group, strings.Join(certification.Groups, ", "))
			continue
		}
		for _, c := range doc.Cases {
			c.group = doc.Group
			if ids[c.ID] {
				bad("%s: case id %q is used twice", base, c.ID)
			}
			ids[c.ID] = true
			for _, p := range c.check(ts.Toolsets, setParams) {
				bad("%s: %s: %s", base, c.ID, p)
			}
			suite.Cases = append(suite.Cases, c)
		}
	}
	if len(problems) > 0 {
		return nil, fmt.Errorf("the suite is not valid:\n  %s", strings.Join(problems, "\n  "))
	}
	suite.SHA256 = hex.EncodeToString(h.Sum(nil))
	return suite, nil
}

// check fills the case's defaults and derived fields and returns what is
// wrong with it.
func (c *Case) check(toolsets map[string][]ToolDef, setParams map[string]map[string]*jsonschema.Schema) []string {
	var out []string
	bad := func(format string, v ...any) { out = append(out, fmt.Sprintf(format, v...)) }

	if c.Kind == "" {
		c.Kind = certification.KindStructural
	}
	if c.Kind != certification.KindStructural && c.Kind != certification.KindSampled {
		bad("kind %q is not structural or sampled", c.Kind)
	}
	if c.Reasoning == "" {
		c.Reasoning = ReasoningOff
	}
	if c.Reasoning != ReasoningOff && c.Reasoning != ReasoningDefault && c.Reasoning != ReasoningLow {
		bad("reasoning %q is not off, default or low", c.Reasoning)
	}
	if c.MaxTokens <= 0 {
		bad("max_tokens is required: an answer with no cap can run for minutes")
	}
	if len(c.Messages) == 0 {
		bad("no messages")
	}
	for i, m := range c.Messages {
		switch m.Role {
		case "system", "user":
			if m.Content == "" {
				bad("message %d: a %s message needs content", i, m.Role)
			}
		case "assistant":
			if m.Content == "" && len(m.ToolCalls) == 0 {
				bad("message %d: an assistant message needs content or tool_calls", i)
			}
		case "tool":
			if m.ToolCallID == "" {
				bad("message %d: a tool message needs tool_call_id", i)
			}
		default:
			bad("message %d: role %q", i, m.Role)
		}
	}

	// Tools and the choice.
	if c.Tools == "" {
		if c.ToolChoice != "" || c.ToolName != "" || c.Parallel != nil {
			bad("tool_choice, tool_name and parallel need tools")
		}
	} else {
		defs, ok := toolsets[c.Tools]
		if !ok {
			bad("toolset %q is not in toolsets.yaml", c.Tools)
		}
		c.toolset = defs
		c.params = setParams[c.Tools]
		if c.ToolChoice == "" {
			c.ToolChoice = ChoiceAuto
		}
		switch c.ToolChoice {
		case ChoiceAuto, ChoiceNone, ChoiceRequired:
			if c.ToolName != "" {
				bad("tool_name goes with tool_choice: named")
			}
		case ChoiceNamed:
			if _, ok := c.params[c.ToolName]; !ok {
				bad("tool_name %q is not in toolset %s", c.ToolName, c.Tools)
			}
		default:
			bad("tool_choice %q is not auto, none, required or named", c.ToolChoice)
		}
		forced := c.ToolChoice == ChoiceRequired || c.ToolChoice == ChoiceNamed
		if forced != (c.group == certification.GroupToolChoiceForced) {
			bad("tool_choice required and named belong in group %s, and nothing else does", certification.GroupToolChoiceForced)
		}
		if c.ResponseFormat != nil {
			bad("tools with response_format is refused by the gateway: a case cannot send both")
		}
	}
	if (c.group == certification.GroupStructuredOutput) != (c.ResponseFormat != nil) {
		bad("response_format belongs in group %s, and every case there has one", certification.GroupStructuredOutput)
	}

	if f := c.ResponseFormat; f != nil {
		switch f.Type {
		case "json_object":
			if f.Schema != nil {
				bad("json_object takes no schema")
			}
		case "json_schema":
			if f.Schema == nil {
				bad("json_schema needs a schema")
				break
			}
			for _, l := range LintSchema(f.Schema) {
				bad("response_format.schema%s", l)
			}
			s, err := CompileSchema(f.Schema)
			if err != nil {
				bad("response_format.schema: %v", err)
			}
			c.respSpec = s
		default:
			bad("response_format.type %q is not json_object or json_schema", f.Type)
		}
	}

	out = append(out, c.Expect.check("expect", c)...)
	if c.Then != nil {
		if c.Tools == "" {
			bad("then needs tools: it sends the calls back with their results")
		}
		if len(c.ToolResults) == 0 {
			bad("then needs tool_results")
		}
		if c.ToolChoice != ChoiceAuto {
			bad("then goes with tool_choice auto: the second turn is sent as the first was")
		}
		out = append(out, c.Then.Expect.check("then.expect", c)...)
	}
	for name := range c.ToolResults {
		if _, ok := c.params[name]; !ok {
			bad("tool_results: %q is not in toolset %s", name, c.Tools)
		}
	}
	return out
}

func (e *Expect) check(where string, c *Case) []string {
	var out []string
	bad := func(format string, v ...any) { out = append(out, where+": "+fmt.Sprintf(format, v...)) }
	switch e.Finish {
	case "", "stop", "tool_calls":
	default:
		bad("finish %q is not stop or tool_calls", e.Finish)
	}
	switch e.Content {
	case "", "nonempty", "empty":
	default:
		bad("content %q is not nonempty or empty", e.Content)
	}
	if e.Calls != nil && e.Calls.Min != nil && e.Calls.Max != nil && *e.Calls.Min > *e.Calls.Max {
		bad("calls: min is above max")
	}
	if e.Names != nil {
		for _, n := range append(append([]string{}, e.Names.Only...), e.Names.Include...) {
			if _, ok := c.params[n]; !ok {
				bad("names: %q is not in the toolset", n)
			}
		}
	}
	for i := range e.Args {
		a := &e.Args[i]
		if _, ok := c.params[a.Name]; !ok {
			bad("args: %q is not in the toolset", a.Name)
		}
		if a.Pointer != "" && !strings.HasPrefix(a.Pointer, "/") {
			bad("args: pointer %q is not a JSON pointer", a.Pointer)
		}
		re, err := regexp.Compile(a.Pattern)
		if err != nil {
			bad("args: %v", err)
		}
		a.re = re
	}
	if e.ContentMatches != "" {
		re, err := regexp.Compile(e.ContentMatches)
		if err != nil {
			bad("content_matches: %v", err)
		}
		e.contentRE = re
	}
	return out
}

// readStrict decodes a YAML file, refusing keys the type does not have: a
// misspelt check would otherwise be a check that never runs.
func readStrict(path string, into any) ([]byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(into); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return raw, nil
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func contains(xs []string, x string) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}
