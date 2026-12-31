module github.com/teraflock/models/tools/certify

go 1.25.0

require (
	github.com/santhosh-tekuri/jsonschema/v6 v6.0.2
	github.com/teraflock/models/tools/validate v0.0.0
	gopkg.in/yaml.v3 v3.0.1
)

require golang.org/x/text v0.14.0 // indirect

replace github.com/teraflock/models/tools/validate => ../validate
