# Contributing

Open an issue before a large change to a public API or compatibility contract.
Make focused changes on a branch and open a pull request against `main`. Describe
the behavior changed, the tests you ran, and any compatibility effect.

Run `bash tools/check.sh --services` before requesting review. This command
needs Docker, `jq`, and `cargo-hack`. Use `--only` for a focused development
check, then run the full command before a release. Do not commit credentials or
local configuration.

See [the release guide](docs/RELEASING.md) for version and publish steps.
