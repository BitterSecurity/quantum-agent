# Contributing

Open an issue before a large change to a public API or compatibility contract.
Make focused changes on a branch and open a pull request against `main`. Describe
the behavior changed, the tests you ran, and any compatibility effect.

For every pull request, add a concise entry under Unreleased in the root
[`CHANGELOG.md`](CHANGELOG.md). Preserve earlier entries and link the pull request.

Run `bash tools/check.sh --services` before requesting review. This command
needs Docker, `jq`, `cargo-hack`, and `cargo-deny`. It checks the whole
workspace, including the harness integration tests in
`crates/quantum-agent-harness/tests/`, the examples in `examples/`, and each
project template in `templates/` as a copied project. Use `--only` for a focused
development check, then run the full command before a release. Offline model
fixtures cover the default tests; live model tests require the contributor's
own credentials and should report their setup and results separately. Never
commit credentials or local configuration.

See [the release guide](docs/RELEASING.md) for version and publish steps.

Follow the [code of conduct](CODE_OF_CONDUCT.md). Report security
vulnerabilities privately as [SECURITY.md](SECURITY.md) describes, not in a
public issue. Dependency changes must pass `cargo deny --locked check`.
