# Contributing

Open an issue for a proposed public API change before a large implementation.
Make focused changes on a branch and open a pull request against `main`. Include
the behavior changed, relevant tests, and any compatibility effect.
For every pull request, add a concise entry under Unreleased in the root
[`CHANGELOG.md`](CHANGELOG.md). Preserve earlier entries and link the pull request.

Run `bash tools/check.sh` before requesting review. It checks the workspace,
including the library's integration tests in `crates/quantum-agent-harness/tests/`
and the examples in `examples/`, and builds and tests each template as a copied
project. The same command runs in CI. Offline model
fixtures cover the default tests; live model tests require the contributor's
own credentials and should report their setup and results separately. Never
commit credentials or local configuration.

See [the release guide](docs/RELEASING.md) for version and publish steps.

Follow the [code of conduct](CODE_OF_CONDUCT.md). Report security
vulnerabilities privately as [SECURITY.md](SECURITY.md) describes, not in a
public issue. Dependency changes must pass `cargo deny check`.
