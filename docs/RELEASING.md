# Release Quantum Agent crates

Quantum Agent uses one version for its published workspace crates. GitHub tags use `v<version>`, such as `v0.0.2`. The first crates.io version is `0.0.1`; a published version cannot be replaced.

## Prepare a release

1. Start from the latest `main` in a release branch. Review `CHANGELOG.md`, `NOTICE`, `PROVENANCE.md`, and the license files. Check that each package includes the files its license requires. The `quantum-agent-api` crate includes Apache-2.0 and Elastic-2.0 material.
2. Set the new version in `[workspace.package]` in `Cargo.toml`. Update every exact `quantum-agent` and `quantum-agent-*` dependency version in the workspace manifests to the same version. Run `cargo update --workspace` and commit `Cargo.lock`.
3. Run the local release gates. `--services` starts disposable PostgreSQL and Redis containers for tests. This command requires Docker, `jq`, and `cargo-hack`.

   ```sh
   bash tools/check.sh --services
   ```

4. Check package contents for every published crate. Review `cargo package --list -p <crate>` output before upload. Do not include local secrets, build output, or private files.
5. Merge the release PR after local gates and the available GitHub checks pass. Record any unavailable check in the PR. Tag the exact merged commit as `v<version>` and push the tag without rewriting an existing tag.

## Publish to crates.io

Publish from the tagged commit. Use `cargo publish --dry-run -p <crate> --locked` immediately before each upload. Wait for each new version to appear in the crates.io index before publishing a crate that depends on it. Publish in this order:

1. `quantum-agent-checkpoint`, `quantum-agent-derive`, and `quantum-agent-sdk`.
2. `quantum-agent-checkpoint-conformance`.
3. `quantum-agent-checkpoint-sqlite` and `quantum-agent-checkpoint-postgres`.
4. `quantum-agent`.
5. `quantum-agent-llm` and `quantum-agent-api`.
6. `quantum-agent-cli`.

For each name, run `cargo publish --dry-run -p <crate> --locked`, then `cargo publish -p <crate> --locked` with a crates.io credential that has publish permission. Do not put a registry token in the repository or a PR. Crate uploads are permanent. If one upload fails, resolve the failure before continuing; do not move the tag to a different commit.

Quantum Agent Harness depends on the published `quantum-agent`, `quantum-agent-llm`, and `quantum-agent-sdk` versions. Publish Harness after those packages are available and its own release checks pass.

## Finish the release

Create a GitHub Release from the existing `v<version>` tag. Use the released `CHANGELOG.md` entry as the release notes and link each crate version. Test a clean consumer project with registry dependencies and no local Cargo patches. Record the consumer result in the release notes.
