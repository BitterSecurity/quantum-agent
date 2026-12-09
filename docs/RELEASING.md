# Release Quantum Agent crates

Quantum Agent uses one version for its published workspace crates. GitHub tags use `v<version>`. The first crates.io version is `0.0.1`. A published crate version cannot be replaced.

`quantum-agent-harness` moved into this workspace at its published version `0.0.3` and keeps an explicit `version` in its manifest until a release PR moves every crate to one workspace version. Until then, its dependencies on the other crates stay at the workspace version, and a release of the harness alone uses the harness version as `<VERSION>`.

Start a release only after the maintainer chooses a version and authorizes publication. Merging into `main` or pushing a tag does not upload crates to crates.io.

## Prepare a release

1. Fetch the latest `main` and create a temporary `release/v<VERSION>` branch for the chosen version. Review `CHANGELOG.md`, `NOTICE`, `PROVENANCE.md`, and the license files. Check that each package includes the files its license requires. The `quantum-agent-api` crate includes Apache-2.0 and Elastic-2.0 material.
2. Set the new version in `[workspace.package]` in `Cargo.toml`. Update every exact `quantum-agent` and `quantum-agent-*` dependency version in `[workspace.dependencies]` to the same version. `tools/release_policy.py` rejects a path dependency there that does not require the workspace version. Run `cargo update --workspace` and commit `Cargo.lock`.
3. Run the local release gates. `--services` starts disposable PostgreSQL and Redis containers for tests. This command requires Docker, `jq`, `cargo-hack`, and `cargo-deny`.

   ```sh
   bash tools/check.sh --services
   ```

4. Check package contents for every published crate. Review `cargo package --list -p <crate>` output before upload. Do not include local secrets, build output, or private files.
5. Open a PR from `release/v<VERSION>` into `main`. The required `Rust workspace` CI job checks the branch name against the workspace version. It rejects version changes in other branches. Merge only after the local gates and GitHub checks pass. Record any unavailable check in the PR. Confirm the merged commit on `main`, then tag that exact commit as `v<VERSION>`. Never move an existing version tag.

## Publish to crates.io

Publish from the tagged commit only after the maintainer authorizes the upload. Run `cargo publish --dry-run -p <crate> --locked` immediately before each upload. Wait for each version to appear in the crates.io index before publishing a crate that depends on it. Publish in this order:

1. `quantum-agent-checkpoint`, `quantum-agent-derive`, and `quantum-agent-sdk`.
2. `quantum-agent-checkpoint-conformance`.
3. `quantum-agent-checkpoint-sqlite` and `quantum-agent-checkpoint-postgres`.
4. `quantum-agent`.
5. `quantum-agent-llm` and `quantum-agent-api`.
6. `quantum-agent-harness`.
7. `quantum-agent-cli`.

The order follows the layers in `tools/layers.toml`: a crate is published after every crate it depends on.

For each name, run `cargo publish --dry-run -p <crate> --locked`, then `cargo publish -p <crate> --locked` with a crates.io credential that has publish permission. Do not put a registry token in the repository or a PR. Crate uploads are permanent. If one upload fails, resolve the failure before continuing; do not move the tag to a different commit.

Before publishing `quantum-agent-harness`, inspect the normalized `Cargo.toml` in its `.crate` (`cargo package --list -p quantum-agent-harness`): it must use registry dependencies. CI runs `cargo package --locked -p quantum-agent-llm -p quantum-agent-harness`. Packaging the two together makes the harness resolve against the llm crate in this checkout, so an llm feature that is not on crates.io yet (such as `gateway`) does not fail the check; the harness's other dependencies come from the registry. That passes while those dependency versions are on crates.io. In a release that raises the workspace version, the step fails until the dependencies are published; run it after those uploads and remove it from CI in that release PR.

### Publish from GitHub Actions

Store a crates.io token with publish access to the published crates in the
`CARGO_REGISTRY_TOKEN` secret for the `crates-io` environment.
The environment accepts only `main` and requires maintainer approval.

For each crate in the order above, run **Publish crates to crates.io**
on `main`. Enter the chosen version, the full SHA of its release tag, and the
crate name. Enable **Upload after the dry run** to publish.
The workflow verifies the tag, SHA, and package version before the dry run.
Wait for that run to finish before dispatching a dependent crate.
If a release stops partway through, resume with the first crate that is
missing from crates.io.

## Finish the release

Create a GitHub Release from the existing `v<version>` tag after every crate upload succeeds. Use the released `CHANGELOG.md` entry as the release notes and link each crate version. Test a clean consumer project with registry dependencies and no local Cargo patches. Record the result in the release notes. Delete the release branch after confirming the tag and release. Keep the tag.

The repository rules protect `v*` tags against deletion and rewriting and protect `release/v*` branches against rewriting. Verify these rules and [immutable GitHub releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases) remain enabled before publishing. Create a draft GitHub Release and attach any assets before publishing it, since an immutable release locks its tag and assets.
