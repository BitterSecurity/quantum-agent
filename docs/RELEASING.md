# Releasing Quantum Agent Harness

The release tag must point to the source revision used for the crate. Create
the GitHub release only after the crates.io upload succeeds. You cannot replace
a published crate version, so inspect the package before uploading it.

1. Choose a new version and update `workspace.package.version` in `Cargo.toml`,
   the README installation example, and `CHANGELOG.md`. Run
   `cargo update --workspace` and commit `Cargo.lock`. The next version after
   the published `0.0.1` must be higher than `0.0.1`.
2. Check that each Quantum Agent dependency's exact `version` exists on
   crates.io. The source workspace may pin a public Git commit for development;
   Cargo's packaged manifest uses the matching registry versions. Release the
   upstream Quantum Agent crates first when the dependency versions change.
3. Run `bash tools/check.sh` and
   `cargo publish --dry-run --locked --package quantum-agent-harness` on the
   release branch. Confirm the package contains the expected license,
   notice, and source files with
   `cargo package --list --package quantum-agent-harness`. Inspect the
   normalized `Cargo.toml` inside the `.crate` produced by the dry run. Confirm
   its dependencies use registry versions.
4. Merge the release branch through a pull request. Confirm its commit ID on
   `main`, then check out that exact commit in a clean worktree. Repeat the dry
   run there and publish with `cargo publish --locked --package quantum-agent-harness`.
5. After crates.io shows the new version, create an annotated `v<VERSION>` tag
   on the published commit and a GitHub release with the matching changelog
   notes. Check the tag points to the published commit and the uploaded package
   contains the reviewed files. Compile an isolated consumer against the
   published version.

The [CI workflow](../.github/workflows/ci.yml) runs the workspace and consumer
checks on pull requests and `main`. It does not publish crates or create tags.
Record local results separately if GitHub Actions did
not run; a queued or skipped check is not a pass.
