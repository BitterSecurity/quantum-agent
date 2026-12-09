# Release Quantum Agent Harness

Only a maintainer's explicit decision starts a new version. Merging a feature PR,
pushing to `main`, or creating a tag does not publish a crate. The CI workflow
checks version changes but has no registry credentials or publish step.

## Prepare the release branch

1. After the maintainer chooses a version, create `release/v<VERSION>` from the
   latest `main`. Use a stable `X.Y.Z` version greater than the version on `main`.
2. Set `workspace.package.version` in `Cargo.toml` to that version. Update the
   README installation example and identify the proposed version under
   Unreleased in `CHANGELOG.md`. Run `cargo update --workspace` and commit
   `Cargo.lock`.
3. Confirm that every Quantum Agent dependency's exact `version` exists on
   crates.io. The source workspace may pin a public Git commit for development;
   Cargo's packaged manifest uses the matching registry versions. Release
   upstream Quantum Agent crates first if those dependency versions change.
4. Open a PR from `release/v<VERSION>` into `main`. CI requires the branch name
   to match the new workspace version. A version change on any other branch
   fails the required `Rust workspace and consumers` check. Review the package
   contents, license files, `NOTICE`, and provenance before merging.

## Verify and publish the chosen version

1. Run `bash tools/check.sh` and
   `cargo publish --dry-run --locked --package quantum-agent-harness` on the
   release branch. Inspect `cargo package --list --package quantum-agent-harness`
   and the normalized `Cargo.toml` in the generated `.crate`. Confirm that the
   package has no private files and uses registry dependencies.
2. Merge the release PR only after its required GitHub check passes and local
   verification is recorded. A skipped or unavailable check is not a pass.
3. Confirm the merged commit on `main`. Check out that exact commit in a clean
    worktree and repeat the dry run. Publish from that commit with
    `cargo publish --locked --package quantum-agent-harness`, or start the
    manual GitHub workflow below. A crates.io version cannot be overwritten or
    deleted.
4. After crates.io shows the version, create an annotated `v<VERSION>` tag on
   the published commit. Create a draft GitHub Release from that tag, add the
   release notes and any assets, then publish it. The repository's immutable
   release setting locks the published tag and assets.
5. Check that the tag points to the published commit and compile an isolated
   consumer against the registry version. Record the result in the release notes.
6. Once publication is verified, move the released `CHANGELOG.md` entries from
   Unreleased into a dated version section in a follow-up pull request.

The repository rules block rewriting `release/v*` branches and block rewriting
or deleting `v*` tags. Verify those rules and immutable releases remain enabled
before publication.

The [CI workflow](../.github/workflows/ci.yml) runs on PRs, `main`, and manual
dispatch. It never uploads a crate or creates a tag. GitHub documents
[immutable releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases),
and Cargo documents the [dry run and package inspection steps](https://doc.rust-lang.org/cargo/reference/publishing.html).

## Publish from GitHub Actions

Store a crates.io token with publish access to `quantum-agent-harness` as the
`CARGO_REGISTRY_TOKEN` secret in the `crates-io` GitHub environment. Restrict
the environment to `main` and require release maintainer approval.

After the release PR merges and its checks pass, run **Publish Harness to
crates.io** on `main`. Enter the approved version and the full release commit
SHA. The release commit must be the tip of `main` when you start the workflow.
The workflow verifies both values and runs a dry run before publishing.
Use the verified release commit for the tag and GitHub release.
