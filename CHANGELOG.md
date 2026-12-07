# Changelog

## Unreleased

- Add runtime activation for known optional API graphs ([issue #8](https://github.com/BitterSecurity/quantum-agent/issues/8)): dormant factories compile on first enable, while assistant discovery and new run routing follow the active state. Group activation prepares every graph before changing any active flag, so a failed request preserves the prior state. Disabled system defaults stay stored for later reactivation. This is proposed source work; release and local runtime verification remain pending.
- Require a matching `release/v<version>` PR branch for workspace version changes. Keep crates.io uploads under the maintainer's control.
- Add a Rust CI workflow and document the release process for the published workspace crates.

## 0.0.1 (2026-12-06)

- Publish the Quantum Agent runtime, checkpoint backends, graph building blocks, SDK, API server, CLI, and runnable examples as public source.
- Document installation, examples, API mapping, source provenance, and third-party license terms.
- Exclude private development plans, local benchmark material, and a consumer fixture pinned to a private Git commit from the public source tree.

The private development history contains the detailed pre-public change record. This public repository begins with one initial commit.
