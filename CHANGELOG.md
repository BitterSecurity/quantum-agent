# Changelog

## Unreleased

- Add a server load benchmark in `benchmarks/server-load` that builds this repository's API server and the Python LangGraph Agent Server and measures both under the same open-loop load, with its method, environment, and cost model.
- Let the CLI use Quantum Agent from crates.io. `dev`, `build`, `up`, and `dockerfile` accept graph crates that depend on `quantum-agent = "=<version>"`, `new` writes the CLI's own release version when the CLI was installed from crates.io, and Harness templates may take `quantum-agent-harness` and `quantum-agent` as crates.io versions.
- Add a security policy, code of conduct, issue and pull request templates, Dependabot updates, and a `cargo deny` license, source, and advisory check. Update `serde_json` to 1.0.157 for RUSTSEC-2026-0650.
- Document the `quantum-agent` CLI: installation, commands, `quantum-agent.json`, and how it selects the Quantum Agent source.
- Add `tests-integration`, which rebuilds four LangGraph tutorials on the workspace crates and checks their transcripts offline. Wait for PostgreSQL's final ready line in `tools/check.sh --services`.
- Test every UUID spelling on the thread routes, run stream join, and thread WebSocket, including exact stored keys on the WebSocket.
- Add a security policy, code of conduct, issue and pull request templates, Dependabot updates, and a `cargo deny` license, source, and advisory check. Update `serde_json` to 1.0.157 for RUSTSEC-2026-0650.
- Document the `quantum-agent` CLI: installation, commands, `quantum-agent.json`, and how it selects the Quantum Agent source.
- Add `tests-integration`, which rebuilds four LangGraph tutorials on the workspace crates and checks their transcripts offline. Wait for PostgreSQL's final ready line in `tools/check.sh --services`.
- Normalize thread and run UUIDs for API lookups and streaming while preserving the requested spelling in response headers. Existing exact thread keys remain addressable.
- Test every UUID spelling on the thread routes, run stream join, and thread WebSocket, including exact stored keys on the WebSocket.
- Resolve thread state with its latest run's graph, enforce cron references, and record cancellations of pending runs before answering.
- Upgrade PostgreSQL API and worker processes together. The cron migration removes records whose assistant or thread is missing and adds foreign keys for those references.
- Attribute database failures to the failed thread or assistant operation.
- Require a matching `release/v<version>` PR branch for workspace version changes. Keep crates.io uploads under the maintainer's control.
- Add a Rust CI workflow and document the release process for the published workspace crates.

## 0.0.1 (2026-12-06)

- Publish the Quantum Agent runtime, checkpoint backends, graph building blocks, SDK, API server, CLI, and runnable examples as public source.
- Document installation, examples, API mapping, source provenance, and third-party license terms.
- Exclude private development plans, local benchmark material, and a consumer fixture pinned to a private Git commit from the public source tree.

The private development history contains the detailed pre-public change record. This public repository begins with one initial commit.
