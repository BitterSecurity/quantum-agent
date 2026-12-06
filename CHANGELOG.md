# Changelog

## Unreleased

- Add pull request and `main` CI, contribution guidance, and a manual release procedure.

## 0.0.1 (2026-12-06)

- Publish the Rust harness on GitHub and crates.io with English documentation and examples.
- Add `SandboxBackend` and `SandboxTransport` for remote file operations. Searches have time and result limits, and media reads return typed content blocks. The transport host supplies access controls.
- Expose a snapshot of run state through `BackendCx::state`, while `BackendCx::files` includes pending writes.
- Allow middleware to exclude declared checkpoint channels from external graph input with `omit_from_input`. Middleware updates and checkpoint resumes retain access.
- Stabilize the `apps/fs-agent` UTF-8 golden search case by searching the error file directly.
- Add three standalone Rust example projects and `templates/index.json` as their catalogue.
- Add external consumer examples and offline recorded-model checks.
- Re-export the Quantum Agent runtime and LLM crates from the library root.
- Rename the public Rust API to `create_quantum_agent`, `QuantumAgentOpts`, and `default_summary_prompt`, and provide a prelude.
- Add workspace checks for formatting, build, tests, Clippy, documentation, dependency boundaries, naming, examples, and templates.
- Port the Deep Agents 0.7.41 API and behavior to Rust on Quantum Agent. See [PROVENANCE.md](PROVENANCE.md).
