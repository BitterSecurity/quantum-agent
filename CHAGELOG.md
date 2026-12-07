# Changelog

## Unreleased

Proposed for `0.0.3` in [PR #11](https://github.com/BitterSecurity/quantum-agent-harness/pull/11). Publication has not occurred.

- Add a request-scoped summarization observer so hosts can report compaction progress and distinguish a summarizer failure from a main-model failure. See [PR #10](https://github.com/BitterSecurity/quantum-agent-harness/pull/10) and [Decepticon #1303](https://github.com/BitterSecurity/Decepticon/issues/1303).
- Consolidate release history into the repository-root `CHAGELOG.md` and update the release procedure to use it in [PR #10](https://github.com/BitterSecurity/quantum-agent-harness/pull/10).
- Include graph configuration in all three Harness templates so projects scaffolded by `quantum-agent new` can run with `quantum-agent dev`.
- Upgrade note: `SummarizationMiddleware` constructors retain their behavior. A direct struct literal must set the new `observer` field, usually to `None`.

## 0.0.2 (2026-12-07)

- Make `create_quantum_agent(model, AgentOpts)` the tool-free composition entry point. The former preassembled constructor is now `create_quantum_agent_preset(model, QuantumAgentOpts)`. When upgrading from 0.0.1, rename calls that pass `QuantumAgentOpts` to `create_quantum_agent_preset`.
- Add opt-in core file tools, a shell tool for executing backends, and an application-owned browser tool.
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
