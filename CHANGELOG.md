# Changelog

## Unreleased

- Add a gateway connection to `quantum-agent-llm` (feature `gateway`): every model call goes through one LLM gateway, a LiteLLM proxy first, chosen by `QUANTUM_AGENT_GATEWAY_*` variables. A model's wire (Chat Completions, Responses or Anthropic Messages) comes from the gateway's `/model/info`, then the model name, then the wires the gateway serves, and the existing `ChatOpenAi` and `ChatAnthropic` are built for it. `init_chat_model` uses the gateway when one is configured, with keyword arguments. Errors, streams, prices, the serving deployment, sessions and reasoning round trips follow the LiteLLM v1.113.0 behavior documented in `crates/quantum-agent-llm/GATEWAY.md`. The harness reads the vendor behind a gateway alias and the gateway's context limit, and no longer retries a gateway's budget refusal.
- Move `quantum-agent-harness` into this workspace with its history, as `crates/quantum-agent-harness`, `examples/harness`, `examples/fs-agent`, `templates/`, and `docs/harness/`. The graph examples moved to `examples/graph`. The harness keeps version 0.0.3 and depends on the workspace crates by path. `quantum-agent new` now fetches the agent templates from this repository, and `--harness-rev` is now `--templates-rev`.
- Declare the internal dependencies once in `[workspace.dependencies]`, check the crate layers in `tools/layers.toml`, keep the formatting and Clippy ceilings per package in `tools/budgets.txt`, and run `cargo deny` from `tools/check.sh`.
- Harness: Move the runnable examples to `examples/` and the file-agent comparison to `examples/fs-agent/` as workspace members tested against this checkout, check the README example with a test, rename `tools/consumer-check.sh` to `tools/template-check.sh`, and rename the changelog file to `CHANGELOG.md` in [PR #14](https://github.com/BitterSecurity/quantum-agent-harness/pull/14).
- Harness: Add a security policy, code of conduct, issue and pull request templates, Dependabot updates, and a `cargo deny` license, source, and advisory check. Update `serde_json` to 1.0.157 for RUSTSEC-2026-0649 and RUSTSEC-2026-0650. See [PR #13](https://github.com/BitterSecurity/quantum-agent-harness/pull/13).
- Harness: Record the verified 0.0.3 publication and registry consumer in [PR #12](https://github.com/BitterSecurity/quantum-agent-harness/pull/12).
- Label the README benchmark results as measurements of an earlier Rust runtime, show every recorded result where it is worse or no different, add the December 4 Postgres and Redis per-run counts, and generate the README table from the recorded data.
- Add a server load benchmark in `benchmarks/server-load` that builds this repository's API server and the Python LangGraph Agent Server and measures both under the same open-loop load, with its method, environment, and cost model.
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

## Quantum Agent Harness

Release history of the `quantum-agent-harness` crate, imported from its former repository. Its versions are 0.0.1 to 0.0.3; the next lockstep release moves every crate to one version.

### 0.0.3 (2026-12-08)

Published from [PR #11](https://github.com/BitterSecurity/quantum-agent-harness/pull/11) as [v0.0.3](https://github.com/BitterSecurity/quantum-agent-harness/releases/tag/v0.0.3). A separate Cargo consumer compiled against the registry checksum `431d7bd3143be983d9b5fb263a77f275ceb62994a9826c5e72de44081c5fc116`.

- Add a request-scoped summarization observer so hosts can report compaction progress and distinguish a summarizer failure from a main-model failure. See [PR #10](https://github.com/BitterSecurity/quantum-agent-harness/pull/10) and [Decepticon #1303](https://github.com/BitterSecurity/Decepticon/issues/1303).
- Consolidate release history into the repository-root `CHANGELOG.md` of that repository and update the release procedure to use it in [PR #10](https://github.com/BitterSecurity/quantum-agent-harness/pull/10).
- Include graph configuration in all three Harness templates so projects scaffolded by `quantum-agent new` can run with `quantum-agent dev`.
- Upgrade note: `SummarizationMiddleware` constructors retain their behavior. A direct struct literal must set the new `observer` field, usually to `None`.

[Compare 0.0.2 to 0.0.3](https://github.com/BitterSecurity/quantum-agent-harness/compare/v0.0.2...v0.0.3).

### 0.0.2 (2026-12-07)

- Make `create_quantum_agent(model, AgentOpts)` the tool-free composition entry point. The former preassembled constructor is now `create_quantum_agent_preset(model, QuantumAgentOpts)`. When upgrading from 0.0.1, rename calls that pass `QuantumAgentOpts` to `create_quantum_agent_preset`.
- Add opt-in core file tools, a shell tool for executing backends, and an application-owned browser tool.
- Add pull request and `main` CI, contribution guidance, and a manual release procedure.

### 0.0.1 (2026-12-06)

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
- Port the Deep Agents 0.7.41 API and behavior to Rust on Quantum Agent. See [PROVENANCE.md](PROVENANCE.md#harness).
