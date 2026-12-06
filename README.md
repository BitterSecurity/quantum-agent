# Quantum Agent Harness

Quantum Agent Harness adds tools and middleware to [Quantum Agent](https://github.com/BitterSecurity/quantum-agent). `create_quantum_agent` builds a model loop from the parts you provide. It starts with no tools. Add file, shell, or browser tools when the application needs them.

You can also build a graph directly and use Harness tools in its nodes. The [Quantum Agent graph example](https://github.com/BitterSecurity/quantum-agent/blob/main/examples/src/bin/graph_api.rs) shows typed state, nodes, and conditional edges.

`create_quantum_agent_preset` is a preassembled example with file tools, subagents, and summarization. Add `TodoListMiddleware` through `QuantumAgentOpts::middleware` when that example needs a `write_todos` planning tool.

Its agent design was inspired by [Deep Agents](https://github.com/langchain-ai/deepagents). [PROVENANCE.md](PROVENANCE.md) records the code origins and attribution.

Use Rust 1.100 or later. The API below is available from this repository. The
published crates.io `0.0.1` still has the previous constructor names. A new
crate version will be chosen and published in a separate release.

## Install

Add the Git source to your `Cargo.toml` until the next release. Pin a commit
with `rev` for production use. The crate re-exports its Quantum Agent
dependencies as `quantum_agent_harness::quantum_agent` and
`quantum_agent_harness::quantum_agent_llm`.

```toml
[dependencies]
quantum-agent-harness = { git = "https://github.com/BitterSecurity/quantum-agent-harness", branch = "main" }
serde_json = "1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

## Read local notes with a composed agent

This example adds only `read_file`, `edit_file`, and `write_file`. `FilesystemBackend` exposes `./notes` as `/` inside those tools. Configure an OpenAI-compatible model endpoint and place its API key in a local file.

```rust
use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let model = Arc::new(ChatOpenAi::new(
        OpenAiConfig::new("https://<OpenAI-compatible-server>/v1", "<model>").api_key_file("<key-file>"),
    )?);
    let agent = Arc::new(create_quantum_agent(
        model.clone(),
        AgentOpts {
            system: Some(quantum_agent_harness::agents::system_message(json!(
                "Answer questions about the user's notes. Read the files before answering."
            ))),
            middleware: vec![Arc::new(FilesystemMiddleware::core(Arc::new(
                FilesystemBackend::new("./notes", true),
            )))],
            model_info: ModelInfo::openai(&model, None),
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "When is the launch, and who owns it?"}]}))
        .await?;
    let history = out.value["messages"].as_array().cloned().unwrap_or_default();
    println!("{}", messages::content_text(history.last().unwrap()));
    Ok(())
}
```

`model_info` supplies the model name, provider, and profile used by middleware. Use `ModelInfo::default()` or fill its fields explicitly for another `ChatModel`, such as `GenericFakeChatModel`. For long runs, use `run_opts()` to raise the recursion limit and `quantum_agent::pregel::invoke` for checkpointing and streaming.

To add shell access, create an executing backend and add `shell_tool(backend)?` to `AgentOpts::tools`. `LocalShellBackend` runs commands on the host and does not isolate them. The application must enforce its sandbox and command permissions. `FilesystemMiddleware::with_permissions` applies only to file tools, even when the shell tool uses the same backend.

To add browser access, implement `BrowserTransport` for an application-owned session and pass `browser_tool(transport)` in `AgentOpts::tools`. The `browser` tool supports `navigate`, `snapshot`, `click`, and `type_text`. The transport controls credentials, allowed URLs, session isolation, and approvals. The harness limits each model-visible browser result to 16,384 characters. Neither browser nor shell is enabled by `create_quantum_agent` unless you add it.

Add planning, skills, or subagents through `AgentOpts::middleware`. Add your own `MiddlewareRef` to the same vector, and add your own `ToolRef` to `AgentOpts::tools`. Web search and MCP tools are not installed automatically.

The [react-agent template](templates/react-agent/src/lib.rs) registers Rust functions with `tool_fn`. The [custom graph test](crates/quantum-agent-harness/tests/minimal_composition.rs) builds a `StateGraph` and passes it as `SubAgent { runnable: Some(graph), .. }`. That graph must expose a `messages` state channel so its result can return to the parent agent.

For the preassembled example, call `create_quantum_agent_preset(model, QuantumAgentOpts { backend: Some(backend), ..Default::default() })`. This example includes the full file-tool set and a general-purpose subagent.

The [`consumer/`](consumer/) project runs the preassembled notes example against recorded model responses without a network connection. Run `cargo run --bin notes` from that directory. For a live model, set `QAH_LLM_ENV` to a file containing `QAH_LLM_BASE_URL`, `QAH_LLM_MODEL`, and `QAH_LLM_KEY_FILE`, then run `cargo run --bin notes -- --live`.

## Remote sandbox backend

`SandboxBackend` provides file tools through a platform-specific `SandboxTransport`. Implement the sandbox ID and asynchronous `execute`, `upload_files`, and `download_files` methods. Use that backend with `FilesystemMiddleware::core`, or pass it through `QuantumAgentOpts::backend` for the preset. The transport returns failures for individual files.

The backend runs file operations inside the sandbox. Its image needs Python 3, a POSIX shell, `grep`, and `head`. Some searches use `rg` when available. The host that supplies the transport controls authentication, execution permissions, and file access. Search operations have time and result limits. Binary reads preserve media type information for image, audio, and file content blocks. Video frame extraction is not implemented.

## Example projects

The [`templates/`](templates/) directory contains standalone Rust projects. Copy one into your own directory and run its test. Each project includes a test that runs without model credentials.

| Template | Contents |
|---|---|
| `deep-agent` | `create_quantum_agent_preset` with `TodoListMiddleware`, file tools, and subagents |
| `agent` | `create_quantum_agent_preset` with file tools, subagents, and sample arithmetic tools |
| `react-agent` | `create_quantum_agent` with an arithmetic tool loop |

```sh
git clone https://github.com/BitterSecurity/quantum-agent-harness
cp -R quantum-agent-harness/templates/deep-agent my-agent
cd my-agent
cargo test
```

To call `build_graph()` with a live model, set `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE`. The example code reads these values from the process environment. Each project uses `GenericFakeChatModel` for its offline test.
The template manifests resolve the public repository's current `main` branch. For a reproducible project, add `rev = "<commit-sha>"` to the harness dependency in the copied `Cargo.toml`. The repository's `tools/check.sh` applies a local Cargo patch while testing templates from a source checkout.

## Repository guide

- [`crates/quantum-agent-harness`](crates/quantum-agent-harness/) contains the library.
- [`consumer/`](consumer/) contains a recorded model example and an offline subagent example.
- [`apps/fs-agent/`](apps/fs-agent/) compares file-tool behavior with Deep Agents 0.7.41.
- [`docs/UPSTREAM.md`](docs/UPSTREAM.md) maps Deep Agents API names to Rust paths.
- [`docs/NAMING.md`](docs/NAMING.md) explains public names and retained wire keys.
- [`PROVENANCE.md`](PROVENANCE.md) records upstream sources and attribution.
- [`tools/check.sh`](tools/check.sh) runs formatting, build, tests, Clippy, documentation, boundary, naming, example, and template checks.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) explains pull requests and local verification.
- [`docs/RELEASING.md`](docs/RELEASING.md) records the crates.io and GitHub release sequence.

See [Quantum Agent](https://github.com/BitterSecurity/quantum-agent) for state graphs, checkpointing, and chat models.
