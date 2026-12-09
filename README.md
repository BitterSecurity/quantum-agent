# Quantum Agent

Quantum Agent is a Rust framework for building stateful agents. It provides graphs, checkpoints, interrupts, streaming, a functional API, long-term stores, and tools. Applications can define their own graph nodes and tools in Rust.

Quantum Agent was inspired by [LangGraph](https://github.com/langchain-ai/langgraph).

This repository contains the runtime, API server, SDK, CLI, and graph building blocks. The [`quantum-agent-harness`](crates/quantum-agent-harness/) crate builds agents with `create_quantum_agent` on top of them.

Use the crates.io packages with Rust 1.100 or later.

## Install

Add only the crates your project needs. The packages below use the same release version, except `quantum-agent-harness`.

```toml
[dependencies]
quantum-agent = "=0.0.1"
# Messages, tools, chat models, ToolNode, and tools_condition.
quantum-agent-llm = "=0.0.1"
# Add this crate for SqliteSaver. For PostgreSQL, use quantum-agent-checkpoint-postgres.
quantum-agent-checkpoint-sqlite = "=0.0.1"
# Add this crate for create_quantum_agent and the harness middleware (published at 0.0.3).
# quantum-agent-harness = "0.0.3"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

- Rust 1.100 or newer is required.
- This repository's `.cargo/config.toml` sets `LIBSQLITE3_FLAGS=-DHAVE_FDATASYNC=1`. Cargo does not apply that setting to downstream projects. Add the same `[env]` setting to your project's `.cargo/config.toml` if you need the same SQLite build.

The HTTP server is available as `quantum-agent-api = "=0.0.1"`. Install the
project CLI with `cargo install quantum-agent-cli --version 0.0.1`. The
[CLI guide](docs/CLI.md) covers its commands and configuration.

## Run your first graph

The `agent` node calls a model, `tools_condition` routes tool calls to `ToolNode`, and `tools` returns to `agent`. `GenericFakeChatModel` returns fixed responses, so the example runs without a network connection.

```rust
use std::sync::Arc;

use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages::{self, ToolCall};
use quantum_agent_llm::tool::tool_fn;
use quantum_agent_llm::{ToolNode, tools_condition};
use serde_json::{Value, json};

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let get_weather = tool_fn(
        "get_weather",
        "Get the weather for a city.",
        json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        |args, _runtime| async move {
            let city = args.get("city").and_then(Value::as_str).unwrap_or("?");
            Ok::<_, Fail>(format!("It is sunny in {city}."))
        },
    );
    let call = ToolCall::new("get_weather", json!({"city": "Seoul"}), "call_1");
    let model = Arc::new(GenericFakeChatModel::new([
        messages::ai("", None, &[call]),
        json!("It is sunny in Seoul."),
    ]));
    let tools = vec![get_weather.into_ref()];
    let specs: Vec<_> = tools.iter().map(|t| t.spec()).collect();

    let mut builder = StateGraph::messages_state();
    builder.add_node(
        "agent",
        node_fn(move |input: NodeInput, ctx: NodeCtx| {
            let (model, specs) = (model.clone(), specs.clone());
            async move {
                let history = input.get("messages").map_or(json!([]), |m| m.value());
                let request = ModelRequest::new(
                    history.as_array().cloned().unwrap_or_default(),
                    specs,
                );
                let reply = model.invoke(request.with_stream(&ctx)).await?;
                Ok(NodeOut::Value(json!({"messages": [reply]})))
            }
        }),
    )?;
    ToolNode::new(tools).add_to(&mut builder, "tools")?;
    builder.add_edge(START, "agent")?;
    builder.add_conditional_edges(
        "agent",
        "tools_condition",
        tools_condition("messages"),
        PathMap::None,
    )?;
    builder.add_edge("tools", "agent")?;
    let agent = Arc::new(builder.compile(CompileOpts::default())?);

    let question = json!({"role": "user", "content": "What is the weather in Seoul?"});
    let out = agent.invoke(json!({"messages": [question]})).await?;
    let history = out.value["messages"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    println!(
        "{}",
        messages::content_text(history.last().unwrap_or(&Value::Null))
    );
    Ok(())
}
```

The code above is [examples/graph/src/bin/quickstart.rs](examples/graph/src/bin/quickstart.rs). Run `cargo run -p quantum-agent-examples --bin quickstart`. It prints `It is sunny in Seoul.`

For a real model, enable `features = ["openai"]` on `quantum-agent-llm`. Wrap `openai::ChatOpenAi::new(OpenAiConfig::new(base_url, model))?` in an `Arc` and pass it as the model. `init_model::init_chat_model("openai:<model-name>", None)` reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` from the environment.

The [`quantum-agent-harness`](crates/quantum-agent-harness/) crate provides `create_quantum_agent` for ready-made agents. Its published version is 0.0.3 while the other crates are at 0.0.1; the next release puts every crate on one version.

## Persist graph state

Pass a checkpointer and a thread ID to retain state between runs of the same thread. Use `get_state`, `get_state_history`, and `update_state` to inspect or change that state.

```rust
let saver = Saver::memory();

let turns = [
    ("thread-1", "user: hi, I am Bob"),
    ("thread-1", "user: what is my name?"),
    ("thread-2", "user: hello"),
];
for (thread, line) in turns {
    let state = graph
        .invoke(&saver, thread, json!({"lines": [line]}))
        .await?;
    println!("{thread}: {:?}", state.lines);
}
```

[examples/graph/src/bin/persistence.rs](examples/graph/src/bin/persistence.rs) shows checkpoint history and replay from an earlier checkpoint. For SQLite, use `Saver::new(SqliteSaver::from_conn_string(path)?)` with `quantum_agent_checkpoint_sqlite::SqliteSaver`.

## Human-in-the-loop

Call `ctx.interrupt(value)` in a node to pause execution. Resume the same thread with `Input::Resume(answer)`.

```rust
builder.add_node("approval", |state: Approval, ctx: NodeCtx| async move {
    let answer =
        ctx.interrupt(json!({"question": "Approve this action?", "action": state.action}))?;
    let next = if answer.as_bool() == Some(true) {
        "proceed"
    } else {
        "cancel"
    };
    Ok(Command::new(vec![], vec![Goto::Node(next.into())]))
})?;
```

Read pending interrupts with `invoke_v2(…).await?.typed_interrupts()`. [examples/graph/src/bin/interrupts.rs](examples/graph/src/bin/interrupts.rs) shows the complete flow.

## Stream graph output

Select modes in `RunOpts::stream` and pass a callback to `invoke` to receive events during execution.

```rust
let stream = StreamCfg::new(&[
    StreamMode::Updates,
    StreamMode::Custom,
    StreamMode::Messages,
    StreamMode::Values,
]);
let opts = RunOpts {
    stream,
    ..Default::default()
};
```

A node emits `custom` events with `ctx.write(value)`. A model invoked with `ModelRequest::with_stream(&ctx)` emits tokens through `messages`. See [examples/graph/src/bin/streaming.rs](examples/graph/src/bin/streaming.rs).

## Stream to web and desktop apps with AG-UI

The API server exposes `POST /ag-ui/{assistant_id}` for graphs registered with a `messages` channel. It accepts an AG-UI `RunAgentInput` and streams AG-UI 1.0 lifecycle, text, tool, state, and custom events over HTTP SSE. The route uses the server's existing authentication and thread storage. Harness graphs registered with the same API server use this route too.

Run the local echo server, then send a request:

```sh
cargo run -p quantum-agent-api --example agui_server
curl -N http://127.0.0.1:2024/ag-ui/echo \
  -H 'Content-Type: application/json' -H 'Accept: text/event-stream' \
  -d '{"threadId":"demo","runId":"run-1","messages":[{"id":"user-1","role":"user","content":"Hello"}]}'
```

See [AG-UI integration](docs/AG-UI.md) for a JavaScript client, the event mapping, and supported input shapes. AG-UI currently requires a single API instance. The separate A2A route keeps its optional A2UI extension.

## Examples

All examples in `examples/` run without network access. `cargo test -p quantum-agent-examples` compares their output with `examples/graph/expected/`.

| Example | Demonstrates |
| --- | --- |
| `quickstart` | A ReAct graph with a model node, `ToolNode`, and `tools_condition` |
| `graph_api` | Typed state, reducers, conditional edges, and Mermaid output |
| `persistence` | Thread state, history, updates, and checkpoint replay |
| `interrupts` | Pausing and resuming with approval or rejection |
| `streaming` | Concurrent `updates`, `custom`, `messages`, and `values` streams |
| `subgraphs` | Subgraphs with shared or separate state |
| `map_reduce` | Distributing work with `Send`, reducers, and routing with `Command` |
| `functional_api` | Parallel tasks, interrupts, and prior values |
| `memory_store` | Memory across threads and a user ID in the run context |
| `react_agent` | A ReAct graph with a system prompt and thread memory |
| `tools` | Tools that read graph state or update it with `Command` |

```sh
cargo run -p quantum-agent-examples --bin persistence
```

[`examples/harness`](examples/harness/) contains examples built with `create_quantum_agent`, and [`examples/fs-agent`](examples/fs-agent/) compares a read-only file agent with its Deep Agents twin.

## Benchmarks

These results compare Python LangGraph with an earlier Rust runtime from which Quantum Agent was derived, with the W1 agent on the LangGraph Agent Server API and a mock model. Server rows use one offered run/s per API and queue pair unless the row names another load. The table keeps every W1 row where the earlier runtime is worse or no different.

<!-- benchmarks:start -->
<!-- Generated by benchmarks/archived-comparison/render.py. -->

| W1 | Python LangGraph | Earlier Rust runtime¹ | Earlier Rust runtime¹ vs Python |
| --- | ---: | ---: | --- |
| CPU per completed run, API + queue (ms) | 516 | 83.6 | 6.17× lower, better |
| Mean anonymous memory (MiB) | 372 | 21.4 | 17.36× lower, better |
| Framework overhead p50 (ms) | 119 | 29.5 | 4.02× lower, better |
| Framework overhead p99 (ms) | 261 | 75.1 | 3.48× lower, better |
| Framework overhead p99.9 (ms) | 304 | 102 | no measurable difference (ranges overlap) |
| Inter-token gap p50 (ms) | 12.0 | 12.1 | 1.01× higher, worse |
| End-to-end p50 (ms) | 6,205 | 6,132 | no measurable difference (ranges overlap) |
| End-to-end p99 (ms) | 12,190 | 12,124 | no measurable difference (ranges overlap) |
| Completed runs/s | 1.05 | 1.05 | no measurable difference (ranges overlap) |
| Postgres transactions per run | 16.4 | 17.2 | no measurable difference (ranges overlap) |
| Postgres row writes per run | 38.4 | 46.0 | 1.20× higher, worse |
| Postgres CPU per run (ms) | 8.55 | 10.5 | 1.22× higher, worse |
| Completed runs/s at the HPA CPU target | 1.88 | 15.14 | 8.08× higher, better |
| Postgres row writes per run, all tables² | 38.9 | 40.8 | 1.05× higher, worse |
| Postgres WAL per run (kB)² | 47.1 | 57.5 | 1.22× higher, worse |
| Postgres CPU per run (ms)² | 23.2 | 21.5 | 1.08× lower, better |
| Run record row size (bytes)² | 1,187 | 1,680 | 1.42× higher, worse |
| Modeled AWS Fargate compute per 1,000 completed runs | $0.0293 | $0.0036 | 87.6% less |

¹ An earlier Rust runtime from which Quantum Agent was derived, not this repository's code. Its source is not public. The server and embedded rows were measured on November 30, 2026. The rows marked ² were measured on December 4, 2026, with a later build that had fixes to its Postgres writes, so its Postgres numbers differ from the November 30 ones. Both runs used a 16 vCPU Intel Xeon Gold 6338 KVM guest ([environment](benchmarks/server-load/ENVIRONMENT.md)). [`benchmarks/server-load`](benchmarks/server-load/) runs the W1 server method against this repository. No result of it on that hardware has been recorded yet. W2 needs a deep-agent library that this repository does not include, and the embedded rows have no public reproduction.

[All recorded results, including W2 and every result that does not favour the earlier runtime](benchmarks/README.md) · [Reproduce the W1 server benchmark on this repository](benchmarks/server-load/) · [Cost model](benchmarks/server-load/COST.md)
<!-- benchmarks:end -->

## Repository layout

| Path | Content |
|---|---|
| `crates/` | Runtime, API server, SDK, CLI, storage, language-model building blocks, and supporting crates |
| `examples/` | `graph/`: runnable graphs, tools, persistence, and streaming; `harness/`: agents built with `create_quantum_agent`; `fs-agent/`: a file agent compared with its Deep Agents twin |
| `templates/` | Agent project templates that `quantum-agent new` copies |
| [`docs/RUNTIME_ARCHITECTURE.md`](docs/RUNTIME_ARCHITECTURE.md) | Runtime code map and LangGraph compatibility limits |
| [`benchmarks/`](benchmarks/README.md) | Server load benchmark, recorded LangGraph comparison, and checkpoint backend measurements |
| `tools/check.sh` | Local verification script, with the crate layers in `tools/layers.toml` |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Contribution and local test guidance |
| [`docs/harness/`](docs/harness/UPSTREAM.md) | Deep Agents mapping and naming rules of the harness crate |
| [`docs/RELEASING.md`](docs/RELEASING.md) | Crate release procedure and publish order |

The SDK crate is an HTTP client for Quantum Agent servers. The API crate hosts
compatible HTTP endpoints; applications can register their own graphs and tools.

## Licenses

The independently authored Rust implementation and the core crates use MIT.
The API crate also includes A2UI JSON assets under Apache-2.0 and request
schemas plus captured response fixtures distributed under Elastic-2.0. The
Elastic-2.0 terms restrict providing the covered software as a hosted or
managed service. Read the [API NOTICE](crates/quantum-agent-api/NOTICE) and
its license files before using the API crate in a hosted product.

```sh
tools/check.sh --services
```
