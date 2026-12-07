# Quantum Agent

Quantum Agent is a Rust framework for building stateful agents. It provides graphs, checkpoints, interrupts, streaming, a functional API, long-term stores, and tools. Applications can define their own graph nodes and tools in Rust.

Quantum Agent was inspired by [LangGraph](https://github.com/langchain-ai/langgraph).

This repository contains the runtime, API server, SDK, CLI, and graph building blocks. [Quantum Agent Harness](https://github.com/BitterSecurity/quantum-agent-harness) builds agents with `create_quantum_agent` on top of them.

Use the crates.io packages with Rust 1.100 or later.

## Install

Add only the crates your project needs. The packages below use the same release version.

```toml
[dependencies]
quantum-agent = "=0.0.1"
# Messages, tools, chat models, ToolNode, and tools_condition.
quantum-agent-llm = "=0.0.1"
# Add this crate for SqliteSaver. For PostgreSQL, use quantum-agent-checkpoint-postgres.
quantum-agent-checkpoint-sqlite = "=0.0.1"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

- Rust 1.100 or newer is required.
- This repository's `.cargo/config.toml` sets `LIBSQLITE3_FLAGS=-DHAVE_FDATASYNC=1`. Cargo does not apply that setting to downstream projects. Add the same `[env]` setting to your project's `.cargo/config.toml` if you need the same SQLite build.

The HTTP server is available as `quantum-agent-api = "=0.0.1"`. Install the
project CLI with `cargo install quantum-agent-cli --version 0.0.1`.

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

The code above is [examples/src/bin/quickstart.rs](examples/src/bin/quickstart.rs). Run `cargo run -p quantum-agent-examples --bin quickstart`. It prints `It is sunny in Seoul.`

For a real model, enable `features = ["openai"]` on `quantum-agent-llm`. Wrap `openai::ChatOpenAi::new(OpenAiConfig::new(base_url, model))?` in an `Arc` and pass it as the model. `init_model::init_chat_model("openai:<model-name>", None)` reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` from the environment.

Quantum Agent Harness provides `create_quantum_agent` for ready-made agents.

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

[examples/src/bin/persistence.rs](examples/src/bin/persistence.rs) shows checkpoint history and replay from an earlier checkpoint. For SQLite, use `Saver::new(SqliteSaver::from_conn_string(path)?)` with `quantum_agent_checkpoint_sqlite::SqliteSaver`.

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

Read pending interrupts with `invoke_v2(…).await?.typed_interrupts()`. [examples/src/bin/interrupts.rs](examples/src/bin/interrupts.rs) shows the complete flow.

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

A node emits `custom` events with `ctx.write(value)`. A model invoked with `ModelRequest::with_stream(&ctx)` emits tokens through `messages`. See [examples/src/bin/streaming.rs](examples/src/bin/streaming.rs).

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

All examples in `examples/` run without network access. `cargo test -p quantum-agent-examples` compares their output with `examples/expected/`.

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

Quantum Agent Harness contains examples built with `create_quantum_agent`.

## Benchmarks

An [archived November 2026 comparison](benchmarks/historical-langgraph-rs.md) measured Python LangGraph 1.2.24 against an earlier `langgraph-rs` prototype on the same W1 ReAct task. At 16 concurrent agents without persistence, its three-run medians were:

| Metric | Python LangGraph | Earlier `langgraph-rs` |
| --- | ---: | ---: |
| Process CPU per run | 113.0 ms | 14.7 ms |
| Model-adjusted overhead p50 | 25.5 ms | 2.2 ms |
| Steady anonymous process memory | 90.8 MB | 6.9 MB |

In that historical workload, the Rust prototype recorded about 87% less process CPU per run, 91% less median model-adjusted overhead, and 92% less steady anonymous memory. The SQLite run did not establish a p99 latency advantage because its ranges overlapped.

These historical figures are not measurements of the current Quantum Agent release. The source report's raw runs are unavailable in this repository. Read the [full table and measurement limits](benchmarks/historical-langgraph-rs.md), including SQLite results and three-run ranges. A separate [checkpoint backend comparison](benchmarks/README.md#checkpoint-backend-comparison) measures the public Quantum Agent source.

## Repository layout

| Path | Content |
|---|---|
| `crates/` | Runtime, API server, SDK, CLI, storage, language-model building blocks, and supporting crates |
| `examples/` | Runnable graphs, tools, persistence, and streaming examples |
| [`docs/RUNTIME_ARCHITECTURE.md`](docs/RUNTIME_ARCHITECTURE.md) | Runtime code map and LangGraph compatibility limits |
| [`docs/GRAPH_ACTIVATION.md`](docs/GRAPH_ACTIVATION.md) | Process-scoped activation of known optional API graphs |
| [`benchmarks/`](benchmarks/README.md) | Historical LangGraph comparison and current checkpoint backend measurements |
| `tools/check.sh` | Local verification script |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Contribution and local test guidance |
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
