# QuantumAgent

QuantumAgent is a Rust port of [LangGraph](https://github.com/langchain-ai/langgraph) 1.2.24. It provides state graphs, checkpoints, interrupts, streaming, a functional API, long-term stores, and graph building blocks. Its modules follow the upstream import paths. For example, `langgraph.graph` corresponds to `quantum_agent::graph`.

This repository contains the runtime and graph building blocks. [Quantum Agent Harness](https://github.com/BitterSecurity/quantum-agent-harness) builds agents with `create_quantum_agent` on top of them.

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

## Run your first graph

This graph follows the upstream [quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart). The `agent` node calls a model, `tools_condition` routes tool calls to `ToolNode`, and `tools` returns to `agent`. `GenericFakeChatModel` returns fixed responses, so the example runs without a network connection.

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

Call `ctx.interrupt(value)` in a node to pause execution. Resume the same thread with `Input::Resume(answer)`, corresponding to upstream `Command(resume=answer)`.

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

## Examples

Each example in `examples/` follows an upstream guide. All examples run without network access. `cargo test -p quantum-agent-examples` compares their output with `examples/expected/`.

| Example | Upstream guide | Demonstrates |
|---|---|---|
| `quickstart` | [quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart) | A ReAct graph with a model node, `ToolNode`, and `tools_condition` |
| `graph_api` | [use-graph-api](https://docs.langchain.com/oss/python/langgraph/use-graph-api), [graph-api-control-flow](https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow), [graph-api-visualize](https://docs.langchain.com/oss/python/langgraph/graph-api-visualize) | Typed state, reducers, conditional edges, and Mermaid output |
| `persistence` | [persistence](https://docs.langchain.com/oss/python/langgraph/persistence), [use-time-travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel) | Thread state, `get_state_history`, `update_state`, and checkpoint replay |
| `interrupts` | [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) | Pausing with `interrupt` and resuming with approval or rejection |
| `streaming` | [streaming](https://docs.langchain.com/oss/python/langgraph/streaming) | Concurrent `updates`, `custom`, `messages`, and `values` streams |
| `subgraphs` | [use-subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs) | Subgraphs that share state and subgraphs with separate state |
| `map_reduce` | [graph-api-send-command](https://docs.langchain.com/oss/python/langgraph/graph-api-send-command) | Distributing work with `Send`, combining results with a reducer, and routing with `Command` |
| `functional_api` | [functional-api](https://docs.langchain.com/oss/python/langgraph/functional-api) | Parallel `task` calls, `interrupt` in an `entrypoint`, and `previous` |
| `memory_store` | [stores](https://docs.langchain.com/oss/python/langgraph/stores), [add-memory](https://docs.langchain.com/oss/python/langgraph/add-memory) | Memory across threads and a user ID in the run context |
| `react_agent` | [quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart), [add-memory](https://docs.langchain.com/oss/python/langgraph/add-memory) | A ReAct graph with a system prompt and thread memory |
| `tools` | [workflows-agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents), [graph-api-send-command](https://docs.langchain.com/oss/python/langgraph/graph-api-send-command) | Tools that read graph state or update it with `Command` |

```sh
cargo run -p quantum-agent-examples --bin persistence
```

Quantum Agent Harness contains examples built with `create_quantum_agent`.

## Migrate from LangGraph

See [the API mapping](docs/UPSTREAM.md) for LangGraph names and their QuantumAgent equivalents. [Provenance](PROVENANCE.md) records the source packages and [NOTICE](NOTICE) records copyright attribution.

## Repository layout

| Path | Content |
|---|---|
| `crates/` | Runtime, storage, SDK, language-model building blocks, and supporting crates |
| `examples/` | Runnable examples based on upstream guides |
| `docs/` | Upstream API mapping |
| `tools/check.sh` | Local verification script |

The SDK crate is an HTTP client for LangGraph-compatible servers. This source release does not include a server or CLI binary.

```sh
tools/check.sh --services
```
