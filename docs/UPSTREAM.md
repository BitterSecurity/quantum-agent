# LangGraph to QuantumAgent API mapping

QuantumAgent follows the module layout of LangGraph. For example, `langgraph.graph` corresponds to `quantum_agent::graph`, and `langgraph.types` corresponds to `quantum_agent::types`. The examples in this repository show the APIs in runnable Rust code.

The core exports commonly used types through `quantum_agent::prelude::*`. The `quantum-agent-llm` crate exports `ToolNode`, `tools_condition`, and `ValidationNode` at its root. It also provides `tool::{tool_fn, ToolOutput, ToolRef, ToolRuntime}`, `chat_model::{ChatModel, ChatModelRef, ModelRequest}`, message helpers, and `fake_chat_models::GenericFakeChatModel`.

[Quantum Agent Harness](https://github.com/BitterSecurity/quantum-agent-harness) provides `create_quantum_agent`. Build a graph directly with the runtime when you need control over its nodes and edges.

| LangGraph Python | QuantumAgent Rust |
|---|---|
| `StateGraph(State)` | `TypedGraph::<S>::new()` with a `#[derive(State)]` struct. Use `#[state(reducer = "add")]` on a field for additive updates. |
| `StateGraph(MessagesState)` | `StateGraph::messages_state()` or a `messages: Vec<Value>` field with `#[state(reducer = "messages")]`. |
| `graph.invoke(input)` | `graph.invoke(json).await?`, which returns `types::GraphOutput { value, interrupts }`. |
| `graph.invoke(input, config)` | `invoke_v2(&graph, &saver, thread, Input::Value(json), &RunOpts::default())`. A typed graph uses `compiled.invoke(&saver, thread, input)`. |
| `result.interrupts` | `out.typed_interrupts()`, which returns `Vec<types::Interrupt>`. |
| `graph.stream(input, stream_mode=[…])` | `RunOpts { stream: StreamCfg::new(&[…]), .. }` with a callback to `invoke`. Read parts with `event.parts(&cfg)`. |
| `get_stream_writer()(data)` | `ctx.write(data)` inside a node. |
| `Command(resume=value)` | `Input::Resume(value)`. |
| `Command(resume={interrupt.id: value})` | `Input::Resume(json!({ interrupt.id: value }))` for a specific interrupt. |
| A node returns `Command(update=…, goto=…)` | Return a `Command` with `goto: vec![Goto::Node(…)]` and `Command::from_update(json!({…}))`. |
| `Send("node", arg)` | `Route::Send(vec![("node".into(), arg)])`, or `Goto::Send { node, arg }` in a command. |
| `InMemorySaver()`, `SqliteSaver.from_conn_string(path)` | `Saver::memory()`, `Saver::new(SqliteSaver::from_conn_string(path)?)`. |
| `get_state(config)`, `get_state_history(config)` | `get_state(&graph, &saver, thread, None, false)`, `get_state_history(&graph, &saver, thread, None, None, None)`. |
| `snapshot.values`, `snapshot.next` | `snapshot.values_json()` and `snapshot.next`. The Rust `snapshot.values` field is a channel list. |
| `update_state(config, values, as_node=…)` | `pregel::update_state(&graph, &saver, thread, None, Some(NodeOut::Value(json)), Some(node))`. |
| Replay from `checkpoint_id` | Set `RunOpts { checkpoint_id: Some(id), .. }` and pass `Input::None`. |
| `graph.get_graph().draw_mermaid()` | `graph.get_graph(0).await?.draw_mermaid()?`. |
| `add_node("sub", subgraph)` | `builder.add_subgraph("sub", &compiled, SubCheckpointer::Inherit)`. |
| Invoke a subgraph in a node or tool | `ctx.invoke_subgraph(&subagent, state).await?`, using `rt.ctx` inside a tool. |
| `@task`, `@entrypoint` | `task(name, f).build()`, `entrypoint(name, EntryOpts::default(), f)`. |
| `InMemoryStore()`, `compile(store=…)`, `runtime.store` | `Store::new(InMemoryStore::new(None))`, `CompileOpts { store: Some(store), .. }`, `ctx.store()`. |
| `context=Context(…)`, `runtime.context` | `RunOpts { context: Some(json), .. }`, `ctx.context()`. |
| `interrupt(value)` | `ctx.interrupt(value)?`. The resume value arrives as `Arc<Value>`. |
| `@tool` | `quantum_agent_llm::tool::tool_fn(name, description, JSON_schema, async_closure)`. |
| `ToolRuntime`, `InjectedState` | The second argument of a tool closure is `ToolRuntime`, with `state`, `tool_call_id`, and `ctx`. |
| A tool returns `Command(update={…})` | `ToolOutput::Command(Command::from_update(json!({…})))`. Include the call's `ToolMessage` in `messages`. |
| `ToolNode(tools)`, `tools_condition` | `ToolNode::new(tools).node()`, `tools_condition("messages")`. |
| `create_react_agent(model, tools, prompt=…)` | Use Harness `create_quantum_agent`, or construct model and tool nodes as shown in `examples/src/bin/quickstart.rs`. |
| `init_chat_model("openai:<model>")` | `init_model::init_chat_model("openai:<model>", None)?` with the `openai` feature. |
