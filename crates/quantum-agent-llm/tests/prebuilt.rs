mod react_graph;

use std::sync::Arc;

use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::fail;
use quantum_agent::graph::{PathMap, SubCheckpointer};
use quantum_agent::prelude::*;
use quantum_agent::stream::{self, StreamCfg};
use quantum_agent::types::StreamPart;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest, ScriptedChatModel};
use quantum_agent_llm::messages::ToolCall;
use quantum_agent_llm::tool::{ToolRef, tool_fn};
use quantum_agent_llm::tool_node::HandleToolErrors;
use quantum_agent_llm::*;
use react_graph::react_graph;
use serde_json::{Value, json};

fn add_tool() -> ToolRef {
    tool_fn(
        "add",
        "Add two integers.",
        json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}),
        |a, _rt| async move { Ok::<_, Fail>(json!(a["a"].as_i64().unwrap_or(0) + a["b"].as_i64().unwrap_or(0))) },
    )
    .into_ref()
}

async fn run(g: &Arc<Graph>, input: Value, stream: StreamCfg) -> (Value, Vec<Event>) {
    let saver = Saver::memory();
    let mut events = Vec::new();
    let opts = RunOpts { stream, ..Default::default() };
    invoke(g, &saver, "t", Input::Value(input), &opts, &mut |e| events.push(e)).await.unwrap();
    let out = events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::Values { state, interrupts: None } => Some(stream::state_json(state)),
            _ => None,
        })
        .unwrap_or(Value::Null);
    (out, events)
}

fn hi() -> Value {
    json!({"messages": [{"type": "human", "content": "hi", "id": "h0"}]})
}

#[tokio::test]
async fn tool_errors_become_messages_when_handled() {
    let fail_tool = tool_fn("fail", "", json!({"type": "object", "properties": {}}), |_a, _rt| async move { Err::<Value, _>(fail("ValueError", "bad")) }).into_ref();
    let model = Arc::new(ScriptedChatModel::new(vec![vec![ToolCall::new("fail", json!({}), "f"), ToolCall::new("nope", json!({}), "n")], vec![]]));
    let node = ToolNode::new(vec![fail_tool]).with_handle_tool_errors(HandleToolErrors::All(true));
    let g = react_graph(model, node, None, CompileOpts::default());
    let (out, _) = run(&g, hi(), StreamCfg::default()).await;
    let msgs = out["messages"].as_array().unwrap();
    assert_eq!(msgs[2]["content"], "Error: ValueError('bad')\n Please fix your mistakes.");
    assert_eq!(msgs[2]["status"], "error");
    assert_eq!(msgs[3]["content"], "Error: nope is not a valid tool, try one of [fail].");
}

#[tokio::test]
async fn messages_stream_has_model_chunks_and_tool_messages() {
    let model = Arc::new(ScriptedChatModel::new(vec![vec![ToolCall::new("add", json!({"a": 1, "b": 2}), "c1")], vec![]]).with_stream(true));
    let g = react_graph(model, ToolNode::new(vec![add_tool()]), None, CompileOpts::default());
    let (_, events) = run(&g, hi(), StreamCfg::new(&[StreamMode::Messages])).await;
    let parts: Vec<StreamPart> = events.iter().flat_map(|e| e.parts(&StreamCfg::new(&[StreamMode::Messages]))).collect();
    let kinds: Vec<(String, String)> = parts
        .iter()
        .map(|p| (p.data[0]["type"].as_str().unwrap().to_string(), p.data[1]["langgraph_node"].as_str().unwrap().to_string()))
        .collect();
    // chunks of the first reply (content, tool calls, end marker), the tool message, then the second reply
    assert!(kinds.contains(&("tool".into(), "tools".into())), "{kinds:?}");
    assert!(kinds.iter().filter(|k| k.0 == "AIMessageChunk").count() >= 4, "{kinds:?}");
    // the final AI messages were streamed as chunks, so never again as whole messages
    assert!(!kinds.iter().any(|k| k.0 == "ai"), "{kinds:?}");
}

#[tokio::test]
async fn tool_node_with_tools_condition() {
    let model = Arc::new(ScriptedChatModel::new(vec![vec![ToolCall::new("add", json!({"a": 2, "b": 2}), "c1")], vec![]]));
    let mut g = StateGraph::new([("chat", Channel::messages())]);
    let m = model.clone();
    g.add_node(
        "llm",
        node_fn(move |i: NodeInput, _c: NodeCtx| {
            let m = m.clone();
            async move {
                let msgs = i.get("chat").map(|v| v.value()).unwrap_or(json!([]));
                let reply = m.invoke(ModelRequest::new(msgs.as_array().cloned().unwrap_or_default(), vec![])).await?;
                Ok::<_, Fail>(vec![("chat".to_string(), CVal::json(json!([reply])))])
            }
        }),
    )
    .unwrap();
    g.add_node("tools", ToolNode::new(vec![add_tool()]).with_messages_key("chat").node()).unwrap();
    g.add_edge(START, "llm").unwrap();
    g.add_conditional_edges("llm", "tools_condition", tools_condition("chat"), PathMap::None).unwrap();
    g.add_edge("tools", "llm").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let (out, _) = run(&g, json!({"chat": [{"type": "human", "content": "q", "id": "h"}]}), StreamCfg::default()).await;
    let msgs = out["chat"].as_array().unwrap();
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[2]["content"], "4");
}

#[tokio::test]
async fn validation_node_reports_pydantic_errors() {
    let schema = json!({"title": "Pt", "type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}, "b": {"type": "string", "default": "d"}}});
    let model = Arc::new(ScriptedChatModel::new(vec![vec![ToolCall::new("Pt", json!({"a": "5"}), "v1"), ToolCall::new("Pt", json!({"b": 3}), "v2")]]));
    let mut g = StateGraph::messages_state();
    let m = model.clone();
    g.add_node(
        "model",
        node_fn(move |i: NodeInput, _c: NodeCtx| {
            let m = m.clone();
            async move {
                let msgs = i.get("messages").map(|v| v.value()).unwrap_or(json!([]));
                let reply = m.invoke(ModelRequest::new(msgs.as_array().cloned().unwrap_or_default(), vec![])).await?;
                Ok::<_, Fail>(vec![("messages".to_string(), CVal::json(json!([reply])))])
            }
        }),
    )
    .unwrap();
    g.add_node("validation", ValidationNode::new([("Pt".to_string(), schema)]).node()).unwrap();
    g.add_edge(START, "model").unwrap();
    g.add_edge("model", "validation").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let (out, _) = run(&g, hi(), StreamCfg::default()).await;
    let msgs = out["messages"].as_array().unwrap();
    assert_eq!(msgs[2]["content"], r#"{"a":5,"b":"d"}"#);
    assert_eq!(msgs[3]["additional_kwargs"]["is_error"], true);
    assert!(msgs[3]["content"].as_str().unwrap().starts_with("2 validation errors for Pt\na\n  Field required"));
}

struct StreamingProbe;

impl ChatModel for StreamingProbe {
    fn invoke(&self, req: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let mut m = messages::ai(json!(if req.streaming() { "streamed" } else { "whole" }), Some("a1"), &[]);
        req.emit_final(&mut m);
        Box::pin(async move { Ok(m) })
    }
}

fn agent_in_subgraph(model: Arc<dyn ChatModel>) -> Arc<Graph> {
    let agent = react_graph(model, ToolNode::new(vec![]), None, CompileOpts::default());
    let mut g = StateGraph::messages_state();
    g.add_subgraph("agent", agent, SubCheckpointer::Inherit, NodeOpts::default()).unwrap();
    g.add_edge(START, "agent").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

#[tokio::test]
async fn subgraph_models_stream_as_the_parent_run_does() {
    let g = agent_in_subgraph(Arc::new(StreamingProbe));
    let messages = StreamCfg::new(&[StreamMode::Values, StreamMode::Messages]);
    for (cfg, want) in [
        (StreamCfg::default(), "whole"),
        (messages, "streamed"),
        (messages.with_subgraphs(true), "streamed"),
        (messages.with_messages_v2(true), "streamed"),
        (StreamCfg::new(&[StreamMode::Values, StreamMode::Tools]), "streamed"),
    ] {
        let (out, _) = run(&g, hi(), cfg).await;
        assert_eq!(out["messages"][1]["content"], want, "{cfg:?}");
    }
}

#[tokio::test]
async fn unforwarded_subgraph_stores_the_message_its_stream_assembles() {
    let model = || Arc::new(ScriptedChatModel::new(vec![vec![]]).with_stream(true)) as Arc<dyn ChatModel>;
    let v2 = StreamCfg::new(&[StreamMode::Values, StreamMode::Messages]).with_messages_v2(true);
    let strip = |mut m: Value| {
        m.as_object_mut().unwrap().remove("id");
        m
    };
    let (fwd, _) = run(&agent_in_subgraph(model()), hi(), v2.with_subgraphs(true)).await;
    let (own, _) = run(&agent_in_subgraph(model()), hi(), v2).await;
    let (whole, _) = run(&agent_in_subgraph(model()), hi(), StreamCfg::default()).await;
    assert_eq!(strip(own["messages"][1].clone()), strip(fwd["messages"][1].clone()));
    assert_ne!(strip(own["messages"][1].clone()), strip(whole["messages"][1].clone()));
}
