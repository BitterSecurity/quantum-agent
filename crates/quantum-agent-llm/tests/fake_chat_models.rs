mod react_graph;

use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent_llm::ToolNode;
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages::{self, ToolCall};
use quantum_agent_llm::tool::{ToolRef, tool_fn};
use react_graph::react_graph;
use serde_json::{Value, json};

fn add_tool() -> ToolRef {
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]});
    tool_fn("add", "Add two integers.", schema, |a, _rt| async move {
        Ok::<_, Fail>(json!(
            a["a"].as_i64().unwrap_or(0) + a["b"].as_i64().unwrap_or(0)
        ))
    })
    .into_ref()
}

fn add_call() -> Value {
    let call = ToolCall::new("add", json!({"a": 1, "b": 2}), "c1");
    messages::ai("", None, &[call])
}

fn agent(script: Vec<Value>) -> Arc<Graph> {
    let model = Arc::new(GenericFakeChatModel::new(script));
    react_graph(
        model,
        ToolNode::new(vec![add_tool()]),
        None,
        CompileOpts::default(),
    )
}

fn question() -> Value {
    json!({"messages": [{"role": "user", "content": "1 + 2?"}]})
}

fn transcript(state: &Value) -> Vec<(String, String)> {
    let all = state["messages"].as_array().cloned().unwrap_or_default();
    all.iter()
        .map(|m| (messages::msg_type(m).to_string(), messages::content_text(m)))
        .collect()
}

fn pairs(want: &[(&str, &str)]) -> Vec<(String, String)> {
    want.iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

async fn stream(g: &Arc<Graph>, messages_v2: bool) -> (Vec<Value>, Value) {
    let modes = [StreamMode::Messages, StreamMode::Values];
    let opts = RunOpts {
        stream: StreamCfg::new(&modes).with_messages_v2(messages_v2),
        ..Default::default()
    };
    let mut chunks = Vec::new();
    let mut last = Value::Null;
    let input = Input::Value(question());
    invoke(g, &Saver::memory(), "t", input, &opts, &mut |e| match e {
        Event::Messages(m) => chunks.push(m.message),
        e @ Event::Values { .. } => last = e.values_json().unwrap_or_default(),
        _ => {}
    })
    .await
    .unwrap();
    (chunks, last)
}

#[tokio::test]
async fn replies_in_order_through_a_react_agent() {
    let done = messages::ai("It is 3.", Some("final"), &[]);
    let out = agent(vec![add_call(), done])
        .invoke(question())
        .await
        .unwrap();
    let want = [
        ("human", "1 + 2?"),
        ("ai", ""),
        ("tool", "3"),
        ("ai", "It is 3."),
    ];
    assert_eq!(transcript(&out.value), pairs(&want));
    let msgs = out.value["messages"].as_array().unwrap();
    assert_eq!(messages::tool_calls(&msgs[1])[0].name, "add");
    let id = msgs[1]["id"].as_str().unwrap();
    assert!(id.starts_with("lc_run--"), "{id}");
    assert_eq!(msgs[3]["id"], "final");
}

#[tokio::test]
async fn an_exhausted_script_fails_like_upstream_in_a_graph() {
    let g = agent(vec![json!("Hello.")]);
    let first = g.invoke(question()).await.unwrap();
    assert_eq!(
        transcript(&first.value),
        pairs(&[("human", "1 + 2?"), ("ai", "Hello.")])
    );
    match g.invoke(question()).await {
        Err(Fail::Py(kind, msg)) => {
            assert_eq!(
                (kind, msg.as_str()),
                ("RuntimeError", "generator raised StopIteration")
            )
        }
        other => panic!("expected RuntimeError, got {other:?}"),
    }
}

#[tokio::test]
async fn streams_content_split_like_re_split_on_whitespace() {
    let g = agent(vec![json!("It  is\n3. ")]);
    let (chunks, last) = stream(&g, false).await;
    let chunks: Vec<&Value> = chunks
        .iter()
        .filter(|c| c["type"] == "AIMessageChunk")
        .collect();
    let tokens: Vec<&str> = chunks
        .iter()
        .map(|c| c["content"].as_str().unwrap())
        .collect();
    assert_eq!(tokens, ["It", " ", "", " ", "is", "\n", "3.", " ", ""]);
    let positions: Vec<&Value> = chunks.iter().map(|c| &c["chunk_position"]).collect();
    assert!(positions[..8].iter().all(|p| p.is_null()), "{positions:?}");
    assert_eq!(positions[8], "last");
    let final_ai = &last["messages"][1];
    assert_eq!(final_ai["content"], "It  is\n3. ");
    assert!(chunks.iter().all(|c| c["id"] == final_ai["id"]));
}

#[tokio::test]
async fn tool_calls_ride_on_the_last_streamed_chunk() {
    let g = agent(vec![add_call(), json!("It is 3.")]);
    let (chunks, last) = stream(&g, false).await;
    let first = chunks
        .iter()
        .find(|c| c["type"] == "AIMessageChunk")
        .unwrap();
    assert_eq!(first["chunk_position"], "last");
    assert_eq!(first["tool_call_chunks"][0]["name"], "add");
    assert_eq!(first["tool_call_chunks"][0]["args"], r#"{"a": 1, "b": 2}"#);
    assert_eq!(transcript(&last).len(), 4);
}

#[tokio::test]
async fn a_messages_v2_agent_runs_the_streamed_tool_call() {
    let g = agent(vec![add_call(), json!("It is 3.")]);
    let (_, last) = stream(&g, true).await;
    let want = [
        ("human", "1 + 2?"),
        ("ai", ""),
        ("tool", "3"),
        ("ai", "It is 3."),
    ];
    assert_eq!(transcript(&last), pairs(&want));
}

#[tokio::test]
async fn additional_kwargs_survive_a_messages_v2_stream() {
    let mut reply = messages::ai("hi there", None, &[]);
    reply["additional_kwargs"] = json!({"foo": "bar"});
    for messages_v2 in [false, true] {
        let g = agent(vec![reply.clone()]);
        let (_, last) = stream(&g, messages_v2).await;
        assert_eq!(
            last["messages"][1]["additional_kwargs"],
            json!({"foo": "bar"}),
            "messages_v2={messages_v2}"
        );
    }
}

#[tokio::test]
async fn an_empty_streamed_reply_fails_like_upstream() {
    let modes = [StreamMode::Messages];
    let opts = RunOpts {
        stream: StreamCfg::new(&modes),
        ..Default::default()
    };
    let g = agent(vec![json!("")]);
    let input = Input::Value(question());
    match invoke(&g, &Saver::memory(), "t", input, &opts, &mut |_| {}).await {
        Err(Fail::Py(kind, msg)) => {
            assert_eq!(
                (kind, msg.as_str()),
                ("ValueError", "No generations found in stream.")
            )
        }
        other => panic!("expected ValueError, got {other:?}"),
    }
    let not_streamed = agent(vec![json!("")]).invoke(question()).await.unwrap();
    assert_eq!(not_streamed.value["messages"][1]["content"], "");
}
