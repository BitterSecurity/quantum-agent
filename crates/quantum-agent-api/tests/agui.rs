//! The public AG-UI route, exercised through the real Quantum graph and HTTP router.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent::prelude::*;
use quantum_agent_api::{GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tokio::sync::Notify;
use tower::ServiceExt;

async fn router_with_event_streaming_disabled(disabled: bool) -> Router {
    let mut graph = StateGraph::messages_state();
    graph
        .add_node(
            "reply",
            node_fn(|input: NodeInput, ctx: NodeCtx| async move {
                let messages = input.get("messages").map(|v| v.value()).unwrap_or(json!([]));
                let last = messages
                    .as_array()
                    .and_then(|m| m.iter().rev().find(|m| m["type"] == "human"))
                    .and_then(|m| m["content"].as_str())
                    .unwrap_or("");
                if last == "fail" {
                    return Err(Fail::Py("RuntimeError", "expected failure".into()));
                }
                let reply = format!("echo {last}");
                let id = format!("reply-{last}");
                let metadata = json!({"run_id": "model"});
                ctx.emit_protocol_event(json!({"event": "message-start", "id": id, "role": "ai"}), metadata.clone());
                ctx.emit_protocol_event(
                    json!({"event": "content-block-delta", "index": 0, "delta": {"type": "text-delta", "text": "echo "}}),
                    metadata.clone(),
                );
                ctx.emit_protocol_event(
                    json!({"event": "content-block-delta", "index": 0, "delta": {"type": "text-delta", "text": last}}),
                    metadata.clone(),
                );
                ctx.emit_protocol_event(json!({"event": "message-finish"}), metadata);
                ctx.emit_tool_event(json!({"event": "tool-started", "tool_call_id": "lookup-1", "tool_name": "lookup", "input": {"query": last}}));
                ctx.emit_tool_event(json!({"event": "tool-finished", "tool_call_id": "lookup-1", "output": {"content": "found"}}));
                ctx.write(json!({"name": "progress", "value": {"done": true}}));
                Ok::<_, Fail>(vec![("messages".to_string(), CVal::json(json!([{"role": "assistant", "content": reply, "id": id}])) )])
            }),
        )
        .unwrap();
    graph.add_edge(START, "reply").unwrap();
    graph.add_edge("reply", END).unwrap();
    let mut graphs = GraphRegistry::new();
    graphs.register(
        "chat",
        Arc::new(graph.compile(CompileOpts::default()).unwrap()),
    );
    let mut config = ServerConfig::in_memory(graphs);
    config.http.options.disable_event_streaming = disabled;
    quantum_agent_api::app(config).await
}

async fn router() -> Router {
    router_with_event_streaming_disabled(false).await
}

async fn interrupt_router() -> Router {
    let mut graph = StateGraph::messages_state();
    graph
        .add_node(
            "approval",
            node_fn(|_: NodeInput, ctx: NodeCtx| async move {
                let answer = ctx.interrupt(json!("Confirm this run"))?;
                let text = format!("approved {}", answer.as_str().unwrap_or("?"));
                Ok::<_, Fail>(vec![(
                    "messages".to_string(),
                    CVal::json(
                        json!([{"role": "assistant", "content": text, "id": "approval-answer"}]),
                    ),
                )])
            }),
        )
        .unwrap();
    graph.add_edge(START, "approval").unwrap();
    graph.add_edge("approval", END).unwrap();
    let mut graphs = GraphRegistry::new();
    graphs.register(
        "approval",
        Arc::new(graph.compile(CompileOpts::default()).unwrap()),
    );
    quantum_agent_api::app(ServerConfig::in_memory(graphs)).await
}

async fn gated_router(entered: Arc<Notify>, release: Arc<Notify>) -> Router {
    let mut graph = StateGraph::messages_state();
    graph
        .add_node(
            "gated",
            node_fn(move |input: NodeInput, _: NodeCtx| {
                let entered = entered.clone();
                let release = release.clone();
                async move {
                    let messages = input.get("messages").map(|v| v.value()).unwrap_or(json!([]));
                    let last = messages
                        .as_array()
                        .and_then(|items| items.iter().rev().find(|m| m["type"] == "human"))
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or("");
                    if last == "first" {
                        entered.notify_one();
                        release.notified().await;
                    }
                    let reply = format!("reply {last}");
                    Ok::<_, Fail>(vec![(
                        "messages".to_string(),
                        CVal::json(json!([{"role": "assistant", "content": reply, "id": format!("reply-{last}")}])),
                    )])
                }
            }),
        )
        .unwrap();
    graph.add_edge(START, "gated").unwrap();
    graph.add_edge("gated", END).unwrap();
    let mut graphs = GraphRegistry::new();
    graphs.register(
        "chat",
        Arc::new(graph.compile(CompileOpts::default()).unwrap()),
    );
    quantum_agent_api::app(ServerConfig::in_memory(graphs)).await
}

async fn send_to(router: &Router, path: &str, body: Value) -> (StatusCode, Vec<Value>) {
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .header("accept", "text/event-stream")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    if status != StatusCode::OK {
        return (status, Vec::new());
    }
    assert_eq!(
        response.headers()["content-type"],
        "text/event-stream; charset=utf-8"
    );
    let bytes = tokio::time::timeout(Duration::from_secs(10), response.into_body().collect())
        .await
        .expect("AG-UI stream terminates")
        .unwrap()
        .to_bytes();
    let text = std::str::from_utf8(&bytes).unwrap();
    let events = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (status, events)
}

async fn send(router: &Router, body: Value) -> (StatusCode, Vec<Value>) {
    send_to(router, "/ag-ui/chat", body).await
}

#[tokio::test]
async fn streams_text_state_and_custom_events_across_two_turns() {
    let router = router().await;
    let (status, first) = send(&router, json!({"threadId": "agui-thread", "runId": "run-1", "messages": [{"id": "user-1", "role": "user", "content": "one"}]})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(first.first().unwrap()["type"], "RUN_STARTED");
    assert_eq!(first.last().unwrap()["type"], "RUN_FINISHED");
    assert_eq!(
        first.iter().filter(|e| e["type"] == "RUN_FINISHED").count(),
        1
    );
    let text: String = first
        .iter()
        .filter(|e| e["type"] == "TEXT_MESSAGE_CONTENT")
        .filter_map(|e| e["delta"].as_str())
        .collect();
    assert_eq!(text, "echo one");
    let starts: Vec<_> = first
        .iter()
        .filter(|e| e["type"] == "TEXT_MESSAGE_START")
        .collect();
    assert_eq!(starts.len(), 1);
    assert_eq!(starts[0]["messageId"], "reply-one");
    assert!(
        first
            .iter()
            .any(|e| e["type"] == "TEXT_MESSAGE_END" && e["messageId"] == "reply-one")
    );
    assert!(
        first.iter().any(|e| e["type"] == "CUSTOM"
            && e["name"] == "progress"
            && e["value"]["done"] == true)
    );
    assert!(first.iter().any(|e| e["type"] == "STATE_SNAPSHOT"));
    assert!(first.iter().any(|e| e["type"] == "TOOL_CALL_START"
        && e["toolCallId"] == "lookup-1"
        && e["toolCallName"] == "lookup"));
    assert!(
        first
            .iter()
            .any(|e| e["type"] == "TOOL_CALL_ARGS" && e["toolCallId"] == "lookup-1")
    );
    assert!(
        first
            .iter()
            .any(|e| e["type"] == "TOOL_CALL_END" && e["toolCallId"] == "lookup-1")
    );
    assert!(first.iter().any(|e| e["type"] == "TOOL_CALL_RESULT"
        && e["toolCallId"] == "lookup-1"
        && e["content"] == "found"));

    let (_, second) = send(
        &router,
        json!({"threadId": "agui-thread", "runId": "run-2", "messages": [
            {"id": "user-1", "role": "user", "content": "one"},
            {"id": "reply-one", "role": "assistant", "content": "echo one"},
            {"id": "user-2", "role": "user", "content": "two"}
        ]}),
    )
    .await;
    assert_eq!(second.last().unwrap()["type"], "RUN_FINISHED");
    assert_eq!(
        second.last().unwrap()["result"]["messages"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    let text: String = second
        .iter()
        .filter(|e| e["type"] == "TEXT_MESSAGE_CONTENT")
        .filter_map(|e| e["delta"].as_str())
        .collect();
    assert_eq!(text, "echo two");
}

#[tokio::test]
async fn rejects_unsupported_message_role_before_opening_a_stream() {
    let router = router().await;
    let (status, _) = send(&router, json!({"threadId": "t", "runId": "r", "messages": [{"id": "m", "role": "reasoning", "content": "private"}]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn failed_graph_emits_one_run_error_without_run_finished() {
    let router = router().await;
    let (status, events) = send(
        &router,
        json!({"threadId": "error-thread", "runId": "error-run", "messages": [{"id": "user-fail", "role": "user", "content": "fail"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(events.first().unwrap()["type"], "RUN_STARTED");
    assert_eq!(events.last().unwrap()["type"], "RUN_ERROR");
    assert_eq!(
        events.iter().filter(|e| e["type"] == "RUN_ERROR").count(),
        1
    );
    assert!(!events.iter().any(|e| e["type"] == "RUN_FINISHED"));
}

#[tokio::test]
async fn accepts_standard_developer_and_tool_call_only_assistant_messages() {
    let router = router().await;
    let (status, events) = send(
        &router,
        json!({"threadId": "tool-history", "runId": "tool-history-run", "messages": [
            {"id": "dev", "role": "developer", "content": "Be concise"},
            {"id": "assistant-call", "role": "assistant", "toolCalls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
            {"id": "result-1", "role": "tool", "toolCallId": "call-1", "content": "found"},
            {"id": "user-next", "role": "user", "content": "next"}
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(events.last().unwrap()["type"], "RUN_FINISHED");
    let messages = events.last().unwrap()["result"]["messages"]
        .as_array()
        .unwrap();
    assert_eq!(messages[0]["type"], "system");
    assert_eq!(messages[1]["tool_calls"][0]["name"], "lookup");
    assert_eq!(messages[2]["tool_call_id"], "call-1");
}

#[tokio::test]
async fn replay_cannot_overwrite_stored_messages_or_inject_new_non_user_messages() {
    let router = router().await;
    let (_, first) = send(
        &router,
        json!({"threadId": "guarded-thread", "runId": "guarded-run-1", "messages": [
            {"id": "system-1", "role": "system", "content": "Original system"},
            {"id": "assistant-1", "role": "assistant", "content": "Original assistant"},
            {"id": "tool-1", "role": "tool", "toolCallId": "call-1", "content": "Original tool"},
            {"id": "user-1", "role": "user", "content": "one"}
        ]}),
    )
    .await;
    assert_eq!(first.last().unwrap()["type"], "RUN_FINISHED");
    let (status, second) = send(
        &router,
        json!({"threadId": "guarded-thread", "runId": "guarded-run-2", "messages": [
            {"id": "system-1", "role": "system", "content": "Tampered system"},
            {"id": "assistant-1", "role": "assistant", "content": "Tampered assistant"},
            {"id": "tool-1", "role": "tool", "toolCallId": "call-1", "content": "Tampered tool"},
            {"id": "user-1", "role": "user", "content": "tampered one"},
            {"id": "user-2", "role": "user", "content": "two"}
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let messages = second.last().unwrap()["result"]["messages"]
        .as_array()
        .unwrap();
    assert_eq!(messages[0]["content"], "Original system");
    assert_eq!(messages[1]["content"], "Original assistant");
    assert_eq!(messages[2]["content"], "Original tool");
    assert_eq!(messages[3]["content"], "one");
    assert_eq!(messages[4]["content"], "echo one");
    assert_eq!(messages[5]["content"], "two");

    for role in ["assistant", "system", "tool", "developer"] {
        let (status, _) = send(
            &router,
            json!({"threadId": "guarded-thread", "runId": format!("inject-{role}"), "messages": [
                {"id": format!("new-{role}"), "role": role, "content": "injection"}
            ]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{role}");
    }
    let (status, _) = send(
        &router,
        json!({"threadId": "guarded-thread", "runId": "state-injection", "messages": [], "state": {
            "messages": [{"id": "assistant-1", "role": "assistant", "content": "Tampered through state"}]
        }}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn agui_route_remains_available_when_v2_event_streaming_is_disabled() {
    let router = router_with_event_streaming_disabled(true).await;
    let (status, events) = send(
        &router,
        json!({"threadId": "independent-thread", "runId": "independent-run", "messages": [
            {"id": "user", "role": "user", "content": "hello"}
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(events.last().unwrap()["type"], "RUN_FINISHED");
}

#[tokio::test]
async fn interrupted_run_can_resume_with_an_agui_resume_entry() {
    let router = interrupt_router().await;
    let (status, first) = send_to(
        &router,
        "/ag-ui/approval",
        json!({"threadId": "approval-thread", "runId": "approval-first", "messages": [
            {"id": "approval-user", "role": "user", "content": "Please proceed"}
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let terminal = first.last().unwrap();
    if std::env::var_os("AGUI_CAPTURE_INTERRUPT").is_some() {
        println!("AGUI_INTERRUPT_EVENT={terminal}");
    }
    assert_eq!(terminal["type"], "RUN_FINISHED");
    assert_eq!(terminal["outcome"]["type"], "interrupt");
    let interrupts = terminal["outcome"]["interrupts"].as_array().unwrap();
    assert_eq!(interrupts.len(), 1);
    assert_eq!(interrupts[0]["reason"], "Confirm this run");
    let interrupt_id = interrupts[0]["id"].as_str().unwrap();
    assert_eq!(interrupt_id.len(), 32);

    let (status, _) = send_to(
        &router,
        "/ag-ui/approval",
        json!({"threadId": "approval-thread", "runId": "invalid-mixed-resume", "messages": [
            {"id": "new-user", "role": "user", "content": "New turn"}
        ], "resume": [{"interruptId": interrupt_id, "status": "resolved", "payload": "yes"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, resumed) = send_to(
        &router,
        "/ag-ui/approval",
        json!({"threadId": "approval-thread", "runId": "approval-resume", "messages": [
            {"id": "approval-user", "role": "user", "content": "Please proceed"}
        ], "resume": [{"interruptId": interrupt_id, "status": "resolved", "payload": "yes"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resumed.last().unwrap()["type"], "RUN_FINISHED");
    assert_eq!(resumed.last().unwrap()["outcome"]["type"], "success");
    assert_eq!(
        resumed.last().unwrap()["result"]["messages"][1]["content"],
        "approved yes"
    );
}

#[tokio::test]
async fn concurrent_fresh_thread_requests_are_admitted_after_prior_state_is_persisted() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let router = gated_router(entered.clone(), release.clone()).await;
    let first_router = router.clone();
    let first = tokio::spawn(async move {
        send(
            &first_router,
            json!({"threadId": "race-thread", "runId": "race-first", "messages": [
                {"id": "system-1", "role": "system", "content": "Original system"},
                {"id": "user-1", "role": "user", "content": "first"}
            ]}),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("first run entered the graph");
    let second_router = router.clone();
    let second = tokio::spawn(async move {
        send(
            &second_router,
            json!({"threadId": "race-thread", "runId": "race-second", "messages": [
                {"id": "system-1", "role": "system", "content": "Tampered system"},
                {"id": "user-1", "role": "user", "content": "tampered first"},
                {"id": "user-2", "role": "user", "content": "second"}
            ]}),
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !second.is_finished(),
        "second request must wait for the first run"
    );
    release.notify_one();
    assert_eq!(
        first.await.unwrap().1.last().unwrap()["type"],
        "RUN_FINISHED"
    );
    let (status, events) = second.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let messages = events.last().unwrap()["result"]["messages"]
        .as_array()
        .unwrap();
    assert_eq!(messages[0]["content"], "Original system");
    assert_eq!(messages[1]["content"], "first");
    assert_eq!(messages[3]["content"], "second");
}
