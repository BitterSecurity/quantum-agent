//! `ChatAnthropic` against a local fake Messages server: the request it builds, the reply it
//! reads (thinking blocks, tool calls, cache usage, streaming), and how failures are classified.
#![cfg(feature = "anthropic")]

mod common;

use common::{FakeServer, Reply};
use quantum_agent::errors::Fail;
use quantum_agent_llm::anthropic::{AnthropicConfig, ChatAnthropic};
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest, ToolSpec};
use quantum_agent_llm::model::Streaming;
use serde_json::{Value, json};

fn cfg(base: &str) -> AnthropicConfig {
    AnthropicConfig::new(base, "claude-opus-5-5").max_retries(0)
}

fn human(t: &str) -> Value {
    json!({"type": "human", "content": t})
}

fn req(msgs: Vec<Value>) -> ModelRequest {
    ModelRequest::new(msgs, Vec::new())
}

fn add_tool() -> ToolSpec {
    ToolSpec {
        name: "add".into(),
        description: "Add.".into(),
        parameters: json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}),
    }
}

fn reply(content: Value, stop: &str) -> String {
    json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
        "stop_reason": stop, "stop_sequence": null,
        "usage": {
            "input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 4
        }
    })
    .to_string()
}

fn ev(name: &str, data: Value) -> String {
    format!("event: {name}\ndata: {data}\n\n")
}

fn block(index: u64, b: Value) -> String {
    ev(
        "content_block_start",
        json!({"type": "content_block_start", "index": index, "content_block": b}),
    )
}

fn delta(index: u64, d: Value) -> String {
    ev(
        "content_block_delta",
        json!({"type": "content_block_delta", "index": index, "delta": d}),
    )
}

fn stop(index: u64) -> String {
    ev(
        "content_block_stop",
        json!({"type": "content_block_stop", "index": index}),
    )
}

fn stream_events() -> Vec<String> {
    let start = json!({"type": "message_start", "message": {
        "id": "msg_s", "model": "claude-opus-5-5", "usage": {"input_tokens": 10, "output_tokens": 1}
    }});
    let end = json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null},
        "usage": {"output_tokens": 30}});
    vec![
        ev("message_start", start),
        block(
            0,
            json!({"type": "thinking", "thinking": "", "signature": ""}),
        ),
        delta(
            0,
            json!({"type": "thinking_delta", "thinking": "Need to add."}),
        ),
        delta(0, json!({"type": "signature_delta", "signature": "sig=="})),
        stop(0),
        block(
            1,
            json!({"type": "tool_use", "id": "toolu_1", "name": "add", "input": {}}),
        ),
        delta(
            1,
            json!({"type": "input_json_delta", "partial_json": "{\"a\": "}),
        ),
        delta(1, json!({"type": "input_json_delta", "partial_json": "2}"})),
        stop(1),
        ev("message_delta", end),
        ev("message_stop", json!({"type": "message_stop"})),
    ]
}

async fn fail_of(m: ChatAnthropic) -> (String, String) {
    match m.invoke(req(vec![human("hi")])).await.unwrap_err() {
        Fail::Py(k, msg) => (k.to_string(), msg),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn the_request_carries_the_messages_wire_headers_tools_and_prompt_cache_marks() {
    let srv = FakeServer::start(vec![Reply::json(
        200,
        &reply(json!([{"type": "text", "text": "ok"}]), "end_turn"),
    )]);
    let key = std::env::temp_dir().join(format!("qa-anthropic-key-{}", std::process::id()));
    std::fs::write(&key, "sk-ant-test\n").unwrap();
    let mut c = cfg(&format!("{}/v1", srv.base))
        .api_key_file(&key)
        .reasoning_effort("high");
    c.cache_control = Some(json!({"type": "ephemeral"}));
    let m = ChatAnthropic::new(c).unwrap();
    let msgs = vec![
        json!({"type": "system", "content": "be brief"}),
        json!({"type": "human", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}),
    ];
    let out = m
        .invoke(ModelRequest::new(msgs, vec![add_tool()]))
        .await
        .unwrap();
    std::fs::remove_file(&key).unwrap();
    assert_eq!(out["content"], "ok");
    let seen = &srv.requests()[0];
    assert_eq!(
        (seen.method.as_str(), seen.path.as_str()),
        ("POST", "/v1/messages")
    );
    assert_eq!(seen.header("x-api-key"), Some("sk-ant-test"));
    assert_eq!(seen.header("anthropic-version"), Some("2023-06-01"));
    assert!(
        seen.header("user-agent")
            .unwrap()
            .starts_with("quantum-agent/")
    );
    let b = seen.json();
    assert_eq!(
        (
            b["model"].clone(),
            b["max_tokens"].clone(),
            b["system"].clone()
        ),
        (json!("claude-opus-5-5"), json!(128000), json!("be brief"))
    );
    assert_eq!(
        b["messages"][0]["content"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(b["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(b["tools"][0]["input_schema"]["required"], json!(["a"]));
    assert_eq!(
        (b["thinking"].clone(), b["output_config"].clone()),
        (json!({"type": "adaptive"}), json!({"effort": "high"}))
    );
    assert!(b.get("stream").is_none());
}

#[tokio::test]
async fn bearer_keys_thinking_off_and_models_without_adaptive_thinking() {
    let srv = FakeServer::start(vec![Reply::json(
        200,
        &reply(json!([{"type": "text", "text": "ok"}]), "end_turn"),
    )]);
    let key = std::env::temp_dir().join(format!("qa-anthropic-bearer-{}", std::process::id()));
    std::fs::write(&key, "k-file").unwrap();
    let m = ChatAnthropic::new(
        cfg(&srv.base)
            .api_key_file(&key)
            .bearer()
            .reasoning_effort("none"),
    )
    .unwrap();
    std::fs::remove_file(&key).unwrap();
    m.invoke(req(vec![human("hi")])).await.unwrap();
    let old = ChatAnthropic::new(
        AnthropicConfig::new(&srv.base, "gw-claude-haiku-4-5")
            .max_retries(0)
            .reasoning_effort("high"),
    )
    .unwrap();
    old.invoke(req(vec![human("hi")])).await.unwrap();
    let seen = srv.requests();
    assert_eq!(
        (seen[0].header("authorization"), seen[0].header("x-api-key")),
        (Some("Bearer k-file"), None)
    );
    assert_eq!(seen[0].json()["thinking"], json!({"type": "disabled"}));
    let b = seen[1].json();
    assert!(b.get("thinking").is_none() && b.get("output_config").is_none());
    assert_eq!(b["max_tokens"], 64000);
}

#[tokio::test]
async fn a_streamed_reply_keeps_the_thinking_block_and_parses_the_tool_call_and_usage() {
    let events = stream_events();
    let srv = FakeServer::start(vec![Reply::sse(
        &events.iter().map(String::as_str).collect::<Vec<_>>(),
    )]);
    let m = ChatAnthropic::new(cfg(&srv.base).streaming(Streaming::Always)).unwrap();
    let out = m
        .invoke(ModelRequest::new(vec![human("2+?")], vec![add_tool()]))
        .await
        .unwrap();
    let c = out["content"].as_array().unwrap();
    assert_eq!(
        (c[0]["thinking"].as_str(), c[0]["signature"].as_str()),
        (Some("Need to add."), Some("sig=="))
    );
    assert_eq!(c[1]["input"], json!({"a": 2}));
    assert_eq!(
        out["tool_calls"],
        json!([{"name": "add", "args": {"a": 2}, "id": "toolu_1", "type": "tool_call"}])
    );
    assert_eq!(
        (
            out["response_metadata"]["stop_reason"].clone(),
            out["id"].clone()
        ),
        (json!("tool_use"), json!("msg_s"))
    );
    assert_eq!(out["usage_metadata"]["output_tokens"], 30);
    let seen = &srv.requests()[0];
    assert_eq!(
        (seen.json()["stream"].clone(), seen.header("accept")),
        (json!(true), Some("text/event-stream"))
    );
    assert_eq!(m.usage().output_tokens, 30);
}

#[tokio::test]
async fn the_next_request_sends_the_thinking_block_back_verbatim_with_joined_tool_results() {
    let srv = FakeServer::start(vec![
        Reply::json(
            200,
            &reply(
                json!([
                    {"type": "thinking", "thinking": "hm", "signature": "SIG"},
                    {"type": "tool_use", "id": "toolu_a", "name": "add", "input": {"a": 1}},
                    {"type": "tool_use", "id": "toolu_b", "name": "add", "input": {"a": 2}}
                ]),
                "tool_use",
            ),
        ),
        Reply::json(
            200,
            &reply(json!([{"type": "text", "text": "3"}]), "end_turn"),
        ),
    ]);
    let m = ChatAnthropic::new(cfg(&srv.base)).unwrap();
    let mut msgs = vec![human("add 1 and 2")];
    let first = m
        .invoke(ModelRequest::new(msgs.clone(), vec![add_tool()]))
        .await
        .unwrap();
    assert_eq!(first["tool_calls"].as_array().unwrap().len(), 2);
    msgs.push(first);
    msgs.push(
        json!({"type": "tool", "content": "1", "tool_call_id": "toolu_a", "status": "success"}),
    );
    msgs.push(
        json!({"type": "tool", "content": "2", "tool_call_id": "toolu_b", "status": "success"}),
    );
    let last = m
        .invoke(ModelRequest::new(msgs, vec![add_tool()]))
        .await
        .unwrap();
    assert_eq!(last["content"], "3");
    let b = srv.requests()[1].json();
    let sent = b["messages"].as_array().unwrap();
    assert_eq!(sent.len(), 3);
    assert_eq!(
        sent[1]["content"][0],
        json!({"type": "thinking", "thinking": "hm", "signature": "SIG"})
    );
    assert_eq!(sent[1]["content"][1]["input"], json!({"a": 1}));
    let results: Vec<&str> = sent[2]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["tool_use_id"].as_str().unwrap())
        .collect();
    assert_eq!(results, ["toolu_a", "toolu_b"]);
}

#[tokio::test]
async fn usage_includes_cache_reads_and_writes() {
    let srv = FakeServer::start(vec![Reply::json(
        200,
        &reply(json!([{"type": "text", "text": "ok"}]), "end_turn"),
    )]);
    let m = ChatAnthropic::new(cfg(&srv.base)).unwrap();
    let out = m.invoke(req(vec![human("hi")])).await.unwrap();
    assert_eq!(out["usage_metadata"]["input_tokens"], 104);
    assert_eq!(
        out["usage_metadata"]["input_token_details"],
        json!({"cache_read": 90, "cache_creation": 4})
    );
    let u = m.usage();
    assert_eq!(
        (
            u.input_tokens,
            u.output_tokens,
            u.cache_read_tokens,
            u.cache_write_tokens
        ),
        (104, 5, 90, 4)
    );
    assert!(u.substituted.is_empty());
}

#[tokio::test]
async fn failures_are_classified_the_same_way_as_on_the_openai_wires() {
    let rate = FakeServer::start(vec![
        Reply::json(
            429,
            r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#,
        )
        .header("retry-after", "2"),
    ]);
    let (k, msg) = fail_of(ChatAnthropic::new(cfg(&rate.base)).unwrap()).await;
    assert_eq!(
        (k.as_str(), msg.as_str()),
        ("AnthropicRateLimitError", "Error code: 429 - slow down")
    );
    let long = FakeServer::start(vec![Reply::json(
        400,
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 250000 > 200000"}}"#,
    )]);
    assert!(
        fail_of(ChatAnthropic::new(cfg(&long.base)).unwrap())
            .await
            .0
            .ends_with("ContextOverflowError")
    );
    let body_err = FakeServer::start(vec![Reply::json(
        200,
        r#"{"error":{"message":"upstream quota gone","type":"insufficient_quota"}}"#,
    )]);
    let (k, msg) = fail_of(ChatAnthropic::new(cfg(&body_err.base)).unwrap()).await;
    assert_eq!(
        (k.as_str(), msg.as_str()),
        ("AnthropicQuotaExhaustedError", "upstream quota gone")
    );
}

#[tokio::test]
async fn an_error_event_or_a_cut_stream_fails_the_call_instead_of_keeping_a_partial_reply() {
    let mut events = stream_events();
    events.truncate(3);
    events.push(ev(
        "error",
        json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
    ));
    let srv = FakeServer::start(vec![Reply::sse(
        &events.iter().map(String::as_str).collect::<Vec<_>>(),
    )]);
    let (k, msg) =
        fail_of(ChatAnthropic::new(cfg(&srv.base).streaming(Streaming::Always)).unwrap()).await;
    assert_eq!(
        (k.as_str(), msg.as_str()),
        ("AnthropicStreamServerError", "Overloaded")
    );
    // every event but the terminal `message_stop`: a connection cut after the stop reason
    let mut unterminated = stream_events();
    unterminated.pop();
    let srv = FakeServer::start(vec![Reply::sse(
        &unterminated.iter().map(String::as_str).collect::<Vec<_>>(),
    )]);
    let (k, msg) =
        fail_of(ChatAnthropic::new(cfg(&srv.base).streaming(Streaming::Always)).unwrap()).await;
    assert_eq!(
        (k.as_str(), msg.as_str()),
        ("APIError", "the stream ended before message_stop")
    );
    let mut cut = stream_events();
    cut.truncate(4);
    let srv = FakeServer::start(vec![Reply::sse(
        &cut.iter().map(String::as_str).collect::<Vec<_>>(),
    )]);
    let (k, _) =
        fail_of(ChatAnthropic::new(cfg(&srv.base).streaming(Streaming::Always)).unwrap()).await;
    assert_eq!(k, "APIError");
}

#[tokio::test]
async fn the_user_agent_is_ours_unless_the_caller_sets_one() {
    for name in [
        None,
        Some("User-Agent"),
        Some("user-agent"),
        Some("USER-AGENT"),
        Some("uSeR-aGeNt"),
    ] {
        let srv = FakeServer::start(vec![Reply::json(
            200,
            &reply(json!([{"type": "text", "text": "ok"}]), "end_turn"),
        )]);
        let c = match name {
            Some(n) => cfg(&srv.base).header(n, "my-agent/1"),
            None => cfg(&srv.base),
        };
        ChatAnthropic::new(c)
            .unwrap()
            .invoke(req(vec![human("hi")]))
            .await
            .unwrap();
        let seen = &srv.requests()[0];
        let uas: Vec<&(String, String)> = seen
            .headers
            .iter()
            .filter(|(k, _)| k == "user-agent")
            .collect();
        assert_eq!(uas.len(), 1, "{name:?}");
        match name {
            Some(_) => assert_eq!(uas[0].1, "my-agent/1"),
            None => assert!(uas[0].1.starts_with("quantum-agent/")),
        }
    }
}

#[tokio::test]
async fn structured_output_is_the_input_of_a_forced_tool() {
    let srv = FakeServer::start(vec![Reply::json(
        200,
        &reply(
            json!([{"type": "tool_use", "id": "t", "name": "Answer", "input": {"n": 7}}]),
            "tool_use",
        ),
    )]);
    let m = ChatAnthropic::new(cfg(&srv.base)).unwrap();
    let v = m
        .invoke_structured(
            vec![human("n?")],
            json!({"title": "Answer", "type": "object", "properties": {"n": {"type": "integer"}}}),
        )
        .await
        .unwrap();
    assert_eq!(v, json!({"n": 7}));
    let b = srv.requests()[0].json();
    assert_eq!(b["tool_choice"], json!({"type": "tool", "name": "Answer"}));
}

#[tokio::test]
async fn pings_and_proxy_events_inside_a_stream_are_ignored() {
    let mut events = stream_events();
    events.insert(1, ": ping\n\n".into());
    events.insert(2, ev("ping", json!({"type": "ping"})));
    events.insert(3, ev("litellm.fallback", json!({"from": "a", "to": "b"})));
    let srv = FakeServer::start(vec![Reply::sse(
        &events.iter().map(String::as_str).collect::<Vec<_>>(),
    )]);
    let out = ChatAnthropic::new(cfg(&srv.base).streaming(Streaming::Always))
        .unwrap()
        .invoke(req(vec![human("hi")]))
        .await
        .unwrap();
    assert_eq!(out["tool_calls"][0]["name"], "add");
}
