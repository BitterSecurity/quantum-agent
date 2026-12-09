//! Conversations through the gateway: the session id and prompt-cache key of a thread, the
//! reasoning each wire keeps and sends back, and the one retry without it when the service
//! refuses it.
#![cfg(feature = "gateway")]

mod common;
mod react_graph;

use std::sync::Arc;

use common::{FakeServer, Reply};
use quantum_agent::prelude::*;
use quantum_agent_llm::ToolNode;
use quantum_agent_llm::anthropic::ChatAnthropic;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::gateway::{Gateway, GatewayOptions};
use quantum_agent_llm::model::{Catalog, ModelInfo, Streaming, Wire};
use quantum_agent_llm::openai::ChatOpenAi;
use react_graph::react_graph;
use serde_json::{Value, json};

fn human(t: &str) -> Value {
    json!({"type": "human", "content": t})
}

fn req(msgs: Vec<Value>) -> ModelRequest {
    ModelRequest::new(msgs, Vec::new())
}

fn entry(alias: &str, provider: &str, upstream: &str, extra: Value) -> ModelInfo {
    let mut mi = json!({"litellm_provider": provider, "mode": "chat"});
    mi.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    ModelInfo::from_listing(
        &json!({"model_name": alias, "litellm_params": {"model": upstream}, "model_info": mi}),
    )
    .unwrap()
}

fn gateway(srv: &FakeServer, entries: Vec<ModelInfo>) -> Gateway {
    let mut c = Catalog::empty();
    for e in entries {
        c.insert(e);
    }
    Gateway::new(&srv.base)
        .options(GatewayOptions {
            client_retries: 0,
            ..Default::default()
        })
        .with_catalog(c)
}

const CHAT: &str = r#"{"id":"c1","object":"chat.completion","created":0,"model":"gw-glm",
    "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;

const RESPONSES: &str = r#"{"id":"resp_1","object":"response","status":"completed","model":"gw-gpt",
    "output":[{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"ENC=="},
        {"type":"message","id":"m1","role":"assistant","status":"completed",
         "content":[{"type":"output_text","text":"ok","annotations":[]}]}],
    "usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}}"#;

const MESSAGES: &str = r#"{"id":"msg_1","type":"message","role":"assistant","model":"gw-claude",
    "content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,
    "usage":{"input_tokens":3,"output_tokens":1}}"#;

#[tokio::test]
async fn the_session_of_a_call_goes_out_as_a_header_and_a_prompt_cache_key() {
    let cat = vec![
        entry("gw-glm", "hosted_vllm", "hosted_vllm/glm", json!({})),
        entry("gw-gpt", "openai", "openai/gpt-6", json!({})),
        entry(
            "gw-claude",
            "anthropic",
            "anthropic/claude-opus-5-5",
            json!({}),
        ),
        entry("gw-sub", "chatgpt", "chatgpt/gpt-6-sol", json!({})),
    ];
    for (alias, body) in [
        ("gw-glm", CHAT),
        ("gw-gpt", RESPONSES),
        ("gw-claude", MESSAGES),
        ("gw-sub", RESPONSES),
    ] {
        let srv = FakeServer::start(vec![Reply::json(200, body)]);
        let m = gateway(&srv, cat.clone()).chat_model(alias).unwrap();
        m.invoke(req(vec![human("hi")]).with_session("thread-7"))
            .await
            .unwrap();
        m.invoke(req(vec![human("hi")])).await.unwrap();
        let seen = srv.requests();
        assert_eq!(
            seen[0].header("x-litellm-session-id"),
            Some("thread-7"),
            "{alias}"
        );
        assert!(
            seen[1].header("x-litellm-session-id").is_none(),
            "{alias}: no thread, no session"
        );
        let key = seen[0].json().get("prompt_cache_key").cloned();
        match alias {
            "gw-glm" | "gw-gpt" => assert_eq!(key, Some(json!("thread-7")), "{alias}"),
            // Messages has block-level cache_control instead, and a subscription refuses the key
            _ => assert_eq!(key, None, "{alias}"),
        }
        assert!(seen[1].json().get("prompt_cache_key").is_none(), "{alias}");
    }
}

#[tokio::test]
async fn a_graph_run_names_its_thread_as_the_session() {
    let srv = FakeServer::start(vec![Reply::json(200, CHAT)]);
    // the name rule sends an unknown name to Responses, which this fake does not serve: pin Chat
    let gw = gateway(&srv, vec![]).wire_override("glm-5.3-flash-x", Wire::ChatCompletions);
    let m: Arc<dyn ChatModel> = gw.chat_model("glm-5.3-flash-x").unwrap();
    let g = react_graph(m, ToolNode::new(vec![]), None, CompileOpts::default());
    let saver = Saver::memory();
    let input = json!({"messages": [{"type": "human", "content": "hi", "id": "h0"}]});
    invoke(
        &g,
        &saver,
        "thread-42",
        Input::Value(input),
        &RunOpts::default(),
        &mut |_| {},
    )
    .await
    .unwrap();
    let seen = srv.requests();
    assert_eq!(seen[0].header("x-litellm-session-id"), Some("thread-42"));
    assert_eq!(seen[0].json()["prompt_cache_key"], json!("thread-42"));
}

fn sse(parts: &[String]) -> Reply {
    Reply::sse(&parts.iter().map(String::as_str).collect::<Vec<_>>())
}

fn chunk(delta: Value, finish: Value) -> String {
    let c = json!({"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gw-claude",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {c}\n\n")
}

#[tokio::test]
async fn claude_through_chat_keeps_its_signed_thinking_and_sends_it_back() {
    // LiteLLM's Chat stream of an Anthropic model: thinking text by index, then its signature
    let parts = [
        chunk(
            json!({"role": "assistant", "reasoning_content": "Let me ", "thinking_blocks": [{"type": "thinking", "thinking": "Let me ", "index": 0}]}),
            Value::Null,
        ),
        chunk(
            json!({"reasoning_content": "think.", "thinking_blocks": [{"type": "thinking", "thinking": "think.", "index": 0}]}),
            Value::Null,
        ),
        chunk(
            json!({"thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "SIG==", "index": 0}]}),
            Value::Null,
        ),
        chunk(
            json!({"thinking_blocks": [{"type": "redacted_thinking", "data": "RED", "index": 1}]}),
            Value::Null,
        ),
        chunk(
            json!({"thinking_blocks": [{"type": "thinking", "thinking": "cut off", "index": 2}]}),
            Value::Null,
        ),
        chunk(json!({"content": "Done."}), Value::Null),
        chunk(json!({}), json!("stop")),
        "data: [DONE]\n\n".to_string(),
    ];
    let srv = FakeServer::start(vec![sse(&parts)]);
    // the gateway serves Claude on Chat only
    let gw = gateway(
        &srv,
        vec![entry(
            "gw-claude",
            "anthropic",
            "anthropic/claude-opus-5-5",
            json!({}),
        )],
    )
    .wires(quantum_agent_llm::model::WireSet::parse("chat").unwrap());
    let route = gw.route("gw-claude");
    assert_eq!(route.wire, Wire::ChatCompletions);
    let m = ChatOpenAi::new(gw.openai_config(&route).streaming(Streaming::Always)).unwrap();
    let first = m.invoke(req(vec![human("hi")])).await.unwrap();
    assert_eq!(first["content"], "Done.");
    assert_eq!(
        first["additional_kwargs"]["thinking_blocks"],
        json!([
            {"type": "thinking", "thinking": "Let me think.", "signature": "SIG==", "index": 0},
            {"type": "redacted_thinking", "data": "RED", "index": 1},
            {"type": "thinking", "thinking": "cut off", "index": 2}
        ])
    );
    assert_eq!(
        first["additional_kwargs"]["reasoning_content"],
        "Let me think."
    );
    // the next request carries the signed blocks, without the stream index, and not the unsigned one
    srv_next(&srv, m, first).await;
}

async fn srv_next(srv: &FakeServer, m: ChatOpenAi, first: Value) {
    let _ = m.invoke(req(vec![human("hi"), first, human("and?")])).await;
    let sent = srv.requests().pop().unwrap().json();
    let assistant = &sent["messages"][1];
    assert_eq!(assistant["role"], "assistant");
    assert_eq!(
        assistant["thinking_blocks"],
        json!([
            {"type": "thinking", "thinking": "Let me think.", "signature": "SIG=="},
            {"type": "redacted_thinking", "data": "RED"}
        ])
    );
    assert!(assistant.get("reasoning_content").is_none());
}

#[tokio::test]
async fn a_responses_route_asks_for_encrypted_reasoning_and_sends_the_items_back() {
    let srv = FakeServer::start(vec![Reply::json(200, RESPONSES)]);
    let gw = gateway(
        &srv,
        vec![entry(
            "gw-gpt",
            "openai",
            "openai/gpt-6",
            json!({"supports_reasoning": true}),
        )],
    );
    let m = ChatOpenAi::new(gw.openai_config(&gw.route("gw-gpt"))).unwrap();
    let first = m.invoke(req(vec![human("hi")])).await.unwrap();
    let body = srv.requests()[0].json();
    assert_eq!(
        (body["include"].clone(), body["store"].clone()),
        (json!(["reasoning.encrypted_content"]), json!(false))
    );
    let block = first["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["type"] == "reasoning")
        .unwrap();
    assert_eq!(block["encrypted_content"], "ENC==");
    m.invoke(req(vec![human("hi"), first, human("and?")]))
        .await
        .unwrap();
    let input = srv.requests()[1].json()["input"].clone();
    let item = input
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "reasoning")
        .unwrap();
    assert_eq!(
        (item["id"].clone(), item["encrypted_content"].clone()),
        (json!("rs_1"), json!("ENC=="))
    );
    // a model not known to reason is not asked for it
    let srv = FakeServer::start(vec![Reply::json(200, RESPONSES)]);
    let gw = gateway(
        &srv,
        vec![entry("gw-gpt", "openai", "openai/gpt-6", json!({}))],
    );
    ChatOpenAi::new(gw.openai_config(&gw.route("gw-gpt")))
        .unwrap()
        .invoke(req(vec![human("hi")]))
        .await
        .unwrap();
    let body = srv.requests()[0].json();
    assert!(
        body.get("include").is_none() && body.get("store").is_none(),
        "{body}"
    );
}

fn with_reasoning() -> Value {
    json!({"type": "ai", "id": "a1",
        "content": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "OLD=="},
                    {"type": "text", "text": "earlier answer"}],
        "tool_calls": [], "additional_kwargs": {}, "response_metadata": {"model_provider": "openai"}})
}

#[tokio::test]
async fn a_refused_reasoning_item_is_dropped_and_the_call_made_once_more() {
    let srv = common::FakeServer::start_with(|n, seen| {
        let has_reasoning = String::from_utf8_lossy(&seen.body).contains("encrypted_content");
        if n == 0 && has_reasoning {
            Reply::json(
                400,
                r#"{"error":{"message":"The encrypted content for item rs_1 could not be verified.","type":"invalid_request_error","param":"input","code":"invalid_encrypted_content"}}"#,
            )
        } else {
            Reply::json(200, RESPONSES)
        }
    });
    let gw = gateway(
        &srv,
        vec![entry(
            "gw-gpt",
            "openai",
            "openai/gpt-6",
            json!({"supports_reasoning": true}),
        )],
    );
    let m = gw.chat_model("gw-gpt").unwrap();
    let out = m
        .invoke(req(vec![human("hi"), with_reasoning(), human("and?")]))
        .await
        .unwrap();
    let seen = srv.requests();
    assert_eq!(seen.len(), 2);
    assert!(String::from_utf8_lossy(&seen[0].body).contains("OLD=="));
    assert!(!String::from_utf8_lossy(&seen[1].body).contains("OLD=="));
    assert_eq!(out["response_metadata"]["reasoning_stripped"], json!(true));
    // the retry is the only one: a second refusal is the call's error
    let srv = FakeServer::start(vec![Reply::json(
        400,
        r#"{"error":{"message":"invalid_encrypted_content","type":"invalid_request_error","param":null,"code":"invalid_encrypted_content"}}"#,
    )]);
    let gw = gateway(
        &srv,
        vec![entry("gw-gpt", "openai", "openai/gpt-6", json!({}))],
    );
    let e = gw
        .chat_model("gw-gpt")
        .unwrap()
        .invoke(req(vec![human("hi"), with_reasoning()]))
        .await
        .unwrap_err();
    assert!(
        e.to_string().starts_with("OpenAIInvalidRequestError"),
        "{e}"
    );
    assert_eq!(srv.requests().len(), 2);
    // a refusal that does not name reasoning is not retried
    let srv = FakeServer::start(vec![Reply::json(
        400,
        r#"{"error":{"message":"bad parameter","type":"invalid_request_error"}}"#,
    )]);
    let gw = gateway(
        &srv,
        vec![entry("gw-gpt", "openai", "openai/gpt-6", json!({}))],
    );
    gw.chat_model("gw-gpt")
        .unwrap()
        .invoke(req(vec![human("hi"), with_reasoning()]))
        .await
        .unwrap_err();
    assert_eq!(srv.requests().len(), 1);
    // and with no reasoning in the conversation there is nothing to take out
    let srv = FakeServer::start(vec![Reply::json(
        400,
        r#"{"error":{"message":"invalid_encrypted_content"}}"#,
    )]);
    let gw = gateway(
        &srv,
        vec![entry("gw-gpt", "openai", "openai/gpt-6", json!({}))],
    );
    gw.chat_model("gw-gpt")
        .unwrap()
        .invoke(req(vec![human("hi")]))
        .await
        .unwrap_err();
    assert_eq!(srv.requests().len(), 1);
}

#[tokio::test]
async fn a_refused_thinking_signature_on_messages_is_retried_without_thinking_blocks() {
    let srv = common::FakeServer::start_with(|n, seen| {
        let has_thinking = String::from_utf8_lossy(&seen.body).contains("\"thinking\"");
        if n == 0 && has_thinking {
            Reply::json(
                400,
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.0: Invalid `signature` in `thinking` block"}}"#,
            )
        } else {
            Reply::json(200, MESSAGES)
        }
    });
    let gw = gateway(
        &srv,
        vec![entry(
            "gw-claude",
            "anthropic",
            "anthropic/claude-opus-5-5",
            json!({}),
        )],
    );
    let route = gw.route("gw-claude");
    let m = ChatAnthropic::new(gw.anthropic_config(&route)).unwrap();
    let ai = json!({"type": "ai", "id": "a1", "content": [
        {"type": "thinking", "thinking": "hm", "signature": "SIG=="}, {"type": "text", "text": "earlier"}],
        "tool_calls": [], "additional_kwargs": {}, "response_metadata": {}});
    let out = m
        .invoke(req(vec![human("hi"), ai, human("and?")]))
        .await
        .unwrap();
    let seen = srv.requests();
    assert_eq!(seen.len(), 2);
    assert!(String::from_utf8_lossy(&seen[0].body).contains("SIG=="));
    assert!(!String::from_utf8_lossy(&seen[1].body).contains("SIG=="));
    assert_eq!(out["response_metadata"]["reasoning_stripped"], json!(true));
}

#[tokio::test]
async fn messages_routes_cache_by_what_the_gateway_says_about_the_model() {
    let srv = FakeServer::start(vec![Reply::json(200, MESSAGES)]);
    let gw = gateway(
        &srv,
        vec![
            entry(
                "gw-claude",
                "anthropic",
                "anthropic/claude-opus-5-5",
                json!({}),
            ),
            entry(
                "gw-bedrock",
                "bedrock",
                "bedrock/anthropic.claude-sonnet-4-5",
                json!({"supports_prompt_caching": false}),
            ),
            entry("claude-glm", "openai", "openai/glm-5.3-flash", json!({})),
            entry(
                "claude-glm-cached",
                "openai",
                "openai/glm",
                json!({"supports_prompt_caching": true}),
            ),
        ],
    )
    .wire_override("claude-glm", Wire::AnthropicMessages)
    .wire_override("claude-glm-cached", Wire::AnthropicMessages);
    for (alias, caches) in [
        ("gw-claude", true),
        ("gw-bedrock", false),
        ("claude-glm", false),
        ("claude-glm-cached", true),
    ] {
        let cfg = gw.anthropic_config(&gw.route(alias));
        assert_eq!(cfg.cache_breakpoints, caches, "{alias}");
    }
    // a Claude name the gateway says nothing about is Claude
    assert!(
        gw.anthropic_config(&gw.route("claude-sonnet-5-5"))
            .cache_breakpoints
    );
}
