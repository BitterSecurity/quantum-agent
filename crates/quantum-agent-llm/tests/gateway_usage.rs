//! What a call through the gateway reports: the price, the deployment that served it, the
//! gateway's diagnostics, the streaming usage the proxy would strip, and the options sent along.
#![cfg(feature = "gateway")]

mod common;

use std::time::Duration;

use common::{FakeServer, Reply};
use quantum_agent_llm::anthropic::ChatAnthropic;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::gateway::{Gateway, GatewayOptions};
use quantum_agent_llm::model::{Catalog, CostSource, ModelInfo, Streaming, Wire};
use quantum_agent_llm::openai::ChatOpenAi;
use serde_json::{Value, json};

fn hi() -> ModelRequest {
    ModelRequest::new(vec![json!({"type": "human", "content": "hi"})], Vec::new())
}

fn entry(alias: &str, provider: &str, upstream: &str) -> ModelInfo {
    ModelInfo::from_listing(&json!({
        "model_name": alias, "litellm_params": {"model": upstream},
        "model_info": {"litellm_provider": provider, "mode": "chat"}
    }))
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

/// The headers a LiteLLM proxy puts on a reply (measured on v1.113.0).
fn litellm(r: Reply) -> Reply {
    r.header("x-litellm-model-name", "openai/glm-5.3-flash")
        .header("x-litellm-model-group", "gw-chat")
        .header("x-litellm-model-id", "6497ee39a3b4006a")
        .header("x-litellm-response-cost", "0.002")
        .header("x-litellm-attempted-retries", "0")
        .header("x-litellm-attempted-fallbacks", "1")
}

const CHAT: &str = r#"{"id":"c1","object":"chat.completion","created":0,"model":"gw-chat",
    "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
    "usage":{"prompt_tokens":15,"completion_tokens":4,"total_tokens":19}}"#;

fn chunk(delta: Value, finish: Value) -> String {
    let c = json!({"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gw-chat",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {c}\n\n")
}

#[tokio::test]
async fn the_deployment_the_price_and_the_diagnostics_come_from_the_headers() {
    let srv = FakeServer::start(vec![litellm(Reply::json(200, CHAT))]);
    let gw = gateway(
        &srv,
        vec![entry("gw-chat", "hosted_vllm", "hosted_vllm/glm-5.3-flash")],
    );
    let m = ChatOpenAi::new(gw.openai_config(&gw.route("gw-chat"))).unwrap();
    let out = m.invoke(hi()).await.unwrap();
    // the reply's own model is the alias that was sent; capability lookups never read it
    assert_eq!(out["response_metadata"]["model_name"], "gw-chat");
    assert_eq!(
        out["response_metadata"]["gateway"],
        json!({"model_name": "openai/glm-5.3-flash", "model_group": "gw-chat", "model_id": "6497ee39a3b4006a",
            "response_cost": 0.002, "attempted_retries": 0, "attempted_fallbacks": 1})
    );
    let totals = m.usage();
    let last = totals.last.unwrap();
    assert_eq!(last.served_model.as_deref(), Some("openai/glm-5.3-flash"));
    let cost = last.cost.unwrap();
    assert_eq!((cost.amount, cost.source), (0.002, CostSource::Gateway));
    // routing an alias to its deployment is not a substitution
    assert!(totals.substituted.is_empty());
    assert_eq!((totals.input_tokens, totals.output_tokens), (15, 4));
}

#[tokio::test]
async fn a_chat_stream_asks_for_usage_and_prices_it_from_the_last_chunk() {
    let usage = json!({"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gw-chat", "choices": [],
        "usage": {"prompt_tokens": 15, "completion_tokens": 4, "total_tokens": 19, "cost": 0.000035}});
    let parts = [
        chunk(json!({"role": "assistant", "content": "ok"}), Value::Null),
        chunk(json!({}), json!("stop")),
        format!("data: {usage}\n\n"),
        "data: [DONE]\n\n".to_string(),
    ];
    let srv = FakeServer::start(vec![litellm(Reply::sse(
        &parts.iter().map(String::as_str).collect::<Vec<_>>(),
    ))]);
    let gw = gateway(
        &srv,
        vec![entry("gw-chat", "hosted_vllm", "hosted_vllm/glm")],
    );
    let cfg = gw
        .openai_config(&gw.route("gw-chat"))
        .streaming(Streaming::Always);
    let m = ChatOpenAi::new(cfg).unwrap();
    m.invoke(hi()).await.unwrap();
    let seen = &srv.requests()[0];
    assert_eq!(
        seen.json()["stream_options"],
        json!({"include_usage": true})
    );
    assert_eq!(
        seen.header("x-litellm-include-cost-in-streaming-usage"),
        Some("true")
    );
    let last = m.usage().last.unwrap();
    assert_eq!((last.input_tokens, last.output_tokens), (15, 4));
    // the body's price is the gateway's; the stream's headers carry none of their own
    let cost = last.cost.unwrap();
    assert_eq!((cost.amount, cost.source), (0.000035, CostSource::Gateway));
    assert_eq!(last.served_model.as_deref(), Some("openai/glm-5.3-flash"));
}

#[tokio::test]
async fn a_translated_messages_stream_reports_its_input_tokens_and_price_in_message_delta() {
    // measured on v1.113.0 for a claude- alias on a non-Anthropic upstream: message_start has
    // zeros, message_delta carries input_tokens, output_tokens and (with the header) a cost
    let ev = |name: &str, d: Value| format!("event: {name}\ndata: {d}\n\n");
    let parts = [
        ev(
            "message_start",
            json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
            "content": [], "model": "claude-glm", "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}}),
        ),
        ": ping\n\n".to_string(),
        ev(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ),
        ev(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
        ),
        ev(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": 0}),
        ),
        ev(
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"input_tokens": 15, "output_tokens": 104, "cost": 0.0}}),
        ),
        ev("message_stop", json!({"type": "message_stop"})),
    ];
    let srv = FakeServer::start(vec![
        Reply::sse(&parts.iter().map(String::as_str).collect::<Vec<_>>())
            .header("x-litellm-model-name", "openai/glm-5.3-flash")
            .header("x-litellm-model-group", "claude-glm"),
    ]);
    let gw = gateway(&srv, vec![]).wire_override("claude-glm", Wire::AnthropicMessages);
    let cfg = gw
        .anthropic_config(&gw.route("claude-glm"))
        .streaming(Streaming::Always);
    let m = ChatAnthropic::new(cfg).unwrap();
    let out = m.invoke(hi()).await.unwrap();
    assert_eq!(out["usage_metadata"]["input_tokens"], 15);
    assert_eq!(out["usage_metadata"]["total_tokens"], 119);
    let last = m.usage().last.unwrap();
    assert_eq!((last.input_tokens, last.output_tokens), (15, 104));
    // a price of 0.0 from the gateway is a known zero, credited to it
    let cost = last.cost.unwrap();
    assert_eq!((cost.amount, cost.source), (0.0, CostSource::Gateway));
    assert_eq!(
        out["response_metadata"]["gateway"]["model_name"],
        "openai/glm-5.3-flash"
    );
    assert_eq!(
        srv.requests()[0].header("x-litellm-include-cost-in-streaming-usage"),
        Some("true")
    );
}

#[tokio::test]
async fn a_subscription_route_reports_a_known_zero_not_an_unknown_price() {
    let reply = r#"{"id":"resp_1","object":"response","status":"completed","model":"gw-sub",
        "output":[{"type":"message","id":"m1","role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":"ok","annotations":[]}]}],
        "usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}}"#;
    let srv = FakeServer::start(vec![Reply::json(200, reply)]);
    let gw = gateway(&srv, vec![entry("gw-sub", "chatgpt", "chatgpt/gpt-6-sol")]);
    let m = ChatOpenAi::new(gw.openai_config(&gw.route("gw-sub"))).unwrap();
    m.invoke(hi()).await.unwrap();
    let cost = m.usage().last.unwrap().cost.unwrap();
    assert_eq!((cost.amount, cost.source), (0.0, CostSource::Gateway));
    // an ordinary route with no price reported stays unknown
    let srv = FakeServer::start(vec![Reply::json(200, CHAT)]);
    let gw = gateway(
        &srv,
        vec![entry("gw-chat", "hosted_vllm", "hosted_vllm/glm")],
    );
    let m = ChatOpenAi::new(gw.openai_config(&gw.route("gw-chat"))).unwrap();
    m.invoke(hi()).await.unwrap();
    assert_eq!(m.usage().last.unwrap().cost, None);
}

#[tokio::test]
async fn the_gateways_retry_count_and_timeout_go_out_as_headers_and_client_retries_stay_low() {
    let srv = FakeServer::start(vec![Reply::json(200, CHAT)]);
    let opts = GatewayOptions {
        client_retries: 0,
        num_retries: Some(3),
        timeout: Some(Duration::from_secs(90)),
    };
    let gw = Gateway::new(&srv.base).options(opts);
    gw.chat_model("glm-5.3-flash")
        .unwrap()
        .invoke(hi())
        .await
        .unwrap();
    let seen = &srv.requests()[0];
    assert_eq!(
        (
            seen.header("x-litellm-num-retries"),
            seen.header("x-litellm-timeout")
        ),
        (Some("3"), Some("90"))
    );
    // nothing is sent when they are not set
    let srv = FakeServer::start(vec![Reply::json(200, CHAT)]);
    Gateway::new(&srv.base)
        .chat_model("glm-5.3-flash")
        .unwrap()
        .invoke(hi())
        .await
        .unwrap();
    let seen = &srv.requests()[0];
    assert!(
        seen.header("x-litellm-num-retries").is_none()
            && seen.header("x-litellm-timeout").is_none()
    );
    // the client retries once by default, since the gateway retries and falls back itself
    let srv = FakeServer::start(vec![
        Reply::json(503, r#"{"error":{"message":"overloaded","code":"server_is_overloaded","type":"service_unavailable_error","param":null}}"#)
            .header("retry-after-ms", "10"),
    ]);
    let gw = Gateway::new(&srv.base);
    assert_eq!(gw.connection_options().client_retries, 1);
    let e = gw
        .chat_model("glm-5.3-flash")
        .unwrap()
        .invoke(hi())
        .await
        .unwrap_err();
    assert!(e.to_string().starts_with("OpenAIAPIError"), "{e}");
    assert_eq!(srv.requests().len(), 2);
}
