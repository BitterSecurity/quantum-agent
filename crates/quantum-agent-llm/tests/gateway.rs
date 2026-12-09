//! The gateway connection against local fake servers: which endpoint each model reaches, the one
//! credential header, the request a subscription route is allowed to send, and the vendor tag.
#![cfg(feature = "gateway")]

mod common;

use std::path::PathBuf;

use common::{FakeServer, Reply, Seen};
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::gateway::{Basis, Gateway};
use quantum_agent_llm::model::{Catalog, ModelInfo, Vendor, Wire, WireSet};
use quantum_agent_llm::openai::ChatOpenAi;
use serde_json::{Value, json};

const KEY: &str = "gw-test-key-0001";

fn key_file(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qa-gw-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("key");
    std::fs::write(&f, format!("{KEY}\n")).unwrap();
    f
}

fn gateway(base: &str, tag: &str) -> Gateway {
    Gateway::new(&format!("{base}/v1"))
        .key_file(key_file(tag))
        .options(quantum_agent_llm::gateway::GatewayOptions {
            client_retries: 0,
            ..Default::default()
        })
}

fn hi() -> ModelRequest {
    ModelRequest::new(vec![json!({"type": "human", "content": "hi"})], Vec::new())
}

fn chat_reply() -> Reply {
    Reply::json(
        200,
        r#"{"id":"c1","object":"chat.completion","created":0,"model":"alias",
        "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}"#,
    )
}

fn responses_reply() -> Reply {
    Reply::json(
        200,
        r#"{"id":"resp_1","object":"response","status":"completed","model":"alias",
        "output":[{"type":"message","id":"m1","role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":"ok","annotations":[]}]}],
        "usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}}"#,
    )
}

fn messages_reply() -> Reply {
    Reply::json(
        200,
        r#"{"id":"msg_1","type":"message","role":"assistant","model":"alias",
        "content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,
        "usage":{"input_tokens":3,"output_tokens":1}}"#,
    )
}

fn entry(alias: &str, provider: &str, upstream: &str) -> ModelInfo {
    ModelInfo::from_listing(&json!({
        "model_name": alias,
        "litellm_params": {"model": upstream},
        "model_info": {"litellm_provider": provider, "mode": "chat"}
    }))
    .unwrap()
}

fn catalog(entries: Vec<ModelInfo>) -> Catalog {
    let mut c = Catalog::empty();
    for e in entries {
        c.insert(e);
    }
    c
}

/// Every header that can carry a credential to a gateway.
const CREDENTIAL_HEADERS: [&str; 8] = [
    "authorization",
    "x-api-key",
    "api-key",
    "x-litellm-api-key",
    "openai-organization",
    "x-goog-api-key",
    "azure-api-key",
    "proxy-authorization",
];

fn credentials(seen: &Seen) -> Vec<(String, String)> {
    seen.headers
        .iter()
        .filter(|(k, _)| CREDENTIAL_HEADERS.contains(&k.as_str()))
        .cloned()
        .collect()
}

#[tokio::test]
async fn each_wire_reaches_its_endpoint_with_exactly_one_credential_header() {
    let cat = catalog(vec![
        entry("gw-gpt", "openai", "openai/gpt-6"),
        entry("gw-glm", "hosted_vllm", "hosted_vllm/glm-5.3-flash"),
        entry("gw-claude", "anthropic", "anthropic/claude-opus-5-5"),
    ]);
    for (model, path, expected_header, value) in [
        (
            "gw-gpt",
            "/v1/responses",
            "authorization",
            format!("Bearer {KEY}"),
        ),
        (
            "gw-glm",
            "/v1/chat/completions",
            "authorization",
            format!("Bearer {KEY}"),
        ),
        ("gw-claude", "/v1/messages", "x-api-key", KEY.to_string()),
    ] {
        let srv = FakeServer::start(vec![match path {
            "/v1/responses" => responses_reply(),
            "/v1/messages" => messages_reply(),
            _ => chat_reply(),
        }]);
        let gw = gateway(&srv.base, &format!("each-{model}")).with_catalog(cat.clone());
        let out = gw.chat_model(model).unwrap().invoke(hi()).await.unwrap();
        assert_eq!(
            out["content"]
                .as_str()
                .or(out["content"][0]["text"].as_str()),
            Some("ok")
        );
        let seen = &srv.requests()[0];
        assert_eq!(
            (seen.method.as_str(), seen.path.as_str()),
            ("POST", path),
            "{model}"
        );
        assert_eq!(
            credentials(seen),
            [(expected_header.to_string(), value)],
            "{model}"
        );
        let ua = seen.header("user-agent").unwrap();
        assert!(ua.starts_with("quantum-agent/"), "{model}: {ua}");
    }
}

#[tokio::test]
async fn a_configured_key_header_carries_the_key_on_every_wire_and_nothing_else_does() {
    let cat = catalog(vec![
        entry("gw-gpt", "openai", "openai/gpt-6"),
        entry("gw-glm", "hosted_vllm", "hosted_vllm/glm-5.3-flash"),
        entry("gw-claude", "anthropic", "anthropic/claude-opus-5-5"),
    ]);
    for (model, reply) in [
        ("gw-gpt", responses_reply()),
        ("gw-glm", chat_reply()),
        ("gw-claude", messages_reply()),
    ] {
        let srv = FakeServer::start(vec![reply]);
        let gw = gateway(&srv.base, &format!("header-{model}"))
            .key_header("x-litellm-api-key")
            .with_catalog(cat.clone());
        gw.chat_model(model).unwrap().invoke(hi()).await.unwrap();
        assert_eq!(
            credentials(&srv.requests()[0]),
            [("x-litellm-api-key".to_string(), KEY.to_string())],
            "{model}"
        );
    }
}

#[tokio::test]
async fn no_key_means_no_credential_header() {
    let srv = FakeServer::start(vec![responses_reply()]);
    let gw = Gateway::new(&srv.base);
    gw.chat_model("gpt-6").unwrap().invoke(hi()).await.unwrap();
    assert!(credentials(&srv.requests()[0]).is_empty());
}

#[tokio::test]
async fn a_gateway_without_messages_sends_a_claude_name_to_chat() {
    // measured on mlapi: POST /messages answers 404 and /chat/completions and /responses work
    let srv = FakeServer::start(vec![chat_reply()]);
    let gw = gateway(&srv.base, "mlapi").wires(WireSet::parse("chat,responses").unwrap());
    let route = gw.route("claude-opus-5-5");
    assert_eq!(
        (route.wire, route.wanted, route.basis),
        (Wire::ChatCompletions, Wire::AnthropicMessages, Basis::Name)
    );
    gw.chat_model("claude-opus-5-5")
        .unwrap()
        .invoke(hi())
        .await
        .unwrap();
    assert_eq!(srv.requests()[0].path, "/v1/chat/completions");
}

#[tokio::test]
async fn a_subscription_route_sends_only_what_chatgpt_accepts() {
    let cat = catalog(vec![entry("gw-sub", "chatgpt", "chatgpt/gpt-6-sol")]);
    let srv = FakeServer::start(vec![responses_reply()]);
    let gw = gateway(&srv.base, "sub").with_catalog(cat);
    let route = gw.route("gw-sub");
    assert!(route.chatgpt() && route.wire == Wire::Responses);
    // the caller sets what a normal route would send; the subscription route drops it
    let cfg = gw.openai_config(&route).temperature(0.2).max_tokens(64);
    let m = ChatOpenAi::new(cfg).unwrap();
    m.invoke(hi()).await.unwrap();
    let body = srv.requests()[0].json();
    assert!(body["input"].is_array(), "{body}");
    for k in [
        "max_output_tokens",
        "max_tokens",
        "metadata",
        "temperature",
        "prompt_cache_key",
        "previous_response_id",
    ] {
        assert!(body.get(k).is_none(), "{k} was sent: {body}");
    }
    assert_eq!(body["model"], "gw-sub");
    // the same settings on an ordinary Responses route are sent
    let srv = FakeServer::start(vec![responses_reply()]);
    let gw = gateway(&srv.base, "plain").with_catalog(catalog(vec![entry(
        "gw-gpt",
        "openai",
        "openai/gpt-6",
    )]));
    let cfg = gw
        .openai_config(&gw.route("gw-gpt"))
        .temperature(0.2)
        .max_tokens(64);
    ChatOpenAi::new(cfg).unwrap().invoke(hi()).await.unwrap();
    let body = srv.requests()[0].json();
    assert_eq!(
        (
            body["temperature"].as_f64(),
            body["max_output_tokens"].as_u64()
        ),
        (Some(0.2), Some(64))
    );
}

#[tokio::test]
async fn replies_carry_the_vendor_behind_the_alias() {
    let cat = catalog(vec![entry(
        "smart",
        "bedrock",
        "bedrock/anthropic.claude-sonnet-4-5",
    )]);
    // the gateway serves Claude on Chat only: the tag is still the real vendor
    let srv = FakeServer::start(vec![chat_reply()]);
    let gw = gateway(&srv.base, "vendor")
        .wires(WireSet::parse("chat").unwrap())
        .with_catalog(cat);
    let route = gw.route("smart");
    assert_eq!(
        (route.wire, route.upstream),
        (Wire::ChatCompletions, Some(Vendor::Anthropic))
    );
    let out = gw.build(&route).unwrap().invoke(hi()).await.unwrap();
    assert_eq!(out["response_metadata"]["model_provider"], "anthropic");
}

#[test]
fn the_model_profile_comes_from_the_gateways_metadata() {
    let info = ModelInfo::from_listing(&json!({
        "model_name": "gw-gpt",
        "model_info": {"litellm_provider": "openai", "max_input_tokens": 400000, "max_output_tokens": 128000,
            "supports_function_calling": true, "supports_vision": true}
    }))
    .unwrap();
    let srv_less = Gateway::new("http://127.0.0.1:1").with_catalog(catalog(vec![info]));
    let profile = srv_less.chat_model("gw-gpt").unwrap().profile().unwrap();
    assert_eq!(profile["max_input_tokens"], json!(400000));
    assert_eq!(
        (
            profile["tool_calling"].clone(),
            profile["image_inputs"].clone()
        ),
        (json!(true), json!(true))
    );
}

#[test]
fn a_missing_key_file_fails_when_the_model_is_built_without_printing_a_key() {
    let gw = Gateway::new("http://127.0.0.1:1").key_file("/nonexistent/qa-gw-key");
    let Err(e) = gw.chat_model("gpt-6") else {
        panic!("built")
    };
    let text = e.to_string();
    assert!(
        text.contains("/nonexistent/qa-gw-key") && !text.contains(KEY),
        "{text}"
    );
    let _: Value = json!(null);
}
