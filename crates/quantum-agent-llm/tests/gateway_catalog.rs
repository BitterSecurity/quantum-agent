//! The gateway's model metadata against a local fake that answers like a LiteLLM proxy:
//! `/v1/models`, `/model/info`, `/model_group/info`; routing from it, the profile, and the
//! request parameters the gateway does not list for a model.
#![cfg(feature = "gateway")]

mod common;

use common::{FakeServer, Reply, Seen};
use quantum_agent_llm::anthropic::ChatAnthropic;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::gateway::{Basis, Gateway, GatewayOptions};
use quantum_agent_llm::model::{Wire, WireSet};
use quantum_agent_llm::openai::ChatOpenAi;
use serde_json::{Value, json};

const MODELS: &str = r#"{"object":"list","data":[
    {"id":"gw-gpt","object":"model","owned_by":"openai","mode":"responses","max_input_tokens":400000,"max_output_tokens":128000},
    {"id":"gw-claude","object":"model","owned_by":"anthropic","mode":"chat"},
    {"id":"gw-glm","object":"model","owned_by":"openai","mode":"chat"},
    {"id":"embed-1","object":"model","owned_by":"openai","mode":"embedding"}]}"#;

fn info_item(alias: &str, provider: &str, upstream: &str, extra: Value) -> Value {
    let mut mi = json!({"litellm_provider": provider, "mode": "chat"});
    mi.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    json!({"model_name": alias, "litellm_params": {"model": upstream, "api_base": "https://private.example", "api_key": "sk-upstream"}, "model_info": mi})
}

fn model_info(items: Vec<Value>) -> String {
    json!({"data": items}).to_string()
}

fn proxy(info: String) -> FakeServer {
    FakeServer::start_with(move |_, seen: &Seen| match seen.path.as_str() {
        "/v1/models" => Reply::json(200, MODELS),
        "/model/info" => Reply::json(200, &info),
        _ => Reply::json(
            200,
            r#"{"id":"x","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
        ),
    })
}

fn gw(srv: &FakeServer) -> Gateway {
    Gateway::new(&srv.base).options(GatewayOptions {
        client_retries: 0,
        ..Default::default()
    })
}

fn hi() -> ModelRequest {
    ModelRequest::new(vec![json!({"type": "human", "content": "hi"})], Vec::new())
}

fn standard_info() -> String {
    model_info(vec![
        info_item(
            "gw-gpt",
            "openai",
            "openai/gpt-6",
            json!({"supports_function_calling": true}),
        ),
        info_item(
            "gw-claude",
            "anthropic",
            "anthropic/claude-opus-5-5",
            json!({}),
        ),
        info_item(
            "gw-glm",
            "hosted_vllm",
            "hosted_vllm/glm-5.3-flash",
            json!({}),
        ),
        info_item(
            "embed-1",
            "openai",
            "openai/text-embedding",
            json!({"mode": "embedding"}),
        ),
    ])
}

#[tokio::test]
async fn the_catalog_routes_each_alias_by_what_the_gateway_says_about_it() {
    let srv = proxy(standard_info());
    let gateway = gw(&srv);
    let load = gateway.load_catalog().await.unwrap();
    assert_eq!(
        (load.models, load.described, load.info_unavailable),
        (3, 3, None)
    );
    assert_eq!(
        gateway
            .models()
            .iter()
            .map(|m| m.name.as_str())
            .collect::<Vec<_>>(),
        ["gw-gpt", "gw-claude", "gw-glm"]
    );
    for (alias, wire) in [
        ("gw-gpt", Wire::Responses),
        ("gw-claude", Wire::AnthropicMessages),
        ("gw-glm", Wire::ChatCompletions),
    ] {
        let r = gateway.route(alias);
        assert_eq!((r.wire, r.basis), (wire, Basis::Metadata), "{alias}");
    }
    // the listing's limits become the profile; the upstream's address and key never do
    let profile = gateway.chat_model("gw-gpt").unwrap().profile().unwrap();
    assert_eq!(
        (
            profile["max_input_tokens"].clone(),
            profile["tool_calling"].clone()
        ),
        (json!(400000), json!(true))
    );
    let dump = format!("{:?}", gateway.models());
    assert!(
        !dump.contains("private.example") && !dump.contains("sk-upstream"),
        "{dump}"
    );
}

#[tokio::test]
async fn the_listing_requests_carry_one_credential_and_never_anthropic_version() {
    let srv = proxy(standard_info());
    let dir = std::env::temp_dir().join(format!("qa-gwc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("key"), "list-key-1\n").unwrap();
    gw(&srv)
        .key_file(dir.join("key"))
        .load_catalog()
        .await
        .unwrap();
    let seen = srv.requests();
    assert_eq!(
        seen.iter().map(|r| r.path.as_str()).collect::<Vec<_>>(),
        ["/v1/models", "/model/info"]
    );
    for r in &seen {
        assert_eq!(r.method, "GET");
        assert_eq!(r.header("authorization"), Some("Bearer list-key-1"));
        assert!(r.header("x-api-key").is_none() && r.header("anthropic-version").is_none());
        assert!(
            r.header("user-agent")
                .unwrap()
                .starts_with("quantum-agent/")
        );
    }
    let srv = proxy(standard_info());
    gw(&srv)
        .key_file(dir.join("key"))
        .key_header("x-litellm-api-key")
        .load_catalog()
        .await
        .unwrap();
    for r in srv.requests() {
        assert_eq!(r.header("x-litellm-api-key"), Some("list-key-1"));
        assert!(r.header("authorization").is_none());
    }
}

#[tokio::test]
async fn a_gateway_without_model_info_still_lists_its_models_and_the_name_rule_routes_them() {
    let srv = FakeServer::start_with(|_, seen: &Seen| match seen.path.as_str() {
        "/v1/models" => Reply::json(
            200,
            r#"{"data":[{"id":"claude-opus-5-5"},{"id":"glm-5.3-flash"}]}"#,
        ),
        _ => Reply::json(404, r#"{"detail":"Not Found"}"#),
    });
    let gateway = gw(&srv).wires(WireSet::parse("chat,responses").unwrap());
    let load = gateway.load_catalog().await.unwrap();
    assert_eq!((load.models, load.described), (2, 0));
    assert_eq!(
        load.info_unavailable.as_deref(),
        Some("OpenAIModelNotFoundError: Error code: 404 - Not Found")
    );
    let r = gateway.route("claude-opus-5-5");
    assert_eq!((r.wire, r.basis), (Wire::ChatCompletions, Basis::Name));
}

#[tokio::test]
async fn model_group_info_fills_in_when_model_info_is_refused() {
    let srv = FakeServer::start_with(|_, seen: &Seen| match seen.path.as_str() {
        "/v1/models" => Reply::json(200, r#"{"data":[{"id":"team-claude"},{"id":"team-gpt"}]}"#),
        "/model_group/info" => Reply::json(
            200,
            r#"{"data":[
              {"model_group":"team-claude","providers":["anthropic"],"mode":"chat","max_input_tokens":200000,"supports_vision":false},
              {"model_group":"team-gpt","providers":["openai","azure"],"mode":"responses"}]}"#,
        ),
        _ => Reply::json(
            403,
            r#"{"error":{"message":"not allowed to access model info","type":"auth_error","param":null,"code":"403"}}"#,
        ),
    });
    let gateway = gw(&srv);
    let load = gateway.load_catalog().await.unwrap();
    assert_eq!((load.models, load.described), (2, 2));
    assert_eq!(gateway.route("team-claude").wire, Wire::AnthropicMessages);
    // two providers in one group: no single family, so no provider is claimed
    assert_eq!(gateway.route("team-gpt").basis, Basis::Name);
    // `supports_vision: false` of a group is `unknown` in a deployment: it is not read
    let info = gateway
        .models()
        .into_iter()
        .find(|m| m.name == "team-claude")
        .unwrap();
    assert_eq!(
        (info.context_window, info.supports.vision),
        (Some(200000), None)
    );
}

#[tokio::test]
async fn an_alias_served_by_deployments_of_different_families_takes_chat() {
    let info = model_info(vec![
        info_item(
            "gw-claude",
            "anthropic",
            "anthropic/claude-opus-5-5",
            json!({}),
        ),
        info_item("gw-claude", "openai", "openai/gpt-6", json!({})),
    ]);
    let srv = proxy(info);
    let gateway = gw(&srv);
    gateway.load_catalog().await.unwrap();
    assert_eq!(gateway.route("gw-claude").wire, Wire::ChatCompletions);
}

#[tokio::test]
async fn a_refused_key_fails_the_load_with_the_gateways_message() {
    let srv = FakeServer::start(vec![Reply::json(
        401,
        r#"{"error":{"message":"Authentication Error, Invalid proxy server token passed.","type":"auth_error","param":null,"code":"401"}}"#,
    )]);
    let e = gw(&srv).load_catalog().await.unwrap_err();
    assert_eq!(
        e.to_string(),
        "OpenAIAuthenticationError: Error code: 401 - Authentication Error, Invalid proxy server token passed."
    );
}

#[tokio::test]
async fn the_blocking_load_works_inside_a_running_runtime_and_is_loaded_once() {
    let srv = proxy(standard_info());
    let gateway = gw(&srv);
    gateway.load_catalog_blocking().unwrap();
    assert_eq!(gateway.route("gw-claude").wire, Wire::AnthropicMessages);
    gateway.load_catalog_blocking().unwrap();
    assert_eq!(srv.requests().len(), 2, "the second call asked again");
}

#[tokio::test]
async fn parameters_the_gateway_does_not_list_for_a_model_are_not_sent() {
    // drop_params is off in LiteLLM: an unsupported parameter is a 400, so it is left out
    let info = model_info(vec![info_item(
        "gw-glm",
        "hosted_vllm",
        "hosted_vllm/glm-5.3-flash",
        json!({"supports_reasoning": false, "supported_openai_params": ["temperature", "max_tokens", "tools", "stream"]}),
    )]);
    let srv = proxy(info);
    let gateway = gw(&srv);
    gateway.load_catalog().await.unwrap();
    let mut cfg = gateway
        .openai_config(&gateway.route("gw-glm"))
        .temperature(0.2)
        .max_tokens(32);
    cfg.top_p = Some(0.9);
    cfg.seed = Some(7);
    cfg.reasoning_effort = Some("high".into());
    ChatOpenAi::new(cfg).unwrap().invoke(hi()).await.unwrap();
    let body = srv.requests().pop().unwrap().json();
    assert_eq!(body["temperature"], json!(0.2));
    for k in ["top_p", "seed", "reasoning_effort"] {
        assert!(body.get(k).is_none(), "{k} was sent: {body}");
    }
    assert_eq!(body["max_completion_tokens"], json!(32));
}

#[tokio::test]
async fn a_model_that_cannot_reason_gets_no_thinking_and_one_that_rejects_sampling_gets_none() {
    // measured: LiteLLM answers `thinking` for a model without supports_reasoning with 400
    // UnsupportedParamsError
    let info = model_info(vec![info_item(
        "claude-glm",
        "openai",
        "openai/glm-5.3-flash",
        json!({"supports_reasoning": false, "supports_sampling_params": false}),
    )]);
    let srv = proxy(info);
    let gateway = gw(&srv).wire_override("claude-glm", Wire::AnthropicMessages);
    gateway.load_catalog().await.unwrap();
    let route = gateway.route("claude-glm");
    assert_eq!(
        (route.wire, route.basis),
        (Wire::AnthropicMessages, Basis::Override)
    );
    let mut cfg = gateway.anthropic_config(&route);
    cfg.thinking = Some(json!({"type": "enabled", "budget_tokens": 1024}));
    cfg.temperature = Some(0.5);
    cfg.max_tokens = Some(64);
    let srv2 = FakeServer::start(vec![Reply::json(
        200,
        r#"{"id":"m","type":"message","role":"assistant","model":"claude-glm","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
    )]);
    cfg.base_url = srv2.base.clone();
    ChatAnthropic::new(cfg).unwrap().invoke(hi()).await.unwrap();
    let body = srv2.requests()[0].json();
    for k in ["thinking", "temperature"] {
        assert!(body.get(k).is_none(), "{k} was sent: {body}");
    }
    assert_eq!(body["max_tokens"], json!(64));
}

#[tokio::test]
async fn nothing_is_gated_when_the_gateway_says_nothing() {
    let srv = proxy(model_info(vec![info_item(
        "gw-glm",
        "hosted_vllm",
        "hosted_vllm/glm",
        json!({}),
    )]));
    let gateway = gw(&srv);
    gateway.load_catalog().await.unwrap();
    let mut cfg = gateway
        .openai_config(&gateway.route("gw-glm"))
        .temperature(0.2);
    cfg.reasoning_effort = Some("low".into());
    assert!(cfg.omit_params.is_empty(), "{:?}", cfg.omit_params);
    ChatOpenAi::new(cfg).unwrap().invoke(hi()).await.unwrap();
    let body = srv.requests().pop().unwrap().json();
    assert_eq!(
        (
            body["temperature"].clone(),
            body["reasoning_effort"].clone()
        ),
        (json!(0.2), json!("low"))
    );
}

#[tokio::test]
async fn a_blocking_load_that_failed_is_not_repeated() {
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let gateway = Gateway::new(&dead);
    assert!(gateway.load_catalog_blocking().is_err());
    let again = gateway.load_catalog_blocking().unwrap_err();
    assert!(
        again.to_string().contains("could not be loaded before"),
        "{again}"
    );
}
