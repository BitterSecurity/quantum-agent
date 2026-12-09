//! `init_chat_model` with a gateway: the gateway is the connection, the wire comes from its
//! metadata, an explicit provider limits the wire, and the keyword arguments reach the model.
#![cfg(feature = "gateway")]

mod common;

use common::{FakeServer, Reply, Seen};
use quantum_agent_llm::chat_model::ModelRequest;
use quantum_agent_llm::gateway::{Gateway, GatewayOptions};
use quantum_agent_llm::init_model::init_chat_model_via;
use quantum_agent_llm::model::WireSet;
use serde_json::{Map, Value, json};

const MODELS: &str = r#"{"data":[{"id":"gw-claude","mode":"chat"},{"id":"gw-glm","mode":"chat"}]}"#;
const INFO: &str = r#"{"data":[
  {"model_name":"gw-claude","litellm_params":{"model":"anthropic/claude-opus-5-5"},
   "model_info":{"litellm_provider":"anthropic","mode":"chat","max_input_tokens":1000000}},
  {"model_name":"gw-glm","litellm_params":{"model":"hosted_vllm/glm"},
   "model_info":{"litellm_provider":"hosted_vllm","mode":"chat"}}]}"#;

fn proxy() -> FakeServer {
    FakeServer::start_with(|_, seen: &Seen| match seen.path.as_str() {
        "/v1/models" => Reply::json(200, MODELS),
        "/model/info" => Reply::json(200, INFO),
        "/v1/messages" => Reply::json(
            200,
            r#"{"id":"m","type":"message","role":"assistant","model":"gw-claude","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
        ),
        _ => Reply::json(
            200,
            r#"{"id":"c","object":"chat.completion","created":0,"model":"gw-glm","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
        ),
    })
}

fn gateway(srv: &FakeServer) -> Gateway {
    Gateway::new(&srv.base).options(GatewayOptions {
        client_retries: 0,
        ..Default::default()
    })
}

fn kw(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

async fn call(m: &quantum_agent_llm::chat_model::ChatModelRef) {
    m.invoke(ModelRequest::new(
        vec![json!({"type": "human", "content": "hi"})],
        vec![],
    ))
    .await
    .unwrap();
}

fn last_path(srv: &FakeServer) -> String {
    srv.requests().pop().unwrap().path
}

#[tokio::test]
async fn the_gateway_loads_its_catalog_once_and_routes_by_metadata_whatever_the_provider() {
    let srv = proxy();
    let gw = gateway(&srv);
    // a name no provider can be inferred from, and one that infers `anthropic`
    for (model, path) in [
        ("gw-claude", "/v1/messages"),
        ("gw-glm", "/v1/chat/completions"),
    ] {
        let m = init_chat_model_via(&gw, model, None, &Map::new()).unwrap();
        call(&m).await;
        assert_eq!(last_path(&srv), path, "{model}");
    }
    let listings = srv.requests().iter().filter(|r| r.method == "GET").count();
    assert_eq!(listings, 2, "/v1/models and /model/info, once");
    // the limits the gateway reports reach the model's profile
    let m = init_chat_model_via(&gw, "gw-claude", None, &Map::new()).unwrap();
    assert_eq!(m.profile().unwrap()["max_input_tokens"], json!(1000000));
}

#[tokio::test]
async fn an_explicit_provider_limits_the_wire_and_litellm_names_the_gateway() {
    let srv = proxy();
    let gw = gateway(&srv);
    // `openai:` forces an OpenAI-style wire even for a model whose metadata says Messages
    let m = init_chat_model_via(&gw, "openai:gw-claude", None, &Map::new()).unwrap();
    call(&m).await;
    assert_eq!(last_path(&srv), "/v1/chat/completions");
    // `anthropic:` forces Messages
    let m = init_chat_model_via(&gw, "gw-glm", Some("anthropic"), &Map::new()).unwrap();
    call(&m).await;
    assert_eq!(last_path(&srv), "/v1/messages");
    // `litellm:` is the gateway, routed as usual
    let m = init_chat_model_via(&gw, "litellm:gw-claude", None, &Map::new()).unwrap();
    call(&m).await;
    assert_eq!(last_path(&srv), "/v1/messages");
    // a gateway that does not serve the forced wires says so
    let mlapi = gateway(&srv).wires(WireSet::parse("chat,responses").unwrap());
    let e = init_chat_model_via(&mlapi, "anthropic:gw-glm", None, &Map::new())
        .err()
        .unwrap();
    assert_eq!(
        e.to_string(),
        "ValueError: the gateway serves chat,responses but \"gw-glm\" needs one of messages"
    );
}

#[tokio::test]
async fn keyword_arguments_reach_the_model_of_whichever_wire() {
    let srv = proxy();
    let gw = gateway(&srv);
    let m = init_chat_model_via(
        &gw,
        "gw-glm",
        None,
        &kw(json!({"temperature": 0.3, "max_tokens": 50})),
    )
    .unwrap();
    call(&m).await;
    let body = srv.requests().pop().unwrap().json();
    assert_eq!(
        (
            body["temperature"].clone(),
            body["max_completion_tokens"].clone()
        ),
        (json!(0.3), json!(50))
    );
    let m = init_chat_model_via(
        &gw,
        "gw-claude",
        None,
        &kw(json!({"temperature": 0.3, "max_tokens": 50, "top_k": 4})),
    )
    .unwrap();
    call(&m).await;
    let body = srv.requests().pop().unwrap().json();
    assert_eq!(
        (
            body["temperature"].clone(),
            body["max_tokens"].clone(),
            body["top_k"].clone()
        ),
        (json!(0.3), json!(50), json!(4))
    );
    // a setting the model does not have is an error, as in `ChatOpenAI(**kwargs)`
    let e = init_chat_model_via(&gw, "gw-glm", None, &kw(json!({"top_k": 4})))
        .err()
        .unwrap();
    assert!(
        e.to_string().contains("unsupported ChatOpenAI setting"),
        "{e}"
    );
}

#[tokio::test]
async fn a_gateway_that_cannot_be_asked_leaves_the_name_rule_in_charge() {
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let gw = Gateway::new(&dead);
    // nothing listens: no catalog, so `claude-` goes to Messages by name
    let m = init_chat_model_via(&gw, "claude-opus-5-5", None, &Map::new()).unwrap();
    assert_eq!(m.meta().provider.as_deref(), Some("anthropic"));
}
