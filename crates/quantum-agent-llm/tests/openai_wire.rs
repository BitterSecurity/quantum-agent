//! `ChatOpenAi` against a local fake server: error classification, retries, the vendor tag of
//! replies behind a gateway, and what a keep-alive-padded or substituted reply looks like.
#![cfg(feature = "openai")]

mod common;

use std::time::Duration;

use common::{FakeServer, Reply};
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::model::Vendor;
use quantum_agent_llm::openai::{ChatOpenAi, OpenAiConfig, Streaming};
use serde_json::{Value, json};

fn model(base: &str, name: &str) -> OpenAiConfig {
    OpenAiConfig::new(format!("{base}/v1"), name).max_retries(0)
}

fn hi() -> ModelRequest {
    ModelRequest::new(vec![json!({"type": "human", "content": "hi"})], Vec::new())
}

const REPLY: &str = concat!(
    r#"{"id":"chatcmpl-1","object":"chat.completion","created":0,"model":"served-model","#,
    r#""choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"#,
    r#""usage":{"prompt_tokens":11,"completion_tokens":2,"total_tokens":13,"#,
    r#""prompt_tokens_details":{"cached_tokens":8},"completion_tokens_details":{"reasoning_tokens":1}}}"#
);

fn chunk(delta: Value, finish: Value) -> String {
    let c = json!({"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "served-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {c}\n\n")
}

async fn fail_of(cfg: OpenAiConfig, srv: &FakeServer) -> (String, String) {
    let _ = srv;
    match ChatOpenAi::new(cfg)
        .unwrap()
        .invoke(hi())
        .await
        .unwrap_err()
    {
        quantum_agent::errors::Fail::Py(k, m) => (k.to_string(), m),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn a_429_surfaces_as_a_rate_limit_error_with_the_service_message() {
    let srv = FakeServer::start(vec![
        Reply::json(
            429,
            r#"{"error":{"message":"Rate limit reached","type":"rate_limit_error"}}"#,
        )
        .header("retry-after", "3"),
    ]);
    let (kind, msg) = fail_of(model(&srv.base, "m"), &srv).await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        (
            "OpenAIRateLimitError",
            "Error code: 429 - Rate limit reached"
        )
    );
}

#[tokio::test]
async fn a_429_with_retry_after_is_retried_and_counted() {
    let srv = FakeServer::start(vec![
        Reply::json(429, "{}").header("retry-after-ms", "50"),
        Reply::json(200, REPLY),
    ]);
    let m = ChatOpenAi::new(model(&srv.base, "m").max_retries(2)).unwrap();
    let out = m.invoke(hi()).await.unwrap();
    assert_eq!(out["content"], "ok");
    assert_eq!((m.usage().calls, m.usage().retries), (1, 1));
    assert_eq!(srv.requests().len(), 2);
}

#[tokio::test]
async fn a_context_overflow_status_keeps_the_suffix_the_harness_matches() {
    let srv = FakeServer::start(vec![Reply::json(
        400,
        r#"{"error":{"message":"maximum context length is 8192 tokens","code":"context_length_exceeded"}}"#,
    )]);
    let (kind, _) = fail_of(model(&srv.base, "m"), &srv).await;
    assert!(kind.ends_with("ContextOverflowError"), "{kind}");
}

#[tokio::test]
async fn a_reply_padded_with_whitespace_still_parses() {
    let srv = FakeServer::start(vec![Reply {
        status: 200,
        headers: vec![],
        body: vec![b"  \n".to_vec(), REPLY.as_bytes().to_vec()],
    }]);
    let out = ChatOpenAi::new(model(&srv.base, "m"))
        .unwrap()
        .invoke(hi())
        .await
        .unwrap();
    assert_eq!(out["content"], "ok");
}

#[tokio::test]
async fn model_provider_names_the_upstream_vendor_not_the_wire() {
    let srv = FakeServer::start(vec![Reply::json(200, REPLY)]);
    let plain = ChatOpenAi::new(model(&srv.base, "gw-claude-opus-5-5"))
        .unwrap()
        .invoke(hi())
        .await
        .unwrap();
    assert_eq!(plain["response_metadata"]["model_provider"], "openai");
    let tagged =
        ChatOpenAi::new(model(&srv.base, "gw-claude-opus-5-5").upstream(Vendor::Anthropic))
            .unwrap();
    let out = tagged.invoke(hi()).await.unwrap();
    assert_eq!(out["response_metadata"]["model_provider"], "anthropic");
    assert_eq!(tagged.ls_params()["ls_provider"], "anthropic");
}

#[tokio::test]
async fn a_streamed_reply_carries_the_upstream_vendor_too() {
    let body = [
        chunk(json!({"role": "assistant", "content": "Hel"}), Value::Null),
        chunk(json!({"content": "lo"}), Value::Null),
        chunk(json!({}), json!("stop")),
        "data: [DONE]\n\n".into(),
    ];
    let srv = FakeServer::start(vec![Reply::sse(
        &body.iter().map(String::as_str).collect::<Vec<_>>(),
    )]);
    let m = ChatOpenAi::new(
        model(&srv.base, "gw-claude")
            .streaming(Streaming::Always)
            .upstream(Vendor::Anthropic),
    )
    .unwrap();
    let out = m.invoke(hi()).await.unwrap();
    assert_eq!(out["content"], "Hello");
    assert_eq!(out["response_metadata"]["model_provider"], "anthropic");
}

#[tokio::test]
async fn a_stream_padded_with_keep_alives_and_cut_by_an_error_event_fails_mid_stream() {
    let body = format!(
        "   \n\n: ping\n\n{}event: error\ndata: {}\n\n",
        chunk(json!({"content": "x"}), Value::Null),
        json!({"error": {"message": "upstream died", "type": "server_error"}})
    );
    let srv = FakeServer::start(vec![Reply::sse(&["  \n", &body])]);
    let (kind, msg) = fail_of(model(&srv.base, "m").streaming(Streaming::Always), &srv).await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("OpenAIStreamServerError", "upstream died")
    );
}

#[tokio::test]
async fn an_error_object_sent_for_a_streaming_request_as_plain_json_is_reported() {
    let srv = FakeServer::start(vec![Reply {
        status: 200,
        headers: vec![],
        body: vec![br#"{"error":{"message":"gateway says no","type":"server_error"}}"#.to_vec()],
    }]);
    let (kind, msg) = fail_of(model(&srv.base, "m").streaming(Streaming::Always), &srv).await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("OpenAIStreamServerError", "gateway says no")
    );
}

#[tokio::test]
async fn a_reply_from_another_model_than_requested_is_counted_with_its_usage() {
    let srv = FakeServer::start(vec![Reply::json(200, REPLY)]);
    let m = ChatOpenAi::new(model(&srv.base, "requested-model")).unwrap();
    m.invoke(hi()).await.unwrap();
    let u = m.usage();
    assert_eq!(
        (
            u.input_tokens,
            u.output_tokens,
            u.cache_read_tokens,
            u.reasoning_tokens
        ),
        (11, 2, 8, 1)
    );
    assert_eq!(u.substituted.get("served-model"), Some(&1));
    let same = ChatOpenAi::new(model(&srv.base, "served-model")).unwrap();
    same.invoke(hi()).await.unwrap();
    assert!(same.usage().substituted.is_empty());
}

#[tokio::test]
async fn a_stuck_server_times_out_as_a_timeout_error() {
    let srv = FakeServer::start_with(|_, _| {
        std::thread::sleep(Duration::from_millis(600));
        Reply::json(200, REPLY)
    });
    let (kind, msg) = fail_of(
        model(&srv.base, "m").timeout(Duration::from_millis(100)),
        &srv,
    )
    .await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("OpenAITimeoutError", "Request timed out.")
    );
}

fn sse_body(parts: &[String]) -> Reply {
    Reply::sse(&parts.iter().map(String::as_str).collect::<Vec<_>>())
}

fn stream_model(base: &str) -> OpenAiConfig {
    model(base, "m").streaming(Streaming::Always)
}

#[tokio::test]
async fn a_chat_stream_ignores_pings_and_proxy_events_and_needs_its_done() {
    let hello = chunk(json!({"role": "assistant", "content": "Hi"}), Value::Null);
    let stop = chunk(json!({}), json!("stop"));
    let noisy = vec![
        ": ping - 2026-12-09\n\n".into(),
        "event: ping\ndata: {}\n\n".into(),
        "event: litellm.fallback\ndata: {\"to\": \"b\"}\n\n".into(),
        hello.clone(),
        stop.clone(),
        "data: [DONE]\n\n".into(),
    ];
    let srv = FakeServer::start(vec![sse_body(&noisy)]);
    let out = ChatOpenAi::new(stream_model(&srv.base))
        .unwrap()
        .invoke(hi())
        .await
        .unwrap();
    assert_eq!(out["content"], "Hi");
    // the same stream cut before [DONE] is an incomplete stream, not a short answer
    let srv = FakeServer::start(vec![sse_body(&[hello, stop])]);
    let (kind, msg) = fail_of(stream_model(&srv.base), &srv).await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("APIError", "the stream ended before [DONE]")
    );
}

#[tokio::test]
async fn a_chat_stream_error_then_done_fails_with_the_providers_message() {
    let inner = r#"{\"error\": {\"message\": \"provider melted\"}}"#;
    let err = format!(
        r#"data: {{"error": {{"message": "litellm.MidStreamFallbackError: litellm.APIError: {inner}", "type": null, "param": null, "code": "500"}}}}"#
    );
    let srv = FakeServer::start(vec![sse_body(&[
        chunk(json!({"content": "x"}), Value::Null),
        format!("{err}\n\n"),
        "data: [DONE]\n\n".into(),
    ])]);
    let (kind, msg) = fail_of(stream_model(&srv.base), &srv).await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("OpenAIStreamServerError", "provider melted")
    );
}

#[tokio::test]
async fn an_error_in_a_200_body_is_classified_not_parsed_as_a_reply() {
    let srv = FakeServer::start(vec![Reply::json(
        200,
        r#"{"error":{"message":"quota gone","type":"insufficient_quota","code":"insufficient_quota"}}"#,
    )]);
    let (kind, msg) = fail_of(model(&srv.base, "m"), &srv).await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("OpenAIQuotaExhaustedError", "quota gone")
    );
    let srv = FakeServer::start(vec![Reply::json(
        200,
        r#"{"id":"resp_1","object":"response","status":"failed","error":{"code":"rate_limit_exceeded","message":"slow"},"output":[]}"#,
    )]);
    let (kind, _) = fail_of(model(&srv.base, "m").use_responses_api(true), &srv).await;
    assert_eq!(kind, "OpenAIRateLimitError");
}

#[tokio::test]
async fn a_503_overload_is_retried_and_a_budget_422_is_not() {
    let srv = FakeServer::start(vec![
        Reply::json(
            503,
            r#"{"error":{"message":"overloaded","type":"service_unavailable_error","param":null,"code":"server_is_overloaded"}}"#,
        )
        .header("retry-after-ms", "20"),
        Reply::json(200, REPLY),
    ]);
    let out = ChatOpenAi::new(model(&srv.base, "m").max_retries(2))
        .unwrap()
        .invoke(hi())
        .await
        .unwrap();
    assert_eq!(out["content"], "ok");
    assert_eq!(srv.requests().len(), 2);
    let srv = FakeServer::start(vec![Reply::json(
        422,
        r#"{"error":{"message":"Budget has been exceeded! Current cost: 5.1, Max budget: 5.0","type":"budget_exceeded","param":null,"code":"422"}}"#,
    )]);
    let (kind, msg) = fail_of(model(&srv.base, "m").max_retries(2), &srv).await;
    assert_eq!(kind, "OpenAIQuotaExhaustedError");
    assert!(
        msg.starts_with("Error code: 422 - Budget has been exceeded"),
        "{msg}"
    );
    assert_eq!(srv.requests().len(), 1);
    // `x-should-retry: false` stops a 500 that would be retried
    let srv = FakeServer::start(vec![
        Reply::json(500, "{}").header("x-should-retry", "false"),
    ]);
    let (kind, _) = fail_of(model(&srv.base, "m").max_retries(2), &srv).await;
    assert_eq!(kind, "OpenAIAPIError");
    assert_eq!(srv.requests().len(), 1);
}

#[tokio::test]
async fn gateway_validation_and_plain_text_errors_keep_a_readable_message() {
    let srv = FakeServer::start(vec![Reply::json(
        422,
        r#"{"detail":[{"type":"missing","loc":["body","model"],"msg":"Field required"}]}"#,
    )]);
    let (kind, msg) = fail_of(model(&srv.base, "m"), &srv).await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        (
            "UnprocessableEntityError",
            "Error code: 422 - body.model: Field required"
        )
    );
    let srv = FakeServer::start(vec![Reply::json(
        502,
        "upstream connect error or disconnect",
    )]);
    let (_, msg) = fail_of(model(&srv.base, "m").max_retries(0), &srv).await;
    assert_eq!(
        msg,
        "Error code: 502 - upstream connect error or disconnect"
    );
}

fn resp_event(name: &str, data: Value) -> String {
    format!("event: {name}\ndata: {data}\n\n")
}

fn completed(text: &str) -> Value {
    json!({"type": "response.completed", "response": {
        "id": "resp_1", "object": "response", "status": "completed", "model": "m",
        "output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}}})
}

#[tokio::test]
async fn a_responses_stream_needs_its_completed_event_and_reports_its_failures() {
    let created = resp_event(
        "response.created",
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
    );
    let delta = resp_event(
        "response.output_text.delta",
        json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "Hi"}),
    );
    let good = FakeServer::start(vec![sse_body(&[
        ": ping\n\n".into(),
        resp_event("ping", json!({"type": "ping"})),
        created.clone(),
        delta.clone(),
        resp_event("response.completed", completed("Hi")),
    ])]);
    let out = ChatOpenAi::new(
        model(&good.base, "m")
            .use_responses_api(true)
            .streaming(Streaming::Always),
    )
    .unwrap()
    .invoke(hi())
    .await
    .unwrap();
    assert_eq!(out["content"][0]["text"], "Hi");
    let cut = FakeServer::start(vec![sse_body(&[created.clone(), delta.clone()])]);
    let (kind, msg) = fail_of(
        model(&cut.base, "m")
            .use_responses_api(true)
            .streaming(Streaming::Always),
        &cut,
    )
    .await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("APIError", "the stream ended before response.completed")
    );
    let failed = FakeServer::start(vec![sse_body(&[
        created.clone(),
        resp_event(
            "response.failed",
            json!({"type": "response.failed", "response": {"id": "resp_1", "status": "failed",
            "error": {"code": "server_error", "message": "model crashed"}}}),
        ),
    ])]);
    let (kind, msg) = fail_of(
        model(&failed.base, "m")
            .use_responses_api(true)
            .streaming(Streaming::Always),
        &failed,
    )
    .await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("OpenAIStreamServerError", "model crashed")
    );
    let errored = FakeServer::start(vec![sse_body(&[
        created,
        resp_event(
            "error",
            json!({"type": "error", "code": "rate_limit_exceeded", "message": "slow down"}),
        ),
    ])]);
    let (kind, msg) = fail_of(
        model(&errored.base, "m")
            .use_responses_api(true)
            .streaming(Streaming::Always),
        &errored,
    )
    .await;
    assert_eq!(
        (kind.as_str(), msg.as_str()),
        ("OpenAIRateLimitError", "slow down")
    );
}

#[tokio::test]
async fn a_stream_whose_chunks_all_name_the_model_reports_it_once() {
    // measured on mlapi: two chunks carry a finish reason and the model
    let parts = [
        chunk(json!({"role": "assistant", "content": "Ok"}), Value::Null),
        chunk(json!({}), json!("stop")),
        chunk(json!({}), json!("stop")),
        format!(
            "data: {}\n\n",
            json!({"id": "c1", "model": "served-model", "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        ),
        "data: [DONE]\n\n".to_string(),
    ];
    let srv = FakeServer::start(vec![sse_body(&parts)]);
    let m = ChatOpenAi::new(stream_model(&srv.base)).unwrap();
    m.invoke(hi()).await.unwrap();
    let last = m.usage().last.unwrap();
    assert_eq!(last.served_model.as_deref(), Some("served-model"));
}
