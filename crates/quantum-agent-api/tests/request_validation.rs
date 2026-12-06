//! Search, count, list and write requests with invalid fields, answered as upstream's production server
//! answers them (tests/fixtures/upstream_request_validation.json, recorded from its image on
//! Postgres): in memory, and on the production stack (`LG_PG_URI` + `LG_REDIS_URI`; skipped
//! without them).
mod common;

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use common::*;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

async fn answers_as_upstream(r: Router, postgres: bool) {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/upstream_request_validation.json")).unwrap();
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let aid = json_call(&r, "POST", "/assistants", Some(json!({"graph_id": "chain"}))).await["assistant_id"].as_str().unwrap().to_string();
    let checkpointed_tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    json_call(&r, "POST", &format!("/threads/{checkpointed_tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let unknown_cron_id = uuid::Uuid::new_v4().to_string();
    let (mut checked, mut wrong) = (0, Vec::new());
    for c in fixture["cases"].as_array().unwrap() {
        let placed = |s: &str| s.replace("{checkpointed_tid}", &checkpointed_tid).replace("{tid}", &tid).replace("{aid}", &aid).replace("{cron_id}", &unknown_cron_id);
        let want_detail = c.get("detail").and_then(Value::as_str).map(placed);
        // only upstream's Postgres runtime rejects values outside its core's integer range
        if !postgres && want_detail.as_ref().is_some_and(|d| d.starts_with("Value out of range")) {
            continue;
        }
        checked += 1;
        let (method, path) = (c["method"].as_str().unwrap(), placed(c["path"].as_str().unwrap()));
        let body = c["body"].as_str().map_or_else(Body::empty, |b| Body::from(placed(b)));
        let req = Request::builder().method(method).uri(&path).header("content-type", "application/json").body(body).unwrap();
        let res = r.clone().oneshot(req).await.unwrap();
        let status = res.status().as_u16();
        let got: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap_or(Value::Null);
        if status != c["status"] || want_detail.as_ref().is_some_and(|d| got["detail"] != d.as_str()) {
            wrong.push(format!("{method} {path} {}: {status} {got}\n  upstream: {} {:?}", c["body"], c["status"], want_detail));
        }
    }
    assert!(wrong.is_empty(), "{} of {checked} answers differ from upstream's:\n{}", wrong.len(), wrong.join("\n"));
}

#[tokio::test]
async fn invalid_request_fields_in_memory() {
    answers_as_upstream(in_memory().await, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_request_fields_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    answers_as_upstream(r, true).await;
}
