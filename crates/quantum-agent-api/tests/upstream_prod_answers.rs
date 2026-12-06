//! Missing and taken records (404, 409) answered as upstream's production server answers them on
//! Postgres (captured in `tests/fixtures/upstream_missing_answers.json`), and ids it takes
//! in any UUID spelling: on the
//! production stack (`LG_PG_URI` + `LG_REDIS_URI`; skipped without them). In memory the answers stay
//! `quantum-agent dev`'s.
mod common;

use axum::body::Body;
use axum::http::Request;
use common::*;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_records_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    let fixture: Value = serde_json::from_str(include_str!("fixtures/upstream_missing_answers.json")).unwrap();
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let run = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let run_id = run["run_id"].as_str().unwrap().to_string();
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{run_id}/join"), None).await;
    let aid = json_call(&r, "POST", "/assistants", Some(json!({"graph_id": "chain"}))).await["assistant_id"].as_str().unwrap().to_string();
    let placed = |s: &str| s.replace("{tid}", &tid).replace("{run_id}", &run_id).replace("{aid}", &aid).replace("{graph}", "chain");
    let mut wrong = Vec::new();
    let cases = fixture["cases"].as_array().unwrap();
    for c in cases {
        let (method, path) = (c["method"].as_str().unwrap(), placed(c["path"].as_str().unwrap()));
        let body = c["body"].as_str().map_or_else(Body::empty, |b| Body::from(placed(b)));
        let req = Request::builder().method(method).uri(&path).header("content-type", "application/json").body(body).unwrap();
        let res = r.clone().oneshot(req).await.unwrap();
        let status = res.status().as_u16();
        let got: Value = serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap_or(Value::Null);
        let want = placed(c["detail"].as_str().unwrap());
        if status != c["status"] || got["detail"] != want.as_str() {
            wrong.push(format!("{} ({method} {path}): {status} {got}\n  upstream: {} {want:?}", c["name"], c["status"]));
        }
    }
    assert!(wrong.is_empty(), "{} of {} answers differ from upstream's:\n{}", wrong.len(), cases.len(), wrong.join("\n"));
}

/// A thread's runs are listed, and runs cancelled, by ids in any spelling upstream's `UUID()` takes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ids_in_any_spelling_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "after_seconds": 600});
    let run_id = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(body)).await["run_id"].as_str().unwrap().to_string();
    let listed = json_call(&r, "GET", &format!("/threads/{}/runs", tid.to_uppercase()), None).await;
    assert_eq!(listed.as_array().map(Vec::len), Some(1), "{listed}");
    let cancel = json!({"thread_id": tid.to_uppercase(), "run_ids": [format!("{{{run_id}}}")]});
    assert_eq!(send(&r, "POST", "/runs/cancel", Some(cancel)).await.status(), axum::http::StatusCode::NO_CONTENT);
}
