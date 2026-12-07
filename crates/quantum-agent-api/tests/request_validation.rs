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

async fn answer(r: &Router, method: &str, path: &str) -> (u16, Value) {
    let res = send(r, method, path, None).await;
    let status = res.status().as_u16();
    (
        status,
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes())
            .unwrap_or(Value::Null),
    )
}

/// A run's path ids validated as upstream's handlers validate them (the thread's first) and
/// taken in any spelling its `UUID()` takes.
async fn run_path_ids_as_upstream(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"]
        .as_str()
        .unwrap()
        .to_string();
    json_call(
        &r,
        "POST",
        &format!("/threads/{tid}/runs/wait"),
        Some(json!({"assistant_id": "chain", "input": {"count": 0}})),
    )
    .await;
    let rid = json_call(&r, "GET", &format!("/threads/{tid}/runs"), None).await[0]["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    let invalid = |what: &str| {
        (
            422,
            json!({"detail": format!("Invalid {what} ID: must be a UUID")}),
        )
    };
    let mut wrong = Vec::new();
    for (method, end) in [
        ("GET", ""),
        ("GET", "/join"),
        ("DELETE", ""),
        ("POST", "/cancel"),
        ("POST", "/cancel?action=rollback&wait=1"),
    ] {
        for (t, run, want) in [
            (tid.as_str(), "not-a-uuid", invalid("run")),
            ("not-a-uuid", rid.as_str(), invalid("thread")),
            ("nope", "nope2", invalid("thread")),
        ] {
            let path = format!("/threads/{t}/runs/{run}{end}");
            let got = answer(&r, method, &path).await;
            if got != want {
                wrong.push(format!("{method} {path}: {got:?}, upstream {want:?}"));
            }
        }
    }
    let (hex_t, hex_r) = (tid.replace('-', ""), rid.replace('-', ""));
    let (s, b) = answer(&r, "GET", &format!("/threads/{hex_t}/runs/{hex_r}")).await;
    if (s, b["run_id"].as_str()) != (200, Some(rid.as_str())) {
        wrong.push(format!("GET by hex ids: {s} {b}"));
    }
    let (s, b) = answer(
        &r,
        "GET",
        &format!("/threads/{tid}/runs/{}/join", rid.to_uppercase()),
    )
    .await;
    if (s, &b) != (200, &json!({"count": 2})) {
        wrong.push(format!("join by an upper-case run id: {s} {b}"));
    }
    // the headers name the run as the request spelled it
    let joined = send(
        &r,
        "GET",
        &format!("/threads/{hex_t}/runs/{}/join", rid.to_uppercase()),
        None,
    )
    .await;
    let header = |k: &str| {
        joined
            .headers()
            .get(k)
            .and_then(|v| v.to_str().ok())
            .map(String::from)
    };
    let at = format!("/threads/{hex_t}/runs/{}", rid.to_uppercase());
    if (header("content-location"), header("location"))
        != (Some(at.clone()), Some(format!("{at}/join")))
    {
        wrong.push(format!(
            "join headers: {:?} {:?}",
            header("content-location"),
            header("location")
        ));
    }
    let pending = json_call(
        &r,
        "POST",
        &format!("/threads/{tid}/runs"),
        Some(json!({"assistant_id": "chain", "input": {"count": 0}, "after_seconds": 3600})),
    )
    .await;
    let pid = pending["run_id"].as_str().unwrap().to_string();
    let (s, b) = answer(
        &r,
        "POST",
        &format!("/threads/{hex_t}/runs/{}/cancel?wait=1", pid.to_uppercase()),
    )
    .await;
    if (s, &b) != (200, &json!({})) {
        wrong.push(format!("cancel by spelled ids: {s} {b}"));
    }
    let (s, b) = answer(&r, "GET", &format!("/threads/{tid}/runs/{pid}")).await;
    if (s, b["status"].as_str()) != (200, Some("interrupted")) {
        wrong.push(format!("the cancelled run: {s} {b}"));
    }
    let (s, _) = answer(&r, "DELETE", &format!("/threads/{tid}/runs/{hex_r}")).await;
    if s != 204 {
        wrong.push(format!("DELETE by a hex run id: {s}"));
    }
    assert!(
        wrong.is_empty(),
        "answers unlike upstream's:\n{}",
        wrong.join("\n")
    );
}

#[tokio::test]
async fn run_path_ids_in_memory() {
    run_path_ids_as_upstream(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_path_ids_on_the_production_stack() {
    let Some(r) = production_stack().await else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    run_path_ids_as_upstream(r).await;
}

async fn canonical_thread_and_stream_ids(router: Router) {
    let id = uuid::Uuid::new_v4();
    let canonical = id.to_string();
    let spelled = id.simple().to_string().to_uppercase();
    let created = json_call(
        &router,
        "POST",
        "/threads",
        Some(json!({"thread_id": spelled})),
    )
    .await;
    assert_eq!(created["thread_id"], canonical);

    let thread = format!("/threads/{spelled}");
    let (status, record) = answer(&router, "GET", &thread).await;
    assert_eq!(status, 200);
    assert_eq!(record["thread_id"], canonical);
    let (_, storage) = answer(&router, "GET", &format!("{thread}/storage")).await;
    assert_eq!(storage["thread_id"], spelled);

    let run_body = json!({"assistant_id": "chain", "input": {"count": 0}});
    let output = json_call(
        &router,
        "POST",
        &format!("{thread}/runs/wait"),
        Some(run_body),
    )
    .await;
    assert_eq!(output["count"], 2);
    let runs = json_call(&router, "GET", &format!("/threads/{canonical}/runs"), None).await;
    let run = runs[0]["run_id"].as_str().unwrap().to_uppercase();
    let run_path = format!("{thread}/runs/{run}");
    let stream_path = format!("{run_path}/stream?stream_mode=values");
    let response = send(&router, "GET", &stream_path, None).await;
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(response.headers()["location"], stream_path.as_str());
    assert_eq!(response.headers()["content-location"], run_path.as_str());
    let body = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        response.into_body().collect(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(body.to_bytes().is_empty());
    assert_eq!(answer(&router, "GET", "/threads/not-a-uuid").await.0, 422);
}

#[tokio::test]
async fn alternate_thread_and_stream_ids_in_memory() {
    canonical_thread_and_stream_ids(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn alternate_thread_and_stream_ids_on_the_production_stack() {
    let Some(router) = production_stack().await else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    canonical_thread_and_stream_ids(router).await;
}

#[tokio::test]
async fn existing_thread_keys_keep_separate_runs_and_checkpoints() {
    use quantum_agent_api::{AppState, ServerConfig, model::Thread};

    let (app, routes) = AppState::build(ServerConfig::in_memory(graphs())).await;
    let canonical = "c0ffee00-1234-4567-89ab-cdef01234567".to_owned();
    let legacy = canonical.to_uppercase();
    for (id, label) in [(&canonical, "canonical"), (&legacy, "legacy")] {
        let metadata = json!({"record": label}).as_object().unwrap().clone();
        app.meta
            .thread_put(Thread::new(id.to_string(), metadata))
            .await
            .unwrap();
    }
    let router = quantum_agent_api::api::router(app.clone(), routes);
    for (id, label, count) in [(&legacy, "legacy", 10), (&canonical, "canonical", 20)] {
        let path = format!("/threads/{id}");
        let (status, thread) = answer(&router, "GET", &path).await;
        assert_eq!(status, 200);
        assert_eq!(thread["thread_id"], id.as_str());
        assert_eq!(thread["metadata"]["record"], label);
        let result = json_call(
            &router,
            "POST",
            &format!("{path}/runs/wait"),
            Some(json!({"assistant_id": "chain", "input": {"count": count}})),
        )
        .await;
        assert_eq!(result["count"], count + 2);
    }
    for (id, count) in [(&legacy, 12), (&canonical, 22)] {
        let path = format!("/threads/{id}");
        let runs = json_call(&router, "GET", &format!("{path}/runs"), None).await;
        assert_eq!(runs.as_array().unwrap().len(), 1);
        assert_eq!(runs[0]["thread_id"], id.as_str());
        let state = json_call(&router, "GET", &format!("{path}/state"), None).await;
        assert_eq!(state["values"]["count"], count);
    }
    let mut run = app.meta.run_list(&legacy).await.unwrap().pop().unwrap();
    let run_id = run.run_id.clone();
    run.run_id = run_id.to_uppercase();
    let path = format!("/threads/{legacy}/runs/{}", run.run_id);
    app.meta.run_put(run.clone()).await.unwrap();
    let (_, record) = answer(&router, "GET", &path).await;
    assert_eq!(record["run_id"], run.run_id);
    let (_, record) = answer(
        &router,
        "GET",
        &format!("/threads/{legacy}/runs/{run_id}"),
    )
    .await;
    assert_eq!(record["run_id"], run_id);
}
