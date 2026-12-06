//! Router-level tests (no network): runs, state, SSE framing, multitask reject.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

#[path = "../src/testing.rs"]
mod testing;

fn chain() -> GraphFactory {
    testing::counter(&["n0", "n1"], 0)
}

async fn router() -> Router {
    let mut graphs = GraphRegistry::new();
    graphs.register_factory("chain", chain()).unwrap();
    // a compiled graph registered through the plain Rust API
    graphs.register("compiled", Arc::new(chain()(&CompileOverrides::default()).unwrap()));
    quantum_agent_api::app(ServerConfig::in_memory(graphs)).await
}

async fn call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Vec<u8>) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let status = res.status();
    (status, res.into_body().collect().await.unwrap().to_bytes().to_vec())
}

async fn json_call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let (s, b) = call(r, method, uri, body).await;
    (s, if b.is_empty() { Value::Null } else { serde_json::from_slice(&b).unwrap() })
}

#[tokio::test]
async fn default_assistants_have_uuid5_ids() {
    let r = router().await;
    let (s, v) = json_call(&r, "POST", "/assistants/search", Some(json!({"graph_id": "chain"}))).await;
    assert_eq!(s, StatusCode::OK);
    // uuid5(6ba7b821-9dad-11d1-80b4-00c04fd430c8, "chain"), as the reference server
    assert_eq!(v[0]["assistant_id"], "608f7b9c-04e5-5cf2-a3f7-ba75a3719808");
    assert_eq!(v[0]["metadata"], json!({"created_by": "system"}));
}

#[tokio::test]
async fn wait_then_state_and_history() {
    let r = router().await;
    let (_, t) = json_call(&r, "POST", "/threads", Some(json!({"metadata": {"k": 1}}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    for graph in ["chain", "compiled"] {
        let (s, out) = json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": graph, "input": {"count": 0}}))).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(out, json!({"count": 2}));
    }
    let (_, st) = json_call(&r, "GET", &format!("/threads/{tid}/state"), None).await;
    assert_eq!(st["values"], json!({"count": 2}));
    assert_eq!(st["metadata"]["source"], "loop");
    assert_eq!(st["metadata"]["graph_id"], "compiled");
    let (_, h) = json_call(&r, "POST", &format!("/threads/{tid}/history"), Some(json!({"limit": 3}))).await;
    assert_eq!(h.as_array().unwrap().len(), 3);
    let (_, th) = json_call(&r, "GET", &format!("/threads/{tid}"), None).await;
    assert_eq!(th["status"], "idle");
    assert_eq!(th["metadata"]["k"], 1);
}

#[tokio::test]
async fn stream_is_sse_with_metadata_first() {
    let r = router().await;
    let (s, body) = call(&r, "POST", "/runs/stream", Some(json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["updates"]}))).await;
    assert_eq!(s, StatusCode::OK);
    let text = String::from_utf8(body).unwrap();
    let events: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
    assert_eq!(events, ["metadata", "updates", "updates"]);
    assert!(text.contains("data: {\"n0\":{\"count\":1}}\r\n\r\n"));
}

#[tokio::test]
async fn unknown_assistant_and_thread() {
    let r = router().await;
    let (s, _) = json_call(&r, "POST", "/runs/wait", Some(json!({"assistant_id": "nope"}))).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    let (s, v) = json_call(&r, "GET", "/threads/00000000-0000-4000-8000-000000000000", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(v["detail"], "Thread with ID 00000000-0000-4000-8000-000000000000 not found");
}

/// Assistant ids as upstream (langgraph-api 0.18.3 `get_assistant_id`, `validate_uuid`; observed
/// on its production image 2026-11-27): runs and `/assistants/{id}/graph` take a graph id for its
/// default assistant; the other assistant routes and `POST /assistants` take UUIDs only (422).
#[tokio::test]
async fn assistant_ids_as_upstream() {
    let r = router().await;
    let uuid = "608f7b9c-04e5-5cf2-a3f7-ba75a3719808";
    let invalid = json!("Invalid assistant ID: must be a UUID");
    for path in ["", "/schemas", "/subgraphs"] {
        let (s, v) = json_call(&r, "GET", &format!("/assistants/chain{path}"), None).await;
        assert_eq!((s, &v["detail"]), (StatusCode::UNPROCESSABLE_ENTITY, &invalid), "GET /assistants/chain{path}");
        let (s, _) = json_call(&r, "GET", &format!("/assistants/{uuid}{path}"), None).await;
        assert_eq!(s, StatusCode::OK, "GET /assistants/{{uuid}}{path}");
    }
    let (s, _) = json_call(&r, "GET", "/assistants/chain/graph", None).await;
    assert_eq!(s, StatusCode::OK);
    let (s, v) = json_call(&r, "GET", "/assistants/nope/graph", None).await;
    assert_eq!((s, &v["detail"]), (StatusCode::UNPROCESSABLE_ENTITY, &invalid));
    for (method, path, body) in [("PATCH", "/assistants/chain", json!({"metadata": {"x": 1}})), ("POST", "/assistants/chain/versions", json!({}))] {
        let (s, v) = json_call(&r, method, path, Some(body)).await;
        assert_eq!((s, &v["detail"]), (StatusCode::UNPROCESSABLE_ENTITY, &invalid), "{method} {path}");
    }
    let (s, v) = json_call(&r, "POST", "/assistants", Some(json!({"graph_id": "chain", "assistant_id": "foo"}))).await;
    assert_eq!((s, &v["detail"]), (StatusCode::UNPROCESSABLE_ENTITY, &invalid));
    let (s, v) = json_call(&r, "POST", "/runs/wait", Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    assert_eq!((s, v["count"].as_i64()), (StatusCode::OK, Some(2)));
}

async fn app_and_router() -> (quantum_agent_api::App, Router) {
    let mut graphs = GraphRegistry::new();
    graphs.register_factory("chain", chain()).unwrap();
    let app = quantum_agent_api::AppState::new(ServerConfig::in_memory(graphs)).await;
    let r = quantum_agent_api::api::router(app.clone(), None);
    (app, r)
}

#[tokio::test]
async fn thread_ttl_sweep_deletes_expired_threads() {
    let (app, r) = app_and_router().await;
    // 0.0005 minutes = 30 ms
    let (_, t) = json_call(&r, "POST", "/threads", Some(json!({"ttl": {"strategy": "delete", "ttl": 0.0005}}))).await;
    let (_, keep) = json_call(&r, "POST", "/threads", Some(json!({"ttl": {"ttl": 60}}))).await;
    let (_, plain) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    assert_eq!(quantum_agent_api::sweep_expired_threads(&app).await.unwrap(), 1);
    let (s, _) = json_call(&r, "GET", &format!("/threads/{}", t["thread_id"].as_str().unwrap()), None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    for other in [&keep, &plain] {
        let (s, _) = json_call(&r, "GET", &format!("/threads/{}", other["thread_id"].as_str().unwrap()), None).await;
        assert_eq!(s, StatusCode::OK);
    }
    let (s, v) = json_call(&r, "POST", "/threads", Some(json!({"ttl": {"strategy": "nope", "ttl": 1}}))).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
}

#[tokio::test]
async fn cron_tick_fires_a_run_on_its_thread() {
    let (app, r) = app_and_router().await;
    let (_, t) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    let body = json!({"assistant_id": "chain", "schedule": "* * * * * *", "input": {"count": 0}});
    let (s, cron) = json_call(&r, "POST", &format!("/threads/{tid}/runs/crons"), Some(body)).await;
    assert_eq!(s, StatusCode::OK, "{cron}");
    tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
    quantum_agent_api::crons::tick(&app).await.unwrap();
    let (_, runs) = json_call(&r, "GET", &format!("/threads/{tid}/runs"), None).await;
    let runs = runs.as_array().unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0]["kwargs"]["config"]["configurable"]["cron_id"], cron["cron_id"]);
    let (_, out) = json_call(&r, "GET", &format!("/threads/{tid}/runs/{}/join", runs[0]["run_id"].as_str().unwrap()), None).await;
    assert_eq!(out, json!({"count": 2}));
    // the next fire moved past now
    let (_, again) = json_call(&r, "GET", &format!("/runs/crons/{}", cron["cron_id"].as_str().unwrap()), None).await;
    assert_ne!(again["next_run_date"], cron["next_run_date"]);
}

#[tokio::test]
async fn copied_thread_records_its_own_id_in_checkpoint_metadata() {
    let r = router().await;
    let (_, t) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let (_, c) = json_call(&r, "POST", &format!("/threads/{tid}/copy"), None).await;
    let cid = c["thread_id"].as_str().unwrap();
    let (_, h) = json_call(&r, "POST", &format!("/threads/{cid}/history"), Some(json!({"limit": 10}))).await;
    let h = h.as_array().unwrap();
    assert_eq!(h.len(), 4);
    assert!(h.iter().all(|s| s["metadata"]["thread_id"] == json!(cid)));
    assert_eq!(h[0]["values"], json!({"count": 2}));
}

#[tokio::test]
async fn a_cancel_wins_over_a_slot_freed_at_once() {
    const RACE_TRIES: usize = 20;
    for _ in 0..RACE_TRIES {
        let (app, r) = app_and_router().await;
        let held = app.worker_slots.clone().acquire_many_owned(app.workers_max as u32).await.unwrap();
        let (_, t) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
        let tid = t["thread_id"].as_str().unwrap().to_string();
        let (_, run) = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
        let rid = run["run_id"].as_str().unwrap().to_string();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let (s, _) = json_call(&r, "POST", &format!("/threads/{tid}/runs/{rid}/cancel"), None).await;
        assert_eq!(s, StatusCode::ACCEPTED);
        drop(held);
        let (_, out) = json_call(&r, "GET", &format!("/threads/{tid}/runs/{rid}/join"), None).await;
        let (_, run) = json_call(&r, "GET", &format!("/threads/{tid}/runs/{rid}"), None).await;
        assert_eq!(run["status"], "interrupted", "{out}");
    }
}

fn slow(ms: u64) -> GraphFactory {
    testing::counter(&["n0"], ms)
}

struct Hooked {
    url: String,
    received: Arc<std::sync::Mutex<Vec<Value>>>,
    app: quantum_agent_api::App,
    r: Router,
}

async fn with_webhooks() -> Hooked {
    let received: Arc<std::sync::Mutex<Vec<Value>>> = Default::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let sink = received.clone();
    let recv = Router::new().route(
        "/hook",
        axum::routing::post(move |axum::Json(v): axum::Json<Value>| {
            let sink = sink.clone();
            async move {
                sink.lock().unwrap().push(v);
                StatusCode::OK
            }
        }),
    );
    tokio::spawn(async move { axum::serve(listener, recv).await.unwrap() });
    let mut graphs = GraphRegistry::new();
    graphs.register_factory("chain", chain()).unwrap();
    graphs.register_factory("slow", slow(3000)).unwrap();
    let mut cfg = ServerConfig::in_memory(graphs);
    cfg.settings.webhooks.allow_loopback = true;
    let app = quantum_agent_api::AppState::new(cfg).await;
    Hooked { url: format!("http://{addr}/hook"), received, r: quantum_agent_api::api::router(app.clone(), None), app }
}

async fn running_run(r: &Router, assistant: &str, hook: &str) -> (String, String) {
    let (_, t) = json_call(r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    let (s, run) = json_call(r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": assistant, "input": {"count": 0}, "webhook": hook}))).await;
    assert_eq!(s, StatusCode::OK, "{run}");
    let rid = run["run_id"].as_str().unwrap().to_string();
    let mut status = Value::Null;
    for _ in 0..100 {
        status = json_call(r, "GET", &format!("/threads/{tid}/runs/{rid}"), None).await.1["status"].clone();
        if status == "running" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(status, "running");
    (tid, rid)
}

async fn webhook_of(h: &Hooked, rid: &str) -> Value {
    for _ in 0..250 {
        if let Some(got) = h.received.lock().unwrap().iter().find(|got| got["run_id"] == json!(rid)) {
            return got.clone();
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("no webhook for run {rid}")
}

/// Upstream's worker calls the webhook of every run it finishes, a rolled-back one included:
/// status `rollback`, no values, and the `UserRollback` with the cancel's reason.
#[tokio::test]
async fn a_rolled_back_run_calls_its_webhook() {
    let h = with_webhooks().await;
    let (r, hook) = (&h.r, &h.url);
    let (tid, rid) = running_run(r, "slow", hook).await;
    let (s, _) = json_call(r, "POST", &format!("/threads/{tid}/runs/{rid}/cancel?action=rollback"), None).await;
    assert_eq!(s, StatusCode::ACCEPTED);
    let got = webhook_of(&h, &rid).await;
    assert_eq!(got["status"], "rollback");
    assert_eq!(got["values"], Value::Null);
    assert_eq!(got["error"], json!({"error": "UserRollback", "message": "rollback requested via POST /threads/{thread_id}/runs/{run_id}/cancel"}));
    assert_eq!(json_call(r, "GET", &format!("/threads/{tid}/runs/{rid}"), None).await.0, StatusCode::NOT_FOUND);

    let (tid, first) = running_run(r, "slow", hook).await;
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "multitask_strategy": "rollback"});
    let (s, next) = json_call(r, "POST", &format!("/threads/{tid}/runs"), Some(body)).await;
    assert_eq!(s, StatusCode::OK, "{next}");
    let got = webhook_of(&h, &first).await;
    assert_eq!(got["status"], "rollback");
    let reason = format!("superseded by run {} (multitask_strategy=rollback)", next["run_id"].as_str().unwrap());
    assert_eq!(got["error"], json!({"error": "UserRollback", "message": reason}));
}

#[tokio::test]
async fn an_interrupted_run_webhook_carries_the_user_interrupt() {
    let h = with_webhooks().await;
    let (r, hook) = (&h.r, &h.url);
    let (tid, rid) = running_run(r, "slow", hook).await;
    let (s, _) = json_call(r, "POST", &format!("/threads/{tid}/runs/{rid}/cancel"), None).await;
    assert_eq!(s, StatusCode::ACCEPTED);
    let got = webhook_of(&h, &rid).await;
    assert_eq!(got["status"], "interrupted");
    assert_eq!(got["error"], json!({"error": "UserInterrupt", "message": "interrupt requested via POST /threads/{thread_id}/runs/{run_id}/cancel"}));

    let (tid, rid) = running_run(r, "slow", hook).await;
    let (s, _) = json_call(r, "POST", "/runs/cancel?action=interrupt", Some(json!({"thread_id": tid, "run_ids": [rid]}))).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    let got = webhook_of(&h, &rid).await;
    assert_eq!(got["error"], json!({"error": "UserInterrupt", "message": "interrupt requested via POST /runs/cancel"}));

    let (_, a) = json_call(r, "POST", "/assistants", Some(json!({"graph_id": "slow"}))).await;
    let aid = a["assistant_id"].as_str().unwrap().to_string();
    let (_, rid) = running_run(r, &aid, hook).await;
    let (s, _) = json_call(r, "DELETE", &format!("/assistants/{aid}"), None).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    let got = webhook_of(&h, &rid).await;
    assert_eq!(got["error"], json!({"error": "UserInterrupt", "message": format!("assistant {aid} was deleted")}));
}

/// Deleting a running run stops it here; upstream lets it finish (`success` webhook) and leaves
/// its thread `busy` in the reference production server.
#[tokio::test]
async fn a_run_deleted_while_running_still_calls_its_webhook() {
    let h = with_webhooks().await;
    let (r, hook) = (&h.r, &h.url);
    let (tid, rid) = running_run(r, "slow", hook).await;
    let (s, _) = json_call(r, "DELETE", &format!("/threads/{tid}/runs/{rid}"), None).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    let got = webhook_of(&h, &rid).await;
    assert_eq!((&got["status"], &got["error"]), (&json!("interrupted"), &json!({"error": "UserInterrupt", "message": "run deleted"})));
}

async fn run_behind_busy_slots(h: &Hooked) -> (tokio::sync::OwnedSemaphorePermit, String, String) {
    let held = h.app.worker_slots.clone().acquire_many_owned(h.app.workers_max as u32).await.unwrap();
    let (_, t) = json_call(&h.r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    let (s, run) = json_call(&h.r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}, "webhook": h.url}))).await;
    assert_eq!(s, StatusCode::OK, "{run}");
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    (held, tid, run["run_id"].as_str().unwrap().to_string())
}

/// A run waits for a worker slot `pending`, as upstream's queue claims a run only for a free
/// worker: cancelled there it ends as a run that never started, `interrupted` with its thread
/// idle and no webhook in the reference production server.
#[tokio::test]
async fn a_run_waiting_for_a_worker_slot_is_pending() {
    let h = with_webhooks().await;
    let (held, tid, rid) = run_behind_busy_slots(&h).await;
    assert_eq!(json_call(&h.r, "GET", &format!("/threads/{tid}/runs/{rid}"), None).await.1["status"], "pending");
    let (s, _) = json_call(&h.r, "POST", &format!("/threads/{tid}/runs/{rid}/cancel"), None).await;
    assert_eq!(s, StatusCode::ACCEPTED);
    drop(held);
    let (_, out) = json_call(&h.r, "GET", &format!("/threads/{tid}/runs/{rid}/join"), None).await;
    assert_eq!(json_call(&h.r, "GET", &format!("/threads/{tid}/runs/{rid}"), None).await.1["status"], "interrupted", "{out}");
    assert_eq!(json_call(&h.r, "GET", &format!("/threads/{tid}"), None).await.1["status"], "idle");
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    assert!(!h.received.lock().unwrap().iter().any(|got| got["run_id"] == json!(rid)), "a run that never started called its webhook");
}

/// A server stopping while a run waits for a worker slot leaves it `pending`, to start as its
/// first attempt in the next process, not `running` as a run cut off mid-attempt.
#[tokio::test]
async fn a_stopping_server_leaves_a_run_waiting_for_a_slot_pending() {
    let h = with_webhooks().await;
    let (_held, tid, rid) = run_behind_busy_slots(&h).await;
    h.app.stop.send_replace(true);
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let run = quantum_agent_api::MetaStore::run_get(&*h.app.meta, &rid).await.unwrap().unwrap();
    assert_eq!((run.status.as_str(), run.attempt), ("pending", 1), "thread {tid}");
}

/// A run cancelled before it started frees its thread for the other instances at once: a run
/// queued behind it on another instance waits for the thread's `lgs_run_done` notice (else for a
/// 1 s poll), as after a run that finished.
#[tokio::test]
async fn a_run_cancelled_before_it_started_wakes_the_instances_waiting_for_its_thread() {
    let Ok(admin) = std::env::var("LG_PG_URI") else { return eprintln!("LG_PG_URI not set: skipped") };
    let name = format!("lgs_api_{}", uuid::Uuid::new_v4().simple());
    let (c, conn) = tokio_postgres::connect(&admin, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    c.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    let mut graphs = GraphRegistry::new();
    graphs.register_factory("chain", chain()).unwrap();
    let cfg = ServerConfig::postgres(graphs, &format!("{}/{name}", admin.rsplit_once('/').unwrap().0), 8).await.unwrap();
    let app = quantum_agent_api::AppState::new(cfg).await;
    let r = quantum_agent_api::api::router(app.clone(), None);
    let mut notices = app.cluster.as_ref().unwrap().subscribe();
    let held = app.worker_slots.clone().acquire_many_owned(app.workers_max as u32).await.unwrap();
    let (_, t) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    let (_, run) = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let rid = run["run_id"].as_str().unwrap().to_string();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let (s, _) = json_call(&r, "POST", &format!("/threads/{tid}/runs/{rid}/cancel"), None).await;
    assert_eq!(s, StatusCode::ACCEPTED);
    let woke = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let Ok(n) = notices.recv().await
                && n.channel == "lgs_run_done"
                && n.payload["thread_id"] == json!(tid)
            {
                return;
            }
        }
    })
    .await;
    assert!(woke.is_ok(), "no lgs_run_done for the thread of a run cancelled before it started");
    drop(held);
}
