//! A cancel is written in its request, as upstream's Postgres runtime (langgraph-api 0.18.3)
//! writes it before answering (run-behaviour trace of py-prod, B2): a pending run is
//! interrupted (deleted on rollback, or when temporary) and its thread back to idle when the
//! answer comes; a running run is marked for its executor and still `running`. `wait=1` answers
//! the run's result: `{}` for a run stopped before it started, the join's 404 error for one
//! deleted, the executor's `UserInterrupt` / `UserRollback`. `/runs/cancel` cancels what it
//! found, then answers 404 if a run it found was not cancelable. Each scenario runs on the
//! in-memory runtime and on Postgres (`LG_PG_URI`).

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use quantum_agent::channels::Channel;
use quantum_agent::prelude::*;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

fn copy(node: &'static str, to: &'static str, sleep_ms: u64) -> GraphFactory {
    Arc::new(move |ov: &CompileOverrides| {
        let mut sg = StateGraph::new([("inp", Channel::LastValue), (to, Channel::LastValue)]);
        sg.add_node(
            node,
            node_fn(move |s: NodeInput, _: NodeCtx| async move {
                if sleep_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
                }
                Ok(vec![(
                    to.to_string(),
                    CVal::json(s.get("inp").map(|v| v.value()).unwrap_or(Value::Null)),
                )])
            }),
        )?;
        sg.add_edge(START, node)?;
        sg.add_edge(node, END)?;
        sg.compile(CompileOpts {
            interrupt_before: ov.interrupt_before.clone().unwrap_or_default(),
            interrupt_after: ov.interrupt_after.clone().unwrap_or_default(),
            ..Default::default()
        })
    })
}

fn graphs() -> GraphRegistry {
    let mut g = GraphRegistry::new();
    g.register_factory("plain", copy("node", "seen", 0))
        .unwrap();
    g.register_factory("slow", copy("node", "seen", 4000))
        .unwrap();
    g
}

async fn call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> (u16, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(
            body.map(|b| Body::from(b.to_string()))
                .unwrap_or_else(Body::empty),
        )
        .unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let s = res.status().as_u16();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn thread(r: &Router) -> String {
    call(r, "POST", "/threads", Some(json!({}))).await.1["thread_id"]
        .as_str()
        .unwrap()
        .to_string()
}

async fn pending(r: &Router, tid: &str) -> String {
    let (s, b) = call(
        r,
        "POST",
        &format!("/threads/{tid}/runs"),
        Some(json!({"assistant_id": "plain", "input": {"inp": "p"}, "after_seconds": 3600})),
    )
    .await;
    assert_eq!(s, 200, "{b}");
    b["run_id"].as_str().unwrap().to_string()
}

async fn status_of(r: &Router, tid: &str, rid: &str) -> Value {
    let (s, b) = call(r, "GET", &format!("/threads/{tid}/runs/{rid}"), None).await;
    if s == 404 {
        Value::Null
    } else {
        b["status"].clone()
    }
}

async fn thread_status(r: &Router, tid: &str) -> Value {
    call(r, "GET", &format!("/threads/{tid}"), None).await.1["status"].clone()
}

async fn running(r: &Router, tid: &str) -> String {
    let rid = call(
        r,
        "POST",
        &format!("/threads/{tid}/runs"),
        Some(json!({"assistant_id": "slow", "input": {"inp": "s"}})),
    )
    .await
    .1["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    until(r, tid, &rid, |s| s == "running").await;
    rid
}

async fn until(r: &Router, tid: &str, rid: &str, done: impl Fn(&Value) -> bool) -> Value {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let s = status_of(r, tid, rid).await;
        if done(&s) {
            return s;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "run {rid} still {s}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

const NOT_CANCELABLE: &str = "No matching runs to cancel. Please verify the thread ID and run IDs are correct, and the runs haven't been deleted or completed.";

/// The runtime's wording of a cancel's 404s (upstream's Postgres runtime words them differently).
fn worded_no_runs(pg: bool) -> String {
    if pg {
        "no matching runs to cancel".into()
    } else {
        "No runs found to cancel.".into()
    }
}

fn worded_not_cancelable(pg: bool) -> String {
    if pg {
        "some runs were not found or not cancelable".into()
    } else {
        NOT_CANCELABLE.into()
    }
}

async fn scenarios(r: &Router, pg: bool) {
    // a pending run: interrupted, its thread idle, at the answer
    let t = thread(r).await;
    let p = pending(r, &t).await;
    assert_eq!(
        call(r, "POST", &format!("/threads/{t}/runs/{p}/cancel"), None)
            .await
            .0,
        202
    );
    assert_eq!(
        (status_of(r, &t, &p).await, thread_status(r, &t).await),
        (json!("interrupted"), json!("idle"))
    );
    let (_, got) = call(r, "GET", &format!("/threads/{t}/runs/{p}"), None).await;
    assert_eq!(
        got["cancel_reason"],
        json!("interrupt requested via POST /threads/{thread_id}/runs/{run_id}/cancel")
    );
    assert_eq!(
        call(r, "POST", &format!("/threads/{t}/runs/{p}/cancel"), None).await,
        (404, json!({"detail": worded_not_cancelable(pg)}))
    );

    // upstream's `has_next`: a thread interrupted before a node stays interrupted, one
    // interrupted after its last node is idle
    for (interrupt, cancel, after) in [
        ("interrupt_before", "/cancel", "interrupted"),
        ("interrupt_before", "/cancel?action=rollback", "interrupted"),
        ("interrupt_before", "", "interrupted"),
        ("interrupt_after", "/cancel", "idle"),
    ] {
        let t = thread(r).await;
        let mut run = json!({"assistant_id": "plain", "input": {"inp": "i"}});
        run[interrupt] = json!(["node"]);
        assert_eq!(
            call(r, "POST", &format!("/threads/{t}/runs/wait"), Some(run))
                .await
                .0,
            200
        );
        let p = pending(r, &t).await;
        let (s, _) = if cancel.is_empty() {
            call(
                r,
                "POST",
                "/runs/cancel",
                Some(json!({"thread_id": t, "run_ids": [p]})),
            )
            .await
        } else {
            call(r, "POST", &format!("/threads/{t}/runs/{p}{cancel}"), None).await
        };
        assert!(s == 202 || s == 204, "{interrupt} {cancel:?}: {s}");
        assert_eq!(
            thread_status(r, &t).await,
            json!(after),
            "{interrupt} {cancel:?}"
        );
    }

    // rollback: the pending run is gone at the answer
    let t = thread(r).await;
    let p = pending(r, &t).await;
    assert_eq!(
        call(
            r,
            "POST",
            &format!("/threads/{t}/runs/{p}/cancel?action=rollback"),
            None
        )
        .await
        .0,
        202
    );
    assert_eq!(
        (status_of(r, &t, &p).await, thread_status(r, &t).await),
        (Value::Null, json!("idle"))
    );

    // an action other than rollback interrupts
    let t = thread(r).await;
    let p = pending(r, &t).await;
    assert_eq!(
        call(
            r,
            "POST",
            &format!("/threads/{t}/runs/{p}/cancel?action=bogus"),
            None
        )
        .await
        .0,
        202
    );
    let (_, got) = call(r, "GET", &format!("/threads/{t}/runs/{p}"), None).await;
    assert_eq!(
        (&got["status"], &got["cancel_reason"]),
        (
            &json!("interrupted"),
            &json!("interrupt requested via POST /threads/{thread_id}/runs/{run_id}/cancel")
        )
    );

    // a stateless (temporary) pending run is deleted
    let (_, c) = call(
        r,
        "POST",
        "/runs",
        Some(json!({"assistant_id": "plain", "input": {"inp": "p"}, "after_seconds": 3600})),
    )
    .await;
    let (st, sp) = (
        c["thread_id"].as_str().unwrap().to_string(),
        c["run_id"].as_str().unwrap().to_string(),
    );
    assert_eq!(
        call(r, "POST", &format!("/threads/{st}/runs/{sp}/cancel"), None)
            .await
            .0,
        202
    );
    assert_eq!(
        (status_of(r, &st, &sp).await, thread_status(r, &st).await),
        (Value::Null, json!("idle"))
    );

    // wait=1 on a pending run: no event, no fallback; deleted, the join's error
    let t = thread(r).await;
    let p = pending(r, &t).await;
    assert_eq!(
        call(
            r,
            "POST",
            &format!("/threads/{t}/runs/{p}/cancel?wait=1"),
            None
        )
        .await,
        (200, json!({}))
    );
    let p = pending(r, &t).await;
    let msg = format!(
        "404: Run with ID '{p}' not found. Please verify the ID is correct and the run hasn't been deleted or expired."
    );
    assert_eq!(
        call(
            r,
            "POST",
            &format!("/threads/{t}/runs/{p}/cancel?wait=1&action=rollback"),
            None
        )
        .await,
        (
            200,
            json!({"__error__": {"error": "HTTPException", "message": msg}})
        )
    );

    // a queued run behind a running one: its thread stays busy
    let t = thread(r).await;
    let run1 = running(r, &t).await;
    let q = call(r, "POST", &format!("/threads/{t}/runs"), Some(json!({"assistant_id": "plain", "input": {"inp": "q"}, "multitask_strategy": "enqueue"}))).await.1["run_id"].as_str().unwrap().to_string();
    assert_eq!(
        call(r, "POST", &format!("/threads/{t}/runs/{q}/cancel"), None)
            .await
            .0,
        202
    );
    assert_eq!(
        (
            status_of(r, &t, &q).await,
            thread_status(r, &t).await,
            status_of(r, &t, &run1).await
        ),
        (json!("interrupted"), json!("busy"), json!("running"))
    );

    // a running run is marked, still running at the answer; its executor records the end
    assert_eq!(
        call(r, "POST", &format!("/threads/{t}/runs/{run1}/cancel"), None)
            .await
            .0,
        202
    );
    assert_eq!(
        until(r, &t, &run1, |s| s != "running").await,
        json!("interrupted")
    );

    // wait=1 on a running run: the executor's error
    let t = thread(r).await;
    let run2 = running(r, &t).await;
    let interrupt = json!({"__error__": {"error": "UserInterrupt", "message": "interrupt requested via POST /threads/{thread_id}/runs/{run_id}/cancel"}});
    assert_eq!(
        call(
            r,
            "POST",
            &format!("/threads/{t}/runs/{run2}/cancel?wait=1"),
            None
        )
        .await,
        (200, interrupt)
    );
    let run3 = running(r, &t).await;
    let rollback = json!({"__error__": {"error": "UserRollback", "message": "rollback requested via POST /threads/{thread_id}/runs/{run_id}/cancel"}});
    assert_eq!(
        call(
            r,
            "POST",
            &format!("/threads/{t}/runs/{run3}/cancel?wait=1&action=rollback"),
            None
        )
        .await,
        (200, rollback)
    );
    assert_eq!(status_of(r, &t, &run3).await, Value::Null);

    // /runs/cancel: what it found is cancelled, then 404 for a run that was not cancelable
    let t = thread(r).await;
    call(
        r,
        "POST",
        &format!("/threads/{t}/runs/wait"),
        Some(json!({"assistant_id": "plain", "input": {"inp": "d"}})),
    )
    .await;
    let done = call(r, "GET", &format!("/threads/{t}/runs"), None).await.1[0]["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    let p = pending(r, &t).await;
    assert_eq!(
        call(
            r,
            "POST",
            "/runs/cancel",
            Some(json!({"thread_id": t, "run_ids": [done, p]}))
        )
        .await,
        (404, json!({"detail": worded_not_cancelable(pg)}))
    );
    assert_eq!(
        (status_of(r, &t, &p).await, thread_status(r, &t).await),
        (json!("interrupted"), json!("idle"))
    );
    let missing = "00000000-0000-4000-8000-0000000000ee";
    let p = pending(r, &t).await;
    assert_eq!(
        call(
            r,
            "POST",
            "/runs/cancel",
            Some(json!({"thread_id": t, "run_ids": [missing, p]}))
        )
        .await
        .0,
        204
    );
    assert_eq!(status_of(r, &t, &p).await, json!("interrupted"));
    assert_eq!(
        call(
            r,
            "POST",
            "/runs/cancel",
            Some(json!({"thread_id": t, "run_ids": [missing]}))
        )
        .await,
        (404, json!({"detail": worded_no_runs(pg)}))
    );
    assert_eq!(
        call(
            r,
            "POST",
            "/runs/cancel",
            Some(json!({"status": "running"}))
        )
        .await,
        (404, json!({"detail": worded_no_runs(pg)}))
    );
    let p = pending(r, &t).await;
    assert_eq!(
        call(
            r,
            "POST",
            "/runs/cancel?action=rollback",
            Some(json!({"status": "pending"}))
        )
        .await
        .0,
        204
    );
    assert_eq!(status_of(r, &t, &p).await, Value::Null);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_is_written_in_its_request_in_memory() {
    scenarios(
        &quantum_agent_api::app(ServerConfig::in_memory(graphs())).await,
        false,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_is_written_in_its_request_on_postgres() {
    let Ok(admin_uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let name = format!("lgs_cancel_{}", uuid::Uuid::new_v4().simple());
    let (c, conn) = tokio_postgres::connect(&admin_uri, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    c.batch_execute(&format!("CREATE DATABASE {name}"))
        .await
        .unwrap();
    let mut u = url::Url::parse(&admin_uri).unwrap();
    u.set_path(&name);
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    scenarios(
        &quantum_agent_api::app(
            ServerConfig::postgres(graphs(), u.as_str(), 8)
                .await
                .unwrap(),
        )
        .await,
        true,
    )
    .await;
}
