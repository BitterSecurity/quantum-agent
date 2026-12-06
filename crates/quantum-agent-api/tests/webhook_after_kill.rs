//! A run's webhook is called even when the instance that finished the run dies before calling
//! it (prod soak gate-2aa2730: api3 was SIGKILLed in the second one of its runs ended — the run
//! was recorded `success`, its webhook was never called by any instance).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent::channels::Channel;
use quantum_agent::prelude::*;
use quantum_agent_api::{GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tokio::sync::Notify;
use tower::ServiceExt;

fn graphs() -> GraphRegistry {
    let mut chain = StateGraph::new([("count", Channel::LastValue), ("task_id", Channel::LastValue), ("zeta", Channel::LastValue)]);
    let inc = || node_fn(|s: NodeInput, _: NodeCtx| std::future::ready(Ok(vec![("count".to_string(), CVal::json(json!(s.get("count").and_then(|v| v.value().as_i64()).unwrap_or(0) + 1)))])));
    chain.add_node("n0", inc()).unwrap();
    chain.add_node("n1", inc()).unwrap();
    chain.add_edge(START, "n0").unwrap();
    chain.add_edge("n0", "n1").unwrap();
    let mut g = GraphRegistry::new();
    g.register("chain", Arc::new(chain.compile(CompileOpts::default()).unwrap()));
    g
}

async fn call(r: &Router, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder().method(method).uri(uri).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let s = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn instance(uri: &str, encrypted: bool) -> (quantum_agent_api::App, Router) {
    let mut cfg = ServerConfig::postgres(graphs(), uri, 4).await.unwrap();
    if encrypted {
        // keys and values as they are: what is stored and sent back must keep the body's order
        cfg = cfg.with_encryption(quantum_agent_api::Encryption::new().encrypt_json(|_, m| Ok(m)).decrypt_json(|_, m| Ok(m)));
    }
    cfg.settings.webhooks.allow_loopback = true;
    let app = quantum_agent_api::AppState::new(cfg).await;
    quantum_agent_api::start_background(&app).await;
    (app.clone(), quantum_agent_api::api::router(app, None))
}

fn receiver(rt: &tokio::runtime::Runtime, calls: Arc<Mutex<Vec<Value>>>, first: Arc<Notify>) -> String {
    let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    let recv = Router::new().route(
        "/hook",
        axum::routing::post(move |axum::Json(v): axum::Json<Value>| {
            let (calls, first) = (calls.clone(), first.clone());
            async move {
                let n = {
                    let mut c = calls.lock().unwrap();
                    c.push(v);
                    c.len()
                };
                if n == 1 {
                    first.notify_one();
                    std::future::pending::<()>().await;
                }
                StatusCode::OK
            }
        }),
    );
    rt.spawn(async move { axum::serve(listener, recv).await.unwrap() });
    format!("http://{addr}/hook")
}

#[test]
fn another_instance_calls_the_webhook_of_a_run_whose_instance_died_before_calling_it() {
    kill_then_take_over(false);
}

/// Encryption at rest moves never-encrypted keys (`task_id`) last; the call sent from the stored
/// copy is still the one built.
#[test]
fn the_call_taken_over_from_an_encrypted_store_is_the_one_built() {
    kill_then_take_over(true);
}

fn kill_then_take_over(encrypted: bool) {
    let Ok(admin) = std::env::var("LG_PG_URI") else { return eprintln!("LG_PG_URI not set: skipped") };
    // (this test binary only) the Postgres channel between the instances, and leases short
    // enough that a dead instance's work is taken over within the test
    unsafe {
        std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true");
        std::env::set_var("QUANTUM_AGENT_RUN_LEASE_SECS", "1");
    }
    let rt = tokio::runtime::Runtime::new().unwrap();
    let name = format!("lgs_hookkill_{}", uuid::Uuid::new_v4().simple());
    rt.block_on(async {
        let (c, conn) = tokio_postgres::connect(&admin, tokio_postgres::NoTls).await.unwrap();
        tokio::spawn(conn);
        c.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
    });
    let uri = format!("{}/{name}", admin.rsplit_once('/').unwrap().0);
    let calls: Arc<Mutex<Vec<Value>>> = Default::default();
    let first = Arc::new(Notify::new());
    let hook = receiver(&rt, calls.clone(), first.clone());

    let run_id = std::thread::spawn({
        let (uri, hook, first) = (uri.clone(), hook.clone(), first.clone());
        move || {
            let rt_a = tokio::runtime::Runtime::new().unwrap();
            let run_id = rt_a.block_on(async {
                let (_app, r) = instance(&uri, encrypted).await;
                let (_, t) = call(&r, "POST", "/threads", json!({})).await;
                let tid = t["thread_id"].as_str().unwrap().to_string();
                let (s, out) = call(&r, "POST", &format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "chain", "input": {"count": 0, "task_id": "t1", "zeta": "z"}, "webhook": hook})).await;
                assert_eq!((s, out), (StatusCode::OK, json!({"count": 2, "task_id": "t1", "zeta": "z"})));
                tokio::time::timeout(Duration::from_secs(10), first.notified()).await.expect("instance A called the webhook");
                let (_, runs) = call(&r, "GET", &format!("/threads/{tid}/runs"), json!({})).await;
                assert_eq!(runs[0]["status"], "success");
                runs[0]["run_id"].as_str().unwrap().to_string()
            });
            // the kill: every task of A is dropped where it stands, its connections closed
            rt_a.shutdown_background();
            run_id
        }
    })
    .join()
    .unwrap();

    rt.block_on(async {
        let (_b, _) = instance(&uri, encrypted).await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        loop {
            if calls.lock().unwrap().len() >= 2 {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "no instance called the webhook of run {run_id} after the instance that finished it died");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    });
    let got = calls.lock().unwrap().clone();
    // as text: the same fields in the same order, at every level
    let strip = |v: &Value| {
        let mut v = v.clone();
        v.as_object_mut().unwrap().shift_remove("webhook_sent_at");
        serde_json::to_string(&v).unwrap()
    };
    assert_eq!(got[1]["run_id"], json!(run_id));
    assert_eq!(strip(&got[1]), strip(&got[0]), "the call is the one A was making");
    assert_eq!(got[1]["status"], "success");
}
