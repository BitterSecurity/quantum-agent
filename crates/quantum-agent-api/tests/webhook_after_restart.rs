//! A single server process (no cluster) killed while making a run's relative webhook call makes
//! that call once it is started again: the stored call is taken up at startup and reaches the new
//! process's own router.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tokio::sync::Notify;
use tower::ServiceExt;

#[path = "../src/testing.rs"]
mod testing;

fn graphs() -> GraphRegistry {
    let mut g = GraphRegistry::new();
    g.register_factory("chain", testing::counter(&["n0"], 0)).unwrap();
    g
}

async fn call(r: &Router, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder().method(method).uri(uri).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let s = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

/// `/hook`: never answered with `hang` (the first process dies with the call in flight), else
/// recorded and answered 200.
fn hook_route(calls: Arc<Mutex<Vec<Value>>>, hang: Option<Arc<Notify>>) -> Router {
    Router::new().route(
        "/hook",
        axum::routing::post(move |axum::Json(v): axum::Json<Value>| {
            let (calls, hang) = (calls.clone(), hang.clone());
            async move {
                if let Some(reached) = hang {
                    reached.notify_one();
                    std::future::pending::<()>().await;
                }
                calls.lock().unwrap().push(v);
                StatusCode::OK
            }
        }),
    )
}

#[test]
fn a_restarted_single_process_makes_the_relative_webhook_call_it_died_making() {
    let Ok(admin) = std::env::var("LG_PG_URI") else { return eprintln!("LG_PG_URI not set: skipped") };
    // (this test binary only) one process, no cross-instance channel
    unsafe { std::env::set_var("QUANTUM_AGENT_CLUSTER", "false") };
    let rt = tokio::runtime::Runtime::new().unwrap();
    let name = format!("lgs_hookrestart_{}", uuid::Uuid::new_v4().simple());
    rt.block_on(async {
        let (c, conn) = tokio_postgres::connect(&admin, tokio_postgres::NoTls).await.unwrap();
        tokio::spawn(conn);
        c.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
    });
    let uri = format!("{}/{name}", admin.rsplit_once('/').unwrap().0);
    let config = |routes: Router| {
        let uri = uri.clone();
        async move {
            let mut cfg = ServerConfig::postgres(graphs(), &uri, 4).await.unwrap().with_routes(routes);
            cfg.settings.webhooks.allow_loopback = true;
            cfg
        }
    };

    let reached = Arc::new(Notify::new());
    let run_id = std::thread::spawn({
        let (reached, cfg) = (reached.clone(), rt.block_on(config(hook_route(Default::default(), Some(reached.clone())))));
        move || {
            let rt_a = tokio::runtime::Runtime::new().unwrap();
            let run_id = rt_a.block_on(async {
                let (app, routes) = quantum_agent_api::AppState::build(cfg).await;
                let r = quantum_agent_api::api::router(app.clone(), routes);
                quantum_agent_api::loopback::install(&app, r.clone());
                quantum_agent_api::start_background(&app).await;
                let (_, t) = call(&r, "POST", "/threads", json!({})).await;
                let tid = t["thread_id"].as_str().unwrap().to_string();
                let (s, _) = call(&r, "POST", &format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "chain", "input": {"count": 0}, "webhook": "/hook"})).await;
                assert_eq!(s, StatusCode::OK);
                tokio::time::timeout(Duration::from_secs(10), reached.notified()).await.expect("the first process called its webhook");
                let (_, runs) = call(&r, "GET", &format!("/threads/{tid}/runs"), json!({})).await;
                runs[0]["run_id"].as_str().unwrap().to_string()
            });
            rt_a.shutdown_background();
            run_id
        }
    })
    .join()
    .unwrap();

    let calls: Arc<Mutex<Vec<Value>>> = Default::default();
    let cfg = rt.block_on(config(hook_route(calls.clone(), None)));
    rt.block_on(async {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            quantum_agent_api::serve_with_shutdown(cfg, &format!("127.0.0.1:{port}"), async move {
                let _ = stopped.await;
            })
            .await
        });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        while !calls.lock().unwrap().iter().any(|c| c["run_id"] == json!(run_id)) {
            assert!(tokio::time::Instant::now() < deadline, "the restarted process never made the webhook call of run {run_id}");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        stop.send(()).unwrap();
        server.await.unwrap().unwrap();
    });
}
