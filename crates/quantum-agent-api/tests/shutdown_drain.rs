use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::http::StatusCode;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::{Value, json};

#[path = "../src/testing.rs"]
mod testing;

fn hook_failing_first_post() -> (Router, Arc<Mutex<Vec<Value>>>) {
    let delivered: Arc<Mutex<Vec<Value>>> = Default::default();
    let first = Arc::new(Mutex::new(true));
    let sink = delivered.clone();
    let route = Router::new().route(
        "/hook",
        axum::routing::post(move |uri: axum::http::Uri, axum::Json(mut v): axum::Json<Value>| {
            let (sink, first) = (sink.clone(), first.clone());
            async move {
                if std::mem::take(&mut *first.lock().unwrap()) {
                    return StatusCode::SERVICE_UNAVAILABLE;
                }
                v["query"] = json!(uri.query());
                sink.lock().unwrap().push(v);
                StatusCode::OK
            }
        }),
    );
    (route, delivered)
}

type Server = (String, tokio::sync::oneshot::Sender<()>, tokio::task::JoinHandle<std::io::Result<()>>);

async fn start(routes: Option<Router>) -> Server {
    let mut graphs = GraphRegistry::new();
    graphs.register_factory("slow", testing::counter(&["n0"], 1000)).unwrap();
    let mut cfg = ServerConfig::in_memory(graphs);
    if let Some(r) = routes {
        cfg = cfg.with_routes(r);
    }
    cfg.settings.webhooks.allow_loopback = true;
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        quantum_agent_api::serve_with_shutdown(cfg, &format!("127.0.0.1:{port}"), async move {
            let _ = stopped.await;
        })
        .await
    });
    let base = format!("http://127.0.0.1:{port}");
    let c = reqwest::Client::new();
    let mut up = false;
    for _ in 0..200 {
        if c.get(format!("{base}/ok")).send().await.is_ok_and(|r| r.status().is_success()) {
            up = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(up, "server did not start");
    (base, stop, server)
}

async fn drained_run(hook: &str, routes: Option<Router>, delivered: &Mutex<Vec<Value>>, started_after: Option<Router>) -> (String, Vec<Value>) {
    let (base, stop, server) = start(routes).await;
    let other = match started_after {
        Some(r) => Some(start(Some(r)).await),
        None => None,
    };
    let c = reqwest::Client::new();
    let thread: Value = c.post(format!("{base}/threads")).json(&json!({})).send().await.unwrap().json().await.unwrap();
    let tid = thread["thread_id"].as_str().unwrap();
    let run: Value = c
        .post(format!("{base}/threads/{tid}/runs"))
        .json(&json!({"assistant_id": "slow", "input": {"count": 0}, "webhook": hook}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rid = run["run_id"].as_str().unwrap().to_string();
    let mut status = Value::Null;
    for _ in 0..200 {
        let r: Value = c.get(format!("{base}/threads/{tid}/runs/{rid}")).send().await.unwrap().json().await.unwrap();
        status = r["status"].clone();
        if status == "running" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(status, "running");

    stop.send(()).unwrap();
    server.await.unwrap().unwrap();
    if let Some((_, stop, server)) = other {
        stop.send(()).unwrap();
        server.await.unwrap().unwrap();
    }
    let got = delivered.lock().unwrap().clone();
    (rid, got)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_finishing_in_the_drain_delivers_its_webhook_before_the_server_returns() {
    let (route, delivered) = hook_failing_first_post();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, route).await.unwrap() });
    let (route_in, delivered_in) = hook_failing_first_post();
    let (route_other, delivered_other) = hook_failing_first_post();
    for (hook, routes, delivered, other) in [
        (format!("http://{addr}/hook"), None, delivered, None),
        ("/hook?note=a b".to_string(), Some(route_in), delivered_in.clone(), Some(route_other)),
    ] {
        let (rid, got) = drained_run(&hook, routes, &delivered, other).await;
        assert_eq!(got.len(), 1, "{hook}: webhook deliveries when the server returned: {got:?}");
        assert_eq!(got[0]["run_id"], json!(rid));
        assert_eq!(got[0]["status"], "success");
    }
    let got = delivered_in.lock().unwrap().clone();
    assert_eq!(got[0]["query"], "note=a%20b");
    assert_eq!(delivered_other.lock().unwrap().len(), 0, "a relative webhook reached another server in the process");
}
