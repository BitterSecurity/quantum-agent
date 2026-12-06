#![allow(dead_code)]

use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::Value;
use tower::ServiceExt;

#[path = "../../src/testing.rs"]
mod testing;

pub fn graphs() -> GraphRegistry {
    let mut graphs = GraphRegistry::new();
    let long: Vec<String> = (0..40).map(|i| format!("n{i}")).collect();
    graphs.register_factory("chain", testing::counter(&["n0", "n1"], 0)).unwrap();
    graphs.register_factory("long", testing::counter(&long, 0)).unwrap();
    graphs.register_factory("slow", testing::counter(&["s1"], 1500)).unwrap();
    graphs
}

/// One server instance on the test deployment, background loops running. Two calls give two
/// instances sharing one Postgres + Redis log.
pub async fn production_stack() -> Option<Router> {
    let uri = deployment().await?;
    let (app, routes) = quantum_agent_api::AppState::build(ServerConfig::postgres(graphs(), uri, 8).await.unwrap()).await;
    quantum_agent_api::start_background(&app).await;
    Some(quantum_agent_api::api::router(app, routes))
}

async fn deployment() -> Option<&'static str> {
    let (admin, redis) = (std::env::var("LG_PG_URI").ok()?, std::env::var("LG_REDIS_URI").ok()?);
    static DEPLOYMENT: tokio::sync::OnceCell<String> = tokio::sync::OnceCell::const_new();
    let uri = DEPLOYMENT
        .get_or_init(|| async {
            let name = format!("lgs_prod_{}", uuid::Uuid::new_v4().simple());
            unsafe {
                std::env::set_var("REDIS_URI", &redis);
                std::env::set_var("REDIS_KEY_PREFIX", format!("{name}:"));
            }
            let (c, conn) = tokio_postgres::connect(&admin, tokio_postgres::NoTls).await.expect("LG_PG_URI");
            tokio::spawn(conn);
            c.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
            format!("{}/{name}", admin.rsplit_once('/').unwrap().0)
        })
        .await;
    Some(uri.as_str())
}

pub async fn in_memory() -> Router {
    quantum_agent_api::app(ServerConfig::in_memory(graphs())).await
}

pub async fn send(r: &Router, method: &str, uri: &str, body: Option<Value>) -> axum::response::Response {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    r.clone().oneshot(req).await.unwrap()
}

pub async fn resume(r: &Router, uri: &str, last_event_id: &str) -> axum::response::Response {
    let req = Request::builder().method("GET").uri(uri).header("last-event-id", last_event_id).body(Body::empty()).unwrap();
    r.clone().oneshot(req).await.unwrap()
}

pub async fn json_call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> Value {
    let res = send(r, method, uri, body).await;
    assert_eq!(res.status(), StatusCode::OK, "{method} {uri}");
    serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap()
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub event: String,
    pub data: Value,
    pub id: Option<String>,
}

pub async fn frames_until(body: Body, last: impl Fn(&Frame) -> bool) -> Vec<Frame> {
    let mut out = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), read_frames(body, &mut out, last)).await.expect("the thread stream's events");
    out
}

/// The first `n` frames of a stream, or those that came within `within`.
pub async fn frames_within(body: Body, n: usize, within: Duration) -> Vec<Frame> {
    let mut out = Vec::new();
    let count = std::cell::Cell::new(0);
    let _ = tokio::time::timeout(
        within,
        read_frames(body, &mut out, |_| {
            count.set(count.get() + 1);
            count.get() >= n
        }),
    )
    .await;
    out
}

/// Every frame of a stream; panics unless it ends within 5 s.
pub async fn frames_to_end(body: Body) -> Vec<Frame> {
    let mut out = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), read_frames(body, &mut out, |_| false)).await.expect("the stream ends");
    out
}

async fn read_frames(body: Body, out: &mut Vec<Frame>, last: impl Fn(&Frame) -> bool) {
    let mut body = body;
    let mut buf = String::new();
    while let Some(f) = body.frame().await {
        let Ok(bytes) = f.unwrap().into_data() else { continue };
        buf.push_str(&std::str::from_utf8(&bytes).unwrap().replace("\r\n", "\n"));
        while let Some(end) = buf.find("\n\n") {
            let block: String = buf.drain(..end + 2).collect();
            let field = |k: &str| block.lines().find_map(|l| l.strip_prefix(k)).map(str::to_string);
            let Some(event) = field("event: ") else { continue };
            let data = serde_json::from_str(&field("data: ").unwrap_or_default()).unwrap_or(Value::Null);
            out.push(Frame { event, data, id: field("id: ") });
            if last(out.last().unwrap()) {
                return;
            }
        }
    }
}
