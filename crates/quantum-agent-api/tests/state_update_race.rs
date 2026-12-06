use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use indexmap::IndexMap;
use quantum_agent::channels::Channel;
use quantum_agent::checkpoint::base::{
    BaseCheckpointSaver, Checkpoint, CheckpointConfig, CheckpointTuple, Saver,
};
use quantum_agent::checkpoint::serde::Typed;
use quantum_agent::checkpoint::value::Error;
use quantum_agent::prelude::*;
use quantum_agent_api::GraphRegistry;
use quantum_agent_api::launch::{LaunchOptions, Setup, config_with};
use serde_json::{Map, Value, json};
use tokio::sync::Notify;
use tower::ServiceExt;

type BoxFut<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>;

#[derive(Default)]
struct HoldFirstReadAfterWrite {
    armed: AtomicBool,
    puts: AtomicUsize,
    used: AtomicBool,
    reached: Notify,
    release: Notify,
}

impl HoldFirstReadAfterWrite {
    fn arm(&self) {
        self.puts.store(0, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
    }

    fn park_here(&self) -> bool {
        self.armed.load(Ordering::SeqCst) && self.puts.load(Ordering::SeqCst) > 0 && !self.used.swap(true, Ordering::SeqCst)
    }
}

struct HoldingSaver {
    inner: Saver,
    gate: Arc<HoldFirstReadAfterWrite>,
}

impl BaseCheckpointSaver for HoldingSaver {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, Error>> {
        let (inner, gate) = (self.inner.clone(), self.gate.clone());
        Box::pin(async move {
            let t = inner.get_tuple(&config).await;
            if gate.park_here() {
                gate.reached.notify_one();
                gate.release.notified().await;
            }
            t
        })
    }

    fn list(&self, config: Option<CheckpointConfig>, filter: Option<Map<String, Value>>, before: Option<CheckpointConfig>, limit: Option<usize>) -> BoxFut<Result<Vec<CheckpointTuple>, Error>> {
        let inner = self.inner.clone();
        Box::pin(async move { inner.list_tuples(config.as_ref(), filter.as_ref(), before.as_ref(), limit).await })
    }

    fn put(&self, config: CheckpointConfig, checkpoint: Checkpoint, metadata: Value, new_versions: IndexMap<String, Value>) -> BoxFut<Result<CheckpointConfig, Error>> {
        let (inner, gate) = (self.inner.clone(), self.gate.clone());
        Box::pin(async move {
            let c = inner.put_checkpoint(&config, checkpoint, &metadata, &new_versions).await?;
            gate.puts.fetch_add(1, Ordering::SeqCst);
            Ok(c)
        })
    }

    fn put_writes(&self, config: CheckpointConfig, writes: Vec<(String, Typed)>, task_id: String, task_path: String) -> BoxFut<Result<(), Error>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            inner.put_writes_typed(&config, &writes, &task_id, &task_path).await
        })
    }
}

fn graphs() -> GraphRegistry {
    let mut g = StateGraph::new([("inp", Channel::LastValue), ("seen", Channel::LastValue)]);
    g.add_node("node", node_fn(|s: NodeInput, _: NodeCtx| std::future::ready(Ok(vec![("seen".to_string(), CVal::json(s.get("inp").map(|v| v.value()).unwrap_or(Value::Null)))]))))
        .unwrap();
    g.add_edge(START, "node").unwrap();
    g.add_edge("node", END).unwrap();
    let mut r = GraphRegistry::new();
    r.register("plain", Arc::new(g.compile(CompileOpts::default()).unwrap()));
    r
}

async fn call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let s = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn interleave_two_updates_and_a_patch(database_uri: Option<String>, inner: Saver) {
    let gate = Arc::new(HoldFirstReadAfterWrite::default());
    let mut s = Setup { graphs: graphs(), ..Default::default() };
    s.checkpointer(HoldingSaver { inner, gate: gate.clone() });
    let opts = LaunchOptions { database_uri, ..LaunchOptions::parse(Vec::<String>::new()).unwrap() };
    let r = quantum_agent_api::app(config_with(s, &opts).await.unwrap()).await;
    let (_, t) = call(&r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    let (s, _) = call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "plain", "input": {"inp": "run"}}))).await;
    assert_eq!(s, StatusCode::OK);

    gate.arm();
    let state = format!("/threads/{tid}/state");
    let a = tokio::spawn({
        let (r, state) = (r.clone(), state.clone());
        async move { call(&r, "POST", &state, Some(json!({"values": {"inp": "a"}}))).await.0 }
    });
    tokio::time::timeout(Duration::from_secs(30), gate.reached.notified()).await.expect("update A read the state after its checkpoint");
    let (sb, _) = call(&r, "POST", &state, Some(json!({"values": {"inp": "b"}}))).await;
    let (sp, _) = call(&r, "PATCH", &format!("/threads/{tid}"), Some(json!({"metadata": {"m": 1}}))).await;
    gate.release.notify_one();
    let sa = tokio::time::timeout(Duration::from_secs(30), a).await.expect("update A finished").unwrap();
    assert_eq!((sa, sb, sp), (StatusCode::OK, StatusCode::OK, StatusCode::OK));

    let (_, th) = call(&r, "GET", &format!("/threads/{tid}"), None).await;
    let (_, st) = call(&r, "GET", &state, None).await;
    assert_eq!(th["values"], st["values"], "the thread record shows the latest checkpoint's values");
    assert_eq!(th["metadata"]["m"], json!(1), "the PATCH stays applied");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_state_updates_leave_the_record_on_the_latest_checkpoint_in_memory() {
    interleave_two_updates_and_a_patch(None, Saver::memory()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_state_updates_leave_the_record_on_the_latest_checkpoint_on_postgres() {
    let Ok(admin) = std::env::var("LG_PG_URI") else { return eprintln!("LG_PG_URI not set: skipped") };
    let name = format!("lgs_race_{}", uuid::Uuid::new_v4().simple());
    let (c, conn) = tokio_postgres::connect(&admin, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    c.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    let uri = format!("{}/{name}", admin.rsplit_once('/').unwrap().0);
    let pg = quantum_agent_checkpoint_postgres::PgSaver::connect(&uri, 8).await.unwrap();
    pg.setup().await.unwrap();
    let inner = Saver::new(pg.with_window(quantum_agent_checkpoint_postgres::Window::Always).with_server_json());
    interleave_two_updates_and_a_patch(Some(uri), inner).await;
}
