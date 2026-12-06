//! `checkpointer.path` / `store.path`: a custom checkpointer and store registered with
//! `Setup::checkpointer` / `Setup::store` replace the built-in ones (records stay in the runtime).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use indexmap::IndexMap;
use quantum_agent::checkpoint::base::{
    BaseCheckpointSaver, Checkpoint, CheckpointConfig, CheckpointTuple, PruneStrategy, Saver,
};
use quantum_agent::checkpoint::serde::Typed;
use quantum_agent::errors::Fail;
use quantum_agent::store::base::{BaseStore, Op, OpResult};
use quantum_agent::store::memory::InMemoryStore;
use quantum_agent_api::launch::{LaunchOptions, Setup, config_with};
use quantum_agent_api::{CompileOverrides, GraphFactory};
use serde_json::{Map, Value, json};
use tower::ServiceExt;

type BoxFut<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>;

/// A checkpointer over the built-in memory saver's public face, counting its calls.
struct CountingSaver {
    inner: Saver,
    puts: Arc<AtomicUsize>,
}

impl BaseCheckpointSaver for CountingSaver {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, quantum_agent::checkpoint::value::Error>> {
        let inner = self.inner.clone();
        Box::pin(async move { inner.get_tuple(&config).await })
    }

    fn list(
        &self,
        config: Option<CheckpointConfig>,
        filter: Option<Map<String, Value>>,
        before: Option<CheckpointConfig>,
        limit: Option<usize>,
    ) -> BoxFut<Result<Vec<CheckpointTuple>, quantum_agent::checkpoint::value::Error>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            inner
                .list_tuples(config.as_ref(), filter.as_ref(), before.as_ref(), limit)
                .await
        })
    }

    fn put(
        &self,
        config: CheckpointConfig,
        checkpoint: Checkpoint,
        metadata: Value,
        new_versions: IndexMap<String, Value>,
    ) -> BoxFut<Result<CheckpointConfig, quantum_agent::checkpoint::value::Error>> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        let inner = self.inner.clone();
        Box::pin(async move {
            inner
                .put_checkpoint(&config, checkpoint, &metadata, &new_versions)
                .await
        })
    }

    fn put_writes(
        &self,
        config: CheckpointConfig,
        writes: Vec<(String, Typed)>,
        task_id: String,
        task_path: String,
    ) -> BoxFut<Result<(), quantum_agent::checkpoint::value::Error>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            inner
                .put_writes_typed(&config, &writes, &task_id, &task_path)
                .await
        })
    }

    fn delete_thread(
        &self,
        thread_id: String,
    ) -> BoxFut<Result<(), quantum_agent::checkpoint::value::Error>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            inner.delete_thread(&thread_id).await
        })
    }

    fn prune(
        &self,
        thread_ids: Vec<String>,
        strategy: PruneStrategy,
    ) -> BoxFut<Result<(), quantum_agent::checkpoint::value::Error>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            inner.prune(&thread_ids, strategy).await
        })
    }
}

/// A store over the in-memory store, counting its batches.
struct CountingStore {
    inner: Arc<InMemoryStore>,
    batches: Arc<AtomicUsize>,
}

impl BaseStore for CountingStore {
    fn batch(
        &self,
        ops: Vec<Op>,
    ) -> quantum_agent::checkpoint::value::BoxFut<Result<Vec<OpResult>, quantum_agent::checkpoint::value::Error>> {
        self.batches.fetch_add(1, Ordering::SeqCst);
        let inner = self.inner.clone();
        Box::pin(async move { inner.batch(ops).await })
    }
}

async fn json_call(
    r: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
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
    let s = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (
        s,
        if b.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&b).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&b).into()))
        },
    )
}

#[path = "../src/testing.rs"]
mod testing;

fn chain() -> GraphFactory {
    testing::counter(&["n0"], 0)
}

#[tokio::test]
async fn custom_checkpointer_and_store_replace_the_built_in_ones() {
    let (puts, batches) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut s = Setup::default();
    s.graphs.register_factory("chain", chain()).unwrap();
    // the function may return the backend directly, a Result, or a future of either
    let saver = CountingSaver { inner: Saver::memory(), puts: puts.clone() };
    s.checkpointer(async move { Ok::<_, String>(saver) });
    s.store(CountingStore { inner: Arc::new(InMemoryStore::new(None)), batches: batches.clone() });
    let cfg = config_with(s, &LaunchOptions::parse(Vec::<String>::new()).unwrap()).await.unwrap();
    let r = quantum_agent_api::app(cfg).await;

    let (_, t) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    let (st, out) = json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    assert_eq!((st, out), (StatusCode::OK, json!({"count": 1})));
    assert!(puts.load(Ordering::SeqCst) >= 2, "the run's checkpoints went to the custom checkpointer");
    let (_, state) = json_call(&r, "GET", &format!("/threads/{tid}/state"), None).await;
    assert_eq!(state["values"], json!({"count": 1}));
    let (_, h) = json_call(&r, "POST", &format!("/threads/{tid}/history"), Some(json!({}))).await;
    assert_eq!(h.as_array().unwrap().len(), 3);

    let (st, _) = json_call(&r, "PUT", "/store/items", Some(json!({"namespace": ["a"], "key": "k", "value": {"v": 1}}))).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let (_, item) = json_call(&r, "GET", "/store/items?namespace=a&key=k", None).await;
    assert_eq!(item["value"], json!({"v": 1}));
    assert!(batches.load(Ordering::SeqCst) >= 2, "store calls went to the custom store");
}

#[tokio::test]
async fn a_backend_load_error_stops_startup() {
    let mut s = Setup::default();
    s.graphs.register_factory("chain", chain()).unwrap();
    s.checkpointer(Err::<CountingSaver, _>("cannot connect"));
    let e = config_with(s, &LaunchOptions::parse(Vec::<String>::new()).unwrap()).await.err().unwrap();
    assert!(e.contains("custom checkpointer failed to load: cannot connect"), "{e}");
}

#[derive(Default)]
struct FlakySaver {
    inner: quantum_agent::checkpoint::base::ExampleSaver,
    down: Arc<std::sync::atomic::AtomicBool>,
}

impl BaseCheckpointSaver for FlakySaver {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, quantum_agent::checkpoint::value::Error>> {
        if self.down.load(Ordering::SeqCst) {
            return Box::pin(async { Err(quantum_agent::checkpoint::value::fail("OSError", "[Errno 111] Connection refused")) });
        }
        self.inner.get_tuple(config)
    }

    fn list(&self, config: Option<CheckpointConfig>, filter: Option<Map<String, Value>>, before: Option<CheckpointConfig>, limit: Option<usize>) -> BoxFut<Result<Vec<CheckpointTuple>, quantum_agent::checkpoint::value::Error>> {
        if self.down.load(Ordering::SeqCst) {
            return Box::pin(async { Err(quantum_agent::checkpoint::value::fail("OSError", "[Errno 111] Connection refused")) });
        }
        self.inner.list(config, filter, before, limit)
    }

    fn put(&self, config: CheckpointConfig, checkpoint: Checkpoint, metadata: Value, new_versions: IndexMap<String, Value>) -> BoxFut<Result<CheckpointConfig, quantum_agent::checkpoint::value::Error>> {
        self.inner.put(config, checkpoint, metadata, new_versions)
    }

    fn put_writes(&self, config: CheckpointConfig, writes: Vec<(String, Typed)>, task_id: String, task_path: String) -> BoxFut<Result<(), quantum_agent::checkpoint::value::Error>> {
        self.inner.put_writes(config, writes, task_id, task_path)
    }
}

#[tokio::test]
async fn a_custom_checkpointer_read_failure_is_a_server_error() {
    let saver = FlakySaver::default();
    let down = saver.down.clone();
    let mut s = Setup::default();
    s.graphs.register_factory("chain", chain()).unwrap();
    s.checkpointer(saver);
    let r = quantum_agent_api::app(config_with(s, &LaunchOptions::parse(Vec::<String>::new()).unwrap()).await.unwrap()).await;
    let (_, t) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    let (st, out) = json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    assert_eq!((st, out), (StatusCode::OK, json!({"count": 1})));

    down.store(true, Ordering::SeqCst);
    // upstream: the checkpointer's exception is not one its handlers take, Starlette's plain-text 500
    let internal = (StatusCode::INTERNAL_SERVER_ERROR, json!("Internal Server Error"));
    assert_eq!(json_call(&r, "GET", &format!("/threads/{tid}/state"), None).await, internal);
    assert_eq!(json_call(&r, "POST", &format!("/threads/{tid}/history"), Some(json!({}))).await, internal);
    let (_, out) = json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 5}}))).await;
    assert_eq!(out["__error__"]["error"], "OSError", "{out}");

    down.store(false, Ordering::SeqCst);
    let (_, state) = json_call(&r, "GET", &format!("/threads/{tid}/state"), None).await;
    assert_eq!(state["values"], json!({"count": 1}), "the failed run wrote nothing over the thread");
    let (_, thread) = json_call(&r, "GET", &format!("/threads/{tid}"), None).await;
    assert_eq!((&thread["status"], &thread["values"]), (&json!("error"), &json!({"count": 1})));
}

mod server_info {
    use super::*;
    use quantum_agent::{graph::CompileOpts, runtime::NodeCtx, typed::{State, TypedGraph}};
    use serde::{Deserialize, Serialize};

    #[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
    #[serde(default)]
    pub struct S {
        pub info: Value,
    }

    async fn node(_s: S, ctx: NodeCtx) -> Result<SUpdate, Fail> {
        let info = ctx.server_info().map(|i| json!({"assistant_id": i.assistant_id, "graph_id": i.graph_id, "user": i.user}));
        Ok(SUpdate { info: Some(json!({"server_info": info, "run_id": ctx.run_id()})) })
    }

    /// `runtime.server_info` and the run id reach nodes of a server run.
    #[tokio::test]
    async fn nodes_see_server_info_and_run_id() {
        let mut s = Setup::default();
        s.graph("info", || {
            let mut g = TypedGraph::<S>::new();
            g.add_node("n", node)?;
            g.add_edge(quantum_agent::constants::START, "n")?;
            g.compile(CompileOpts::default())
        })
        .unwrap();
        let r = quantum_agent_api::app(config_with(s, &LaunchOptions::parse(Vec::<String>::new()).unwrap()).await.unwrap()).await;
        let (_, t) = json_call(&r, "POST", "/threads", Some(json!({}))).await;
        let tid = t["thread_id"].as_str().unwrap().to_string();
        let (st, run) = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "info", "input": {}}))).await;
        assert_eq!(st, StatusCode::OK);
        let rid = run["run_id"].as_str().unwrap().to_string();
        let (_, out) = json_call(&r, "GET", &format!("/threads/{tid}/runs/{rid}/join"), None).await;
        let info = &out["info"];
        assert_eq!(info["run_id"], json!(rid));
        assert_eq!(info["server_info"]["graph_id"], "info");
        assert_eq!(info["server_info"]["assistant_id"], json!(run["assistant_id"]));
        // no custom auth: the no-auth user has no identity, so no user (upstream `_build_server_info`)
        assert_eq!(info["server_info"]["user"], Value::Null);
    }
}
