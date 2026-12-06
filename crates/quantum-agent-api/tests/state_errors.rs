//! Checkpointer failures on the thread state API, on a real Postgres: the server's records live
//! in one database, its checkpointer in another that it reaches as a role of its own, so the
//! database can refuse the checkpointer alone.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use indexmap::IndexMap;
use quantum_agent::channels::Channel;
use quantum_agent::checkpoint::base::{
    BaseCheckpointSaver, Checkpoint, CheckpointConfig, CheckpointTuple, PruneStrategy, Saver,
};
use quantum_agent::checkpoint::serde::Typed;
use quantum_agent::checkpoint::value::Error;
use quantum_agent::prelude::*;
use quantum_agent_api::GraphRegistry;
use quantum_agent_api::launch::{LaunchOptions, Setup, config_with};
use quantum_agent_checkpoint_postgres::{PgSaver, Window};
use serde_json::{Map, Value, json};
use tower::ServiceExt;

fn graphs() -> GraphRegistry {
    let mut plain = StateGraph::new([("inp", Channel::LastValue), ("seen", Channel::LastValue)]);
    plain
        .add_node("node", node_fn(|s: NodeInput, _: NodeCtx| std::future::ready(Ok(vec![("seen".to_string(), CVal::json(s.get("inp").map(|v| v.value()).unwrap_or(Value::Null)))]))))
        .unwrap();
    let mut chat = StateGraph::new([("messages", Channel::LastValue)]);
    chat.add_node("node", node_fn(|_: NodeInput, _: NodeCtx| std::future::ready(Ok(Vec::new())))).unwrap();
    let mut g = GraphRegistry::new();
    for (id, mut sg) in [("plain", plain), ("chat", chat)] {
        sg.add_edge(START, "node").unwrap();
        sg.add_edge("node", END).unwrap();
        g.register(id, Arc::new(sg.compile(CompileOpts::default()).unwrap()));
    }
    g
}

struct Through(Saver);

type BoxFut<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>;

impl BaseCheckpointSaver for Through {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.get_tuple(&config).await })
    }
    fn list(&self, config: Option<CheckpointConfig>, filter: Option<Map<String, Value>>, before: Option<CheckpointConfig>, limit: Option<usize>) -> BoxFut<Result<Vec<CheckpointTuple>, Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.list_tuples(config.as_ref(), filter.as_ref(), before.as_ref(), limit).await })
    }
    fn put(&self, config: CheckpointConfig, checkpoint: Checkpoint, metadata: Value, new_versions: IndexMap<String, Value>) -> BoxFut<Result<CheckpointConfig, Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.put_checkpoint(&config, checkpoint, &metadata, &new_versions).await })
    }
    fn put_writes(&self, config: CheckpointConfig, writes: Vec<(String, Typed)>, task_id: String, task_path: String) -> BoxFut<Result<(), Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.put_writes_typed(&config, &writes, &task_id, &task_path).await })
    }
    fn delete_thread(&self, thread_id: String) -> BoxFut<Result<(), Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.delete_thread(&thread_id).await })
    }
    fn delete_for_runs(&self, run_ids: Vec<String>) -> BoxFut<Result<(), Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.delete_for_runs(&run_ids).await })
    }
    fn copy_thread(&self, source: String, target: String) -> BoxFut<Result<(), Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.copy_thread(&source, &target).await })
    }
    fn prune(&self, thread_ids: Vec<String>, strategy: PruneStrategy) -> BoxFut<Result<(), Error>> {
        let s = self.0.clone();
        Box::pin(async move { s.prune(&thread_ids, strategy).await })
    }
}

async fn call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .header("accept", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let s = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (s, serde_json::from_slice(&b).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&b).into())))
}

async fn connect(uri: &str) -> tokio_postgres::Client {
    let (c, conn) = tokio_postgres::connect(uri, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    c
}

struct Stack {
    r: Router,
    /// The admin on the server (superuser).
    admin: tokio_postgres::Client,
    /// The admin on the checkpointer's database, which owns its tables.
    ck: tokio_postgres::Client,
    /// The role the server's checkpointer connects as.
    role: String,
}

impl Stack {
    async fn new() -> Option<Stack> {
        let Ok(admin_uri) = std::env::var("LG_PG_URI") else {
            eprintln!("LG_PG_URI not set: skipped");
            return None;
        };
        let id = uuid::Uuid::new_v4().simple().to_string();
        let (meta_db, ck_db, role) = (format!("lgs_se_meta_{id}"), format!("lgs_se_ck_{id}"), format!("lgs_se_{id}"));
        let admin = connect(&admin_uri).await;
        for sql in [format!("CREATE DATABASE {meta_db}"), format!("CREATE DATABASE {ck_db}"), format!("CREATE ROLE {role} LOGIN")] {
            admin.batch_execute(&sql).await.unwrap();
        }
        let at = |db: &str, user: Option<&str>| {
            let mut u = url::Url::parse(&admin_uri).unwrap();
            u.set_path(db);
            if let Some(user) = user {
                u.set_username(user).unwrap();
                u.set_password(None).unwrap();
            }
            u.to_string()
        };
        PgSaver::connect(&at(&ck_db, None), 1).await.unwrap().setup().await.unwrap();
        let ck = connect(&at(&ck_db, None)).await;
        ck.batch_execute(&format!("GRANT ALL ON ALL TABLES IN SCHEMA public TO {role}; GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO {role}"))
            .await
            .unwrap();
        unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
        let saver = PgSaver::connect(&at(&ck_db, Some(&role)), 2).await.unwrap().with_window(Window::Always).with_server_json();
        let mut setup = Setup { graphs: graphs(), ..Default::default() };
        setup.checkpointer(Through(Saver::new(saver)));
        let opts = LaunchOptions { database_uri: Some(at(&meta_db, None)), pool_size: 8, ..LaunchOptions::parse(Vec::<String>::new()).unwrap() };
        let cfg = config_with(setup, &opts).await.unwrap();
        Some(Stack { r: quantum_agent_api::app(cfg).await, admin, ck, role })
    }

    /// A thread with one finished run (`{"inp": "run", "seen": "run"}`).
    async fn thread_with_a_run(&self) -> String {
        let (_, t) = call(&self.r, "POST", "/threads", Some(json!({}))).await;
        let tid = t["thread_id"].as_str().unwrap().to_string();
        let (s, out) = call(&self.r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "plain", "input": {"inp": "run"}}))).await;
        assert_eq!((s, out), (StatusCode::OK, json!({"inp": "run", "seen": "run"})));
        tid
    }

    /// The database refuses the checkpointer's role: its connections are ended and new ones
    /// fail with `too many connections for role` (SQLSTATE 53300).
    async fn refuse_connections(&self) {
        let role = &self.role;
        self.admin
            .batch_execute(&format!("ALTER ROLE {role} CONNECTION LIMIT 0; SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = '{role}'"))
            .await
            .unwrap();
    }

    /// The checkpointer's role may no longer read checkpoints (`permission denied`, SQLSTATE 42501).
    async fn refuse_reads(&self) {
        self.ck.batch_execute(&format!("REVOKE SELECT ON checkpoints FROM {}", self.role)).await.unwrap();
    }

    /// The same from the next checkpoint the checkpointer writes: a trigger revokes the read in
    /// that write's transaction, so the write commits and every read after it fails.
    async fn refuse_reads_after_the_next_write(&self) {
        let role = &self.role;
        self.ck
            .batch_execute(&format!(
                "CREATE FUNCTION lgs_refuse_reads() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS $$ \
                 BEGIN REVOKE SELECT ON checkpoints FROM {role}; RETURN NULL; END $$; \
                 CREATE TRIGGER lgs_refuse_reads AFTER INSERT ON checkpoints FOR EACH STATEMENT EXECUTE FUNCTION lgs_refuse_reads()"
            ))
            .await
            .unwrap();
    }
}

/// A database refusing the checkpointer is a server error (upstream: psycopg's
/// `OperationalError` is not one of the handled exceptions, so 500), not a bad request; an
/// update the graph rejects stays 400 (`InvalidUpdateError`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_checkpointer_is_a_server_error_and_a_bad_update_a_client_error() {
    let Some(s) = Stack::new().await else { return };
    let tid = s.thread_with_a_run().await;
    let state = format!("/threads/{tid}/state");
    let (st, body) = call(&s.r, "POST", &state, Some(json!({"values": {"inp": "x"}, "as_node": "nope"}))).await;
    assert_eq!((st, &body["detail"]), (StatusCode::BAD_REQUEST, &json!("Node nope does not exist")));

    s.refuse_connections().await;
    for _ in 0..3 {
        let (st, body) = call(&s.r, "POST", &state, Some(json!({"values": {"inp": "x"}}))).await;
        assert_eq!((st, body), internal(), "a refused checkpointer answered {st}");
    }
}

/// Starlette's plain-text 500: upstream's handlers take no checkpointer exception.
fn internal() -> (StatusCode, Value) {
    (StatusCode::INTERNAL_SERVER_ERROR, json!("Internal Server Error"))
}

/// A checkpoint read that fails is a server error on every thread endpoint that reads
/// checkpoints (upstream: the driver's exception, 500), not an empty state, an empty history, a
/// copy without checkpoints or a prune that did nothing; the thread record keeps its values.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_checkpoint_read_is_a_server_error_not_an_empty_state() {
    let Some(s) = Stack::new().await else { return };
    let tid = s.thread_with_a_run().await;
    let (_, st) = call(&s.r, "GET", &format!("/threads/{tid}/state"), None).await;
    let cid = st["checkpoint"]["checkpoint_id"].as_str().unwrap().to_string();

    s.refuse_reads().await;
    for (method, uri, body) in [
        ("GET", format!("/threads/{tid}/state"), None),
        ("GET", format!("/threads/{tid}/state/{cid}"), None),
        ("POST", format!("/threads/{tid}/state/checkpoint"), Some(json!({"checkpoint": {"checkpoint_id": cid}}))),
        ("POST", format!("/threads/{tid}/history"), Some(json!({}))),
        ("GET", format!("/threads/{tid}/history"), None),
        ("GET", format!("/threads/{tid}/storage"), None),
    ] {
        assert_eq!(call(&s.r, method, &uri, body).await, internal(), "{method} {uri}");
    }
    let copy = call(&s.r, "POST", &format!("/threads/{tid}/copy"), None).await;
    assert_eq!(copy, (StatusCode::INTERNAL_SERVER_ERROR, json!({"detail": format!("failed to copy checkpoint data for thread {tid}")})));
    // upstream's `Threads.prune` logs a failed `keep_latest` batch and skips it
    let prune = call(&s.r, "POST", "/threads/prune", Some(json!({"thread_ids": [tid], "strategy": "keep_latest"}))).await;
    assert_eq!(prune, (StatusCode::OK, json!({"pruned_count": 0})));
    let (_, t) = call(&s.r, "GET", &format!("/threads/{tid}"), None).await;
    assert_eq!(t["values"], json!({"inp": "run", "seen": "run"}));
}

/// A state update whose checkpoint is written but cannot be read back answers 500 and leaves the
/// thread record as it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_state_update_whose_read_back_fails_leaves_the_thread_record_as_it_was() {
    let Some(s) = Stack::new().await else { return };
    let tid = s.thread_with_a_run().await;
    s.refuse_reads_after_the_next_write().await;
    let update = call(&s.r, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"inp": "x"}}))).await;
    let (_, t) = call(&s.r, "GET", &format!("/threads/{tid}"), None).await;
    assert_eq!((update, &t["values"]), (internal(), &json!({"inp": "run", "seen": "run"})));
}

/// A2A `tasks/get` of a finished task reads the run's messages from the thread's history: a read
/// that fails is the JSON-RPC internal error (upstream's `except Exception` around the method),
/// not a task without its messages.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_a2a_task_whose_history_cannot_be_read_is_an_internal_error() {
    let Some(s) = Stack::new().await else { return };
    let (_, found) = call(&s.r, "POST", "/assistants/search", Some(json!({"graph_id": "chat"}))).await;
    let a2a = format!("/a2a/{}", found[0]["assistant_id"].as_str().unwrap());
    let msg = json!({"role": "user", "parts": [{"kind": "text", "text": "hello"}], "messageId": "m1"});
    let (_, sent) = call(&s.r, "POST", &a2a, Some(json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": msg}}))).await;
    let task_id = sent["result"]["id"].as_str().unwrap_or_else(|| panic!("message/send answered {sent}")).to_string();
    let get = json!({"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": task_id}});
    let (_, before) = call(&s.r, "POST", &a2a, Some(get.clone())).await;
    assert_eq!(before["result"]["status"]["state"], json!("completed"), "{before}");

    s.refuse_reads().await;
    let (_, after) = call(&s.r, "POST", &a2a, Some(get)).await;
    assert_eq!(after["error"], json!({"code": -32603, "message": "Internal server error"}), "{after}");
}
