//! Thread copy and delete are all or nothing, as upstream's Postgres runtime does them (one
//! transaction: a failure part-way leaves no new thread and no checkpoints of it, or the deleted
//! thread whole).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
use quantum_agent::checkpoint::value::{Error, fail};
use quantum_agent::prelude::*;
use quantum_agent_api::launch::{LaunchOptions, Setup, config_with};
use quantum_agent_api::meta::MetaStore;
use quantum_agent_api::{GraphRegistry, ServerConfig};
use quantum_agent_checkpoint_postgres::{PgSaver, Window};
use serde_json::{Map, Value, json};
use tower::ServiceExt;

type BoxFut<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>;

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
        .header("accept", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let s = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn thread_with_runs(r: &Router) -> String {
    let (_, t) = call(r, "POST", "/threads", Some(json!({}))).await;
    let tid = t["thread_id"].as_str().unwrap().to_string();
    for inp in ["one", "two"] {
        let (s, out) = call(r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "plain", "input": {"inp": inp}}))).await;
        assert_eq!((s, out), (StatusCode::OK, json!({"inp": inp, "seen": inp})));
    }
    tid
}

async fn connect(uri: &str) -> tokio_postgres::Client {
    let (c, conn) = tokio_postgres::connect(uri, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    c
}

const CHECKPOINT_TABLES: [&str; 3] = ["checkpoints", "checkpoint_blobs", "checkpoint_writes"];

struct Faults(tokio_postgres::Client);

impl Faults {
    async fn new(c: tokio_postgres::Client) -> Faults {
        c.batch_execute(
            "CREATE TABLE lgs_fault (tbl text, src text, n int, seen int DEFAULT 0);
             CREATE FUNCTION lgs_fault_ins() RETURNS trigger LANGUAGE plpgsql AS $$
             DECLARE r lgs_fault;
             BEGIN
               UPDATE lgs_fault SET seen = seen + 1 WHERE tbl = TG_TABLE_NAME AND NEW.thread_id::text <> src RETURNING * INTO r;
               IF r.tbl IS NOT NULL AND r.seen >= r.n THEN RAISE EXCEPTION 'injected on % row %', TG_TABLE_NAME, r.seen; END IF;
               RETURN NEW;
             END $$;
             CREATE FUNCTION lgs_fault_del() RETURNS trigger LANGUAGE plpgsql AS $$
             BEGIN RAISE EXCEPTION 'injected on delete from %', TG_TABLE_NAME; END $$;
             CREATE FUNCTION lgs_fault_del_of() RETURNS trigger LANGUAGE plpgsql AS $$
             BEGIN
               IF EXISTS (SELECT 1 FROM lgs_fault WHERE tbl = TG_TABLE_NAME AND src = OLD.thread_id::text) THEN
                 RAISE EXCEPTION 'injected on delete from % of %', TG_TABLE_NAME, OLD.thread_id;
               END IF;
               RETURN OLD;
             END $$;",
        )
        .await
        .unwrap();
        Faults(c)
    }

    async fn fail_insert(&self, table: &str, except: &str, n: i32) {
        self.0.execute("INSERT INTO lgs_fault (tbl, src, n) VALUES ($1, $2, $3)", &[&table, &except, &n]).await.unwrap();
        self.0.batch_execute(&format!("CREATE TRIGGER lgs_fault_ins BEFORE INSERT ON {table} FOR EACH ROW EXECUTE FUNCTION lgs_fault_ins()")).await.unwrap();
    }

    async fn fail_delete(&self, table: &str) {
        self.0.batch_execute(&format!("CREATE TRIGGER lgs_fault_del BEFORE DELETE ON {table} FOR EACH ROW EXECUTE FUNCTION lgs_fault_del()")).await.unwrap();
    }

    async fn fail_delete_of(&self, table: &str, thread: &str) {
        self.0.execute("INSERT INTO lgs_fault (tbl, src, n) VALUES ($1, $2, 0)", &[&table, &thread]).await.unwrap();
        self.0.batch_execute(&format!("CREATE TRIGGER lgs_fault_del BEFORE DELETE ON {table} FOR EACH ROW EXECUTE FUNCTION lgs_fault_del_of()")).await.unwrap();
    }

    async fn clear(&self, table: &str) {
        self.0
            .batch_execute(&format!("DELETE FROM lgs_fault; DROP TRIGGER IF EXISTS lgs_fault_ins ON {table}; DROP TRIGGER IF EXISTS lgs_fault_del ON {table}"))
            .await
            .unwrap();
    }

    async fn count(&self, sql: &str, id: &str) -> i64 {
        self.0.query_one(sql, &[&id]).await.unwrap().get(0)
    }

    async fn other_checkpoint_rows(&self, src: &str) -> i64 {
        let mut n = 0;
        for t in CHECKPOINT_TABLES {
            n += self.count(&format!("SELECT count(*) FROM {t} WHERE thread_id <> $1"), src).await;
        }
        n
    }

    async fn checkpoint_rows(&self, id: &str) -> i64 {
        let mut n = 0;
        for t in CHECKPOINT_TABLES {
            n += self.count(&format!("SELECT count(*) FROM {t} WHERE thread_id = $1"), id).await;
        }
        n
    }
}

async fn database(prefix: &str) -> Option<String> {
    let Ok(admin_uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return None;
    };
    let db = format!("{prefix}_{}", uuid::Uuid::new_v4().simple());
    connect(&admin_uri).await.batch_execute(&format!("CREATE DATABASE {db}")).await.unwrap();
    let mut u = url::Url::parse(&admin_uri).unwrap();
    u.set_path(&db);
    Some(u.to_string())
}

async fn one_database() -> Option<(Router, Faults)> {
    let uri = database("lgs_ta").await?;
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    let cfg = ServerConfig::postgres(graphs(), &uri, 8).await.unwrap();
    let r = quantum_agent_api::app(cfg).await;
    Some((r, Faults::new(connect(&uri).await).await))
}

async fn two_databases() -> Option<(Router, Faults, Faults)> {
    let meta_uri = database("lgs_ta_meta").await?;
    let ck_uri = database("lgs_ta_ck").await?;
    let saver = PgSaver::connect(&ck_uri, 2).await.unwrap().with_window(Window::Always).with_server_json();
    saver.setup().await.unwrap();
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    let mut s = Setup { graphs: graphs(), ..Default::default() };
    s.checkpointer(FailingSaver::over(Saver::new(saver)));
    let opts = LaunchOptions { database_uri: Some(meta_uri.clone()), pool_size: 8, ..LaunchOptions::parse(Vec::<String>::new()).unwrap() };
    let r = quantum_agent_api::app(config_with(s, &opts).await.unwrap()).await;
    Some((r, Faults::new(connect(&meta_uri).await).await, Faults::new(connect(&ck_uri).await).await))
}

async fn thread_count(r: &Router) -> Value {
    call(r, "POST", "/threads/count", Some(json!({}))).await.1
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_failing_part_way_leaves_nothing_in_one_database() {
    let Some((r, db)) = one_database().await else { return };
    let src = thread_with_runs(&r).await;
    let (_, state) = call(&r, "GET", &format!("/threads/{src}/state"), None).await;
    let copy = format!("/threads/{src}/copy");
    for (table, n) in [("checkpoints", 1), ("checkpoints", 2), ("checkpoint_writes", 1), ("checkpoint_blobs", 1), ("lgs_thread", 1)] {
        db.fail_insert(table, &src, n).await;
        let (st, _) = call(&r, "POST", &copy, None).await;
        db.clear(table).await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{table} row {n}");
        assert_eq!(db.other_checkpoint_rows(&src).await, 0, "checkpoints left by a copy failing on {table} row {n}");
        assert_eq!(db.count("SELECT count(*) FROM lgs_thread WHERE thread_id <> $1", &src).await, 0, "a thread left by a copy failing on {table} row {n}");
    }
    assert_eq!(thread_count(&r).await, json!(1));

    let (st, t) = call(&r, "POST", &copy, None).await;
    assert_eq!(st, StatusCode::OK);
    let new = t["thread_id"].as_str().unwrap();
    let (_, copied) = call(&r, "GET", &format!("/threads/{new}/state"), None).await;
    assert_eq!(copied["values"], state["values"]);
    assert_eq!(db.checkpoint_rows(new).await, db.checkpoint_rows(&src).await);
    // upstream sets the copy's id on every copied checkpoint's metadata (`jsonb_set`)
    let ids: Vec<Option<String>> = db.0.query("SELECT metadata->>'thread_id' FROM checkpoints WHERE thread_id = $1", &[&new]).await.unwrap().iter().map(|r| r.get(0)).collect();
    assert!(!ids.is_empty() && ids.iter().all(|i| i.as_deref() == Some(new)), "{ids:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delete_failing_part_way_leaves_the_thread_whole_in_one_database() {
    let Some((r, db)) = one_database().await else { return };
    for table in ["lgs_thread", "lgs_run", "checkpoints", "checkpoint_writes", "checkpoint_blobs"] {
        let tid = thread_with_runs(&r).await;
        let rows = db.checkpoint_rows(&tid).await;
        db.fail_delete(table).await;
        let (st, _) = call(&r, "DELETE", &format!("/threads/{tid}"), None).await;
        db.clear(table).await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{table}");
        assert_eq!(db.checkpoint_rows(&tid).await, rows, "checkpoints deleted by a delete failing on {table}");
        assert_eq!(db.count("SELECT count(*) FROM lgs_run WHERE thread_id = $1", &tid).await, 2, "runs deleted by a delete failing on {table}");
        let (_, state) = call(&r, "GET", &format!("/threads/{tid}/state"), None).await;
        assert_eq!(state["values"], json!({"inp": "two", "seen": "two"}), "{table}");

        let (st, _) = call(&r, "DELETE", &format!("/threads/{tid}"), None).await;
        assert_eq!(st, StatusCode::NO_CONTENT);
        assert_eq!(db.checkpoint_rows(&tid).await, 0);
        assert_eq!(db.count("SELECT count(*) FROM lgs_run WHERE thread_id = $1", &tid).await, 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_transaction_run_again_finds_the_copy_done() {
    let Some(uri) = database("lgs_ta").await else { return };
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    let cfg = ServerConfig::postgres(graphs(), &uri, 8).await.unwrap();
    let r = quantum_agent_api::app(cfg).await;
    let src = thread_with_runs(&r).await;
    let meta = quantum_agent_api::pg::PgMeta::connect(&uri, 2).await.unwrap();
    let saver = Saver::new(PgSaver::on_pool(meta.saver_pool()).with_window(Window::Always).with_server_json());
    let t = quantum_agent_api::model::Thread::new(uuid::Uuid::new_v4().to_string(), Map::new());
    assert!(meta.thread_copy_with_checkpoints(&saver, &src, t.clone()).await.unwrap());
    assert!(meta.thread_copy_with_checkpoints(&saver, &src, t.clone()).await.unwrap());
    let db = connect(&uri).await;
    let rows = |id: String| {
        let db = &db;
        async move { db.query_one("SELECT count(*) FROM checkpoints WHERE thread_id = $1", &[&id]).await.unwrap().get::<_, i64>(0) }
    };
    assert_eq!(rows(t.thread_id.clone()).await, rows(src.clone()).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_failing_part_way_leaves_nothing_across_two_databases() {
    let Some((r, meta, ck)) = two_databases().await else { return };
    let src = thread_with_runs(&r).await;
    let copy = format!("/threads/{src}/copy");
    for (db, table, n) in [(&ck, "checkpoints", 2), (&ck, "checkpoint_writes", 1), (&meta, "lgs_thread", 1)] {
        db.fail_insert(table, &src, n).await;
        let (st, _) = call(&r, "POST", &copy, None).await;
        db.clear(table).await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{table} row {n}");
        assert_eq!(ck.other_checkpoint_rows(&src).await, 0, "checkpoints left by a copy failing on {table} row {n}");
    }
    assert_eq!(thread_count(&r).await, json!(1));
    let (st, _) = call(&r, "POST", &copy, None).await;
    assert_eq!(st, StatusCode::OK);
}

/// Upstream's `Threads.prune` deletes thread by thread and prunes `keep_latest` in batches,
/// logging and skipping what fails: 200 with the count of what it pruned.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_prune_skips_the_threads_it_fails_on() {
    let Some((r, db)) = one_database().await else { return };
    let ids = [thread_with_runs(&r).await, thread_with_runs(&r).await, thread_with_runs(&r).await];
    db.fail_delete_of("checkpoints", &ids[1]).await;
    let (st, body) = call(&r, "POST", "/threads/prune", Some(json!({"thread_ids": ids, "strategy": "delete"}))).await;
    db.clear("checkpoints").await;
    assert_eq!((st, body), (StatusCode::OK, json!({"pruned_count": 2})));
    let mut found = Vec::new();
    for id in &ids {
        found.push(call(&r, "GET", &format!("/threads/{id}"), None).await.0);
    }
    assert_eq!(found, [StatusCode::NOT_FOUND, StatusCode::OK, StatusCode::NOT_FOUND]);
    assert_eq!(db.count("SELECT count(*) FROM lgs_run WHERE thread_id = $1", &ids[1]).await, 2);

    let kept = &ids[1];
    let rows = db.checkpoint_rows(kept).await;
    db.fail_delete("checkpoints").await;
    let (st, body) = call(&r, "POST", "/threads/prune", Some(json!({"thread_ids": [kept], "strategy": "keep_latest"}))).await;
    db.clear("checkpoints").await;
    assert_eq!((st, body), (StatusCode::OK, json!({"pruned_count": 0})));
    assert_eq!(db.checkpoint_rows(kept).await, rows);
}

struct FailingSaver {
    inner: Saver,
    armed: Arc<AtomicBool>,
    writes_before_failure: Arc<AtomicUsize>,
    slow: Arc<AtomicBool>,
}

impl FailingSaver {
    fn over(inner: Saver) -> FailingSaver {
        FailingSaver { inner, armed: Default::default(), writes_before_failure: Default::default(), slow: Default::default() }
    }

    fn refuse(&self) -> bool {
        self.armed.load(Ordering::SeqCst) && self.writes_before_failure.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1)).is_err()
    }
}

impl BaseCheckpointSaver for FailingSaver {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, Error>> {
        let inner = self.inner.clone();
        Box::pin(async move { inner.get_tuple(&config).await })
    }

    fn list(&self, config: Option<CheckpointConfig>, filter: Option<Map<String, Value>>, before: Option<CheckpointConfig>, limit: Option<usize>) -> BoxFut<Result<Vec<CheckpointTuple>, Error>> {
        let inner = self.inner.clone();
        Box::pin(async move { inner.list_tuples(config.as_ref(), filter.as_ref(), before.as_ref(), limit).await })
    }

    fn put(&self, config: CheckpointConfig, checkpoint: Checkpoint, metadata: Value, new_versions: IndexMap<String, Value>) -> BoxFut<Result<CheckpointConfig, Error>> {
        if self.refuse() {
            return Box::pin(async { Err(fail("OperationalError", "injected")) });
        }
        let (inner, slow) = (self.inner.clone(), self.slow.load(Ordering::SeqCst));
        Box::pin(async move {
            if slow {
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
            inner.put_checkpoint(&config, checkpoint, &metadata, &new_versions).await
        })
    }

    fn put_writes(&self, config: CheckpointConfig, writes: Vec<(String, Typed)>, task_id: String, task_path: String) -> BoxFut<Result<(), Error>> {
        if self.refuse() {
            return Box::pin(async { Err(fail("OperationalError", "injected")) });
        }
        let inner = self.inner.clone();
        Box::pin(async move { inner.put_writes_typed(&config, &writes, &task_id, &task_path).await })
    }

    fn delete_thread(&self, thread_id: String) -> BoxFut<Result<(), Error>> {
        let inner = self.inner.clone();
        Box::pin(async move { inner.delete_thread(&thread_id).await })
    }

    fn prune(&self, thread_ids: Vec<String>, strategy: PruneStrategy) -> BoxFut<Result<(), Error>> {
        let inner = self.inner.clone();
        Box::pin(async move { inner.prune(&thread_ids, strategy).await })
    }
}

#[tokio::test]
async fn a_copy_failing_part_way_leaves_nothing_in_memory() {
    let inner = Saver::memory();
    let saver = FailingSaver::over(inner.clone());
    let (armed, writes_before_failure) = (saver.armed.clone(), saver.writes_before_failure.clone());
    let mut s = Setup { graphs: graphs(), ..Default::default() };
    s.checkpointer(saver);
    let r = quantum_agent_api::app(config_with(s, &LaunchOptions::parse(Vec::<String>::new()).unwrap()).await.unwrap()).await;
    let src = thread_with_runs(&r).await;
    for n in [0, 1, 2, 3] {
        writes_before_failure.store(n, Ordering::SeqCst);
        armed.store(true, Ordering::SeqCst);
        let (st, _) = call(&r, "POST", &format!("/threads/{src}/copy"), None).await;
        armed.store(false, Ordering::SeqCst);
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "failing after {n} writes");
        let all = inner.list_tuples(None, None, None, None).await.unwrap();
        let others: Vec<&str> = all.iter().map(|t| t.config.thread_id.as_str()).filter(|t| *t != src).collect();
        assert!(others.is_empty(), "checkpoints left by a copy failing after {n} writes: {others:?}");
    }
    assert_eq!(thread_count(&r).await, json!(1));
}

#[tokio::test]
async fn a_copy_given_up_part_way_ends_whole_or_absent_in_memory() {
    let inner = Saver::memory();
    let saver = FailingSaver::over(inner.clone());
    let slow = saver.slow.clone();
    let mut s = Setup { graphs: graphs(), ..Default::default() };
    s.checkpointer(saver);
    let r = quantum_agent_api::app(config_with(s, &LaunchOptions::parse(Vec::<String>::new()).unwrap()).await.unwrap()).await;
    let src = thread_with_runs(&r).await;
    let src_rows = inner.list_tuples(Some(&CheckpointConfig { thread_id: src.clone(), any_ns: true, ..Default::default() }), None, None, None).await.unwrap().len();
    slow.store(true, Ordering::SeqCst);
    let req = Request::builder().method("POST").uri(format!("/threads/{src}/copy")).body(Body::empty()).unwrap();
    assert!(tokio::time::timeout(std::time::Duration::from_millis(250), r.clone().oneshot(req)).await.is_err(), "the copy finished before it was given up");
    let mut left = Vec::new();
    for _ in 0..50 {
        let all = inner.list_tuples(None, None, None, None).await.unwrap();
        let mut by_thread: IndexMap<String, usize> = IndexMap::new();
        for t in all.iter().filter(|t| t.config.thread_id != src) {
            *by_thread.entry(t.config.thread_id.clone()).or_default() += 1;
        }
        left.clear();
        for (id, n) in by_thread {
            let (st, _) = call(&r, "GET", &format!("/threads/{id}"), None).await;
            if st != StatusCode::OK || n != src_rows {
                left.push((id, st, n));
            }
        }
        if left.is_empty() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    panic!("checkpoints without a whole copy (thread, its record, checkpoints of {src_rows}): {left:?}");
}
