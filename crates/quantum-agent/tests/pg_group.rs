//! Group commit of the Postgres saver's saves (`CHECKPOINT_BATCH_DELAY` /
//! `CHECKPOINT_MAX_BATCH_SIZE`, upstream's checkpoint ingestion batches): concurrent saves commit
//! in one transaction, each caller returns only once its save is committed (readable from any
//! connection), and a batch that fails gives each caller its own result. Needs `LG_PG_URI`;
//! skipped without it.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use indexmap::IndexMap;
use quantum_agent::checkpoint::base::{Checkpoint, CheckpointConfig};
use quantum_agent::checkpoint::serde::Typed;
use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use quantum_agent_checkpoint_postgres::saver::{DEFAULT_BATCH_DELAY, PgSaver, Window};
use serde_json::{Value, json};

static SETUP: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn saver(uri: &str, delay: Duration, max: usize, window: Window) -> Saver {
    let pg = PgSaver::connect(uri, 2).await.expect("connect").with_max_connections(8).with_batching(delay, max, 4).with_window(window);
    {
        let _g = SETUP.lock().await;
        pg.setup().await.expect("setup");
    }
    Saver::new(pg)
}

async fn admin(uri: &str) -> tokio_postgres::Client {
    let (c, conn) = tokio_postgres::connect(uri, tokio_postgres::NoTls).await.expect("admin connect");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    c
}

fn checkpoint(id: &str) -> (Checkpoint, IndexMap<String, Value>) {
    let mut cp = Checkpoint { v: 4, id: id.to_string(), ts: "2026-11-25T00:00:00+00:00".into(), ..Default::default() };
    cp.channel_values.insert("msgs".into(), Typed::msgpack(&json!([1, 2, 3])));
    cp.channel_values.insert("n".into(), Typed::msgpack(&json!(7)));
    let mut nv = IndexMap::new();
    nv.insert("msgs".to_string(), json!("00000000000000000000000000000001.0"));
    nv.insert("n".to_string(), json!("00000000000000000000000000000001.0"));
    cp.channel_versions = nv.clone().into_iter().collect();
    (cp, nv)
}

/// The transactions (`xmin`) that wrote these threads' rows of `table`.
async fn xmins(c: &tokio_postgres::Client, table: &str, threads: &[String]) -> usize {
    let row = c.query_one(&format!("SELECT count(DISTINCT xmin::text)::bigint FROM {table} WHERE thread_id = ANY($1)"), &[&threads]).await.unwrap();
    row.get::<_, i64>(0) as usize
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_saves_commit_in_one_transaction_and_are_durable_on_return() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    // a wide window so that every save of the burst lands in one batch
    let s = saver(&uri, Duration::from_millis(200), 1000, Window::Shared).await;
    let a = admin(&uri).await;
    let threads: Vec<String> = (0..24).map(|_| uuid::Uuid::new_v4().to_string()).collect();
    let all = Arc::new(tokio::sync::Barrier::new(threads.len()));
    let tasks: Vec<_> = threads
        .iter()
        .cloned()
        .map(|t| {
            let (s, uri, all) = (s.clone(), uri.clone(), all.clone());
            tokio::spawn(async move {
                let id = uuid::Uuid::new_v4().to_string();
                let (cp, nv) = checkpoint(&id);
                s.put_checkpoint(&CheckpointConfig::new(&t, "", None), cp, &json!({"step": 1}), &nv).await.expect("put");
                // committed on return: another connection sees it
                let c = admin(&uri).await;
                let n: i64 = c.query_one("SELECT count(*) FROM checkpoints WHERE thread_id = $1 AND checkpoint_id = $2", &[&t, &id]).await.unwrap().get(0);
                assert_eq!(n, 1, "checkpoint of {t} not visible after put returned");
                let b: i64 = c.query_one("SELECT count(*) FROM checkpoint_blobs WHERE thread_id = $1", &[&t]).await.unwrap().get(0);
                assert_eq!(b, 1, "blob of {t}");
                // the writes in a second burst
                all.wait().await;
                let cfg = CheckpointConfig::new(&t, "", Some(&id));
                let w = vec![("msgs".to_string(), Typed::msgpack(&json!(["w"]))), ("__error__".to_string(), Typed::msgpack(&json!("e")))];
                s.put_writes_typed(&cfg, &w, "task-1", "~__pregel_pull, a").await.expect("put_writes");
                let n: i64 = c.query_one("SELECT count(*) FROM checkpoint_writes WHERE thread_id = $1", &[&t]).await.unwrap().get(0);
                assert_eq!(n, 2, "writes of {t} not visible after put_writes returned");
                let got = s.get_tuple(&cfg).await.unwrap().expect("tuple");
                assert_eq!(got.pending_writes.len(), 2);
                assert_eq!(got.checkpoint.channel_values.len(), 2);
            })
        })
        .collect();
    for t in tasks {
        t.await.unwrap();
    }
    // the first save of a burst finds no other in flight and commits at once, the rest in one batch
    let n = xmins(&a, "checkpoints", &threads).await;
    assert!(n <= 2, "24 concurrent puts: {n} transactions");
    assert_eq!(xmins(&a, "checkpoint_blobs", &threads).await, n);
    let n = xmins(&a, "checkpoint_writes", &threads).await;
    assert!(n <= 2, "24 concurrent put_writes: {n} transactions");

    // CHECKPOINT_MAX_BATCH_SIZE closes a batch: 24 saves at most 5 a batch
    let s = saver(&uri, Duration::from_millis(200), 5, Window::Shared).await;
    let threads: Vec<String> = (0..24).map(|_| uuid::Uuid::new_v4().to_string()).collect();
    let tasks: Vec<_> = threads
        .iter()
        .cloned()
        .map(|t| {
            let s = s.clone();
            tokio::spawn(async move {
                let (cp, nv) = checkpoint(&uuid::Uuid::new_v4().to_string());
                s.put_checkpoint(&CheckpointConfig::new(&t, "", None), cp, &json!({}), &nv).await.expect("put");
            })
        })
        .collect();
    for t in tasks {
        t.await.unwrap();
    }
    let n = xmins(&a, "checkpoints", &threads).await;
    assert!((5..=24).contains(&n), "{n} transactions for 24 puts at most 5 a batch");
}

/// A batch the database rejects is retried save by save: the bad save fails alone, the others
/// commit; two saves of one row in a batch (which one statement cannot do) both succeed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_batch_gives_each_caller_its_own_result() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let s = saver(&uri, Duration::from_millis(200), 1000, Window::Shared).await;
    let good: Vec<String> = (0..6).map(|_| uuid::Uuid::new_v4().to_string()).collect();
    let mut tasks = Vec::new();
    for t in good.iter().cloned() {
        let s = s.clone();
        tasks.push(tokio::spawn(async move {
            let (cp, nv) = checkpoint(&uuid::Uuid::new_v4().to_string());
            s.put_checkpoint(&CheckpointConfig::new(&t, "", None), cp, &json!({}), &nv).await.map(|_| ())
        }));
    }
    // a text value Postgres refuses (NUL)
    {
        let s = s.clone();
        tasks.push(tokio::spawn(async move {
            let (cp, nv) = checkpoint(&uuid::Uuid::new_v4().to_string());
            s.put_checkpoint(&CheckpointConfig::new("bad\0thread", "", None), cp, &json!({}), &nv).await.map(|_| ())
        }));
    }
    // the same special write twice in one batch
    let dup = uuid::Uuid::new_v4().to_string();
    for v in ["first", "second"] {
        let (s, dup) = (s.clone(), dup.clone());
        tasks.push(tokio::spawn(async move {
            let cfg = CheckpointConfig::new(&dup, "", Some("c1"));
            s.put_writes_typed(&cfg, &[("__error__".to_string(), Typed::msgpack(&json!(v)))], "t", "").await
        }));
    }
    let mut results = Vec::new();
    for t in tasks {
        results.push(t.await.unwrap());
    }
    for r in &results[..6] {
        r.as_ref().expect("a good save in a failed batch");
    }
    let e = results[6].as_ref().expect_err("the bad save fails");
    assert_eq!(e.kind(), "CheckpointSaverError");
    assert!(!quantum_agent::checkpoint::base::is_transient(e));
    results[7].as_ref().expect("dup write 1");
    results[8].as_ref().expect("dup write 2");
    for t in &good {
        assert!(s.get_tuple(&CheckpointConfig::new(t, "", None)).await.unwrap().is_some(), "{t}");
    }
    let a = admin(&uri).await;
    let n: i64 = a.query_one("SELECT count(*) FROM checkpoint_writes WHERE thread_id = $1", &[&dup]).await.unwrap().get(0);
    assert_eq!(n, 1);
}

fn chain() -> Arc<Graph> {
    let mut g = StateGraph::new([("n", Reducer::Add)]);
    for (a, b) in [("a", "b"), ("b", "c")] {
        g.add_node(a, node_fn(|_, _| async move { Ok(vec![("n".to_string(), CVal::json(json!([1])))]) })).unwrap();
        g.add_edge(a, b).unwrap();
    }
    g.add_node("c", node_fn(|_, _| async move { Ok(vec![("n".to_string(), CVal::json(json!([1])))]) })).unwrap();
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

/// The library's window: a run alone never waits it (a 10 s window would hold each of the run's
/// saves).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_librarys_lone_run_does_not_wait_the_window() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let s = saver(&uri, Duration::from_secs(10), 1000, Window::Shared).await;
    let t = uuid::Uuid::new_v4().to_string();
    let t0 = Instant::now();
    invoke(&chain(), &s, &t, Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
    assert_eq!(quantum_agent::stream::state_json(&get_state(&chain(), &s, &t, None, false).await.unwrap().values)["n"], json!([1, 1, 1]));
}

/// The server's window (upstream's ingestion loop): every batch waits it, so a run alone commits
/// its tasks' writes together with checkpoints. START -> a -> b -> c saves 5 checkpoints and 4
/// tasks' writes; with nodes far faster than the window the writes join the input checkpoint's
/// batch and each later checkpoint (chained on the one before) commits alone: 5 transactions,
/// none with writes only (each save alone: 9). Everything is committed when the run returns.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_servers_lone_run_commits_its_writes_with_checkpoints() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let s = saver(&uri, Duration::from_millis(500), 1000, Window::Always).await;
    let a = admin(&uri).await;
    let t = uuid::Uuid::new_v4().to_string();
    invoke(&chain(), &s, &t, Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    let count = async |sql: &str| a.query_one(sql, &[&t]).await.unwrap().get::<_, i64>(0);
    assert_eq!(count("SELECT count(*) FROM checkpoints WHERE thread_id = $1").await, 5);
    assert_eq!(count("SELECT count(*) FROM checkpoint_writes WHERE thread_id = $1").await, 7);
    let txns = count(
        "SELECT count(DISTINCT x)::bigint FROM (SELECT xmin::text x FROM checkpoints WHERE thread_id = $1
         UNION ALL SELECT xmin::text FROM checkpoint_writes WHERE thread_id = $1) u",
    )
    .await;
    let writes_only = count(
        "SELECT count(DISTINCT xmin::text)::bigint FROM checkpoint_writes w WHERE thread_id = $1
         AND NOT EXISTS (SELECT 1 FROM checkpoints c WHERE c.thread_id = $1 AND c.xmin::text = w.xmin::text)",
    )
    .await;
    assert_eq!((txns, writes_only), (5, 0), "(transactions, of them writes only)");
    assert_eq!(quantum_agent::stream::state_json(&get_state(&chain(), &s, &t, None, false).await.unwrap().values)["n"], json!([1, 1, 1]));
}

/// A step of two tasks: `charge` (a side effect) finishes at once, `flaky` runs on; the process
/// dies while `flaky` runs. With the server's window `charge`'s writes are committed within the
/// window, not held for the step's checkpoint (which waits for `flaky`): resuming the thread runs
/// `flaky` only. The process's death: its runtime shut down, every save in flight dropped.
#[test]
fn a_crash_after_a_task_finished_does_not_run_it_again() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let charges = Arc::new(AtomicUsize::new(0));
    let graph = |charges: Arc<AtomicUsize>, crash: Option<std::sync::mpsc::Sender<()>>| {
        let mut g = StateGraph::new([("charged", Reducer::Last), ("flaky", Reducer::Last)]);
        let c = charges.clone();
        g.add_node(
            "charge",
            node_fn(move |_, _| {
                c.fetch_add(1, Ordering::SeqCst);
                async move { Ok(vec![("charged".to_string(), CVal::json(json!(true)))]) }
            }),
        )
        .unwrap();
        let crash = std::sync::Mutex::new(crash);
        g.add_node(
            "flaky",
            node_fn(move |_, _| {
                let (charges, crash) = (charges.clone(), crash.lock().unwrap().take());
                async move {
                    if let Some(crash) = crash {
                        while charges.load(Ordering::SeqCst) == 0 {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        let _ = crash.send(());
                        std::future::pending::<()>().await;
                    }
                    Ok(vec![("flaky".to_string(), CVal::json(json!("ok")))])
                }
            }),
        )
        .unwrap();
        for n in ["charge", "flaky"] {
            g.add_edge(START, n).unwrap();
            g.add_edge(n, END).unwrap();
        }
        Arc::new(g.compile(CompileOpts::default()).unwrap())
    };
    let rt = || tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let t = uuid::Uuid::new_v4().to_string();
    let (crash, crashed) = std::sync::mpsc::channel();
    let first = rt();
    first.spawn({
        let (uri, t, g) = (uri.clone(), t.clone(), graph(charges.clone(), Some(crash)));
        async move {
            let s = saver(&uri, DEFAULT_BATCH_DELAY, 1000, Window::Always).await;
            let _ = invoke(&g, &s, &t, Input::Value(json!({})), &RunOpts::default(), &mut |_| {}).await;
        }
    });
    crashed.recv_timeout(Duration::from_secs(60)).expect("the run reached the crash");
    first.shutdown_background();
    rt().block_on(async {
        let s = saver(&uri, DEFAULT_BATCH_DELAY, 1000, Window::Always).await;
        let g = graph(charges.clone(), None);
        invoke(&g, &s, &t, Input::None, &RunOpts::default(), &mut |_| {}).await.unwrap();
        let st = quantum_agent::stream::state_json(&get_state(&g, &s, &t, None, false).await.unwrap().values);
        assert_eq!((&st["charged"], &st["flaky"]), (&json!(true), &json!("ok")));
    });
    assert_eq!(charges.load(Ordering::SeqCst), 1, "charge ran again on resume");
}
