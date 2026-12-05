//! A Postgres restart (here: every connection of the database terminated by the server) does not
//! leave the checkpointer or the store broken: the next use reconnects, a failure on the way is a
//! `Fail` that `checkpoint::is_transient` recognizes, never a panic. Needs `LG_PG_URI`; skipped
//! without it.
use std::sync::Arc;

use quantum_agent::checkpoint::base::{CheckpointConfig, is_transient};
use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use quantum_agent::store::base::Store;
use quantum_agent_checkpoint_postgres::PgSaver;
use quantum_agent_checkpoint_postgres::store::{PostgresStore, VectorOptions};
use serde_json::{Map, json};

/// Terminate every other connection to the database, as a server restart does.
async fn terminate_others(uri: &str) {
    let (client, conn) = tokio_postgres::connect(uri, tokio_postgres::NoTls).await.expect("admin connect");
    let h = tokio::spawn(async move {
        let _ = conn.await;
    });
    client
        .execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()", &[])
        .await
        .expect("terminate");
    drop(client);
    let _ = h.await;
    // the clients' driver tasks see the closed sockets
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
}

/// `f` once; a failure must be transient, and then the retry must succeed.
async fn once_or_transient<T, F, Fut>(mut f: F) -> T
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, quantum_agent::checkpoint::value::Error>>,
{
    match f().await {
        Ok(v) => v,
        Err(e) => {
            assert!(is_transient(&e), "not transient: {} {}", e.kind(), e.str_py());
            f().await.expect("after reconnect")
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn checkpointer_survives_restart() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let pg = PgSaver::connect(&uri, 2).await.expect("connect");
    pg.setup().await.expect("setup");
    let saver = Saver::new(pg);
    let mut g = StateGraph::new([("n", Reducer::Add)]);
    g.add_node("a", node_fn(|_, _| async move { Ok(vec![("n".to_string(), CVal::json(json!([1])))]) })).unwrap();
    g.add_edge(START, "a").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let thread = uuid::Uuid::new_v4().to_string();
    invoke(&g, &saver, &thread, Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();

    terminate_others(&uri).await;
    // reads: the legacy methods do not panic; the try_ methods reconnect
    let cfg = CheckpointConfig::new(&thread, "", None);
    let t = once_or_transient(|| saver.get_tuple(&cfg)).await;
    assert!(t.is_some());
    terminate_others(&uri).await;
    let _ = saver.latest(&thread, "").await;
    assert!(saver.latest(&thread, "").await.unwrap().is_some());
    // a run after the restart
    terminate_others(&uri).await;
    let opts = RunOpts::default();
    if let Err(e) = invoke(&g, &saver, &thread, Input::Value(json!({"n": []})), &opts, &mut |_| {}).await {
        assert!(e.is_transient(), "not transient: {} {}", e.kind(), e.str_py());
        invoke(&g, &saver, &thread, Input::Value(json!({"n": []})), &opts, &mut |_| {}).await.expect("after reconnect");
    }
    assert_eq!(get_state(&g, &saver, &thread, None, false).await.unwrap().values_json(), json!({"n": [1, 1]}));
    let hist = saver.list(&thread, "", None, None, None).await.unwrap();
    assert!(hist.len() >= 6);
    let _ = saver.delete_thread(&thread).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn store_survives_restart() {
    let Ok(uri) = std::env::var("LG_STORE_PG_URI") else {
        eprintln!("LG_STORE_PG_URI not set: skipped");
        return;
    };
    let s = PostgresStore::connect(&uri, 2, None, VectorOptions::default(), None).await.expect("connect");
    s.setup(None).await.expect("setup");
    let store = Store::new(s);
    let ns = vec!["reconnect".to_string(), uuid::Uuid::new_v4().to_string()];
    let mut v = Map::new();
    v.insert("x".into(), json!(1));
    store.put(&ns, "k", v.clone(), Default::default(), None).await.unwrap();
    terminate_others(&uri).await;
    let got = once_or_transient(|| store.get(&ns, "k")).await;
    assert_eq!(got.map(|i| i.value), Some(v.clone()));
    terminate_others(&uri).await;
    once_or_transient(|| store.put(&ns, "k2", v.clone(), Default::default(), None)).await;
    assert!(store.get(&ns, "k2").await.unwrap().is_some());
}
