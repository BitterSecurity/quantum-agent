//! `list(config, before=…)` with a `before` config that names no checkpoint. Upstream's
//! `PostgresSaver` and `SqliteSaver` compare `checkpoint_id < NULL` and list nothing;
//! `InMemorySaver` skips the filter and lists every checkpoint. A `before` id that names no
//! stored checkpoint still lists the older ids (a string comparison) on every saver; an empty id
//! is no id to `InMemorySaver` (a falsy value) and an id like any other to the SQL savers.
//! Postgres needs `LG_PG_URI` (a database with the upstream schema), otherwise it is skipped.

use std::sync::Arc;

use quantum_agent::checkpoint::base::CheckpointConfig;
use quantum_agent::prelude::*;
use serde_json::json;

fn graph() -> Arc<Graph> {
    let mut g = StateGraph::new([("x", Reducer::Last)]);
    g.add_node("a", node_fn(|_, _| async { Ok(vec![("x".to_string(), CVal::json(json!(2)))]) })).unwrap();
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

/// Saves three checkpoints on a new thread; the listed counts for a `before` with no id, one with
/// an id older than all and one with an id newer than all. `empty_id_lists_all`: the saver treats an
/// empty `before` id as no id (`InMemorySaver`).
async fn counts(saver: Saver, empty_id_lists_all: bool) -> (usize, usize, usize) {
    let thread = uuid::Uuid::new_v4().to_string();
    invoke(&graph(), &saver, &thread, Input::Value(json!({"x": 1})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    let cfg = CheckpointConfig::new(&thread, "", None);
    let n = |before: CheckpointConfig| {
        let (saver, cfg) = (saver.clone(), cfg.clone());
        async move { saver.list_tuples(Some(&cfg), None, Some(&before), None).await.unwrap().len() }
    };
    assert_eq!(saver.list_tuples(Some(&cfg), None, None, None).await.unwrap().len(), 3);
    let empty = n(CheckpointConfig::new(&thread, "", Some(""))).await;
    assert_eq!(empty, if empty_id_lists_all { 3 } else { 0 });
    (
        n(CheckpointConfig::new(&thread, "", None)).await,
        n(CheckpointConfig::new(&thread, "", Some("00000000-0000-0000-0000-000000000000"))).await,
        n(CheckpointConfig::new(&thread, "", Some("ffffffff-ffff-ffff-ffff-ffffffffffff"))).await,
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_lists_everything_before_a_config_without_an_id() {
    assert_eq!(counts(Saver::memory(), true).await, (3, 0, 3));
}

#[tokio::test(flavor = "multi_thread")]
async fn sqlite_lists_nothing_before_a_config_without_an_id() {
    let path = std::env::temp_dir().join(format!("lg-list-before-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let saver = Saver::new(quantum_agent_checkpoint_sqlite::SqliteSaver::open(path.to_str().unwrap()).unwrap());
    assert_eq!(counts(saver, false).await, (0, 0, 3));
    let _ = std::fs::remove_file(&path);
}

#[tokio::test(flavor = "multi_thread")]
async fn postgres_lists_nothing_before_a_config_without_an_id() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let pg = quantum_agent_checkpoint_postgres::PgSaver::connect(&uri, 2).await.expect("connect");
    pg.setup().await.expect("setup");
    assert_eq!(counts(Saver::new(pg), false).await, (0, 0, 3));
}
