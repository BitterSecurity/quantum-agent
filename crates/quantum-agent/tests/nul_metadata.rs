//! NUL in run metadata recorded with the server's merge, as upstream's server runtimes record it
//!: the in-memory runtime's
//! `InMemorySaver.put` removes NUL from top-level strings; the Postgres runtime encodes the
//! checkpoints and metadata it writes with `json_dumpb`, so NUL and the text `\u0000` read back as
//! U+FFFD. Postgres needs `LG_PG_URI`, otherwise it is skipped.

use std::sync::Arc;

use quantum_agent::checkpoint::base::CheckpointConfig;
use quantum_agent::pregel::MetadataMerge;
use quantum_agent::prelude::*;
use serde_json::{Map, Value, json};

fn graph() -> Arc<Graph> {
    let mut g = StateGraph::new([("x", Reducer::Last)]);
    g.add_node("a", node_fn(|_, _| async { Ok(vec![("x".to_string(), CVal::json(json!(2)))]) })).unwrap();
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

async fn nul_run_checkpoint_metadata(saver: &Saver) -> (String, Vec<Value>) {
    let thread = uuid::Uuid::new_v4().to_string();
    let md = json!({"u": "a\u{0}b", "nested": {"k": "c\u{0}d"}, "lit": "\\u0000", "k\u{0}ey": "v"});
    let opts = RunOpts { metadata: md.as_object().cloned(), metadata_merge: MetadataMerge::Server, ..Default::default() };
    invoke(&graph(), saver, &thread, Input::Value(json!({"x": 1})), &opts, &mut |_| {}).await.unwrap();
    let all = saver.list_tuples(Some(&CheckpointConfig::new(&thread, "", None)), None, None, None).await.unwrap();
    (thread, all.into_iter().map(|t| t.metadata).collect())
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_removes_nul_from_top_level_metadata_strings() {
    let saver = Saver::memory();
    let (thread, metadata) = nul_run_checkpoint_metadata(&saver).await;
    assert_eq!(metadata.len(), 3);
    for m in &metadata {
        assert_eq!((&m["u"], &m["nested"], &m["lit"], &m["k\u{0}ey"]), (&json!("ab"), &json!({"k": "c\u{0}d"}), &json!("\\u0000"), &json!("v")), "{m}");
    }
    let filter: Map<String, Value> = json!({"nested": {"k": "c\u{0}d"}}).as_object().cloned().unwrap();
    assert_eq!(saver.list_tuples(Some(&CheckpointConfig::new(&thread, "", None)), Some(&filter), None, None).await.unwrap().len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn postgres_server_json_reads_nul_back_as_the_replacement_character() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let pg = quantum_agent_checkpoint_postgres::PgSaver::connect(&uri, 2).await.expect("connect").with_server_json();
    pg.setup().await.expect("setup");
    let (_, metadata) = nul_run_checkpoint_metadata(&Saver::new(pg)).await;
    assert_eq!(metadata.len(), 3);
    for m in &metadata {
        assert_eq!((&m["u"], &m["nested"], &m["lit"], &m["k\u{fffd}ey"]), (&json!("a\u{fffd}b"), &json!({"k": "c\u{fffd}d"}), &json!("\\ufffd"), &json!("v")), "{m}");
    }
}
