//! Run metadata on checkpoints under each [`MetadataMerge`].

use std::sync::Arc;

use quantum_agent::checkpoint::base::CheckpointConfig;
use quantum_agent::graph::SubCheckpointer;
use quantum_agent::pregel::{MetadataMerge, bulk_update_state_with};
use quantum_agent::prelude::*;
use quantum_agent::types::StateUpdate;
use serde_json::{Map, Value, json};

fn run_metadata() -> Map<String, Value> {
    serde_json::from_value(json!({
        "user": "u\u{0}1",
        "n": 2,
        "f": 0.5,
        "ok": true,
        "nested": {"a": 1},
        "list": [1, 2],
        "none": null,
        "__hidden": "h",
        "thread_id": "t",
    }))
    .unwrap()
}

fn graph() -> Arc<Graph> {
    let mut sub = StateGraph::new([("x", Reducer::Last)]);
    sub.add_node("inner", node_fn(|_, _| async { Ok(vec![]) })).unwrap();
    sub.add_edge(START, "inner").unwrap();
    let sub = Arc::new(sub.compile(CompileOpts::default()).unwrap());
    let mut g = StateGraph::new([("x", Reducer::Last)]);
    g.add_subgraph("sub", sub, SubCheckpointer::Inherit, NodeOpts::default()).unwrap();
    g.add_edge(START, "sub").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

/// The metadata of the run's last root checkpoint and of a checkpoint of its subgraph.
async fn metadata_after_run(merge: MetadataMerge) -> (Map<String, Value>, Map<String, Value>) {
    let g = graph();
    let saver = Saver::memory();
    let opts = RunOpts { metadata: Some(run_metadata()), metadata_merge: merge, ..Default::default() };
    invoke(&g, &saver, "t", Input::Value(json!({"x": 1})), &opts, &mut |_| {}).await.unwrap();
    let all = saver.list_tuples(Some(&CheckpointConfig { any_ns: true, ..CheckpointConfig::new("t", "", None) }), None, None, None).await.unwrap();
    let obj = |v: &Value| v.as_object().cloned().unwrap();
    let root = all.iter().find(|t| t.config.checkpoint_ns.is_empty()).map(|t| obj(&t.metadata)).unwrap();
    let sub = all.iter().find(|t| !t.config.checkpoint_ns.is_empty()).map(|t| obj(&t.metadata)).unwrap();
    (root, sub)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_library_saver_records_scalar_run_metadata_only() {
    let (root, sub) = metadata_after_run(MetadataMerge::Saver).await;
    for m in [&root, &sub] {
        assert_eq!(m["user"], "u1");
        assert_eq!(m["n"], 2);
        assert_eq!(m["f"], 0.5);
        assert_eq!(m["ok"], true);
        for k in ["nested", "list", "none", "__hidden", "thread_id"] {
            assert!(!m.contains_key(k), "{k} recorded: {m:?}");
        }
    }
    // a subgraph's task keys are not recorded; its parents still are (the loop's own key)
    for k in ["checkpoint_ns", "checkpoint_map", "langgraph_step", "langgraph_node", "langgraph_triggers", "langgraph_path", "langgraph_checkpoint_ns"] {
        assert!(!sub.contains_key(k), "{k} recorded: {sub:?}");
    }
    assert!(sub["parents"].as_object().is_some_and(|p| p.contains_key("")), "{sub:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_server_merge_records_every_run_metadata_value() {
    let (root, sub) = metadata_after_run(MetadataMerge::Server).await;
    for m in [&root, &sub] {
        assert_eq!(m["nested"], json!({"a": 1}));
        assert_eq!(m["list"], json!([1, 2]));
        assert_eq!(m["thread_id"], "t");
    }
    assert!(sub["checkpoint_ns"].as_str().is_some_and(|ns| ns.starts_with("sub:")), "{sub:?}");
    assert_eq!(sub["langgraph_node"], "sub");
}

// Upstream's `bulk_update_state` passes the config only to its first superstep; later ones get
// the config `put` returned, whose thread and checkpoint ids the library savers' merge leaves out
// (`EXCLUDED_METADATA_KEYS`).
#[tokio::test(flavor = "multi_thread")]
async fn a_bulk_update_records_run_metadata_on_its_first_superstep_only() {
    let g = graph();
    let saver = Saver::memory();
    invoke(&g, &saver, "t", Input::Value(json!({"x": 1})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    let update = |x| vec![StateUpdate { values: Some(NodeOut::Update(vec![("x".into(), CVal::json(json!(x)))])), ..Default::default() }];
    bulk_update_state_with(&g, &saver, "t", None, vec![update(2), update(3), update(4)], Some(run_metadata()), MetadataMerge::Saver).await.unwrap();
    let all = saver.list_tuples(Some(&CheckpointConfig::new("t", "", None)), None, None, Some(3)).await.unwrap();
    let metadata: Vec<Value> = all.into_iter().rev().map(|t| t.metadata).collect();
    assert_eq!(metadata[0]["user"], "u1");
    for m in &metadata[1..] {
        let keys: Vec<&str> = m.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, ["source", "step", "parents"], "{m}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_state_update_merges_its_metadata_as_asked() {
    let g = graph();
    let saver = Saver::memory();
    invoke(&g, &saver, "t", Input::Value(json!({"x": 1})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    let update = || vec![vec![StateUpdate { values: Some(NodeOut::Update(vec![("x".into(), CVal::json(json!(2)))])), ..Default::default() }]];
    for (merge, nested) in [(MetadataMerge::Saver, None), (MetadataMerge::Server, Some(json!({"a": 1})))] {
        bulk_update_state_with(&g, &saver, "t", None, update(), Some(run_metadata()), merge).await.unwrap();
        let m = get_state(&g, &saver, "t", None, false).await.unwrap().metadata.unwrap();
        assert_eq!(m["source"], "update");
        assert_eq!(m["n"], 2);
        assert_eq!(m.get("nested").cloned(), nested, "{merge:?}");
    }
}
