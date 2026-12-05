//! `PostgresSaver.prune(strategy="keep_latest")` as upstream's `_keep_latest`: each namespace keeps
//! its latest checkpoint, a finished subgraph call's namespace goes with the root checkpoint it
//! started from, and a thread that uses a `DeltaChannel` is refused. Needs `LG_PG_URI`.
use std::sync::Arc;

use quantum_agent::checkpoint::base::PruneStrategy;
use quantum_agent::graph::{NodeFn, SubCheckpointer};
use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use quantum_agent_checkpoint_postgres::PgSaver;
use serde_json::json;

fn add(name: &'static str) -> NodeFn {
    node_fn(move |_, _| async move { Ok(vec![("log".to_string(), CVal::json(json!([name])))]) })
}

async fn run(g: &Arc<Graph>, saver: &Saver, thread: &str, input: serde_json::Value) {
    invoke(g, saver, thread, Input::Value(input), &RunOpts::default(), &mut |_| {}).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn keep_latest_like_upstream() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let pg = PgSaver::connect(&uri, 1).await.expect("connect");
    pg.setup().await.expect("setup");
    let pg = Arc::new(pg);
    let saver = Saver::from_arc(pg.clone());

    // a graph with an inherited-checkpointer subgraph: each call has its own namespace
    let mut sub = StateGraph::new([("log", Reducer::Add)]);
    sub.add_node("s", add("s")).unwrap();
    sub.add_edge(START, "s").unwrap();
    let sub = Arc::new(sub.compile(CompileOpts::default()).unwrap());
    let mut g = StateGraph::new([("log", Reducer::Add)]);
    g.add_node("a", add("a")).unwrap();
    g.add_subgraph("sub", sub, SubCheckpointer::Inherit, NodeOpts::default()).unwrap();
    g.add_edge(START, "a").unwrap();
    g.add_edge("a", "sub").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let t = uuid::Uuid::new_v4().to_string();
    run(&g, &saver, &t, json!({"log": []})).await;
    run(&g, &saver, &t, json!({"log": ["again"]})).await;
    let before = get_state(&g, &saver, &t, None, false).await.unwrap().values_json();
    pg.prune(&[t.clone()], PruneStrategy::KeepLatest).await.expect("prune");
    // the root keeps one checkpoint, without a parent
    let root = saver.list(&t, "", None, None, None).await.unwrap();
    assert_eq!(root.len(), 1);
    assert!(root[0].parent.is_none());
    // both subgraph calls started from a root checkpoint that is gone: their namespaces go too
    let (client, conn) = tokio_postgres::connect(&uri, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    let nss: Vec<String> = client
        .query("SELECT DISTINCT checkpoint_ns FROM checkpoints WHERE thread_id = $1", &[&t])
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    assert_eq!(nss, vec![String::new()]);
    // the latest state is unchanged
    assert_eq!(get_state(&g, &saver, &t, None, false).await.unwrap().values_json(), before);

    // a DeltaChannel thread is refused (NotImplementedError), nothing deleted
    let mut d = StateGraph::new([("log", Channel::delta(Arc::new(|s: &CVal, ws: &[CVal]| {
        let mut out = s.to_value().as_array().cloned().unwrap_or_default();
        for w in ws {
            out.extend(w.to_value().as_array().cloned().unwrap_or_default());
        }
        Ok(CVal::json(json!(out)))
    }), CVal::json(json!([])), 50).unwrap())]);
    d.add_node("a", add("a")).unwrap();
    d.add_edge(START, "a").unwrap();
    let d = Arc::new(d.compile(CompileOpts::default()).unwrap());
    let td = uuid::Uuid::new_v4().to_string();
    run(&d, &saver, &td, json!({"log": []})).await;
    run(&d, &saver, &td, json!({"log": []})).await;
    let n_before = saver.list(&td, "", None, None, None).await.unwrap().len();
    let e = pg.prune(&[td.clone()], PruneStrategy::KeepLatest).await.unwrap_err();
    assert_eq!(e.kind(), "NotImplementedError");
    assert_eq!(e.str_py(), format!("keep_latest can't prune threads that use a DeltaChannel: {td}"));
    assert_eq!(saver.list(&td, "", None, None, None).await.unwrap().len(), n_before);
}
