//! Graphs run on a metadata-encrypting checkpointer (`Saver::encrypted`), as the server wraps its saver
//! with `QUANTUM_AGENT_ENCRYPT_CHECKPOINT_METADATA=1`: every engine path (puts, writes, delta-channel
//! history, resumed threads) goes through the wrapper. 2026-11-24: the engine's `put_writes` and
//! `delta_channel_history` were not handled by the wrapper and panicked in the prod soak.

use std::sync::Arc;

use quantum_agent::checkpoint::serde::encrypted::MetaCodec;
use quantum_agent::graph::StateKey;
use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use serde_json::{Value, json};

/// Marks the run's extras (`secret`) on the way in and restores them on the way out.
struct Seal;
impl MetaCodec for Seal {
    fn encrypt_meta(&self, meta: &mut Value) {
        if let Some(m) = meta.as_object_mut()
            && let Some(v) = m.remove("secret")
        {
            m.insert("secret_sealed".into(), v);
        }
    }
    fn decrypt_meta(&self, meta: &mut Value) {
        if let Some(m) = meta.as_object_mut()
            && let Some(v) = m.remove("secret_sealed")
        {
            m.insert("secret".into(), v);
        }
    }
}

fn graph(delta: bool) -> Arc<Graph> {
    let log = if delta { Channel::delta_list_add(3).unwrap() } else { Channel::list_add() };
    let state: Vec<(String, StateKey)> = vec![("log".to_string(), log.into())];
    let mut g = StateGraph::new(state);
    for (n, next) in [("a", "b"), ("b", END)] {
        let v = n.to_string();
        g.add_node(n, node_fn(move |_i: NodeInput, _c: NodeCtx| {
            let v = v.clone();
            async move { Ok::<_, Fail>(vec![("log".to_string(), CVal::json(json!([v])))]) }
        }))
        .unwrap();
        g.add_edge(n, next).unwrap();
    }
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn graphs_run_on_an_encrypting_saver() {
    for delta in [false, true] {
        for d in [Durability::Sync, Durability::Async, Durability::Exit] {
            let inner = Saver::new(quantum_agent::checkpoint::memory::MemorySaver::default());
            let saver = Saver::encrypted(inner.clone(), Arc::new(Seal));
            let g = graph(delta);
            let mut md = serde_json::Map::new();
            md.insert("secret".into(), json!("s3cret"));
            let opts = RunOpts { durability: d, metadata: Some(md), ..Default::default() };
            // two runs on one thread: the second loads the first's checkpoints (and delta history)
            for _ in 0..2 {
                invoke(&g, &saver, "t", Input::Value(json!({"log": ["s"]})), &opts, &mut |_| {}).await.unwrap_or_else(|e| panic!("{delta} {d:?}: {}", e.repr()));
            }
            let st = get_state(&g, &saver, "t", None, false).await.unwrap();
            let values = quantum_agent::stream::state_json(&st.values);
            assert_eq!(values["log"].as_array().unwrap().len(), 6, "{delta} {d:?}: {values}");
            // the wrapped saver holds the sealed form, the wrapper reads it back
            let raw = inner.latest("t", "").await.unwrap().unwrap();
            assert!(raw.meta.get("secret").is_none() && raw.meta.get("secret_sealed").is_some(), "{delta} {d:?}: {}", raw.meta);
            assert_eq!(saver.latest("t", "").await.unwrap().unwrap().meta["secret"], "s3cret");
        }
    }
}
