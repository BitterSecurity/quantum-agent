//! A failing checkpointer fails the run (upstream re-raises a background save's exception when
//! the loop exits), in every durability mode; delta-channel graphs wait for their writes only.
use std::sync::Arc;

use quantum_agent::graph::StateKey;
use quantum_agent::prelude::*;
use serde_json::json;

fn graph(delta: bool) -> Arc<Graph> {
    let log = if delta { Channel::delta_list_add(3).unwrap() } else { Channel::list_add() };
    let state: Vec<(String, StateKey)> = vec![("log".to_string(), log.into())];
    let mut g = StateGraph::new(state);
    g.add_node("a", node_fn(|_i: NodeInput, _c: NodeCtx| async move { Ok::<_, Fail>(vec![("log".to_string(), CVal::json(json!(["a"])))]) }))
        .unwrap();
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

async fn run(g: &Arc<Graph>, saver: &Saver, thread: &str, d: Durability) -> Result<(), Fail> {
    let opts = RunOpts { durability: d, ..Default::default() };
    invoke(g, saver, thread, Input::Value(json!({"log": ["s"]})), &opts, &mut |_| {}).await
}

#[tokio::test(flavor = "multi_thread")]
async fn storage_errors_fail_the_run() {
    let dir = std::env::temp_dir().join(format!("lg-saver-errors-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for delta in [false, true] {
        for d in [Durability::Sync, Durability::Async, Durability::Exit] {
            let path = dir.join(format!("t-{delta}-{d:?}.db"));
            let _ = std::fs::remove_file(&path);
            let saver = Saver::new(quantum_agent_checkpoint_sqlite::SqliteSaver::open(path.to_str().unwrap()).unwrap());
            let g = graph(delta);
            run(&g, &saver, "ok", d).await.expect("a healthy saver");
            // break the storage under the saver: reads work, but writes and checkpoints can no
            // longer be stored
            let c = rusqlite::Connection::open(&path).unwrap();
            c.execute_batch(
                "CREATE TRIGGER no_writes BEFORE INSERT ON writes BEGIN SELECT RAISE(ABORT, 'disk full'); END;
                 CREATE TRIGGER no_checkpoints BEFORE INSERT ON checkpoints BEGIN SELECT RAISE(ABORT, 'disk full'); END;",
            )
            .unwrap();
            let err = run(&g, &saver, "broken", d).await.expect_err("a failing saver fails the run");
            assert_eq!(err.kind(), "CheckpointSaverError", "{delta} {d:?}: {}", err.repr());
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
