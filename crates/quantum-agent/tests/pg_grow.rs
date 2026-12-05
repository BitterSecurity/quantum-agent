//! `PgSaver::with_max_connections`: concurrent runs get connections of their own (up to the
//! maximum) instead of queueing behind each other's commits on a few shared ones; without a
//! maximum the saver keeps the connections it opened; every run's checkpoints are intact. Needs `LG_PG_URI`; skipped without it.
use std::sync::Arc;

use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use quantum_agent_checkpoint_postgres::PgSaver;
use serde_json::json;

fn graph() -> Arc<Graph> {
    let mut g = StateGraph::new([("n", Reducer::Add)]);
    for (a, b) in [("a", "b"), ("b", "c")] {
        g.add_node(a, node_fn(|_, _| async move { Ok(vec![("n".to_string(), CVal::json(json!([1])))]) })).unwrap();
        g.add_edge(a, b).unwrap();
    }
    g.add_node("c", node_fn(|_, _| async move { Ok(vec![("n".to_string(), CVal::json(json!([1])))]) })).unwrap();
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

/// Two `setup()`s at once on a fresh database collide: the tests of this file take turns.
static SETUP: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn pg_saver(pg: PgSaver) -> (Saver, Arc<PgSaver>) {
    let pg = Arc::new(pg);
    (Saver::from_arc(pg.clone()), pg)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_runs_open_connections_up_to_the_maximum_if_given_one() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let pg = PgSaver::connect(&uri, 1).await.expect("connect").with_max_connections(4);
    {
        let _g = SETUP.lock().await;
        pg.setup().await.expect("setup");
    }
    let (saver, pg) = pg_saver(pg);
    let g = graph();
    // 32 at once: more connections, never above the maximum, every run's state complete
    let runs: Vec<_> = (0..32)
        .map(|_| {
            let (g, saver) = (g.clone(), saver.clone());
            tokio::spawn(async move {
                let t = uuid::Uuid::new_v4().to_string();
                invoke(&g, &saver, &t, Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
                t
            })
        })
        .collect();
    for r in runs {
        let t = r.await.unwrap();
        let s = get_state(&g, &saver, &t, None, false).await.unwrap();
        assert_eq!(quantum_agent::stream::state_json(&s.values)["n"], json!([1, 1, 1]), "thread {t}");
    }
    let n = pg.connections();
    assert!((2..=4).contains(&n), "{n} connections");

    // without a maximum: the connections opened at the start, however many runs at once (one
    // test with the above: two `setup()`s at once on a fresh database collide)
    let (saver, pg) = pg_saver(PgSaver::connect(&uri, 2).await.expect("connect"));
    let runs: Vec<_> = (0..16)
        .map(|_| {
            let (g, saver) = (g.clone(), saver.clone());
            tokio::spawn(async move {
                let t = uuid::Uuid::new_v4().to_string();
                invoke(&g, &saver, &t, Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
            })
        })
        .collect();
    for r in runs {
        r.await.unwrap();
    }
    assert_eq!(pg.connections(), 2);
}
