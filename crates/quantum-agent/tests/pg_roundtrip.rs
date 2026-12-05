//! PgSaver must behave like MemorySaver: the same run, pause, resume, time travel and state
//! update give the same states and history. Needs a real Postgres with the upstream schema
//! (`PostgresSaver.setup()`); set `LG_PG_URI`, otherwise the test is skipped.
use std::sync::Arc;

use quantum_agent::pregel::{get_state, get_state_history, update_state};
use quantum_agent::prelude::*;
use quantum_agent_checkpoint_postgres::PgSaver;
use serde_json::{Value, json};

fn graph() -> Arc<Graph> {
    let mut g = StateGraph::new([("log", Reducer::Add)]);
    g.add_node(
        "a",
        node_fn(|_, _| async { Ok(vec![("log".to_string(), CVal::json(json!(["a"])))]) }),
    )
    .unwrap();
    g.add_node(
        "b",
        node_fn(|_, ctx: NodeCtx| async move {
            let answer = ctx.interrupt(json!("ok?"))?;
            Ok(vec![("log".to_string(), CVal::json(json!([format!("b:{}", answer.as_str().unwrap_or_default())])))])
        }),
    )
    .unwrap();
    g.add_edge(START, "a").unwrap();
    g.add_edge("a", "b").unwrap();
    g.add_edge("b", END).unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

fn values(s: &StateSnapshot) -> Value {
    Value::Object(s.values.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
}

/// Run the scenario; returns every observable state in order.
async fn scenario(saver: Saver, thread: &str) -> Vec<Value> {
    let g = graph();
    let opts = RunOpts::default();
    let mut sink = |_: Event| {};
    let mut out = Vec::new();
    invoke(&g, &saver, thread, Input::Value(json!({"log": ["in"]})), &opts, &mut sink).await.unwrap();
    let s = get_state(&g, &saver, thread, None, false).await.unwrap();
    out.push(json!([values(&s), s.next, s.interrupts.len()]));
    invoke(&g, &saver, thread, Input::Resume(json!("yes")), &opts, &mut sink).await.unwrap();
    let s = get_state(&g, &saver, thread, None, false).await.unwrap();
    out.push(json!([values(&s), s.next]));
    // resume again from the paused checkpoint: as upstream, the task's stored answer wins
    // (a different answer takes a state update, below)
    let hist = get_state_history(&g, &saver, thread, None, None, None).await.unwrap();
    out.push(json!(hist.iter().map(|h| values(h)).collect::<Vec<_>>()));
    let paused = hist.iter().find(|h| h.next == vec!["b".to_string()]).unwrap();
    let id = paused.checkpoint_id.clone().unwrap();
    let at = RunOpts { checkpoint_id: Some(id.clone()), ..Default::default() };
    invoke(&g, &saver, thread, Input::Resume(json!("no")), &at, &mut sink).await.unwrap();
    let s = get_state(&g, &saver, thread, None, false).await.unwrap();
    out.push(json!([values(&s), s.next]));
    // edit the old checkpoint as node `a`: the branch's versions must not collide
    let up = update_state(
        &g,
        &saver,
        thread,
        Some(&id),
        Some(NodeOut::Update(vec![("log".into(), CVal::json(json!(["edit"])))])),
        Some("a"),
    )
    .await
    .unwrap();
    let s = get_state(&g, &saver, thread, Some(&up), false).await.unwrap();
    out.push(json!([values(&s), s.next]));
    let back = get_state(&g, &saver, thread, Some(&id), false).await.unwrap();
    out.push(json!([values(&back), back.next]));
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn pg_matches_memory() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let thread = uuid::Uuid::new_v4().to_string();
    // as upstream: construct, then `setup()` (works on a fresh database)
    let saver = PgSaver::connect(&uri, 2).await.expect("connect");
    saver.setup().await.expect("setup");
    let pg = Saver::new(saver);
    let mem = Saver::new(MemorySaver::default());
    let a = scenario(mem, &thread).await;
    let b = scenario(pg, &thread).await;
    assert_eq!(a, b);
    // sanity: the resumed branch and the fork both kept their own values
    assert_eq!(a[1][0]["log"], json!(["in", "a", "b:yes"]));
    assert_eq!(a[3][0]["log"], json!(["in", "a", "b:yes"]));
    assert_eq!(a[4][0]["log"], json!(["in", "a", "edit"]));
    assert_eq!(a[5][0]["log"], json!(["in", "a"]));
}

/// A user checkpointer (`ExampleSaver`, written only against `BaseCheckpointSaver`) runs the same
/// scenario as the in-memory saver: interrupts, resume, update_state, time travel, history.
#[tokio::test(flavor = "multi_thread")]
async fn custom_saver_matches_memory() {
    let thread = uuid::Uuid::new_v4().to_string();
    let custom = Saver::from_base(Arc::new(quantum_agent::checkpoint::base::ExampleSaver::default()));
    let mem = Saver::new(MemorySaver::default());
    let a = scenario(mem, &thread).await;
    let b = scenario(custom, &thread).await;
    assert_eq!(a, b);
}
