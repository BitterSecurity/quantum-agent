//! `PgSaver::connect_shallow` (upstream `ShallowPostgresSaver`): a run with an interrupt and a
//! resume ends as on the in-memory saver, while the tables keep only the latest checkpoint per
//! namespace, one blob per channel, and the writes of the latest checkpoint and its parent.
//! Needs a real Postgres database of its own (the shallow tables share the full saver's names);
//! set `LG_PG_SHALLOW_URI`, otherwise the test is skipped.
use std::sync::Arc;

use quantum_agent::checkpoint::base::{CheckpointConfig, PruneStrategy};
use quantum_agent::pregel::{get_state, get_state_history};
use quantum_agent::prelude::*;
use quantum_agent_checkpoint_postgres::PgSaver;
use serde_json::{Value, json};

fn graph() -> Arc<Graph> {
    let mut g = StateGraph::new([("log", Reducer::Add)]);
    for n in ["a", "c"] {
        g.add_node(n, node_fn(move |_, _| async move { Ok(vec![("log".to_string(), CVal::json(json!([n])))]) })).unwrap();
    }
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
    g.add_edge("b", "c").unwrap();
    g.add_edge("c", END).unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

fn values(s: &StateSnapshot) -> Value {
    Value::Object(s.values.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
}

async fn run(saver: &Saver, thread: &str) -> Vec<Value> {
    let g = graph();
    let opts = RunOpts::default();
    let mut sink = |_: Event| {};
    let mut out = Vec::new();
    invoke(&g, saver, thread, Input::Value(json!({"log": ["in"]})), &opts, &mut sink).await.unwrap();
    let s = get_state(&g, saver, thread, None, false).await.unwrap();
    out.push(json!([values(&s), s.next, s.interrupts.len()]));
    invoke(&g, saver, thread, Input::Resume(json!("yes")), &opts, &mut sink).await.unwrap();
    let s = get_state(&g, saver, thread, None, false).await.unwrap();
    out.push(json!([values(&s), s.next]));
    invoke(&g, saver, thread, Input::Value(json!({"log": ["again"]})), &opts, &mut sink).await.unwrap();
    let s = get_state(&g, saver, thread, None, false).await.unwrap();
    out.push(json!([values(&s), s.next, s.interrupts.len()]));
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn shallow_pg_keeps_latest_only() {
    let Ok(uri) = std::env::var("LG_PG_SHALLOW_URI") else {
        eprintln!("LG_PG_SHALLOW_URI not set: skipped");
        return;
    };
    let thread = uuid::Uuid::new_v4().to_string();
    let saver = PgSaver::connect_shallow(&uri, 2).await.expect("connect");
    assert!(saver.is_shallow());
    saver.setup().await.expect("setup");
    saver.setup().await.expect("setup twice");
    let pg = Saver::new(saver);
    let mem = Saver::new(MemorySaver::default());
    let a = run(&mem, &thread).await;
    let b = run(&pg, &thread).await;
    assert_eq!(a, b);
    assert_eq!(b[1][0]["log"], json!(["in", "a", "b:yes", "c"]));

    // history: the one latest checkpoint; an older checkpoint id reads the latest
    let g = graph();
    let hist = get_state_history(&g, &pg, &thread, None, None, None).await.unwrap();
    assert_eq!(hist.len(), 1);
    let latest = pg.get_tuple(&CheckpointConfig::new(&thread, "", None)).await.unwrap().unwrap();
    assert!(latest.parent_config.is_none());
    let old = pg.get_tuple(&CheckpointConfig::new(&thread, "", Some("1ef00000-0000-6000-8000-000000000000"))).await.unwrap().unwrap();
    assert_eq!(old.checkpoint.id, latest.checkpoint.id);
    // `before` names the `checkpoint_id` column the shallow table lacks: the query fails with
    // the server's message, as upstream's psycopg `UndefinedColumn` does
    let Err(e) = pg.list(&thread, "", None, Some("x"), None).await else { panic!("list(before=…) did not fail") };
    let msg = e.str_py();
    assert!(msg.contains(r#"column "checkpoint_id" does not exist"#), "{msg}");

    // the tables (upstream's shallow schema): one checkpoint row, one blob row per channel,
    // writes only of the latest checkpoint and its parent
    let (client, conn) = tokio_postgres::connect(&uri, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    let count = |sql: &'static str| {
        let (client, thread) = (&client, thread.clone());
        async move { client.query_one(sql, &[&thread]).await.unwrap().get::<_, i64>(0) }
    };
    assert_eq!(count("SELECT count(*) FROM checkpoints WHERE thread_id = $1").await, 1);
    let cols: Vec<String> = client
        .query("SELECT column_name::text FROM information_schema.columns WHERE table_name = 'checkpoints' ORDER BY ordinal_position", &[])
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    assert_eq!(cols, ["thread_id", "checkpoint_ns", "type", "checkpoint", "metadata"]);
    let chans: Vec<String> = client
        .query("SELECT channel FROM checkpoint_blobs WHERE thread_id = $1 ORDER BY channel", &[&thread])
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    let mut uniq = chans.clone();
    uniq.dedup();
    assert_eq!(chans, uniq);
    assert!(chans.contains(&"log".to_string()));
    let body: Value = client.query_one("SELECT checkpoint FROM checkpoints WHERE thread_id = $1", &[&thread]).await.unwrap().get(0);
    assert!(body.get("channel_values").is_none(), "values live in blobs only");
    let ids: Vec<String> = client
        .query("SELECT DISTINCT checkpoint_id FROM checkpoint_writes WHERE thread_id = $1", &[&thread])
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    assert!(ids.len() <= 2, "writes of at most two checkpoints: {ids:?}");

    // extensions over upstream (which raises NotImplementedError): prune, delete_thread
    let ids_of = vec![thread.clone()];
    pg.prune(&ids_of, PruneStrategy::KeepLatest).await.unwrap();
    assert!(count("SELECT count(*) FROM checkpoint_writes WHERE thread_id = $1 AND checkpoint_id <> (SELECT checkpoint->>'id' FROM checkpoints WHERE thread_id = $1 AND checkpoint_ns = '')").await == 0);
    assert_eq!(pg.get_tuple(&CheckpointConfig::new(&thread, "", None)).await.unwrap().unwrap().checkpoint.id, latest.checkpoint.id);
    pg.delete_thread(&thread).await.unwrap();
    assert!(pg.get_tuple(&CheckpointConfig::new(&thread, "", None)).await.unwrap().is_none());
    assert_eq!(count("SELECT count(*) FROM checkpoint_blobs WHERE thread_id = $1").await, 0);
}
