use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent_checkpoint_sqlite::SqliteSaver;
use serde_json::{Value, json};

fn read(input: &NodeInput, key: &str) -> Value {
    input.get(key).map_or(Value::Null, |v| v.value())
}

fn compile(g: StateGraph) -> Arc<Graph> {
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

fn ask_graph() -> Arc<Graph> {
    let mut g = StateGraph::new([("answer", Reducer::Last)]);
    g.add_node(
        "ask",
        node_fn(|_, ctx: NodeCtx| async move {
            let question = json!({"question": "proceed?"});
            let answer = ctx.interrupt_with_schema(question, json!({"type": "string"}))?;
            Ok(NodeOut::Value(json!({"answer": *answer})))
        }),
    )
    .unwrap();
    g.add_edge(START, "ask").unwrap();
    compile(g)
}

#[tokio::test]
async fn typed_interrupts_carry_value_id_and_schema() {
    let g = ask_graph();
    let saver = Saver::memory();
    let input = Input::Value(json!({}));
    let paused = invoke_v2(&g, &saver, "t", input, &RunOpts::default())
        .await
        .unwrap();
    let interrupts = paused.typed_interrupts();
    assert_eq!(interrupts.len(), 1);
    assert_eq!(interrupts[0].value, json!({"question": "proceed?"}));
    assert_eq!(
        interrupts[0].response_schema,
        Some(json!({"type": "string"}))
    );
    let snapshot = get_state(&g, &saver, "t", None, false).await.unwrap();
    assert_eq!(snapshot.typed_interrupts(), interrupts);

    let resume = Input::Resume(json!({interrupts[0].id.clone(): "yes"}));
    let done = invoke_v2(&g, &saver, "t", resume, &RunOpts::default())
        .await
        .unwrap();
    assert_eq!(done.value, json!({"answer": "yes"}));
    assert!(done.typed_interrupts().is_empty());
}

#[test]
fn interrupt_serializes_without_an_absent_schema() {
    let raw = json!({"value": [1, 2], "id": "abc"});
    let i = Interrupt::from_value(&raw).unwrap();
    assert_eq!(i.response_schema, None);
    assert_eq!(serde_json::to_value(&i).unwrap(), raw);
    assert_eq!(Interrupt::from_value(&json!({"value": 1})), None);
}

#[tokio::test]
async fn command_from_update_writes_like_a_returned_dict() {
    let mut g = StateGraph::new([("count", Reducer::Last), ("log", Reducer::Add)]);
    g.add_node(
        "step",
        node_fn(
            |_, _| async move { Ok(Command::from_update(json!({"count": 2, "log": ["b", "c"]}))) },
        ),
    )
    .unwrap();
    g.add_edge(START, "step").unwrap();
    let out = compile(g)
        .invoke(json!({"count": 1, "log": ["a"]}))
        .await
        .unwrap();
    assert_eq!(out.value, json!({"count": 2, "log": ["a", "b", "c"]}));
}

fn nested() -> (Arc<Graph>, Arc<Graph>) {
    let mut child = StateGraph::new([("x", Reducer::Last)]);
    child
        .add_node(
            "inc",
            node_fn(|s: NodeInput, _| async move {
                let x = read(&s, "x").as_i64().unwrap_or(0);
                Ok(NodeOut::Value(json!({"x": x + 10})))
            }),
        )
        .unwrap();
    child.add_edge(START, "inc").unwrap();
    let child = compile(child);
    let sub = child.clone();
    let mut parent = StateGraph::new([("y", Reducer::Last)]);
    parent
        .add_node(
            "call",
            node_fn(move |_, ctx: NodeCtx| {
                let sub = sub.clone();
                async move {
                    let out = ctx.invoke_subgraph(&sub, json!({"x": 1})).await?;
                    Ok(NodeOut::Value(
                        json!({"y": out["x"].as_i64().unwrap_or(0) + 1}),
                    ))
                }
            }),
        )
        .unwrap();
    parent.add_edge(START, "call").unwrap();
    (compile(parent), child)
}

#[tokio::test]
async fn invoke_subgraph_runs_the_graph_in_the_task_namespace() {
    let (parent, _) = nested();
    let opts = RunOpts {
        stream: StreamCfg::new(&[StreamMode::Updates]).with_subgraphs(true),
        ..Default::default()
    };
    let mut seen = Vec::new();
    let input = Input::Value(json!({}));
    invoke(&parent, &Saver::memory(), "t", input, &opts, &mut |e| {
        let ns = match &e {
            Event::Sub { ns, .. } => ns.clone(),
            _ => Vec::new(),
        };
        let event = match e {
            Event::Sub { event, .. } => *event,
            e => e,
        };
        if let Some(update) = event.updates_json() {
            seen.push((ns, update));
        }
    })
    .await
    .unwrap();
    assert_eq!(seen.len(), 2, "{seen:?}");
    let (ns, update) = &seen[0];
    assert_eq!(ns.len(), 1);
    assert!(ns[0].starts_with("call:"), "{ns:?}");
    assert_eq!(update, &json!({"inc": {"x": 11}}));
    assert_eq!(seen[1], (Vec::new(), json!({"call": {"y": 12}})));
}

#[tokio::test]
async fn invoke_subgraph_pauses_the_parent_on_an_inner_interrupt() {
    let ask = ask_graph();
    let mut parent = StateGraph::new([("reply", Reducer::Last)]);
    parent
        .add_node(
            "delegate",
            node_fn(move |_, ctx: NodeCtx| {
                let ask = ask.clone();
                async move {
                    let out = ctx.invoke_subgraph(&ask, json!({})).await?;
                    Ok(NodeOut::Value(json!({"reply": out["answer"]})))
                }
            }),
        )
        .unwrap();
    parent.add_edge(START, "delegate").unwrap();
    let parent = compile(parent);
    let saver = Saver::memory();
    let input = Input::Value(json!({}));
    let paused = invoke_v2(&parent, &saver, "t", input, &RunOpts::default())
        .await
        .unwrap();
    let interrupts = paused.typed_interrupts();
    assert_eq!(interrupts.len(), 1);
    assert_eq!(interrupts[0].value, json!({"question": "proceed?"}));
    let resume = Input::Resume(json!("go"));
    let done = invoke_v2(&parent, &saver, "t", resume, &RunOpts::default())
        .await
        .unwrap();
    assert_eq!(done.value, json!({"reply": "go"}));
}

#[tokio::test]
async fn graph_invoke_runs_without_a_checkpointer() {
    let (parent, child) = nested();
    assert_eq!(
        child.invoke(json!({"x": 5})).await.unwrap().value,
        json!({"x": 15})
    );
    assert_eq!(
        parent.invoke(json!({})).await.unwrap().value,
        json!({"y": 12})
    );
    let paused = ask_graph().invoke(json!({})).await.unwrap();
    let interrupts = paused.typed_interrupts();
    assert_eq!(interrupts.len(), 1);
    assert_eq!(interrupts[0].value, json!({"question": "proceed?"}));
}

async fn sqlite_turn(path: &str, n: i64) -> Result<StateSnapshot, Fail> {
    let mut g = StateGraph::new([("n", Reducer::Last)]);
    g.add_node(
        "inc",
        node_fn(|s: NodeInput, _| async move {
            Ok(NodeOut::Value(
                json!({"n": read(&s, "n").as_i64().unwrap_or(0) + 1}),
            ))
        }),
    )?;
    g.add_edge(START, "inc")?;
    let g = compile(g);
    let saver = Saver::new(SqliteSaver::from_conn_string(path)?);
    if n > 0 {
        let input = Input::Value(json!({"n": n}));
        invoke_v2(&g, &saver, "t", input, &RunOpts::default()).await?;
    }
    get_state(&g, &saver, "t", None, false).await
}

#[tokio::test]
async fn sqlite_from_conn_string_persists_across_reopen() {
    let path = std::env::temp_dir().join(format!("qa-upstream-api-{}.sqlite", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let path_str = path.to_string_lossy().to_string();
    let first = sqlite_turn(&path_str, 1).await.unwrap();
    assert_eq!(first.values_json(), json!({"n": 2}));
    let reopened = sqlite_turn(&path_str, 0).await.unwrap();
    assert_eq!(reopened.values_json(), json!({"n": 2}));
    assert_eq!(reopened.checkpoint_id, first.checkpoint_id);
    let _ = std::fs::remove_file(&path);

    let target =
        std::env::temp_dir().join(format!("qa-upstream-uri-{}.sqlite", std::process::id()));
    let _ = std::fs::remove_file(&target);
    let uri = format!("file:{}?mode=rwc", target.to_string_lossy());
    assert!(SqliteSaver::from_conn_string(&uri).is_err());
    assert!(!target.exists());

    let in_memory = sqlite_turn(":memory:", 4).await.unwrap();
    assert_eq!(in_memory.values_json(), json!({"n": 5}));

    match sqlite_turn("/nonexistent-qa-dir/db.sqlite", 1).await {
        Err(Fail::Py(kind, _)) => assert_eq!(kind, "OperationalError"),
        other => panic!("expected an OperationalError, got {other:?}"),
    }
}
