//! The typed layer: a derived state drives the same engine as the dynamic API.


use std::sync::Arc;

use quantum_agent::func::{EntryOpts, entrypoint_typed, task_typed};
use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use quantum_agent::typed;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(State, Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct Agent {
    #[state(reducer = "add")]
    log: Vec<String>,
    count: i64,
    #[state(reducer = "messages")]
    messages: Vec<Value>,
    answer: Option<String>,
    #[state(reducer_fn = "union")]
    tags: Vec<String>,
    #[state(managed = "remaining_steps")]
    #[serde(skip_serializing)]
    remaining: i64,
}

fn union(a: &CVal, b: &CVal) -> Result<CVal, Fail> {
    let mut v: Vec<Value> = a.to_value().as_array().cloned().unwrap_or_default();
    for x in b.to_value().as_array().cloned().unwrap_or_default() {
        if !v.contains(&x) {
            v.push(x);
        }
    }
    Ok(CVal::json(Value::Array(v)))
}

fn graph() -> Compiled<Agent> {
    let mut g = TypedGraph::<Agent>::new();
    g.add_node("think", |s: Agent, _ctx| async move {
        Ok(AgentUpdate {
            count: Some(s.count + 1),
            log: Some(vec![format!("think{}", s.count)]),
            messages: Some(vec![json!({"type": "ai", "content": format!("t{}", s.count), "id": format!("m{}", s.count)})]),
            tags: Some(vec!["a".into(), format!("n{}", s.count % 2)]),
            ..Default::default()
        })
    })
    .unwrap();
    g.add_node("ask", |s: Agent, ctx: NodeCtx| async move {
        let ans = ctx.interrupt(json!({"count": s.count}))?;
        Ok(AgentUpdate { answer: Some(ans.as_str().map(String::from)), ..Default::default() })
    })
    .unwrap();
    g.add_edge(START, "think").unwrap();
    g.add_conditional_edges("think", "route", |s: &Agent| if s.count < 3 { "think" } else { "ask" }, PathMap::None).unwrap();
    g.add_edge("ask", END).unwrap();
    g.compile(CompileOpts::default()).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn typed_graph_runs_interrupts_and_resumes() {
    let app = graph();
    let saver = Saver::memory();
    let s = app.invoke(&saver, "t", Agent { log: vec!["in".into()], ..Default::default() }).await.unwrap();
    assert_eq!(s.count, 3);
    assert_eq!(s.log, ["in", "think0", "think1", "think2"]);
    assert_eq!(s.messages.len(), 3);
    assert_eq!(s.tags, ["a", "n0", "n1"]);
    assert_eq!(s.answer, None);
    let done = app.resume(&saver, "t", json!("yes")).await.unwrap();
    assert_eq!(done.answer.as_deref(), Some("yes"));
    assert_eq!(app.get_state(&saver, "t").await.unwrap(), done);
}

#[tokio::test(flavor = "multi_thread")]
async fn wrong_input_type_is_a_validation_error() {
    let app = graph();
    let saver = Saver::memory();
    let e = app.invoke(&saver, "t", json!({"count": "three"})).await.unwrap_err();
    assert_eq!(e.kind(), "ValidationError");
}

#[test]
fn schema_lists_fields_in_order() {
    let names: Vec<&str> = <Agent as typed::State>::schema().into_iter().map(|(k, _)| k).collect();
    assert_eq!(names, ["log", "count", "messages", "answer", "tags", "remaining"]);
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Doc {
    title: String,
    words: usize,
}

#[tokio::test(flavor = "multi_thread")]
async fn typed_functional_api() {
    let count = task_typed("count", |d: Doc, _ctx| async move { Ok(d.title.split(' ').count()) }).build();
    let g = Arc::new(entrypoint_typed("main", EntryOpts::default(), move |titles: Vec<String>, ctx: NodeCtx| {
        let count = count.clone();
        async move {
            let mut out = Vec::new();
            for t in titles {
                let n: usize = ctx.call_typed(&count, &Doc { title: t.clone(), words: 0 }).await?;
                out.push(Doc { title: t, words: n });
            }
            Ok(out)
        }
    }));
    let saver = Saver::memory();
    let mut last = Value::Null;
    invoke(&g, &saver, "t", Input::Value(json!(["a b", "c d e"])), &RunOpts::default(), &mut |e| {
        if let Event::Values { state, .. } = e {
            last = state.first().map(|(_, v)| v.to_value()).unwrap_or(Value::Null);
        }
    })
    .await
    .unwrap();
    let docs: Vec<Doc> = serde_json::from_value(last).unwrap();
    assert_eq!(docs, [Doc { title: "a b".into(), words: 2 }, Doc { title: "c d e".into(), words: 3 }]);
}

/// A raw identifier names its channel without the `r#` prefix (serde does the same).
#[derive(State, Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct Keywords {
    r#final: Option<String>,
    r#type: i64,
}

#[test]
fn raw_identifier_channel_names() {
    let names: Vec<&str> = <Keywords as quantum_agent::typed::State>::schema().into_iter().map(|(n, _)| n).collect();
    assert_eq!(names, vec!["final", "type"]);
    assert_eq!(serde_json::to_value(Keywords { r#final: Some("x".into()), r#type: 1 }).unwrap(), json!({"final": "x", "type": 1}));
}

/// D-11: an async path function routes like the sync one (the dynamic layer: trace cases).
#[tokio::test(flavor = "multi_thread")]
async fn async_conditional_edges_route() {
    let mut g = TypedGraph::<Agent>::new();
    g.add_node("think", |s: Agent, _ctx| async move {
        Ok(AgentUpdate { count: Some(s.count + 1), log: Some(vec![format!("think{}", s.count)]), ..Default::default() })
    })
    .unwrap();
    g.add_node("done", |_s: Agent, _ctx| async move { Ok(AgentUpdate { answer: Some(Some("ok".into())), ..Default::default() }) })
        .unwrap();
    g.add_edge(START, "think").unwrap();
    g.add_conditional_edges_async(
        "think",
        "route",
        |s: Agent| async move {
            tokio::task::yield_now().await;
            if s.count < 3 { "think" } else { "done" }
        },
        PathMap::None,
    )
    .unwrap();
    g.add_edge("done", END).unwrap();
    let app = g.compile(CompileOpts::default()).unwrap();
    let s = app.invoke(&Saver::memory(), "t", Agent::default()).await.unwrap();
    assert_eq!(s.log, ["think0", "think1", "think2"]);
    assert_eq!(s.answer.as_deref(), Some("ok"));
}
