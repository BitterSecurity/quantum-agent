//! Functional API: task calls, interrupts inside tasks, resume reusing finished calls, previous.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use quantum_agent::func::{EntryOpts, Final};
use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use quantum_agent::stream::StreamCfg;
use serde_json::{Value, json};

async fn run(g: &Arc<Graph>, saver: &Saver, input: Input) -> Result<(Value, Vec<Event>), Fail> {
    let mut events = Vec::new();
    invoke(g, saver, "t", input, &RunOpts::default(), &mut |e| events.push(e)).await?;
    let out = events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::Values { state, interrupts: None } => Some(state.first().map(|(_, v)| v.to_value()).unwrap_or(Value::Null)),
            _ => None,
        })
        .unwrap_or(Value::Null);
    Ok((out, events))
}

#[tokio::test(flavor = "multi_thread")]
async fn interrupts_in_tasks_resume_in_order() {
    let runs = Arc::new(AtomicUsize::new(0));
    let r2 = runs.clone();
    let ask = task("ask", move |arg: Value, ctx: NodeCtx| {
        let r2 = r2.clone();
        async move {
            r2.fetch_add(1, Ordering::SeqCst);
            let a = ctx.interrupt(json!({"q": arg}))?;
            Ok(json!(format!("{}={}", arg.as_str().unwrap_or_default(), a.as_str().unwrap_or_default())))
        }
    })
    .build();
    let g = Arc::new(entrypoint("main", EntryOpts::default(), move |_input: Value, ctx: NodeCtx| {
        let ask = ask.clone();
        async move {
            let x = ctx.call(&ask, json!("x")).await?;
            let y = ctx.call(&ask, json!("y")).await?;
            Ok::<Value, Fail>(json!([*x, *y]))
        }
    }));
    let saver = Saver::memory();
    run(&g, &saver, Input::Value(json!(0))).await.unwrap();
    let (_, ev) = run(&g, &saver, Input::Resume(json!("1"))).await.unwrap();
    assert!(ev.iter().any(|e| matches!(e, Event::Interrupt(i) if i[0]["value"] == json!({"q": "y"}))), "{ev:?}");
    let (out, _) = run(&g, &saver, Input::Resume(json!("2"))).await.unwrap();
    assert_eq!(out, json!(["x=1", "y=2"]));
    // x ran twice (interrupted, resumed), y twice: never more
    assert_eq!(runs.load(Ordering::SeqCst), 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn previous_and_final() {
    let g = Arc::new(entrypoint("main", EntryOpts::default(), |input: Value, ctx: NodeCtx| async move {
        let prev = ctx.previous().unwrap_or(Value::Null);
        Ok::<_, Fail>(Final { value: json!([prev, input.clone()]), save: json!({"last": input}) })
    }));
    let saver = Saver::memory();
    let (a, _) = run(&g, &saver, Input::Value(json!(1))).await.unwrap();
    let (b, _) = run(&g, &saver, Input::Value(json!(2))).await.unwrap();
    assert_eq!(a, json!([null, 1]));
    assert_eq!(b, json!([{"last": 1}, 2]));
}

/// Upstream's payload shapes for an entrypoint graph: `updates` are `{task: value}` and
/// `{entrypoint: value}` (not `{"__return__": …}`), state values are the bare return value
/// (`None` before it returns), not `{"__end__": …}`.
#[tokio::test(flavor = "multi_thread")]
async fn entrypoint_payload_shapes() {
    let double = task("double", |arg: Value, _ctx: NodeCtx| async move { Ok::<_, Fail>(json!(arg.as_i64().unwrap_or(0) * 2)) }).build();
    let g = Arc::new(entrypoint("main", EntryOpts::default(), move |input: Value, ctx: NodeCtx| {
        let double = double.clone();
        async move {
            let x = ctx.call(&double, input).await?;
            let ok = ctx.interrupt(json!("ok?"))?;
            Ok::<_, Fail>(json!([(*x).clone(), (*ok).clone()]))
        }
    }));
    let saver = Saver::memory();
    let opts = RunOpts { stream: StreamCfg::new(&[StreamMode::Updates, StreamMode::Values]), ..Default::default() };
    let mut events = Vec::new();
    invoke(&g, &saver, "t", Input::Value(json!(3)), &opts, &mut |e| events.push(e)).await.unwrap();
    let updates: Vec<Value> = events.iter().filter_map(Event::updates_json).collect();
    assert!(updates.contains(&json!({"double": 6})), "{updates:?}");
    let snap = get_state(&g, &saver, "t", None, false).await.unwrap();
    assert_eq!(snap.values_json(), Value::Null);
    let mut events = Vec::new();
    invoke(&g, &saver, "t", Input::Resume(json!("yes")), &opts, &mut |e| events.push(e)).await.unwrap();
    let updates: Vec<Value> = events.iter().filter_map(Event::updates_json).collect();
    assert!(updates.contains(&json!({"main": [6, "yes"]})), "{updates:?}");
    let snap = get_state(&g, &saver, "t", None, false).await.unwrap();
    assert_eq!(snap.values_json(), json!([6, "yes"]));
}
