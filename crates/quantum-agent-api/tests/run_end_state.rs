//! What a finished run records (its output, its thread's values, status and interrupts) agrees
//! with the thread's state read back, whatever way the run ended: to its end, at a dynamic
//! interrupt (also in a hidden task, which streams no interrupt event, and in a subgraph), at
//! `interrupt_before`/`interrupt_after`, under each durability, on a DeltaChannel, after a fork.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use quantum_agent::channels::Channel;
use quantum_agent::graph::{NodeFn, SubCheckpointer};
use quantum_agent::prelude::*;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

#[path = "../src/testing.rs"]
mod testing;

fn inc(key: &'static str) -> NodeFn {
    node_fn(move |s: NodeInput, _| {
        let n = s.get(key).and_then(|v| v.value().as_i64()).unwrap_or(0);
        std::future::ready(Ok(vec![(key.to_string(), CVal::json(json!(n + 1)))]))
    })
}

/// `count` incremented by `first`, then `second` interrupts and writes the resume value to `ans`.
fn interrupting(first: &str, second: &'static str) -> Graph {
    let mut g = StateGraph::new([("count", Channel::LastValue), ("ans", Channel::LastValue)]);
    g.add_node(first, inc("count")).unwrap();
    g.add_node(
        second,
        node_fn(move |_, ctx: NodeCtx| async move {
            let v = ctx.interrupt(json!({ "node": second }))?;
            Ok(vec![("ans".to_string(), CVal::One(v))])
        }),
    )
    .unwrap();
    g.add_edge(START, first).unwrap();
    g.add_edge(first, second).unwrap();
    g.compile(CompileOpts::default()).unwrap()
}

/// The test graphs: `chain` (two increments),
/// `intr` (an increment, then an interrupt), `sub` (an increment, then `intr`'s shape as a
/// subgraph) and `delta` (three appends to a `DeltaChannel` with snapshot frequency 2).
fn graphs() -> GraphRegistry {
    let mut g = GraphRegistry::new();
    g.register_factory("chain", testing::counter(&["n0", "n1"], 0)).unwrap();
    g.register("intr", Arc::new(interrupting("n0", "n1")));
    let mut sub = StateGraph::new([("count", Channel::LastValue), ("ans", Channel::LastValue)]);
    sub.add_node("p0", inc("count")).unwrap();
    sub.add_subgraph("sg", Arc::new(interrupting("i0", "i1")), SubCheckpointer::Inherit, NodeOpts::default()).unwrap();
    sub.add_edge(START, "p0").unwrap();
    sub.add_edge("p0", "sg").unwrap();
    g.register("sub", Arc::new(sub.compile(CompileOpts::default()).unwrap()));
    let mut delta = StateGraph::new([("items", Channel::delta_list_add(2).unwrap()), ("count", Channel::LastValue)]);
    let append = |v: &'static str| move |_: NodeInput, _: NodeCtx| std::future::ready(Ok(vec![("items".to_string(), CVal::Seq(Arc::new(vec![Arc::new(json!([v]))])))]));
    delta
        .add_node(
            "a",
            node_fn(|s: NodeInput, _: NodeCtx| {
                let n = s.get("count").and_then(|v| v.value().as_i64()).unwrap_or(0);
                std::future::ready(Ok(vec![
                    ("items".to_string(), CVal::Seq(Arc::new(vec![Arc::new(json!(["x"]))]))),
                    ("count".to_string(), CVal::json(json!(n + 1))),
                ]))
            }),
        )
        .unwrap();
    delta.add_node("b", node_fn(append("y"))).unwrap();
    delta.add_node("c", node_fn(append("z"))).unwrap();
    delta.add_edge(START, "a").unwrap();
    delta.add_edge("a", "b").unwrap();
    delta.add_edge("b", "c").unwrap();
    g.register("delta", Arc::new(delta.compile(CompileOpts::default()).unwrap()));
    g
}

async fn call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> Value {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&b).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&b).into_owned()))
}

async fn thread(r: &Router) -> String {
    call(r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string()
}

/// Run `body` on `tid` with /runs/wait; what the run and its thread recorded must be what the
/// thread's state reads back.
async fn scen(r: &Router, name: &str, tid: &str, body: Value) {
    let out = call(r, "POST", &format!("/threads/{tid}/runs/wait"), Some(body)).await;
    let th = call(r, "GET", &format!("/threads/{tid}"), None).await;
    let st = call(r, "GET", &format!("/threads/{tid}/state"), None).await;
    let pending = st["interrupts"].as_array().map_or(0, Vec::len);
    let recorded = th["interrupts"].as_object().map_or(0, |m| m.values().filter_map(Value::as_array).map(Vec::len).sum());
    let reported = out.get("__interrupt__").and_then(Value::as_array).map_or(0, Vec::len);
    assert_eq!(th["values"], st["values"], "{name}: thread values");
    assert_eq!(recorded, pending, "{name}: thread interrupts {th}");
    assert_eq!(reported, pending, "{name}: run output {out}");
    let busy_next = st["next"].as_array().is_some_and(|n| !n.is_empty());
    assert_eq!(th["status"], if busy_next { "interrupted" } else { "idle" }, "{name}: thread status");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_finished_run_records_its_thread_state() {
    let r = quantum_agent_api::app(ServerConfig::in_memory(graphs())).await;
    let hidden = json!({"tags": ["langsmith:hidden"]});

    let t = thread(&r).await;
    scen(&r, "intr_plain", &t, json!({"assistant_id": "intr", "input": {"count": 0}})).await;
    scen(&r, "intr_plain_resume", &t, json!({"assistant_id": "intr", "command": {"resume": "yes"}})).await;

    let t = thread(&r).await;
    scen(&r, "intr_hidden", &t, json!({"assistant_id": "intr", "input": {"count": 0}, "config": hidden})).await;
    scen(&r, "intr_hidden_resume", &t, json!({"assistant_id": "intr", "command": {"resume": "yes"}, "config": hidden})).await;

    let t = thread(&r).await;
    scen(&r, "ibefore", &t, json!({"assistant_id": "chain", "input": {"count": 0}, "interrupt_before": ["n1"]})).await;
    let t = thread(&r).await;
    scen(&r, "iafter", &t, json!({"assistant_id": "chain", "input": {"count": 0}, "interrupt_after": ["n0"]})).await;
    let t = thread(&r).await;
    scen(&r, "ibefore_hidden", &t, json!({"assistant_id": "chain", "input": {"count": 0}, "interrupt_before": ["n1"], "config": hidden})).await;

    for d in ["exit", "async", "sync"] {
        let t = thread(&r).await;
        scen(&r, &format!("durability_{d}"), &t, json!({"assistant_id": "chain", "input": {"count": 0}, "durability": d})).await;
        let t = thread(&r).await;
        scen(&r, &format!("intr_durability_{d}"), &t, json!({"assistant_id": "intr", "input": {"count": 0}, "durability": d})).await;
        scen(&r, &format!("intr_durability_{d}_resume"), &t, json!({"assistant_id": "intr", "command": {"resume": "ok"}, "durability": d})).await;
    }

    for sg in [false, true] {
        let t = thread(&r).await;
        scen(&r, &format!("sub_intr_sg{sg}"), &t, json!({"assistant_id": "sub", "input": {"count": 0}, "subgraphs": sg, "stream_mode": ["values"]})).await;
        scen(&r, &format!("sub_intr_sg{sg}_resume"), &t, json!({"assistant_id": "sub", "command": {"resume": "ok"}, "subgraphs": sg})).await;
        let t = thread(&r).await;
        scen(&r, &format!("sub_intr_hidden_sg{sg}"), &t, json!({"assistant_id": "sub", "input": {"count": 0}, "subgraphs": sg, "config": hidden})).await;
    }

    let t = thread(&r).await;
    for i in 0..3 {
        scen(&r, &format!("delta_{i}"), &t, json!({"assistant_id": "delta", "input": {"count": 0}})).await;
    }

    // a second run with no input on a finished thread; goto; fork from the first checkpoint
    let t = thread(&r).await;
    scen(&r, "chain_first", &t, json!({"assistant_id": "chain", "input": {"count": 0}})).await;
    scen(&r, "chain_noinput", &t, json!({"assistant_id": "chain", "input": null})).await;
    scen(&r, "chain_goto", &t, json!({"assistant_id": "chain", "command": {"goto": "n1"}})).await;
    let hist = call(&r, "POST", &format!("/threads/{t}/history"), Some(json!({"limit": 100}))).await;
    let oldest = hist.as_array().unwrap().iter().rev().find(|s| s["next"] == json!(["n0"])).cloned();
    if let Some(s) = oldest {
        let cid = s["checkpoint"]["checkpoint_id"].clone();
        scen(&r, "chain_fork", &t, json!({"assistant_id": "chain", "input": null, "checkpoint_id": cid})).await;
        scen(&r, "chain_fork_update", &t, json!({"assistant_id": "chain", "command": {"update": {"count": 100}}, "checkpoint_id": cid})).await;
    }
}
