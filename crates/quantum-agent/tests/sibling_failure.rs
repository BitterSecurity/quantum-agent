//! A task failing while a sibling of the same superstep runs: the sibling stops at its next
//! await (upstream's async runner cancels it), but a sibling that finishes without reaching one
//! keeps its writes, so a resume does not run it again (upstream commits it in its done callback).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use quantum_agent::errors::fail;
use quantum_agent::func::EntryOpts;
use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use serde_json::json;

fn finish_without_awaiting() {
    std::thread::sleep(Duration::from_millis(200));
}

fn charge_beside_failing_flaky(charges: Arc<AtomicUsize>, flaky_runs: Arc<AtomicUsize>) -> Arc<Graph> {
    let started = Arc::new(tokio::sync::Notify::new());
    let mut g = StateGraph::new([("charged", Reducer::Last), ("flaky", Reducer::Last)]);
    let s = started.clone();
    g.add_node(
        "charge",
        node_fn(move |_, _ctx: NodeCtx| {
            let (s, charges) = (s.clone(), charges.clone());
            async move {
                charges.fetch_add(1, Ordering::SeqCst);
                s.notify_one();
                finish_without_awaiting();
                Ok(vec![("charged".to_string(), CVal::json(json!(true)))])
            }
        }),
    )
    .unwrap();
    g.add_node(
        "flaky",
        node_fn(move |_, _ctx: NodeCtx| {
            let (s, runs) = (started.clone(), flaky_runs.clone());
            async move {
                if runs.fetch_add(1, Ordering::SeqCst) == 0 {
                    s.notified().await;
                    return Err(fail("RuntimeError", "transient failure"));
                }
                Ok(vec![("flaky".to_string(), CVal::json(json!("ok")))])
            }
        }),
    )
    .unwrap();
    for n in ["charge", "flaky"] {
        g.add_edge(START, n).unwrap();
        g.add_edge(n, END).unwrap();
    }
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sibling_finishing_after_a_failure_is_not_run_again_on_resume() {
    for durability in [Durability::Sync, Durability::Async] {
        let (charges, flaky_runs) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let g = charge_beside_failing_flaky(charges.clone(), flaky_runs.clone());
        let saver = Saver::memory();
        let opts = RunOpts { durability, ..Default::default() };
        let first = invoke(&g, &saver, "t", Input::Value(json!({})), &opts, &mut |_| {}).await;
        assert!(matches!(first, Err(Fail::Py("RuntimeError", _))), "{first:?}");
        invoke(&g, &saver, "t", Input::None, &opts, &mut |_| {}).await.unwrap();
        assert_eq!(charges.load(Ordering::SeqCst), 1, "{durability:?}: charge ran again on resume");
        assert_eq!(flaky_runs.load(Ordering::SeqCst), 2);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sibling_awaiting_after_a_failure_is_cancelled() {
    let finished = Arc::new(AtomicBool::new(false));
    let f = finished.clone();
    let mut g = StateGraph::new([("hello", Reducer::Last)]);
    g.add_node(
        "agent",
        node_fn(move |_, _ctx: NodeCtx| {
            let f = f.clone();
            async move {
                tokio::time::sleep(Duration::from_secs(5)).await;
                f.store(true, Ordering::SeqCst);
                Ok(vec![])
            }
        }),
    )
    .unwrap();
    g.add_node("bad", node_fn(|_, _ctx: NodeCtx| async { Err::<Vec<(String, CVal)>, _>(fail("ValueError", "I am bad")) })).unwrap();
    for n in ["agent", "bad"] {
        g.add_edge(START, n).unwrap();
    }
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let t = Instant::now();
    let r = invoke(&g, &Saver::memory(), "t", Input::Value(json!({"hello": "world"})), &RunOpts::default(), &mut |_| {}).await;
    assert!(matches!(r, Err(Fail::Py("ValueError", _))), "{r:?}");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    assert!(!finished.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn task_call_finishing_after_a_failure_is_not_run_again_on_resume() {
    let (charges, flaky_runs) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let started = Arc::new(tokio::sync::Notify::new());
    let (s, c) = (started.clone(), charges.clone());
    let charge = task("charge", move |_: serde_json::Value, _ctx: NodeCtx| {
        let (s, c) = (s.clone(), c.clone());
        async move {
            c.fetch_add(1, Ordering::SeqCst);
            s.notify_one();
            finish_without_awaiting();
            Ok(json!("charged"))
        }
    })
    .build();
    let r = flaky_runs.clone();
    let flaky = task("flaky", move |_: serde_json::Value, _ctx: NodeCtx| {
        let (s, r) = (started.clone(), r.clone());
        async move {
            if r.fetch_add(1, Ordering::SeqCst) == 0 {
                s.notified().await;
                return Err(fail("RuntimeError", "transient failure"));
            }
            Ok(json!("ok"))
        }
    })
    .build();
    let g = Arc::new(entrypoint("main", EntryOpts::default(), move |_: serde_json::Value, ctx: NodeCtx| {
        let (charge, flaky) = (charge.clone(), flaky.clone());
        async move {
            let (a, b) = tokio::try_join!(ctx.call(&charge, json!(1)), ctx.call(&flaky, json!(2)))?;
            Ok::<_, Fail>(json!([(*a).clone(), (*b).clone()]))
        }
    }));
    let saver = Saver::memory();
    let first = invoke(&g, &saver, "t", Input::Value(json!(0)), &RunOpts::default(), &mut |_| {}).await;
    assert!(matches!(first, Err(Fail::Py("RuntimeError", _))), "{first:?}");
    invoke(&g, &saver, "t", Input::None, &RunOpts::default(), &mut |_| {}).await.unwrap();
    assert_eq!(charges.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sibling_interrupting_after_a_failure_keeps_only_its_interrupt() {
    let mut g = StateGraph::new([("a", Reducer::Last), ("b", Reducer::Last)]);
    g.add_node(
        "b",
        node_fn(|_, ctx: NodeCtx| async move {
            finish_without_awaiting();
            let v = ctx.interrupt(json!("q"))?;
            Ok(vec![("b".to_string(), CVal::json((*v).clone()))])
        }),
    )
    .unwrap();
    g.add_node(
        "a",
        node_fn(|_, _ctx: NodeCtx| async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            Err::<Vec<(String, CVal)>, _>(fail("RuntimeError", "a failed"))
        }),
    )
    .unwrap();
    for n in ["a", "b"] {
        g.add_edge(START, n).unwrap();
    }
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let saver = Saver::memory();
    let r = invoke(&g, &saver, "t", Input::Value(json!({})), &RunOpts::default(), &mut |_| {}).await;
    assert!(matches!(r, Err(Fail::Py("RuntimeError", _))), "{r:?}");
    let snap = get_state(&g, &saver, "t", None, false).await.unwrap();
    let b = snap.tasks.iter().find(|t| t.name == "b").unwrap();
    assert_eq!((b.error.clone(), b.interrupts.len()), (None, 1));
}

/// The step timeout passes while `x` runs; `x` then interrupts. Upstream raises `TimeoutError`
/// (`_panic_or_proceed` only weighs futures done at the timeout) and keeps the interrupt write
/// (done callback).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn step_timeout_wins_over_an_interrupt_after_it() {
    let mut g = StateGraph::new([("x", Reducer::Last), ("y", Reducer::Last)]);
    g.add_node(
        "x",
        node_fn(|_, ctx: NodeCtx| async move {
            finish_without_awaiting();
            let v = ctx.interrupt(json!("q"))?;
            Ok(vec![("x".to_string(), CVal::json((*v).clone()))])
        }),
    )
    .unwrap();
    g.add_node(
        "y",
        node_fn(|_, _ctx: NodeCtx| async move {
            tokio::time::sleep(Duration::from_secs(5)).await;
            Ok(vec![("y".to_string(), CVal::json(json!("done")))])
        }),
    )
    .unwrap();
    for n in ["x", "y"] {
        g.add_edge(START, n).unwrap();
    }
    let mut g = g.compile(CompileOpts::default()).unwrap();
    g.step_timeout = Some(0.1);
    let g = Arc::new(g);
    let saver = Saver::memory();
    let r = invoke(&g, &saver, "t", Input::Value(json!({})), &RunOpts::default(), &mut |_| {}).await;
    assert!(matches!(r, Err(Fail::Py("TimeoutError", _))), "{r:?}");
    assert_eq!(get_state(&g, &saver, "t", None, false).await.unwrap().interrupts.len(), 1);
}
