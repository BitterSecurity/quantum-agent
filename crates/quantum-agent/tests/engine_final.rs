//! Engine final round: custom stream delivered as written (G13), run cancellation awaiting
//! in-flight saves (S1), `add_messages` ids on message objects (S2), non-dict node return (G1).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::graph::SubCheckpointer;
use quantum_agent::pregel::{get_state, get_state_history};
use quantum_agent::prelude::*;
use quantum_agent::runtime::{RunControl, current_run_context};
use quantum_agent::stream::{ScopedTransformer, StreamCfg, stream_events};
use quantum_agent::typed;
use serde_json::{Value, json};

/// A node that writes a custom chunk, then waits until the consumer saw it (or 2 s).
fn writer_graph(seen: Arc<AtomicBool>) -> Arc<Graph> {
    let mut g = StateGraph::new([("seen", Reducer::Last)]);
    g.add_node(
        "x",
        node_fn(move |_, ctx: NodeCtx| {
            let seen = seen.clone();
            async move {
                ctx.write(json!("tok"));
                for _ in 0..400 {
                    if seen.load(Ordering::SeqCst) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Ok(vec![(
                    "seen".to_string(),
                    CVal::json(json!(seen.load(Ordering::SeqCst))),
                )])
            }
        }),
    )
    .unwrap();
    g.add_edge(START, "x").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn custom_reaches_invoke_sink_while_node_runs() {
    let seen = Arc::new(AtomicBool::new(false));
    let g = writer_graph(seen.clone());
    let cfg = StreamCfg::new(&[StreamMode::Custom, StreamMode::Values]);
    let mut last = Value::Null;
    invoke(
        &g,
        &Saver::memory(),
        "t",
        Input::Value(json!({})),
        &RunOpts {
            stream: cfg,
            ..Default::default()
        },
        &mut |e| {
            for p in e.parts(&cfg) {
                if p.mode == StreamMode::Custom {
                    seen.store(true, Ordering::SeqCst);
                } else {
                    last = p.data;
                }
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(last, json!({"seen": true}));
}

#[tokio::test(flavor = "multi_thread")]
async fn custom_reaches_v3_events_while_node_runs() {
    let seen = Arc::new(AtomicBool::new(false));
    let g = writer_graph(seen.clone());
    let run = stream_events(
        &g,
        &Saver::memory(),
        "t",
        Input::Value(json!({})),
        RunOpts::default(),
        vec![ScopedTransformer::factory(StreamMode::Custom)],
    );
    let custom = run.extension("custom").expect("custom projection");
    assert_eq!(custom.next().await, Some(json!("tok")));
    seen.store(true, Ordering::SeqCst);
    assert_eq!(run.output().await.unwrap(), Some(json!({"seen": true})));
    let mut methods = Vec::new();
    while let Some(e) = run.events().try_next() {
        methods.push(e.method.clone());
    }
    assert!(methods.iter().any(|m| m == "custom"), "{methods:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn cancel_awaits_inflight_saves() {
    let mut g = StateGraph::new([("n", Reducer::Last)]);
    g.add_node(
        "a",
        node_fn(|_, _| async { Ok(vec![("n".to_string(), CVal::json(json!(1)))]) }),
    )
    .unwrap();
    g.add_node(
        "slow",
        node_fn(|_, _| async {
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok(vec![("n".to_string(), CVal::json(json!(2)))])
        }),
    )
    .unwrap();
    g.add_edge(START, "a").unwrap();
    g.add_edge("a", "slow").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let saver = Saver::memory();
    let control = Arc::new(RunControl::default());
    let c2 = control.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        c2.request_cancel("client disconnected");
    });
    let started = std::time::Instant::now();
    let err = invoke(
        &g,
        &saver,
        "t",
        Input::Value(json!({"n": 0})),
        &RunOpts {
            control: Some(control.clone()),
            ..Default::default()
        },
        &mut |_| {},
    )
    .await
    .unwrap_err();
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(err.kind(), "CancelledError");
    assert_eq!(err.str_py(), "client disconnected");
    assert!(control.cancel_requested());
    // the checkpoints before the cancel are stored: `a` ran, `slow` is next
    let snap = get_state(&g, &saver, "t", None, false).await.unwrap();
    assert_eq!(snap.values_json(), json!({"n": 1}));
    assert_eq!(snap.next, ["slow"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn cancel_before_start_stores_input_checkpoint() {
    let mut g = StateGraph::new([("n", Reducer::Last)]);
    g.add_node(
        "a",
        node_fn(|_, _| async { Ok(vec![("n".to_string(), CVal::json(json!(1)))]) }),
    )
    .unwrap();
    g.add_edge(START, "a").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let saver = Saver::memory();
    let control = Arc::new(RunControl::default());
    control.request_cancel("early");
    let err = invoke(
        &g,
        &saver,
        "t",
        Input::Value(json!({"n": 0})),
        &RunOpts {
            control: Some(control),
            ..Default::default()
        },
        &mut |_| {},
    )
    .await
    .unwrap_err();
    assert_eq!(err.kind(), "CancelledError");
    // observed only once user tasks run: the input and `START` steps are stored, `a` is next
    let snap = get_state(&g, &saver, "t", None, false).await.unwrap();
    assert_eq!(snap.values_json(), json!({"n": 0}));
    assert_eq!(snap.next, ["a"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn add_messages_ids_message_objects_in_updates() {
    let mut g = StateGraph::messages_state();
    g.add_node(
        "n",
        node_fn(|_, _| async {
            Ok(vec![(
                "messages".to_string(),
                CVal::json(json!([
                    {"type": "ai", "content": "obj", "response_metadata": {}, "additional_kwargs": {}},
                    {"role": "user", "content": "dict"}
                ])),
            )])
        }),
    )
    .unwrap();
    g.add_edge(START, "n").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let cfg = StreamCfg::new(&[StreamMode::Updates, StreamMode::Values]);
    let (mut upd, mut vals) = (Value::Null, Value::Null);
    invoke(
        &g,
        &Saver::memory(),
        "t",
        Input::Value(json!({"messages": []})),
        &RunOpts {
            stream: cfg,
            ..Default::default()
        },
        &mut |e| {
            for p in e.parts(&cfg) {
                match p.mode {
                    StreamMode::Updates => upd = p.data,
                    _ => vals = p.data,
                }
            }
        },
    )
    .await
    .unwrap();
    let written = &upd["n"]["messages"];
    let id = written[0]["id"]
        .as_str()
        .expect("message object gets its id in the update");
    assert_eq!(vals["messages"][0]["id"], json!(id));
    // a plain dict is converted to a new message: the update keeps it without an id
    assert!(written[1].get("id").is_none_or(Value::is_null));
    assert!(vals["messages"][1]["id"].is_string());
}

#[tokio::test(flavor = "multi_thread")]
async fn non_dict_return_is_invalid_update() {
    let mut g = StateGraph::new([("some_key", Reducer::Last)]);
    g.add_node(
        "bad_node",
        node_fn(|_, _| async { Ok(typed::update_of(&json!(["whoops"]))) }),
    )
    .unwrap();
    g.add_edge(START, "bad_node").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let err = invoke(
        &g,
        &Saver::memory(),
        "t",
        Input::Value(json!({"some_key": "x"})),
        &RunOpts::default(),
        &mut |_| {},
    )
    .await
    .unwrap_err();
    assert_eq!(err.kind(), "InvalidUpdateError");
    assert_eq!(
        err.str_py(),
        "Expected dict, got ['whoops']\nFor troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/INVALID_GRAPH_NODE_RETURN_VALUE"
    );
}

/// A custom saver counting `get_tuple` calls.
struct CountingSaver(quantum_agent::checkpoint::base::ExampleSaver, Arc<std::sync::atomic::AtomicUsize>);

impl quantum_agent::checkpoint::base::BaseCheckpointSaver for CountingSaver {
    fn get_tuple(&self, config: quantum_agent::checkpoint::base::CheckpointConfig) -> BoxFut<Result<Option<quantum_agent::checkpoint::base::CheckpointTuple>, quantum_agent::checkpoint::value::Error>> {
        self.1.fetch_add(1, Ordering::SeqCst);
        self.0.get_tuple(config)
    }
    fn list(
        &self,
        config: Option<quantum_agent::checkpoint::base::CheckpointConfig>,
        filter: Option<serde_json::Map<String, Value>>,
        before: Option<quantum_agent::checkpoint::base::CheckpointConfig>,
        limit: Option<usize>,
    ) -> BoxFut<Result<Vec<quantum_agent::checkpoint::base::CheckpointTuple>, quantum_agent::checkpoint::value::Error>> {
        self.0.list(config, filter, before, limit)
    }
    fn put(
        &self,
        config: quantum_agent::checkpoint::base::CheckpointConfig,
        checkpoint: quantum_agent::checkpoint::base::Checkpoint,
        metadata: Value,
        new_versions: quantum_agent::indexmap::IndexMap<String, Value>,
    ) -> BoxFut<Result<quantum_agent::checkpoint::base::CheckpointConfig, quantum_agent::checkpoint::value::Error>> {
        self.0.put(config, checkpoint, metadata, new_versions)
    }
    fn put_writes(
        &self,
        config: quantum_agent::checkpoint::base::CheckpointConfig,
        writes: Vec<(String, quantum_agent::checkpoint::serde::Typed)>,
        task_id: String,
        task_path: String,
    ) -> BoxFut<Result<(), quantum_agent::checkpoint::value::Error>> {
        self.0.put_writes(config, writes, task_id, task_path)
    }
}

/// `get_state_history` builds each snapshot from the listed tuple (`_prepare_state_snapshot`):
/// no `get_tuple` per checkpoint, and the same snapshots as reading each one.
#[tokio::test(flavor = "multi_thread")]
async fn state_history_reads_only_the_list() {
    let mut g = StateGraph::new([("n", Reducer::Add)]);
    for name in ["a", "b"] {
        g.add_node(name, node_fn(|_, _| async move { Ok(vec![("n".to_string(), CVal::json(json!([1])))]) })).unwrap();
    }
    g.add_edge(START, "a").unwrap();
    g.add_edge("a", "b").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let gets = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let saver = Saver::from_base(Arc::new(CountingSaver(Default::default(), gets.clone())));
    for _ in 0..3 {
        invoke(&g, &saver, "t", Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    }
    gets.store(0, Ordering::SeqCst);
    let hist = get_state_history(&g, &saver, "t", None, None, None).await.unwrap();
    assert_eq!(gets.load(Ordering::SeqCst), 0);
    assert!(hist.len() >= 9, "{}", hist.len());
    for h in &hist {
        let one = get_state(&g, &saver, "t", h.checkpoint_id.as_deref(), false).await.unwrap();
        assert_eq!(format!("{h:?}"), format!("{one:?}"));
    }
}

/// `config["metadata"]` inside a node (`NodeCtx::run_metadata`), as upstream 1.2.24 shows it
/// for the same graphs: run metadata, `thread_id`, the task's `langgraph_*` keys; in a subgraph
/// also the parent task's `checkpoint_ns`, and the node's `add_node(metadata=…)`.
#[tokio::test(flavor = "multi_thread")]
async fn run_metadata_matches_config_metadata() {
    let seen = Arc::new(std::sync::Mutex::new(serde_json::Map::new()));
    let rec = |name: &'static str, seen: Arc<std::sync::Mutex<serde_json::Map<String, Value>>>| {
        node_fn(move |_, ctx: NodeCtx| {
            let seen = seen.clone();
            async move {
                seen.lock().unwrap().insert(name.into(), Value::Object(ctx.run_metadata().cloned().unwrap_or_default()));
                Ok(vec![])
            }
        })
    };
    let mut sub = StateGraph::new([("x", Reducer::Last)]);
    let nm: serde_json::Map<String, Value> = serde_json::from_value(json!({"nm": 1})).unwrap();
    sub.add_node_with("inner", rec("inner", seen.clone()), NodeOpts { metadata: Some(nm), ..Default::default() }).unwrap();
    sub.add_edge(START, "inner").unwrap();
    let sub = Arc::new(sub.compile(CompileOpts::default()).unwrap());
    let mut g = StateGraph::new([("x", Reducer::Last)]);
    g.add_node("outer", rec("outer", seen.clone())).unwrap();
    g.add_subgraph("sub", sub, SubCheckpointer::Inherit, NodeOpts::default()).unwrap();
    g.add_edge(START, "outer").unwrap();
    g.add_edge("outer", "sub").unwrap();
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let saver = Saver::memory();
    let md: serde_json::Map<String, Value> = serde_json::from_value(json!({"parent_thread_id": "p", "run_id": "r1"})).unwrap();
    invoke(&g, &saver, "t", Input::Value(json!({"x": 1})), &RunOpts { metadata: Some(md), ..Default::default() }, &mut |_| {}).await.unwrap();
    let seen = seen.lock().unwrap().clone();
    let (outer, inner) = (&seen["outer"], &seen["inner"]);
    let ns = |v: &Value| v.as_str().unwrap().to_string();
    for (m, node) in [(outer, "outer"), (inner, "inner")] {
        assert_eq!(m["parent_thread_id"], "p");
        assert_eq!(m["run_id"], "r1");
        assert_eq!(m["thread_id"], "t");
        assert_eq!(m["langgraph_step"], 1);
        assert_eq!(m["langgraph_node"], node);
        assert_eq!(m["langgraph_triggers"], json!([format!("branch:to:{node}")]));
        assert_eq!(m["langgraph_path"], json!(["__pregel_pull", node]));
        assert!(m.get("checkpoint_map").is_none());
    }
    assert!(ns(&outer["langgraph_checkpoint_ns"]).starts_with("outer:"));
    assert!(outer.get("checkpoint_ns").is_none() && outer.get("nm").is_none());
    let sub_ns = ns(&inner["checkpoint_ns"]);
    assert!(sub_ns.starts_with("sub:") && !sub_ns.contains('|'));
    assert!(ns(&inner["langgraph_checkpoint_ns"]).starts_with(&format!("{sub_ns}|inner:")));
    assert_eq!(inner["nm"], 1);
}

/// `RunOpts::run_context` reaches every task: a lone task (run in place), parallel tasks
/// (spawned), and a subgraph's tasks; outside the run there is none.
#[tokio::test(flavor = "multi_thread")]
async fn run_context_reaches_every_task() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::<(String, Option<String>)>::new()));
    let rec = |name: &'static str, seen: Arc<std::sync::Mutex<Vec<(String, Option<String>)>>>| {
        node_fn(move |_, _ctx: NodeCtx| {
            let seen = seen.clone();
            async move {
                let v = current_run_context().and_then(|c| c.downcast_ref::<String>().cloned());
                seen.lock().unwrap().push((name.to_string(), v));
                Ok(vec![])
            }
        })
    };
    let mut sub = StateGraph::new([("x", Reducer::Last)]);
    sub.add_node("inner", rec("inner", seen.clone())).unwrap();
    sub.add_edge(START, "inner").unwrap();
    let sub = Arc::new(sub.compile(CompileOpts::default()).unwrap());
    let mut g = StateGraph::new([("x", Reducer::Last)]);
    g.add_node("first", rec("first", seen.clone())).unwrap();
    g.add_node("a", rec("a", seen.clone())).unwrap();
    g.add_node("b", rec("b", seen.clone())).unwrap();
    g.add_subgraph("sub", sub, SubCheckpointer::Inherit, NodeOpts::default()).unwrap();
    g.add_edge(START, "first").unwrap();
    for n in ["a", "b", "sub"] {
        g.add_edge("first", n).unwrap();
    }
    let g = Arc::new(g.compile(CompileOpts::default()).unwrap());
    let opts = RunOpts { run_context: Some(Arc::new("user-1".to_string())), ..Default::default() };
    invoke(&g, &Saver::memory(), "t", Input::Value(json!({"x": 1})), &opts, &mut |_| {}).await.unwrap();
    let mut seen = seen.lock().unwrap().clone();
    seen.sort();
    let want: Vec<(String, Option<String>)> = ["a", "b", "first", "inner"].iter().map(|n| (n.to_string(), Some("user-1".to_string()))).collect();
    assert_eq!(seen, want);
    assert!(current_run_context().is_none());
}
