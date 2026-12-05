//! `stream_events` (v3) consumed live: projections while the run goes, a user transformer with
//! a wired projection, interleave, abort.

use std::sync::Arc;
use std::time::Duration;

use quantum_agent::prelude::*;
use quantum_agent::stream::{
    Emit, ProjectionSpec, ProtocolEvent, ScopedTransformer, StreamTransformer, TransformerFactory,
    stream_events,
};
use serde_json::{Value, json};

fn graph(sleep_ms: u64) -> Arc<Graph> {
    let mut g = StateGraph::new([("log", Reducer::Add)]);
    for (name, next) in [("a", "b"), ("b", "c"), ("c", END)] {
        g.add_node(
            name,
            node_fn(move |_, ctx: NodeCtx| async move {
                ctx.write(json!({"at": name}));
                tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
                Ok(vec![("log".to_string(), CVal::json(json!([name])))])
            }),
        )
        .unwrap();
        g.add_edge(name, next).unwrap();
    }
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

/// Counts finished tasks; pushes to a wired projection (`custom:done` in the main log).
struct Counter(usize);

impl StreamTransformer for Counter {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Tasks]
    }
    fn init(&mut self) -> Vec<ProjectionSpec> {
        vec![ProjectionSpec { key: "done".into(), wire_name: Some("done".into()) }]
    }
    fn process(&mut self, e: &mut ProtocolEvent, out: &mut Emit) -> bool {
        if e.method == "tasks" && e.data.get("result").is_some() {
            self.0 += 1;
            out.push("done", json!(self.0));
        }
        true
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn live_projections() {
    let g = graph(30);
    let saver = Saver::memory();
    let counter: TransformerFactory = Arc::new(|_: &[String]| Box::new(Counter(0)) as Box<dyn StreamTransformer>);
    let run = stream_events(
        &g,
        &saver,
        "t",
        Input::Value(json!({"log": []})),
        RunOpts::default(),
        vec![counter, ScopedTransformer::factory(StreamMode::Custom)],
    );
    // the first snapshot arrives while the run is still going
    let first = run.values().next().await.unwrap();
    assert_eq!(first, json!({"log": []}));
    assert!(!run.events().is_closed());
    // interleave custom writes and counter pushes in arrival order
    let mut seen = Vec::new();
    while let Some((name, v)) = run.interleave_next(&["custom", "done"]).await {
        seen.push((name, v));
    }
    let names: Vec<&str> = seen.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["custom", "done", "custom", "done", "custom", "done"]);
    assert_eq!(run.output().await.unwrap(), Some(json!({"log": ["a", "b", "c"]})));
    // the wired projection is in the main log as `custom:done`, with increasing seq
    let mut evs = Vec::new();
    while let Some(e) = run.events().try_next() {
        evs.push(e);
    }
    let done: Vec<Value> = evs.iter().filter(|e| e.method == "custom:done").map(|e| e.data.clone()).collect();
    assert_eq!(done, [json!(1), json!(2), json!(3)]);
    assert!(evs.windows(2).all(|w| w[0].seq() < w[1].seq()));
}

#[tokio::test(flavor = "multi_thread")]
async fn abort_stops_the_run() {
    let g = graph(200);
    let saver = Saver::memory();
    let run = stream_events(&g, &saver, "t", Input::Value(json!({"log": []})), RunOpts::default(), vec![]);
    let _ = run.values().next().await;
    run.abort();
    assert!(run.events().is_closed());
    let rest = run.values().collect().await;
    assert!(rest.len() < 3, "aborted run kept going: {rest:?}");
}
