use std::time::Instant;

use quantum_agent::prelude::*;
use quantum_agent_checkpoint_sqlite::SqliteSaver;
use serde::{Deserialize, Serialize};
use serde_json::json;

const OPERATIONS: i64 = 100;
const TRIALS: usize = 5;

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Counter {
    count: i64,
}

fn graph() -> Result<Compiled<Counter>, Fail> {
    let mut builder = TypedGraph::<Counter>::new();
    builder.add_node("increment", |state: Counter, _| async move {
        Ok(CounterUpdate {
            count: Some(state.count + 1),
        })
    })?;
    builder.add_edge(START, "increment")?;
    builder.compile(CompileOpts::default())
}

async fn measure(graph: &Compiled<Counter>, saver: &Saver, backend: &str, trial: usize) -> usize {
    let mut failures = 0;
    let start = Instant::now();
    for expected in 1..=OPERATIONS {
        match graph.invoke(saver, "bench", json!({})).await {
            Ok(state) if state.count == expected => {}
            _ => failures += 1,
        }
    }
    if graph
        .get_state(saver, "bench")
        .await
        .map_or(true, |state| state.count != OPERATIONS)
    {
        failures += 1;
    }
    let elapsed = start.elapsed();
    println!(
        "{backend},{trial},{OPERATIONS},{},{failures}",
        elapsed.as_nanos()
    );
    failures
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let graph = graph()?;
    println!("backend,trial,operations,elapsed_ns,failures");
    match std::env::args().nth(1).as_deref() {
        Some("--memory") => {
            let failures = measure(&graph, &Saver::memory(), "memory", 1).await;
            assert_eq!(failures, 0, "benchmark output or checkpoint was incorrect");
            return Ok(());
        }
        Some(_) => panic!("usage: checkpoint_benchmark [--memory]"),
        None => {}
    }
    let mut failures = 0;
    for trial in 1..=TRIALS {
        for backend in if trial % 2 == 1 {
            ["memory", "sqlite_file"]
        } else {
            ["sqlite_file", "memory"]
        } {
            if backend == "memory" {
                failures += measure(&graph, &Saver::memory(), backend, trial).await;
            } else {
                let db = std::env::temp_dir().join(format!(
                    "quantum-agent-benchmark-{}-{trial}.sqlite",
                    std::process::id()
                ));
                let saver = Saver::new(
                    SqliteSaver::from_conn_string(db.to_str().expect("UTF-8 temp path"))
                        .expect("open SQLite database"),
                );
                failures += measure(&graph, &saver, backend, trial).await;
                drop(saver);
                std::fs::remove_file(db).expect("remove benchmark database");
            }
        }
    }
    assert_eq!(failures, 0, "benchmark output or checkpoint was incorrect");
    Ok(())
}
