//! Upstream how-to: [Use the graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api), with
//! [conditional edges](https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow) and [visualization](https://docs.langchain.com/oss/python/langgraph/graph-api-visualize).
//! A typed state with a reducer, nodes, a conditional edge that loops, and the graph as Mermaid.

use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Counter {
    count: i64,
    #[state(reducer = "add")]
    log: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let mut builder = TypedGraph::<Counter>::new();
    builder.add_node("increment", |state: Counter, _| async move {
        let count = state.count + 1;
        Ok(CounterUpdate {
            count: Some(count),
            log: Some(vec![format!("count is {count}")]),
        })
    })?;
    builder.add_node("report", |state: Counter, _| async move {
        Ok(CounterUpdate {
            log: Some(vec![format!("stopped at {}", state.count)]),
            ..Default::default()
        })
    })?;
    builder.add_edge(START, "increment")?;
    builder.add_conditional_edges(
        "increment",
        "keep_going",
        |state: &Counter| {
            if state.count < 3 {
                "increment"
            } else {
                "report"
            }
        },
        PathMap::List(vec!["increment".into(), "report".into()]),
    )?;
    builder.add_edge("report", END)?;
    let graph = builder.compile(CompileOpts::default())?;

    let result = graph.invoke(&Saver::null(), "", Counter::default()).await?;
    println!("count: {}", result.count);
    for line in &result.log {
        println!("log: {line}");
    }
    print!("{}", graph.graph.get_graph(0).await?.draw_mermaid()?);
    Ok(())
}
