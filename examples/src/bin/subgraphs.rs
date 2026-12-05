//! Upstream how-to: [Use subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs).
//! A compiled graph added as a node shares state keys with its parent. A graph with a different
//! state is called from inside a node, which maps the state in and out.

use quantum_agent::graph::SubCheckpointer;
use quantum_agent::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Parent {
    topic: String,
    plan: String,
    summary: String,
}

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Research {
    question: String,
    answer: String,
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let mut planner = TypedGraph::<Parent>::new();
    planner.add_node("plan", |state: Parent, _| async move {
        Ok(ParentUpdate {
            plan: Some(format!("read about {}", state.topic)),
            ..Default::default()
        })
    })?;
    planner.add_edge(START, "plan")?;
    let planner = planner.compile(CompileOpts::default())?;

    let mut research = TypedGraph::<Research>::new();
    research.add_node("answer", |state: Research, _| async move {
        Ok(ResearchUpdate {
            answer: Some(format!("notes for '{}'", state.question)),
            ..Default::default()
        })
    })?;
    research.add_edge(START, "answer")?;
    let research = research.compile(CompileOpts::default())?;

    let mut builder = TypedGraph::<Parent>::new();
    builder.add_subgraph("planner", &planner, SubCheckpointer::Inherit)?;
    builder.add_node("research", move |state: Parent, ctx: NodeCtx| {
        let research = research.graph.clone();
        async move {
            let out = ctx
                .invoke_subgraph(&research, json!({"question": state.plan}))
                .await?;
            let answer = out["answer"].as_str().unwrap_or_default().to_string();
            Ok(ParentUpdate {
                summary: Some(answer),
                ..Default::default()
            })
        }
    })?;
    builder.add_edge(START, "planner")?;
    builder.add_edge("planner", "research")?;
    let graph = builder.compile(CompileOpts::default())?;

    let saver = Saver::memory();
    let result = graph
        .invoke(&saver, "thread-1", json!({"topic": "rust"}))
        .await?;
    println!("plan: {}", result.plan);
    println!("summary: {}", result.summary);
    let snapshot = get_state(&graph.graph, &saver, "thread-1", None, false).await?;
    println!("parent checkpoint values: {}", snapshot.values_json());
    Ok(())
}
