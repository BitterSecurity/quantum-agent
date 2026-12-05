//! Upstream how-to: [Send and Command](https://docs.langchain.com/oss/python/langgraph/graph-api-send-command).
//! A conditional edge sends one task per subject, each with its own input. The tasks run in
//! the same step and a reducer collects their results. A node then updates the state and ends
//! the run with one `Command`.

use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use quantum_agent::typed::state_of;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Overall {
    subjects: Vec<String>,
    #[state(reducer = "add")]
    jokes: Vec<String>,
    best: String,
}

#[derive(Deserialize)]
struct JokeInput {
    subject: String,
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let mut builder = TypedGraph::<Overall>::new();
    builder.add_node("generate_topics", |_: Overall, _| async move {
        Ok(OverallUpdate {
            subjects: Some(vec!["lions".into(), "elephants".into(), "penguins".into()]),
            ..Default::default()
        })
    })?;
    builder.inner.add_node(
        "generate_joke",
        node_fn(|input: NodeInput, _| async move {
            let JokeInput { subject } = state_of(&input)?;
            Ok(NodeOut::Value(
                json!({"jokes": [format!("a joke about {subject}")]}),
            ))
        }),
    )?;
    builder.add_node("pick_best", |state: Overall, _| async move {
        let best = state
            .jokes
            .iter()
            .max_by_key(|j| j.len())
            .cloned()
            .unwrap_or_default();
        Ok(Command {
            goto: vec![Goto::End],
            ..Command::from_update(json!({"best": best}))
        })
    })?;
    builder.add_edge(START, "generate_topics")?;
    builder.add_conditional_edges(
        "generate_topics",
        "continue_to_jokes",
        |state: &Overall| {
            Route::Send(
                state
                    .subjects
                    .iter()
                    .map(|s| ("generate_joke".to_string(), json!({"subject": s})))
                    .collect(),
            )
        },
        PathMap::None,
    )?;
    builder.add_edge("generate_joke", "pick_best")?;
    let graph = builder.compile(CompileOpts::default())?;

    let result = graph.invoke(&Saver::null(), "", json!({})).await?;
    for joke in &result.jokes {
        println!("joke: {joke}");
    }
    println!("best: {}", result.best);
    Ok(())
}
