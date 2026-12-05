//! Upstream how-to: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence), [view thread state and
//! history](https://docs.langchain.com/oss/python/langgraph/add-memory) and [time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel).
//! A checkpointer keeps each thread's state between runs. Read it back with `get_state` and
//! `get_state_history`, edit it with `update_state`, and replay from an earlier checkpoint.

use quantum_agent::pregel::update_state;
use quantum_agent::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Chat {
    #[state(reducer = "add")]
    lines: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let mut builder = TypedGraph::<Chat>::new();
    builder.add_node("reply", |state: Chat, _| async move {
        let heard = state.lines.len();
        Ok(ChatUpdate {
            lines: Some(vec![format!("bot: I have heard {heard} line(s)")]),
        })
    })?;
    builder.add_edge(START, "reply")?;
    let graph = builder.compile(CompileOpts::default())?;
    let saver = Saver::memory();

    let turns = [
        ("thread-1", "user: hi, I am Bob"),
        ("thread-1", "user: what is my name?"),
        ("thread-2", "user: hello"),
    ];
    for (thread, line) in turns {
        let state = graph
            .invoke(&saver, thread, json!({"lines": [line]}))
            .await?;
        println!("{thread}: {:?}", state.lines);
    }

    let history = get_state_history(&graph.graph, &saver, "thread-1", None, None, None).await?;
    for snapshot in &history {
        let step = snapshot
            .metadata
            .as_ref()
            .map_or(json!(null), |m| m["step"].clone());
        let lines = snapshot.values_json()["lines"]
            .as_array()
            .map_or(0, Vec::len);
        println!(
            "checkpoint step {step}: {lines} line(s), next {:?}",
            snapshot.next
        );
    }

    update_state(
        &graph.graph,
        &saver,
        "thread-1",
        None,
        Some(NodeOut::Value(
            json!({"lines": ["note: Bob prefers short answers"]}),
        )),
        Some("reply"),
    )
    .await?;
    println!(
        "after update_state: {:?}",
        graph.get_state(&saver, "thread-1").await?.lines
    );

    let before_first_reply = history
        .iter()
        .find(|s| {
            s.next == ["reply"] && s.values_json()["lines"].as_array().map_or(0, Vec::len) == 1
        })
        .and_then(|s| s.checkpoint_id.clone());
    let opts = RunOpts {
        checkpoint_id: before_first_reply,
        ..Default::default()
    };
    let replayed = graph.run(&saver, "thread-1", Input::None, &opts).await?;
    println!("replayed from the first turn: {:?}", replayed.lines);
    Ok(())
}
