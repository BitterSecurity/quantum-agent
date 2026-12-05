//! Upstream how-to: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), approve or reject.
//! A node pauses the run with `interrupt`, the caller reads the interrupt, and
//! `Input::Resume` (upstream's `Command(resume=…)`) continues it with the human's answer.

use quantum_agent::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Approval {
    action: String,
    status: String,
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let mut builder = TypedGraph::<Approval>::new();
    builder.add_node("approval", |state: Approval, ctx: NodeCtx| async move {
        let answer =
            ctx.interrupt(json!({"question": "Approve this action?", "action": state.action}))?;
        let next = if answer.as_bool() == Some(true) {
            "proceed"
        } else {
            "cancel"
        };
        Ok(Command::new(vec![], vec![Goto::Node(next.into())]))
    })?;
    builder.add_node("proceed", |_: Approval, _| async move {
        Ok(ApprovalUpdate {
            status: Some("approved".into()),
            ..Default::default()
        })
    })?;
    builder.add_node("cancel", |_: Approval, _| async move {
        Ok(ApprovalUpdate {
            status: Some("rejected".into()),
            ..Default::default()
        })
    })?;
    builder.add_edge(START, "approval")?;
    builder.add_edge("proceed", END)?;
    builder.add_edge("cancel", END)?;
    let graph = builder.compile(CompileOpts::default())?;
    let saver = Saver::memory();

    for (thread, answer) in [("approve-1", true), ("reject-1", false)] {
        let input = json!({"action": "transfer $500", "status": "pending"});
        let paused = invoke_v2(
            &graph.graph,
            &saver,
            thread,
            Input::Value(input),
            &RunOpts::default(),
        )
        .await?;
        for interrupt in paused.typed_interrupts() {
            println!("[{thread}] interrupted: {}", interrupt.value);
        }
        let snapshot = get_state(&graph.graph, &saver, thread, None, false).await?;
        println!("[{thread}] waiting at {:?}", snapshot.next);

        let done = invoke_v2(
            &graph.graph,
            &saver,
            thread,
            Input::Resume(json!(answer)),
            &RunOpts::default(),
        )
        .await?;
        println!(
            "[{thread}] resumed with {answer}: status {}",
            done.value["status"]
        );
    }
    Ok(())
}
