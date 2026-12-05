//! Upstream how-to: [Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api).
//! Tasks run in parallel inside an entrypoint, the entrypoint pauses for review with
//! `interrupt`, and a later run on the same thread reads the last result as `previous`.

use std::sync::Arc;

use quantum_agent::func::EntryOpts;
use quantum_agent::prelude::*;
use serde_json::{Value, json};

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let write_title = task("write_title", |topic: Value, _| async move {
        Ok(json!(format!(
            "All about {}",
            topic.as_str().unwrap_or_default()
        )))
    })
    .build();
    let write_essay = task("write_essay", |topic: Value, _| async move {
        Ok(json!(format!(
            "An essay about {}.",
            topic.as_str().unwrap_or_default()
        )))
    })
    .build();

    let workflow = Arc::new(entrypoint(
        "workflow",
        EntryOpts::default(),
        move |topic: Value, ctx: NodeCtx| {
            let (write_title, write_essay) = (write_title.clone(), write_essay.clone());
            async move {
                let runs_before = ctx.previous().and_then(|p| p["runs"].as_i64()).unwrap_or(0);
                let (title, essay) = tokio::join!(
                    ctx.call(&write_title, topic.clone()),
                    ctx.call(&write_essay, topic)
                );
                let (title, essay) = ((*title?).clone(), (*essay?).clone());
                let approved =
                    ctx.interrupt(json!({"title": title, "essay": essay, "action": "approve?"}))?;
                Ok(
                    json!({"title": title, "essay": essay, "approved": *approved, "runs": runs_before + 1}),
                )
            }
        },
    ));
    let saver = Saver::memory();

    let paused = invoke_v2(
        &workflow,
        &saver,
        "essay-1",
        Input::Value(json!("cats")),
        &RunOpts::default(),
    )
    .await?;
    println!("interrupt: {}", paused.typed_interrupts()[0].value);
    let done = invoke_v2(
        &workflow,
        &saver,
        "essay-1",
        Input::Resume(json!(true)),
        &RunOpts::default(),
    )
    .await?;
    println!("result: {}", done.value);

    invoke_v2(
        &workflow,
        &saver,
        "essay-1",
        Input::Value(json!("dogs")),
        &RunOpts::default(),
    )
    .await?;
    let again = invoke_v2(
        &workflow,
        &saver,
        "essay-1",
        Input::Resume(json!(false)),
        &RunOpts::default(),
    )
    .await?;
    println!("second run: {}", again.value);
    Ok(())
}
