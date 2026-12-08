//! Upstream tutorial: persistence (checkpointer, `get_state`, `get_state_history`, time travel).

use std::path::Path;
use std::sync::Arc;

use quantum_agent::errors::fail;
use quantum_agent::prelude::*;
use quantum_agent_checkpoint_sqlite::SqliteSaver;
use quantum_agent_llm::chat_model::ChatModelRef;
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use serde_json::json;

use crate::model::{messages_of, react_graph, transcript};

const THREAD: &str = "conversation-1";

/// The model turns this tutorial replays.
pub fn recorded() -> GenericFakeChatModel {
    GenericFakeChatModel::new([
        json!("Nice to meet you, Bob."),
        json!("Your name is Bob."),
        json!("You told me your name is Bob."),
    ])
}

fn open(path: &Path) -> Result<Saver, Fail> {
    Ok(Saver::new(SqliteSaver::from_conn_string(
        &path.to_string_lossy(),
    )?))
}

async fn first_turn_then_restart(agent: &Arc<Graph>, path: &Path) -> Result<(), Fail> {
    let saver = open(path)?;
    invoke_v2(
        agent,
        &saver,
        THREAD,
        user("Hi! I'm Bob."),
        &RunOpts::default(),
    )
    .await?;
    Ok(())
}

fn user(text: &str) -> Input {
    Input::Value(json!({"messages": [{"role": "user", "content": text}]}))
}

/// Two turns on one SQLite-backed thread, its state and history, then a fork from turn 1.
pub async fn run(model: ChatModelRef) -> Result<Vec<String>, Fail> {
    let path = std::env::temp_dir().join(format!(
        "quantum-agent-integration-tests-persist-{}.sqlite",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let agent = react_graph(
        model,
        Vec::new(),
        "You are a friendly assistant. Answer in one short sentence.",
    )?;
    let mut out = Vec::new();

    first_turn_then_restart(&agent, &path).await?;
    let saver = open(&path)?;
    let after_turn_1 = get_state(&agent, &saver, THREAD, None, false).await?;
    out.push(format!(
        "after turn 1: {} messages, checkpoint step {}",
        messages_of(&after_turn_1.values_json()).len(),
        step(&after_turn_1)
    ));

    invoke_v2(
        &agent,
        &saver,
        THREAD,
        user("What's my name?"),
        &RunOpts::default(),
    )
    .await?;
    let now = get_state(&agent, &saver, THREAD, None, false).await?;
    out.push("thread:".into());
    out.extend(
        transcript(&messages_of(&now.values_json()))
            .into_iter()
            .map(|l| format!("  {l}")),
    );
    out.push(format!("next: {:?}", now.next));

    let history = get_state_history(&agent, &saver, THREAD, None, None, None).await?;
    out.push(format!(
        "history: {} checkpoints, newest first",
        history.len()
    ));
    for s in &history {
        out.push(format!(
            "  step {} source {} messages {} next {:?}",
            step(s),
            source(s),
            messages_of(&s.values_json()).len(),
            s.next
        ));
    }

    let fork_from = after_turn_1
        .checkpoint_id
        .clone()
        .ok_or_else(|| fail("ValueError", "no checkpoint after turn 1"))?;
    let fork = RunOpts {
        checkpoint_id: Some(fork_from),
        ..Default::default()
    };
    let forked = invoke_v2(
        &agent,
        &saver,
        THREAD,
        user("Do you remember my name?"),
        &fork,
    )
    .await?;
    out.push("fork from turn 1:".into());
    out.extend(
        transcript(&messages_of(&forked.value))
            .into_iter()
            .map(|l| format!("  {l}")),
    );
    let history = get_state_history(&agent, &saver, THREAD, None, None, None).await?;
    out.push(format!("history after fork: {} checkpoints", history.len()));

    drop(saver);
    let _ = std::fs::remove_file(&path);
    Ok(out)
}

fn step(s: &StateSnapshot) -> i64 {
    s.metadata
        .as_ref()
        .and_then(|m| m["step"].as_i64())
        .unwrap_or(-99)
}

fn source(s: &StateSnapshot) -> String {
    s.metadata
        .as_ref()
        .and_then(|m| m["source"].as_str())
        .unwrap_or("?")
        .to_string()
}
