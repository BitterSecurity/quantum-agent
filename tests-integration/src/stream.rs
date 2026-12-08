//! Upstream tutorial: streaming (`stream_mode=["updates", "messages", "values"]`).

use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::ChatModelRef;
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages;
use serde_json::json;

use crate::react;

/// The model turns this tutorial replays (the `react` tutorial's).
pub fn recorded() -> GenericFakeChatModel {
    react::recorded()
}

/// Runs the `react` agent with three stream modes and summarizes each event.
pub async fn run(model: ChatModelRef) -> Result<Vec<String>, Fail> {
    let agent = react::agent(model)?;
    let opts = RunOpts {
        stream: StreamCfg::new(&[
            StreamMode::Updates,
            StreamMode::Messages,
            StreamMode::Values,
        ]),
        ..Default::default()
    };
    let input = json!({"messages": [{"role": "user", "content": react::QUESTION}]});
    let mut out: Vec<String> = Vec::new();
    let mut tokens: Option<(String, Vec<String>)> = None;
    let flush = |out: &mut Vec<String>, tokens: &mut Option<(String, Vec<String>)>| {
        if let Some((node, chunks)) = tokens.take() {
            out.push(format!("messages {node}: tokens {}", chunks.join("|")));
        }
    };
    invoke(
        &agent,
        &Saver::memory(),
        "stream",
        Input::Value(input),
        &opts,
        &mut |event| match &event {
            Event::Messages(m) if m.message["type"] == "AIMessageChunk" => {
                let text = messages::content_text(&m.message);
                if text.is_empty() {
                    return;
                }
                let node = m.metadata["langgraph_node"]
                    .as_str()
                    .unwrap_or("?")
                    .to_string();
                tokens
                    .get_or_insert_with(|| (node, Vec::new()))
                    .1
                    .push(text);
            }
            Event::Messages(m) => {
                flush(&mut out, &mut tokens);
                out.push(format!(
                    "messages {}: {} message",
                    m.metadata["langgraph_node"].as_str().unwrap_or("?"),
                    messages::msg_type(&m.message)
                ));
            }
            Event::Updates { node, .. } => {
                flush(&mut out, &mut tokens);
                let update = event.updates_json().unwrap_or_default();
                let wrote: Vec<String> = update[node.as_str()]
                    .as_object()
                    .map(|o| o.keys().cloned().collect())
                    .unwrap_or_default();
                out.push(format!("updates {node}: wrote {}", wrote.join(", ")));
            }
            Event::Values { .. } => {
                flush(&mut out, &mut tokens);
                let n = event
                    .values_json()
                    .map(|v| v["messages"].as_array().map_or(0, Vec::len))
                    .unwrap_or(0);
                out.push(format!("values: {n} messages"));
            }
            _ => {}
        },
    )
    .await?;
    flush(&mut out, &mut tokens);
    Ok(out)
}
