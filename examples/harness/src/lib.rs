pub mod mini_deep;
pub mod model;

use std::path::Path;
use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use serde_json::{Value, json};

pub const QUESTION: &str =
    "When is the launch, who owns it, and what blocks it? Answer from the notes in the workspace.";

pub async fn ask(
    model: Arc<dyn ChatModel>,
    info: ModelInfo,
    notes: &Path,
) -> Result<Vec<Value>, Fail> {
    let agent = Arc::new(create_quantum_agent_preset(
        model,
        QuantumAgentOpts {
            system_prompt: Some(
                "You answer questions about the user's notes. Read the files before you answer."
                    .into(),
            ),
            backend: Some(Arc::new(FilesystemBackend::new(notes, true))),
            model_info: info,
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": QUESTION}]}))
        .await?;
    Ok(out.value["messages"]
        .as_array()
        .cloned()
        .unwrap_or_default())
}

pub fn transcript(history: &[Value]) -> Vec<String> {
    history
        .iter()
        .map(|m| {
            let text = messages::content_text(m);
            match messages::msg_type(m) {
                "ai" if !messages::tool_calls(m).is_empty() => {
                    let calls: Vec<String> = messages::tool_calls(m)
                        .iter()
                        .map(|c| format!("{}({})", c.name, c.args))
                        .collect();
                    format!("ai -> {}", calls.join(", "))
                }
                "tool" => format!(
                    "tool {}: {}",
                    m["name"].as_str().unwrap_or("?"),
                    text.replace('\n', "\\n")
                ),
                other => format!("{other}: {}", text.replace('\n', "\\n")),
            }
        })
        .collect()
}
