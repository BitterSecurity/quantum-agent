//! An agent for multi-step work (`create_quantum_agent_preset` with [`TodoListMiddleware`]): it plans
//! with a todo list (`write_todos`), keeps notes and drafts in a file system kept in the graph
//! state (`ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`) and hands
//! subtasks to a general-purpose sub-agent (`task`).
//!
//! The model is any OpenAI-compatible endpoint, configured from the environment (see
//! `.env.example`). [`build_graph`] constructs the graph for a configured model.

use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use quantum_agent_harness::quantum_agent::errors::fail;
use serde_json::Value;

const SYSTEM_PROMPT: &str = "You are a capable assistant for multi-step work. For any task with more than two steps, \
first write a plan with `write_todos` and keep it updated. Keep notes and drafts in files. Answer the user when the \
work is done.";

/// Build an agent graph from environment configuration.
pub fn build_graph() -> Result<Graph, Fail> {
    let model = ChatOpenAi::new(model_config()?)?;
    let info = ModelInfo::openai(&model, None);
    agent(Arc::new(model), info)
}

/// The agent on any chat model (the test passes a scripted one).
pub fn agent(model: Arc<dyn ChatModel>, model_info: ModelInfo) -> Result<Graph, Fail> {
    create_quantum_agent_preset(
        model,
        QuantumAgentOpts {
            system_prompt: Some(SYSTEM_PROMPT.into()),
            tools: Vec::new(),
            middleware: vec![Arc::new(TodoListMiddleware)],
            model_info,
            ..Default::default()
        },
    )
}

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.trim().is_empty())
}

/// The chat model configuration from the environment (see `.env.example`).
pub fn model_config() -> Result<OpenAiConfig, Fail> {
    let base = env("OPENAI_BASE_URL").unwrap_or_else(|| "https://api.openai.com/v1".into());
    let model = env("OPENAI_MODEL").unwrap_or_else(|| "gpt-4o-mini".into());
    let mut cfg = OpenAiConfig::new(base, model).temperature(0.0);
    cfg = match env("OPENAI_API_KEY_FILE") {
        Some(f) => cfg.api_key_file(f),
        None => cfg.api_key_env("OPENAI_API_KEY"),
    };
    if let Some(extra) = env("OPENAI_EXTRA_BODY") {
        let v: Value = serde_json::from_str(&extra)
            .map_err(|e| fail("ValueError", format!("OPENAI_EXTRA_BODY is not JSON: {e}")))?;
        cfg = cfg.extra_body(v);
    }
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[tokio::test]
    async fn plans_then_answers() -> Result<(), Fail> {
        let todos = json!([{"content": "say hello", "status": "completed"}]);
        let model = GenericFakeChatModel::new([
            messages::ai(
                "",
                None,
                &[ToolCall::new(
                    "write_todos",
                    json!({"todos": todos}),
                    "call_1",
                )],
            ),
            json!("Done: said hello."),
        ]);
        let graph = Arc::new(agent(Arc::new(model), ModelInfo::default())?);
        let out = graph
            .invoke(json!({"messages": [{"role": "user", "content": "say hello"}]}))
            .await?;
        assert_eq!(out.value["todos"], todos);
        let history = out.value["messages"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert!(
            history
                .iter()
                .any(|m| messages::msg_type(m) == "tool" && m["name"] == "write_todos")
        );
        assert_eq!(
            messages::content_text(history.last().unwrap()),
            "Done: said hello."
        );
        Ok(())
    }
}
