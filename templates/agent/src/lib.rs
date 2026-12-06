//! A general agent (`create_quantum_agent_preset`): a chat model with your tools, a file system kept in
//! the graph state (`ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`), a
//! general-purpose sub-agent (`task`) and context summarization.
//!
//! The model is any OpenAI-compatible endpoint, configured from the environment (see
//! `.env.example`). [`build_graph`] constructs the graph for a configured model.

use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use quantum_agent_harness::quantum_agent::errors::fail;
use serde_json::{Map, Value, json};

const SYSTEM_PROMPT: &str =
    "You are a helpful assistant. Use the tools for arithmetic and answer briefly.";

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
            tools: tools(),
            model_info,
            ..Default::default()
        },
    )
}

fn int_arg(a: &Map<String, Value>, k: &str) -> Result<i64, Fail> {
    a.get(k)
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
        })
        .ok_or_else(|| fail("ValueError", format!("{k} must be an integer")))
}

fn two_ints() -> Value {
    json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"]
    })
}

/// The agent's tools: replace or extend them.
pub fn tools() -> Vec<ToolRef> {
    vec![
        tool_fn(
            "add",
            "Add two integers.",
            two_ints(),
            |a, _rt| async move { Ok::<_, Fail>(json!(int_arg(&a, "a")? + int_arg(&a, "b")?)) },
        )
        .into_ref(),
        tool_fn(
            "multiply",
            "Multiply two integers.",
            two_ints(),
            |a, _rt| async move { Ok::<_, Fail>(json!(int_arg(&a, "a")? * int_arg(&a, "b")?)) },
        )
        .into_ref(),
    ]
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
    use super::*;

    #[tokio::test]
    async fn calls_a_tool_then_answers() -> Result<(), Fail> {
        let model = GenericFakeChatModel::new([
            messages::ai(
                "",
                None,
                &[ToolCall::new("add", json!({"a": 2, "b": 3}), "call_1")],
            ),
            json!("2 + 3 = 5"),
        ]);
        let graph = Arc::new(agent(Arc::new(model), ModelInfo::default())?);
        let out = graph
            .invoke(json!({"messages": [{"role": "user", "content": "add 2 and 3"}]}))
            .await?;
        let history = out.value["messages"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let tool = history
            .iter()
            .find(|m| messages::msg_type(m) == "tool")
            .expect("a tool message");
        assert_eq!(tool["name"], "add");
        assert_eq!(messages::content_text(tool), "5");
        assert_eq!(messages::content_text(history.last().unwrap()), "2 + 3 = 5");
        Ok(())
    }
}
