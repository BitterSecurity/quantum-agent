//! Shared parts of the tutorials: the ReAct graph, the optional live model, and transcript
//! formatting.

use std::sync::Arc;
use std::time::Duration;

use quantum_agent::errors::fail;
use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::{ChatModelRef, ModelRequest, ToolSpec};
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages;
use quantum_agent_llm::openai::{ChatOpenAi, OpenAiConfig};
use quantum_agent_llm::tool::ToolRef;
use quantum_agent_llm::{ToolNode, tools_condition};
use serde_json::{Value, json};

/// An OpenAI-compatible model configured from `LG_LLM_BASE_URL`, `LG_LLM_MODEL`, and
/// `LG_LLM_KEY_FILE`. The key is read from the file and never printed.
pub fn live() -> Result<ChatModelRef, Fail> {
    let base = std::env::var("LG_LLM_BASE_URL")
        .map_err(|_| fail("KeyError", "set LG_LLM_BASE_URL for --live"))?;
    let model = std::env::var("LG_LLM_MODEL")
        .map_err(|_| fail("KeyError", "set LG_LLM_MODEL for --live"))?;
    let key = std::env::var("LG_LLM_KEY_FILE")
        .map_err(|_| fail("KeyError", "set LG_LLM_KEY_FILE for --live"))?;
    let cfg = OpenAiConfig::new(base, model)
        .api_key_file(key)
        .temperature(0.0)
        .timeout(Duration::from_secs(120));
    Ok(Arc::new(ChatOpenAi::new(cfg)?))
}

/// The prebuilt ReAct loop built from core parts: a model node, a `ToolNode`, and
/// `tools_condition` routing back to the model until it stops calling tools.
pub fn react_graph(
    model: ChatModelRef,
    tools: Vec<ToolRef>,
    system: &str,
) -> Result<Arc<Graph>, Fail> {
    let specs: Arc<Vec<ToolSpec>> = Arc::new(tools.iter().map(|t| t.spec()).collect());
    model.bind_tools(&specs)?;
    let system = messages::system(system);
    let mut g = StateGraph::messages_state();
    g.add_node(
        "agent",
        node_fn(move |input: NodeInput, ctx: NodeCtx| {
            let (model, specs, system) = (model.clone(), specs.clone(), system.clone());
            async move {
                let history = input
                    .get("messages")
                    .map(|m| messages::as_list(&m.value()))
                    .unwrap_or_default();
                let prompt = std::iter::once(system).chain(history).collect();
                let request = ModelRequest::new(prompt, specs.to_vec()).with_stream(&ctx);
                let reply = model.invoke(request).await?;
                Ok::<_, Fail>(NodeOut::Value(json!({"messages": [reply]})))
            }
        }),
    )?;
    ToolNode::new(tools).add_to(&mut g, "tools")?;
    g.add_edge(START, "agent")?;
    g.add_conditional_edges(
        "agent",
        "tools_condition",
        tools_condition("messages"),
        PathMap::None,
    )?;
    g.add_edge("tools", "agent")?;
    Ok(Arc::new(g.compile(CompileOpts::default())?))
}

/// One line per message: `role: text`, or the tool calls an AI message made.
pub fn transcript(messages: &[Value]) -> Vec<String> {
    messages
        .iter()
        .map(|m| {
            let text = messages::content_text(m);
            match messages::msg_type(m) {
                "ai" => {
                    let calls = messages::tool_calls(m);
                    if calls.is_empty() {
                        format!("ai: {text}")
                    } else {
                        let calls: Vec<String> = calls
                            .iter()
                            .map(|c| format!("{}({})", c.name, c.args))
                            .collect();
                        format!("ai -> {}", calls.join(", "))
                    }
                }
                "tool" => format!("tool {}: {text}", m["name"].as_str().unwrap_or("?")),
                other => format!("{other}: {text}"),
            }
        })
        .collect()
}

/// The `messages` list of a graph state, or an empty list.
pub fn messages_of(state: &Value) -> Vec<Value> {
    state["messages"].as_array().cloned().unwrap_or_default()
}

/// Runs a tutorial with its recorded model, or with the live model when `--live` is passed,
/// and prints the transcript.
pub async fn main<F, Fut>(recorded: fn() -> GenericFakeChatModel, run: F)
where
    F: FnOnce(ChatModelRef) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<String>, Fail>>,
{
    let model: ChatModelRef = if std::env::args().any(|a| a == "--live") {
        match live() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        }
    } else {
        Arc::new(recorded())
    };
    match run(model).await {
        Ok(lines) => lines.iter().for_each(|l| println!("{l}")),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
