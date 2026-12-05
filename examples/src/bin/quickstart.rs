//! Upstream how-to: the [quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
//! agent.

use std::sync::Arc;

use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages::{self, ToolCall};
use quantum_agent_llm::tool::tool_fn;
use quantum_agent_llm::{ToolNode, tools_condition};
use serde_json::{Value, json};

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let get_weather = tool_fn(
        "get_weather",
        "Get the weather for a city.",
        json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        |args, _runtime| async move {
            let city = args.get("city").and_then(Value::as_str).unwrap_or("?");
            Ok::<_, Fail>(format!("It is sunny in {city}."))
        },
    );
    let call = ToolCall::new("get_weather", json!({"city": "Seoul"}), "call_1");
    let model = Arc::new(GenericFakeChatModel::new([
        messages::ai("", None, &[call]),
        json!("It is sunny in Seoul."),
    ]));
    let tools = vec![get_weather.into_ref()];
    let specs: Vec<_> = tools.iter().map(|t| t.spec()).collect();

    let mut builder = StateGraph::messages_state();
    builder.add_node(
        "agent",
        node_fn(move |input: NodeInput, ctx: NodeCtx| {
            let (model, specs) = (model.clone(), specs.clone());
            async move {
                let history = input.get("messages").map_or(json!([]), |m| m.value());
                let request = ModelRequest::new(
                    history.as_array().cloned().unwrap_or_default(),
                    specs,
                );
                let reply = model.invoke(request.with_stream(&ctx)).await?;
                Ok(NodeOut::Value(json!({"messages": [reply]})))
            }
        }),
    )?;
    ToolNode::new(tools).add_to(&mut builder, "tools")?;
    builder.add_edge(START, "agent")?;
    builder.add_conditional_edges(
        "agent",
        "tools_condition",
        tools_condition("messages"),
        PathMap::None,
    )?;
    builder.add_edge("tools", "agent")?;
    let agent = Arc::new(builder.compile(CompileOpts::default())?);

    let question = json!({"role": "user", "content": "What is the weather in Seoul?"});
    let out = agent.invoke(json!({"messages": [question]})).await?;
    let history = out.value["messages"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    println!(
        "{}",
        messages::content_text(history.last().unwrap_or(&Value::Null))
    );
    Ok(())
}
