//! Upstream how-to: the [quickstart agent](https://docs.langchain.com/oss/python/langgraph/quickstart) with
//! [short-term memory](https://docs.langchain.com/oss/python/langgraph/add-memory) on a thread.
//! `GenericFakeChatModel` plays the model, so the run is offline and its output is fixed.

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
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
        |args, _runtime| async move {
            let city = args.get("city").and_then(Value::as_str).unwrap_or_default();
            Ok::<_, Fail>(format!("It is always sunny in {city}."))
        },
    );
    let model = Arc::new(GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "get_weather",
                json!({"city": "Seoul"}),
                "call_1",
            )],
        ),
        json!("It is sunny in Seoul."),
        json!("You asked about Seoul."),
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
                let prompt = std::iter::once(messages::system(
                    "You are a helpful weather assistant.",
                ))
                .chain(history.as_array().cloned().unwrap_or_default())
                .collect();
                let request = ModelRequest::new(prompt, specs);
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
    let saver = Saver::memory();

    for question in [
        "What is the weather in Seoul?",
        "Which city did I ask about?",
    ] {
        let input = json!({"messages": [{"role": "user", "content": question}]});
        invoke_v2(
            &agent,
            &saver,
            "chat-1",
            Input::Value(input),
            &RunOpts::default(),
        )
        .await?;
    }
    let state = get_state(&agent, &saver, "chat-1", None, false).await?;
    for message in state.values_json()["messages"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let calls: Vec<String> = messages::tool_calls(message)
            .iter()
            .map(|c| format!("{}({})", c.name, c.args))
            .collect();
        let text = if calls.is_empty() {
            messages::content_text(message)
        } else {
            calls.join(", ")
        };
        println!("{}: {text}", messages::msg_type(message));
    }
    Ok(())
}
