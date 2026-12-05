//! Upstream how-to: the [agent with `ToolNode`](https://docs.langchain.com/oss/python/langgraph/workflows-agents) and
//! [`Command` inside tools](https://docs.langchain.com/oss/python/langgraph/graph-api-send-command).
//! `ToolNode` and `tools_condition` in your own graph. One tool reads the graph state through
//! its runtime, the other updates the state with a `Command`.

use std::sync::Arc;

use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages::{self, ToolCall};
use quantum_agent_llm::tool::{ToolRef, tool_fn};
use quantum_agent_llm::{ToolNode, tools_condition};
use serde_json::{Value, json};

fn tools() -> Vec<ToolRef> {
    let save_name = tool_fn(
        "save_name",
        "Remember the user's name.",
        json!({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}),
        |args, runtime| async move {
            let name = args
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let reply = messages::tool("Saved.", &runtime.tool_call_id, Some("save_name"));
            Ok::<_, Fail>(Command::from_update(
                json!({"user_name": name, "messages": [reply]}),
            ))
        },
    );
    let greet = tool_fn(
        "greet",
        "Greet the user by the saved name.",
        json!({"type": "object", "properties": {}}),
        |_args, runtime| async move {
            let name = runtime.state["user_name"]
                .as_str()
                .unwrap_or("stranger")
                .to_string();
            Ok::<_, Fail>(format!("Hello, {name}!"))
        },
    );
    vec![save_name.into_ref(), greet.into_ref()]
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let model = Arc::new(GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new("save_name", json!({"name": "Ada"}), "call_1")],
        ),
        messages::ai("", None, &[ToolCall::new("greet", json!({}), "call_2")]),
        json!("Done: I saved your name and greeted you."),
    ]));

    let mut builder = StateGraph::new([
        ("messages", Reducer::Messages),
        ("user_name", Reducer::Last),
    ]);
    builder.add_node(
        "agent",
        node_fn(move |input: NodeInput, ctx: NodeCtx| {
            let model = model.clone();
            async move {
                let history = input.get("messages").map_or(json!([]), |m| m.value());
                let request =
                    ModelRequest::new(history.as_array().cloned().unwrap_or_default(), vec![]);
                let reply = model.invoke(request.with_stream(&ctx)).await?;
                Ok(NodeOut::Value(json!({"messages": [reply]})))
            }
        }),
    )?;
    builder.add_node("tools", ToolNode::new(tools()).node())?;
    builder.add_edge(START, "agent")?;
    builder.add_conditional_edges(
        "agent",
        "tools_condition",
        tools_condition("messages"),
        PathMap::None,
    )?;
    builder.add_edge("tools", "agent")?;
    let graph = Arc::new(builder.compile(CompileOpts::default())?);

    let out = graph
        .invoke(json!({"messages": [{"role": "user", "content": "I am Ada. Please greet me."}]}))
        .await?;
    for message in out.value["messages"].as_array().into_iter().flatten() {
        let calls: Vec<String> = messages::tool_calls(message)
            .iter()
            .map(|c| c.name.clone())
            .collect();
        let text = if calls.is_empty() {
            messages::content_text(message)
        } else {
            format!("calls {}", calls.join(", "))
        };
        println!("{}: {text}", messages::msg_type(message));
    }
    println!("user_name: {}", out.value["user_name"]);
    Ok(())
}
