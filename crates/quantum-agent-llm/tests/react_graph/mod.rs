#![allow(dead_code)]

use std::sync::Arc;

use quantum_agent::graph::PathMap;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest, ToolSpec};
use quantum_agent_llm::messages;
use quantum_agent_llm::{ToolNode, tools_condition};
use serde_json::json;

pub fn react_graph(model: Arc<dyn ChatModel>, tools: ToolNode, system: Option<&str>, compile: CompileOpts) -> Arc<Graph> {
    let specs: Arc<Vec<ToolSpec>> = Arc::new(tools.tools_by_name().values().map(|t| t.spec()).collect());
    if !specs.is_empty() {
        model.bind_tools(&specs).expect("bind_tools");
    }
    let system = system.map(messages::system);
    let mut g = StateGraph::messages_state();
    g.add_node(
        "agent",
        node_fn(move |input: NodeInput, ctx: NodeCtx| {
            let (model, specs, system) = (model.clone(), specs.clone(), system.clone());
            async move {
                let history = input.get("messages").map(|m| messages::as_list(&m.value())).unwrap_or_default();
                let prompt = system.into_iter().chain(history).collect();
                let reply = model.invoke(ModelRequest::new(prompt, specs.to_vec()).with_stream(&ctx)).await?;
                Ok::<_, Fail>(NodeOut::Value(json!({"messages": [reply]})))
            }
        }),
    )
    .unwrap();
    tools.add_to(&mut g, "tools").unwrap();
    g.add_edge(START, "agent").unwrap();
    g.add_conditional_edges("agent", "tools_condition", tools_condition("messages"), PathMap::None).unwrap();
    g.add_edge("tools", "agent").unwrap();
    Arc::new(g.compile(compile).unwrap())
}
