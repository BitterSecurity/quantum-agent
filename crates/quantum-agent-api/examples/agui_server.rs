//! A local AG-UI server with a deterministic chat graph. No model key is needed.
//! Run with `cargo run -p quantum-agent-api --example agui_server`.

use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent_api::{GraphRegistry, ServerConfig};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = StateGraph::messages_state();
    graph.add_node(
        "echo",
        node_fn(|input: NodeInput, ctx: NodeCtx| async move {
            let messages = input.get("messages").map(|v| v.value()).unwrap_or(json!([]));
            let user_text = messages
                .as_array()
                .and_then(|items| items.iter().rev().find(|m| m["type"] == "human"))
                .and_then(|m| m["content"].as_str())
                .unwrap_or("");
            let reply = format!("Echo: {user_text}");
            let id = uuid::Uuid::new_v4().to_string();
            let model = json!({"run_id": "echo"});
            ctx.emit_protocol_event(json!({"event": "message-start", "id": id, "role": "ai"}), model.clone());
            ctx.emit_protocol_event(json!({"event": "content-block-delta", "index": 0, "delta": {"type": "text-delta", "text": "Echo: "}}), model.clone());
            ctx.emit_protocol_event(json!({"event": "content-block-delta", "index": 0, "delta": {"type": "text-delta", "text": user_text}}), model.clone());
            ctx.emit_protocol_event(json!({"event": "message-finish"}), model);
            Ok::<_, Fail>(NodeOut::Value(json!({"messages": [{"role": "assistant", "content": reply, "id": id}]})))
        }),
    )?;
    graph.add_edge(START, "echo")?;
    graph.add_edge("echo", END)?;
    let mut graphs = GraphRegistry::new();
    graphs.register("echo", Arc::new(graph.compile(CompileOpts::default())?));
    let router = quantum_agent_api::app(ServerConfig::in_memory(graphs)).await;
    let addr = std::env::var("AGUI_ADDR").unwrap_or_else(|_| "127.0.0.1:2024".into());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("AG-UI endpoint: http://{addr}/ag-ui/echo");
    quantum_agent_api::axum::serve(listener, router).await?;
    Ok(())
}
