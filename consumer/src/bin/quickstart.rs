use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let model = Arc::new(ChatOpenAi::new(
        OpenAiConfig::new("https://<OpenAI-compatible-server>/v1", "<model>").api_key_file("<key-file>"),
    )?);
    let agent = Arc::new(create_quantum_agent(
        model.clone(),
        QuantumAgentOpts {
            system_prompt: Some("You answer questions about the user's notes. Read the files before you answer.".into()),
            backend: Some(Arc::new(FilesystemBackend::new("./notes", true))),
            model_info: ModelInfo::openai(&model, None),
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "When is the launch, and who owns it?"}]}))
        .await?;
    let history = out.value["messages"].as_array().cloned().unwrap_or_default();
    println!("{}", messages::content_text(history.last().unwrap()));
    Ok(())
}
