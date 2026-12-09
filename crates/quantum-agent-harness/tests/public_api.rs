use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use serde_json::{Value, json};

fn scratch_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("qah-public-api-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("notes.txt"), "the launch is on friday\n").unwrap();
    dir
}

#[tokio::test]
async fn reads_a_local_directory() -> Result<(), Fail> {
    let dir = scratch_dir();
    let model = GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "read_file",
                json!({"file_path": "/notes.txt"}),
                "call_1",
            )],
        ),
        json!("The launch is on Friday."),
    ]);
    let agent = Arc::new(create_quantum_agent_preset(
        Arc::new(model),
        QuantumAgentOpts {
            backend: Some(Arc::new(FilesystemBackend::new(&dir, true))),
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "When is the launch?"}]}))
        .await?;
    let history = out.value["messages"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let tool = history
        .iter()
        .find(|m| messages::msg_type(m) == "tool")
        .expect("a tool message");
    assert!(messages::content_text(tool).contains("the launch is on friday"));
    assert_eq!(
        messages::content_text(history.last().unwrap_or(&Value::Null)),
        "The launch is on Friday."
    );
    std::fs::remove_dir_all(dir).unwrap();
    Ok(())
}
