use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use serde_json::{Value, json};

#[tokio::test(flavor = "multi_thread")]
async fn too_few_steps_end_with_sorry_not_an_error() {
    let root = std::env::temp_dir().join(format!("fs-agent-steps-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let info = ModelInfo {
        name: Some("glm-5.3-flash".into()),
        provider: Some("openai".into()),
        openai_compatible: true,
        ..Default::default()
    };
    for limit in 5..=12 {
        let mut script: Vec<Value> = (0..30)
            .map(|i| {
                messages::ai(
                    "",
                    None,
                    &[ToolCall::new("ls", json!({"path": "/"}), &format!("c{i}"))],
                )
            })
            .collect();
        script.push(json!("done"));
        let model = Arc::new(GenericFakeChatModel::new(script));
        let agent = fs_agent::agent(model, info.clone(), root.clone()).unwrap();
        let opts = RunOpts {
            recursion_limit: limit,
            ..Default::default()
        };
        let input = json!({"messages": [{"role": "user", "content": "go"}]});
        let out = invoke_v2(&agent, &Saver::memory(), "t", Input::Value(input), &opts)
            .await
            .unwrap_or_else(|e| panic!("recursion_limit={limit}: {e}"));
        let last = out.value["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        assert_eq!(
            messages::content_text(&last),
            "Sorry, need more steps to process this request.",
            "recursion_limit={limit}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}
