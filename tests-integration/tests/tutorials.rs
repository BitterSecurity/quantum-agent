use std::path::Path;
use std::sync::Arc;

use quantum_agent::errors::Fail;
use quantum_agent_integration_tests::{hitl, persist, react, stream};
use quantum_agent_llm::chat_model::ChatModelRef;
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;

async fn check<F, Fut>(name: &str, recorded: fn() -> GenericFakeChatModel, run: F)
where
    F: FnOnce(ChatModelRef) -> Fut,
    Fut: Future<Output = Result<Vec<String>, Fail>>,
{
    let got = run(Arc::new(recorded()))
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .join("\n")
        + "\n";
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("expected")
        .join(format!("{name}.txt"));
    if std::env::var_os("UPDATE_EXPECTED").is_some() {
        std::fs::write(&path, &got).expect("write the expected output");
    }
    let want = std::fs::read_to_string(&path).unwrap_or_default();
    assert_eq!(
        got,
        want,
        "{name}: output differs from {}; after a deliberate change, rerun with UPDATE_EXPECTED=1",
        path.display()
    );
}

#[tokio::test]
async fn react() {
    check("react", react::recorded, react::run).await;
}

#[tokio::test]
async fn persist() {
    check("persist", persist::recorded, persist::run).await;
}

#[tokio::test]
async fn hitl() {
    check("hitl", hitl::recorded, hitl::run).await;
}

#[tokio::test]
async fn stream() {
    check("stream", stream::recorded, stream::run).await;
}
