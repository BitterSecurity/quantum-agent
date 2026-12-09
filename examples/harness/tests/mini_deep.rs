use std::sync::Arc;

use quantum_agent_harness_examples::mini_deep;

#[tokio::test]
async fn plans_writes_delegates_and_edits() {
    let got = mini_deep::run(Arc::new(mini_deep::recorded()))
        .await
        .unwrap()
        .join("\n")
        + "\n";
    let path = format!("{}/expected/mini_deep.txt", env!("CARGO_MANIFEST_DIR"));
    assert_eq!(
        got,
        std::fs::read_to_string(&path).unwrap_or_default(),
        "output differs from {path}"
    );
}
