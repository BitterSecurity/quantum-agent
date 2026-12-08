//! Prints the `stream` tutorial transcript; `--live` uses an OpenAI-compatible model.

use quantum_agent_integration_tests::{model, stream};

#[tokio::main]
async fn main() {
    model::main(stream::recorded, stream::run).await;
}
