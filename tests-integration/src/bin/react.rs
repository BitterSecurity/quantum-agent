//! Prints the `react` tutorial transcript; `--live` uses an OpenAI-compatible model.

use quantum_agent_integration_tests::{model, react};

#[tokio::main]
async fn main() {
    model::main(react::recorded, react::run).await;
}
