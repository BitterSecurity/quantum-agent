use std::sync::Arc;

use quantum_agent_harness_examples::mini_deep;

#[tokio::main]
async fn main() {
    match mini_deep::run(Arc::new(mini_deep::recorded())).await {
        Ok(lines) => println!("{}", lines.join("\n")),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
