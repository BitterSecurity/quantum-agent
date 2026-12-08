use std::path::{Path, PathBuf};
use std::sync::Arc;

use quantum_agent_harness_examples::model::{Recording, Replay, live};
use quantum_agent_harness_examples::{ask, transcript};

fn here(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(p)
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let notes = here("fixtures/notes");
    let result = if args.iter().any(|a| a == "--live") {
        let record = args
            .iter()
            .position(|a| a == "--record")
            .and_then(|i| args.get(i + 1))
            .map(PathBuf::from);
        match live() {
            Err(e) => Err(e),
            Ok((model, info)) => {
                let rec = Arc::new(Recording::new(model));
                let out = ask(rec.clone(), info.clone(), &notes).await;
                match (&out, record) {
                    (Ok(_), Some(path)) => rec.save(&info, &path).map(|()| out.unwrap()),
                    _ => out,
                }
            }
        }
    } else {
        match Replay::load(&here("recordings/notes.json")) {
            Err(e) => Err(e),
            Ok((model, info)) => ask(Arc::new(model), info, &notes).await,
        }
    };
    match result {
        Ok(history) => transcript(&history).iter().for_each(|l| println!("{l}")),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
