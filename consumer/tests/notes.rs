use std::path::Path;
use std::sync::Arc;

use qah_consumer::model::Replay;
use qah_consumer::{ask, transcript};

#[tokio::test]
async fn replays_the_recorded_live_run() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (model, info) = Replay::load(&dir.join("recordings/notes.json")).unwrap();
    let model = Arc::new(model);
    let history = ask(model.clone(), info, &dir.join("fixtures/notes")).await.unwrap();
    assert!(model.finished(), "the agent made fewer model calls than the recording");
    let expected = std::fs::read_to_string(dir.join("tests/expected/notes.txt")).unwrap();
    assert_eq!(transcript(&history).join("\n") + "\n", expected);
}
