use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use quantum_agent::checkpoint::base::{
    BaseCheckpointSaver, Checkpoint, CheckpointConfig, CheckpointTuple, ExampleSaver,
};
use quantum_agent::checkpoint::serde::Typed;
use quantum_agent::checkpoint::serde::encrypted::MetaCodec;
use quantum_agent::checkpoint::value::{BoxFut, Error, fail};
use quantum_agent::indexmap::IndexMap;
use quantum_agent::pregel::{get_state, get_state_history};
use quantum_agent::prelude::*;
use serde_json::{Map, Value, json};

#[derive(Default)]
struct FlakySaver {
    inner: ExampleSaver,
    down: AtomicBool,
    puts: AtomicUsize,
}

fn refused() -> Error {
    fail("OSError", "[Errno 111] Connection refused")
}

impl BaseCheckpointSaver for FlakySaver {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, Error>> {
        if self.down.load(Ordering::SeqCst) {
            return Box::pin(async { Err(refused()) });
        }
        self.inner.get_tuple(config)
    }
    fn list(&self, config: Option<CheckpointConfig>, filter: Option<Map<String, Value>>, before: Option<CheckpointConfig>, limit: Option<usize>) -> BoxFut<Result<Vec<CheckpointTuple>, Error>> {
        if self.down.load(Ordering::SeqCst) {
            return Box::pin(async { Err(refused()) });
        }
        self.inner.list(config, filter, before, limit)
    }
    fn put(&self, config: CheckpointConfig, checkpoint: Checkpoint, metadata: Value, new_versions: IndexMap<String, Value>) -> BoxFut<Result<CheckpointConfig, Error>> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.put(config, checkpoint, metadata, new_versions)
    }
    fn put_writes(&self, config: CheckpointConfig, writes: Vec<(String, Typed)>, task_id: String, task_path: String) -> BoxFut<Result<(), Error>> {
        self.inner.put_writes(config, writes, task_id, task_path)
    }
}

fn counter() -> Arc<Graph> {
    let mut g = StateGraph::new([("n", Reducer::Add)]);
    g.add_node("a", node_fn(|_, _| async { Ok(vec![("n".to_string(), CVal::json(json!([1])))]) })).unwrap();
    g.add_edge(START, "a").unwrap();
    Arc::new(g.compile(CompileOpts::default()).unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_read_fails_invoke_and_state_reads() {
    let g = counter();
    let custom = Arc::new(FlakySaver::default());
    let saver = Saver::from_base(custom.clone());
    invoke(&g, &saver, "t", Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    let puts = custom.puts.load(Ordering::SeqCst);

    custom.down.store(true, Ordering::SeqCst);
    let e = invoke(&g, &saver, "t", Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap_err();
    assert_eq!((e.kind(), e.str_py().as_str()), ("OSError", "[Errno 111] Connection refused"));
    assert_eq!(custom.puts.load(Ordering::SeqCst), puts, "nothing was written over the unread thread");

    for e in [
        get_state(&g, &saver, "t", None, false).await.unwrap_err(),
        get_state(&g, &saver, "t", None, true).await.unwrap_err(),
        get_state_history(&g, &saver, "t", None, None, None).await.unwrap_err(),
        saver.get_tuple(&CheckpointConfig::new("t", "", None)).await.unwrap_err().into(),
        saver.list_tuples(Some(&CheckpointConfig::new("t", "", None)), None, None, None).await.unwrap_err().into(),
        saver.latest("t", "").await.err().unwrap().into(),
        saver.delta_channel_history(&CheckpointConfig::new("t", "", None), &["n".to_string()]).await.unwrap_err().into(),
    ] {
        assert_eq!(e.kind(), "OSError", "{}", e.str_py());
    }

    custom.down.store(false, Ordering::SeqCst);
    let s = get_state(&g, &saver, "t", None, false).await.unwrap();
    assert_eq!(s.values_json(), json!({"n": [1]}));
    assert_eq!(get_state_history(&g, &saver, "t", None, None, None).await.unwrap().len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_read_under_metadata_encryption_is_returned() {
    struct Plain;
    impl MetaCodec for Plain {
        fn encrypt_meta(&self, _: &mut Value) {}
        fn decrypt_meta(&self, _: &mut Value) {}
    }
    let custom = Arc::new(FlakySaver::default());
    let saver = Saver::encrypted(Saver::from_base(custom.clone()), Arc::new(Plain));
    let g = counter();
    invoke(&g, &saver, "t", Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    custom.down.store(true, Ordering::SeqCst);
    assert_eq!(get_state(&g, &saver, "t", None, false).await.unwrap_err().kind(), "OSError");
    assert_eq!(saver.get_tuple(&CheckpointConfig::new("t", "", None)).await.unwrap_err().kind(), "OSError");
    assert_eq!(saver.list("t", "", None, None, None).await.err().unwrap().kind(), "OSError");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_undecodable_sqlite_checkpoint_is_an_error_not_an_empty_thread() {
    let path = std::env::temp_dir().join(format!("lg-undecodable-{}.db", uuid::Uuid::new_v4()));
    let saver = Saver::new(quantum_agent_checkpoint_sqlite::SqliteSaver::open(path.to_str().unwrap()).unwrap());
    let g = counter();
    invoke(&g, &saver, "t", Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.unwrap();
    for (sql, what) in [("UPDATE checkpoints SET metadata = 'not json'", "metadata"), ("UPDATE checkpoints SET metadata = '{}', checkpoint = X'C1C1C1'", "checkpoint")] {
        rusqlite::Connection::open(&path).unwrap().execute_batch(sql).unwrap();
        assert!(get_state(&g, &saver, "t", None, false).await.is_err(), "{what}");
        assert!(invoke(&g, &saver, "t", Input::Value(json!({"n": []})), &RunOpts::default(), &mut |_| {}).await.is_err(), "{what}");
    }
    let _ = std::fs::remove_file(&path);
}
