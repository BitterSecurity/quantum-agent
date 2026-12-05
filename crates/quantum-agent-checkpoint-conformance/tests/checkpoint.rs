//! Upstream's checkpoint-conformance suite (`checkpoint::conformance`) on the in-crate savers. The
//! expected results are those `facade/conformance_run.py` records for the same savers in
//! `report/gates/conformance.json` (`rust-memory`, `rust-custom`: FULL, 9/9).

use std::sync::Arc;

use quantum_agent_checkpoint::base::{
    BaseCheckpointSaver, Checkpoint, CheckpointConfig, CheckpointTuple, ExampleSaver, Saver,
};
use quantum_agent_checkpoint::indexmap::IndexMap;
use quantum_agent_checkpoint::serde::Typed;
use quantum_agent_checkpoint::value::{BoxFut, Error};
use quantum_agent_checkpoint_conformance::{
    Capability, DetectedCapabilities, Progress, Report, SaverFactory, ValidateOpts, validate,
    validate_saver,
};
use serde_json::{Map, Value};

/// Upstream's test count per capability (`ALL_*_TESTS`).
const COUNTS: [(Capability, usize); 9] = [
    (Capability::Put, 17),
    (Capability::PutWrites, 10),
    (Capability::GetTuple, 11),
    (Capability::List, 16),
    (Capability::DeleteThread, 5),
    (Capability::DeleteForRuns, 7),
    (Capability::CopyThread, 8),
    (Capability::Prune, 8),
    (Capability::DeltaChannelHistory, 10),
];

fn assert_full(report: &Report) {
    for (cap, n) in COUNTS {
        let r = report.get(cap).unwrap();
        assert!(r.detected, "{cap} not detected");
        assert_eq!(r.passed, Some(true), "{cap} failed: {:#?}", r.failures);
        assert_eq!((r.tests_passed, r.tests_failed), (n, 0), "{cap}");
        assert_eq!(r.tests.len(), n);
    }
    assert!(report.passed_all_base());
    assert!(report.passed_all());
    assert_eq!(report.conformance_level(), "FULL");
    assert!(report.to_string().contains("Result: FULL (9/9)"), "{report}");
}

#[test]
fn test_names_match_upstream() {
    for (cap, n) in COUNTS {
        assert_eq!(cap.test_names().len(), n, "{cap}");
    }
    assert_eq!(Capability::Put.test_names()[0], "test_put_returns_config");
    assert_eq!(Capability::DeltaChannelHistory.test_names()[9], "test_history_orders_pathless_writes_first");
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_saver_is_full() {
    let factory: SaverFactory = Arc::new(|| Box::pin(async { Saver::memory() }));
    let report = validate(factory, ValidateOpts { name: "MemorySaver".into(), progress: Progress::Verbose, ..Default::default() }).await;
    report.print_report();
    assert_full(&report);
    let text = report.to_string();
    assert!(text.contains("    Checkpointer Validation: MemorySaver\n"));
    assert!(text.contains("    BASE CAPABILITIES\n      ✅ delete_thread        \n"), "{text}");
    assert!(text.contains("    EXTENDED CAPABILITIES\n      ✅ copy_thread          \n"), "{text}");
    assert_eq!(report.to_json()["conformance_level"], "FULL");
}

#[tokio::test(flavor = "multi_thread")]
async fn example_custom_saver_is_full() {
    let factory: SaverFactory = Arc::new(|| Box::pin(async { Saver::from_base(Arc::new(ExampleSaver::default())) }));
    let report = validate(factory, ValidateOpts { name: "ExampleSaver".into(), progress: Progress::Dots, ..Default::default() }).await;
    report.print_report();
    assert_full(&report);
}

/// Only the required trait methods: the optional ones keep the `NotImplementedError` defaults.
struct Minimal(ExampleSaver);

impl BaseCheckpointSaver for Minimal {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, Error>> {
        self.0.get_tuple(config)
    }
    fn list(&self, config: Option<CheckpointConfig>, filter: Option<Map<String, Value>>, before: Option<CheckpointConfig>, limit: Option<usize>) -> BoxFut<Result<Vec<CheckpointTuple>, Error>> {
        self.0.list(config, filter, before, limit)
    }
    fn put(&self, config: CheckpointConfig, checkpoint: Checkpoint, metadata: Value, new_versions: IndexMap<String, Value>) -> BoxFut<Result<CheckpointConfig, Error>> {
        self.0.put(config, checkpoint, metadata, new_versions)
    }
    fn put_writes(&self, config: CheckpointConfig, writes: Vec<(String, Typed)>, task_id: String, task_path: String) -> BoxFut<Result<(), Error>> {
        self.0.put_writes(config, writes, task_id, task_path)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn missing_optional_methods_are_not_detected() {
    let saver = Saver::from_base(Arc::new(Minimal(ExampleSaver::default())));
    let d = DetectedCapabilities::from_saver(&saver).await;
    for cap in [Capability::DeleteThread, Capability::DeleteForRuns, Capability::CopyThread, Capability::Prune] {
        assert!(d.missing.contains(&cap), "{cap}");
    }
    let report = validate_saver(&saver, ValidateOpts::named("Minimal")).await;
    report.print_report();
    // delete_thread is a base capability: missing it fails base conformance
    assert!(!report.passed_all_base());
    // as upstream: `passed_all()` (hence FULL) only looks at detected capabilities
    assert_eq!(report.conformance_level(), "FULL");
    let text = report.to_string();
    assert!(text.contains("⊘  delete_thread        (not implemented)"), "{text}");
    assert!(text.contains("Result: FULL (5/5)"), "{text}");
}

#[tokio::test(flavor = "multi_thread")]
async fn selected_and_skipped_capabilities() {
    let opts = ValidateOpts {
        name: "MemorySaver".into(),
        capabilities: Some([Capability::Put, Capability::Prune].into()),
        skip_capabilities: [Capability::Prune].into(),
        ..Default::default()
    };
    let report = validate_saver(&Saver::memory(), opts).await;
    assert_eq!(report.get(Capability::Put).unwrap().tests_passed, 17);
    let prune = report.get(Capability::Prune).unwrap();
    assert!(!prune.detected && prune.passed.is_none() && prune.tests_skipped == 1);
    assert!(!report.passed_all_base());
    assert_eq!(report.conformance_level(), "FULL");
}

/// `list` ignores `limit`: the list suite fails and the report says so.
struct NoLimit(ExampleSaver);

impl BaseCheckpointSaver for NoLimit {
    fn get_tuple(&self, config: CheckpointConfig) -> BoxFut<Result<Option<CheckpointTuple>, Error>> {
        self.0.get_tuple(config)
    }
    fn list(&self, config: Option<CheckpointConfig>, filter: Option<Map<String, Value>>, before: Option<CheckpointConfig>, _limit: Option<usize>) -> BoxFut<Result<Vec<CheckpointTuple>, Error>> {
        self.0.list(config, filter, before, None)
    }
    fn put(&self, config: CheckpointConfig, checkpoint: Checkpoint, metadata: Value, new_versions: IndexMap<String, Value>) -> BoxFut<Result<CheckpointConfig, Error>> {
        self.0.put(config, checkpoint, metadata, new_versions)
    }
    fn put_writes(&self, config: CheckpointConfig, writes: Vec<(String, Typed)>, task_id: String, task_path: String) -> BoxFut<Result<(), Error>> {
        self.0.put_writes(config, writes, task_id, task_path)
    }
    fn delete_thread(&self, thread_id: String) -> BoxFut<Result<(), Error>> {
        self.0.delete_thread(thread_id)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn failing_tests_are_reported() {
    let saver = Saver::from_base(Arc::new(NoLimit(ExampleSaver::default())));
    let report = validate_saver(&saver, ValidateOpts::named("NoLimit")).await;
    report.print_report();
    let list = report.get(Capability::List).unwrap();
    assert_eq!(list.passed, Some(false));
    assert_eq!(list.tests_failed, 2);
    assert!(list.failures[0].starts_with("test_list_limit: "), "{:?}", list.failures);
    assert!(list.failures[1].starts_with("test_list_limit_plus_before: "), "{:?}", list.failures);
    assert!(!report.passed_all_base());
    assert_eq!(report.conformance_level(), "BASE");
    assert!(report.to_string().contains("❌ list                 (2 failed)"), "{report}");
}
