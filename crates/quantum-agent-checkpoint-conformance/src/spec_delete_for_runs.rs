//! `spec/test_delete_for_runs.py`: DELETE_FOR_RUNS capability tests.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use super::util::*;
use quantum_agent_checkpoint::base::{CheckpointConfig, Saver};
use quantum_agent_checkpoint::value::Error;

/// `_put_with_run_id`: a checkpoint with `run_id` in its metadata.
async fn put_with_run_id(s: &Saver, tid: &str, run_id: &str, ns: &str, parent: Option<&CheckpointConfig>) -> Result<CheckpointConfig, Error> {
    put(s, &child_of(tid, ns, parent), generate_checkpoint(), generate_metadata("loop", 0, json!({"run_id": run_id})), json!({})).await
}

/// `{t.metadata.get("run_id") for t in alist(config)}`.
async fn run_ids(s: &Saver, config: &CheckpointConfig) -> Result<BTreeSet<String>, Error> {
    Ok(list(s, config).await?.iter().filter_map(|t| t.metadata.get("run_id").and_then(Value::as_str).map(String::from)).collect())
}

/// One run_id removed.
async fn test_delete_for_runs_single(s: Saver) -> R {
    let tid = uuid4();
    let (run1, run2) = (uuid4(), uuid4());
    let stored1 = put_with_run_id(&s, &tid, &run1, "", None).await?;
    put_with_run_id(&s, &tid, &run2, "", Some(&stored1)).await?;
    // Pre-delete: verify both runs exist
    let pre = run_ids(&s, &cfg(&tid)).await?;
    ensure!(pre.contains(&run1), "Pre-delete: run1 should exist");
    ensure!(pre.contains(&run2), "Pre-delete: run2 should exist");
    s.delete_for_runs(std::slice::from_ref(&run1)).await?;
    // run1's checkpoint should be gone; run2 should remain
    let post = run_ids(&s, &cfg(&tid)).await?;
    ensure!(!post.contains(&run1));
    ensure!(post.contains(&run2));
    Ok(())
}

/// List of run_ids removed.
async fn test_delete_for_runs_multiple(s: Saver) -> R {
    let tid = uuid4();
    let (run1, run2, run3) = (uuid4(), uuid4(), uuid4());
    let s1 = put_with_run_id(&s, &tid, &run1, "", None).await?;
    let s2 = put_with_run_id(&s, &tid, &run2, "", Some(&s1)).await?;
    put_with_run_id(&s, &tid, &run3, "", Some(&s2)).await?;
    // Pre-delete: verify all 3 runs exist
    let pre = run_ids(&s, &cfg(&tid)).await?;
    ensure!(pre.contains(&run1), "Pre-delete: run1 should exist");
    ensure!(pre.contains(&run2), "Pre-delete: run2 should exist");
    ensure!(pre.contains(&run3), "Pre-delete: run3 should exist");
    s.delete_for_runs(&[run1.clone(), run2.clone()]).await?;
    let post = run_ids(&s, &cfg(&tid)).await?;
    ensure!(!post.contains(&run1));
    ensure!(!post.contains(&run2));
    ensure!(post.contains(&run3));
    Ok(())
}

/// Unrelated runs untouched.
async fn test_delete_for_runs_preserves_other_runs(s: Saver) -> R {
    let tid = uuid4();
    let (run_keep, run_delete) = (uuid4(), uuid4());
    put_with_run_id(&s, &tid, &run_keep, "", None).await?;
    put_with_run_id(&s, &tid, &run_delete, "", None).await?;
    // Pre-delete: verify both runs exist
    let pre = run_ids(&s, &cfg(&tid)).await?;
    ensure!(pre.contains(&run_keep), "Pre-delete: run_keep should exist");
    ensure!(pre.contains(&run_delete), "Pre-delete: run_delete should exist");
    s.delete_for_runs(std::slice::from_ref(&run_delete)).await?;
    ensure!(run_ids(&s, &cfg(&tid)).await?.contains(&run_keep));
    Ok(())
}

/// Associated writes cleaned up.
async fn test_delete_for_runs_removes_writes(s: Saver) -> R {
    let tid = uuid4();
    let run1 = uuid4();
    let stored = put_with_run_id(&s, &tid, &run1, "", None).await?;
    put_writes(&s, &stored, &[("ch", json!("val"))], &uuid4(), "").await?;
    // Pre-delete: verify writes exist
    let pre = s.get_tuple(&stored).await?;
    ensure!(pre.is_some(), "Pre-delete: checkpoint should exist");
    let n = pre.unwrap().pending_writes.len();
    ensure!(n == 1, "Pre-delete: expected 1 write, got {n}");
    s.delete_for_runs(std::slice::from_ref(&run1)).await?;
    // The checkpoint (and its writes) should be gone
    ensure!(s.get_tuple(&stored).await?.is_none());
    Ok(())
}

/// Empty list no error.
async fn test_delete_for_runs_empty_list_noop(s: Saver) -> R {
    s.delete_for_runs(&[]).await?;
    Ok(())
}

/// Missing run_ids no error.
async fn test_delete_for_runs_nonexistent_noop(s: Saver) -> R {
    s.delete_for_runs(&[uuid4()]).await?;
    Ok(())
}

/// All namespaces cleaned.
async fn test_delete_for_runs_across_namespaces(s: Saver) -> R {
    let tid = uuid4();
    let run1 = uuid4();
    put_with_run_id(&s, &tid, &run1, "", None).await?;
    put_with_run_id(&s, &tid, &run1, "child:1", None).await?;
    // Pre-delete: verify run1 present in both namespaces
    for ns in ["", "child:1"] {
        ensure!(run_ids(&s, &generate_config(&tid, ns, None)).await?.contains(&run1), "Pre-delete: run1 should exist in ns='{ns}'");
    }
    s.delete_for_runs(std::slice::from_ref(&run1)).await?;
    for ns in ["", "child:1"] {
        ensure!(!run_ids(&s, &generate_config(&tid, ns, None)).await?.contains(&run1));
    }
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_delete_for_runs_single,
        test_delete_for_runs_multiple,
        test_delete_for_runs_preserves_other_runs,
        test_delete_for_runs_removes_writes,
        test_delete_for_runs_empty_list_noop,
        test_delete_for_runs_nonexistent_noop,
        test_delete_for_runs_across_namespaces,
    ]
}
