//! `spec/test_copy_thread.py`: COPY_THREAD capability tests.

use serde_json::{Value, json};

use super::util::*;
use quantum_agent_checkpoint::base::{CheckpointConfig, Saver};
use quantum_agent_checkpoint::value::Error;

/// `_setup_source_thread`: `n` checkpoints per namespace on `tid`; the stored configs.
async fn setup_source_thread(s: &Saver, tid: &str, n: i64, namespaces: &[&str]) -> Result<Vec<CheckpointConfig>, Error> {
    let mut stored = Vec::new();
    for ns in namespaces {
        let mut parent: Option<CheckpointConfig> = None;
        for i in 0..n {
            let cp = checkpoint_with(json!({"step": i}), json!({"step": 1}));
            let c = put(s, &child_of(tid, ns, parent.as_ref()), cp, md(i), json!({"step": 1})).await?;
            stored.push(c.clone());
            parent = Some(c);
        }
    }
    Ok(stored)
}

/// Checkpoints appear on target thread.
async fn test_copy_thread_basic(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    setup_source_thread(&s, &src, 3, &[""]).await?;
    s.copy_thread(&src, &dst).await?;
    let n = list(&s, &cfg(&dst)).await?.len();
    ensure!(n == 3, "Expected 3 copied checkpoints, got {n}");
    Ok(())
}

/// All checkpoints copied, not just latest.
async fn test_copy_thread_all_checkpoints(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    setup_source_thread(&s, &src, 3, &[""]).await?;
    s.copy_thread(&src, &dst).await?;
    let mut src_results = list(&s, &cfg(&src)).await?;
    let mut dst_results = list(&s, &cfg(&dst)).await?;
    ensure!(dst_results.len() == src_results.len());
    // Verify content matches
    src_results.sort_by(|a, b| a.checkpoint.id.cmp(&b.checkpoint.id));
    dst_results.sort_by(|a, b| a.checkpoint.id.cmp(&b.checkpoint.id));
    for (a, b) in src_results.iter().zip(&dst_results) {
        ensure!(values_of(&a.checkpoint) == values_of(&b.checkpoint), "channel_values mismatch for checkpoint {}", a.checkpoint.id);
    }
    Ok(())
}

/// Metadata intact on copied checkpoints.
async fn test_copy_thread_preserves_metadata(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    setup_source_thread(&s, &src, 2, &[""]).await?;
    s.copy_thread(&src, &dst).await?;
    let step = |t: &quantum_agent_checkpoint::base::CheckpointTuple| t.metadata.get("step").and_then(Value::as_i64).unwrap_or(0);
    let mut src_t = list(&s, &cfg(&src)).await?;
    let mut dst_t = list(&s, &cfg(&dst)).await?;
    ensure!(src_t.len() == dst_t.len(), "zip() argument lengths differ: {} != {}", src_t.len(), dst_t.len());
    src_t.sort_by_key(step);
    dst_t.sort_by_key(step);
    for (a, b) in src_t.iter().zip(&dst_t) {
        for (k, v) in a.metadata.as_object().into_iter().flatten() {
            ensure!(Some(v) == b.metadata.get(k), "metadata[{k:?}] mismatch: {v} != {:?}", b.metadata.get(k));
        }
    }
    Ok(())
}

/// Root + child namespaces copied.
async fn test_copy_thread_preserves_namespaces(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    setup_source_thread(&s, &src, 1, &["", "child:1"]).await?;
    s.copy_thread(&src, &dst).await?;
    for ns in ["", "child:1"] {
        let n = list(&s, &generate_config(&dst, ns, None)).await?.len();
        ensure!(n == 1, "Expected 1 checkpoint in namespace '{ns}', got {n}");
    }
    Ok(())
}

/// Pending writes copied.
async fn test_copy_thread_preserves_writes(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    let configs = setup_source_thread(&s, &src, 1, &[""]).await?;
    // Add a write to the source
    put_writes(&s, configs.last().unwrap(), &[("ch", json!("write_val"))], &uuid4(), "").await?;
    s.copy_thread(&src, &dst).await?;
    let tup = s.get_tuple(&cfg(&dst)).await?;
    ensure!(tup.is_some());
    let pw = tup.unwrap().pending_writes;
    ensure!(pw.len() == 1, "Expected 1 write, got {}", pw.len());
    let (_, c, v) = w3(&pw[0]);
    ensure!(c == "ch", "channel mismatch: {c:?}");
    ensure!(v == "write_val", "value mismatch: {v}");
    Ok(())
}

/// Checkpoint order maintained.
async fn test_copy_thread_preserves_ordering(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    setup_source_thread(&s, &src, 4, &[""]).await?;
    s.copy_thread(&src, &dst).await?;
    let src_ids: Vec<String> = list(&s, &cfg(&src)).await?.into_iter().map(|t| t.checkpoint.id).collect();
    let dst_ids: Vec<String> = list(&s, &cfg(&dst)).await?.into_iter().map(|t| t.checkpoint.id).collect();
    // Order should match (both newest-first)
    ensure!(src_ids == dst_ids);
    Ok(())
}

/// Source thread still intact after copy.
async fn test_copy_thread_source_unchanged(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    setup_source_thread(&s, &src, 2, &[""]).await?;
    // Snapshot source before copy
    let before: Vec<String> = list(&s, &cfg(&src)).await?.into_iter().map(|t| t.checkpoint.id).collect();
    s.copy_thread(&src, &dst).await?;
    // Source should be unchanged
    let after: Vec<String> = list(&s, &cfg(&src)).await?.into_iter().map(|t| t.checkpoint.id).collect();
    ensure!(before == after);
    Ok(())
}

/// Graceful handling of non-existent source thread.
async fn test_copy_thread_nonexistent_source(s: Saver) -> R {
    let (src, dst) = (uuid4(), uuid4());
    // Some implementations may raise; that's acceptable (`Saver::copy_thread` drops the error)
    s.copy_thread(&src, &dst).await?;
    // Destination should be empty
    ensure!(list(&s, &cfg(&dst)).await?.is_empty());
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_copy_thread_basic,
        test_copy_thread_all_checkpoints,
        test_copy_thread_preserves_metadata,
        test_copy_thread_preserves_namespaces,
        test_copy_thread_preserves_writes,
        test_copy_thread_preserves_ordering,
        test_copy_thread_source_unchanged,
        test_copy_thread_nonexistent_source,
    ]
}
