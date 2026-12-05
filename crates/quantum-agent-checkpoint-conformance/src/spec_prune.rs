//! `spec/test_prune.py`: PRUNE capability tests (`prune(thread_ids, strategy)`).

use serde_json::json;

use super::util::*;
use quantum_agent_checkpoint::base::{CheckpointConfig, PruneStrategy, Saver};
use quantum_agent_checkpoint::value::Error;

/// `_setup_thread`: `n` chained checkpoints in namespace `ns`; the stored configs.
async fn setup_thread(s: &Saver, tid: &str, n: i64, ns: &str) -> Result<Vec<CheckpointConfig>, Error> {
    let mut stored: Vec<CheckpointConfig> = Vec::new();
    for i in 0..n {
        let c = put(s, &child_of(tid, ns, stored.last()), generate_checkpoint(), md(i), json!({})).await?;
        stored.push(c);
    }
    Ok(stored)
}

/// Only latest checkpoint survives.
async fn test_prune_keep_latest_single_thread(s: Saver) -> R {
    let tid = uuid4();
    let configs = setup_thread(&s, &tid, 4, "").await?;
    s.prune(std::slice::from_ref(&tid), PruneStrategy::KeepLatest).await?;
    let results = list(&s, &cfg(&tid)).await?;
    ensure!(results.len() == 1);
    ensure!(results[0].config.checkpoint_id == configs.last().unwrap().checkpoint_id);
    Ok(())
}

/// Each thread keeps its latest.
async fn test_prune_keep_latest_multiple_threads(s: Saver) -> R {
    let (tid1, tid2) = (uuid4(), uuid4());
    let c1 = setup_thread(&s, &tid1, 3, "").await?;
    let c2 = setup_thread(&s, &tid2, 2, "").await?;
    s.prune(&[tid1.clone(), tid2.clone()], PruneStrategy::KeepLatest).await?;
    for (tid, last) in [(&tid1, c1.last().unwrap()), (&tid2, c2.last().unwrap())] {
        let results = list(&s, &cfg(tid)).await?;
        ensure!(results.len() == 1);
        ensure!(results[0].config.checkpoint_id == last.checkpoint_id);
    }
    Ok(())
}

/// Latest per namespace kept.
async fn test_prune_keep_latest_across_namespaces(s: Saver) -> R {
    let tid = uuid4();
    // Root namespace: 3 checkpoints; child namespace: 2 checkpoints
    let root_latest = setup_thread(&s, &tid, 3, "").await?.pop();
    let child_latest = setup_thread(&s, &tid, 2, "child:1").await?.pop();
    ensure!(root_latest.is_some());
    ensure!(child_latest.is_some());
    s.prune(std::slice::from_ref(&tid), PruneStrategy::KeepLatest).await?;
    for (ns, expected) in [("", root_latest.unwrap()), ("child:1", child_latest.unwrap())] {
        let results = list(&s, &generate_config(&tid, ns, None)).await?;
        ensure!(results.len() == 1);
        ensure!(results[0].config.checkpoint_id == expected.checkpoint_id);
    }
    Ok(())
}

/// Latest checkpoint's writes kept.
async fn test_prune_keep_latest_preserves_writes(s: Saver) -> R {
    let tid = uuid4();
    let configs = setup_thread(&s, &tid, 3, "").await?;
    // Add writes to the latest
    put_writes(&s, configs.last().unwrap(), &[("ch", json!("val"))], &uuid4(), "").await?;
    s.prune(std::slice::from_ref(&tid), PruneStrategy::KeepLatest).await?;
    let tup = s.get_tuple(&cfg(&tid)).await?;
    ensure!(tup.is_some());
    let pw = tup.unwrap().pending_writes;
    ensure!(pw.len() == 1, "Expected 1 write, got {}", pw.len());
    let (_, c, v) = w3(&pw[0]);
    ensure!(c == "ch", "channel mismatch: {c:?}");
    ensure!(v == "val", "value mismatch: {v}");
    Ok(())
}

/// delete_all strategy removes everything.
async fn test_prune_delete_all(s: Saver) -> R {
    let tid = uuid4();
    setup_thread(&s, &tid, 3, "").await?;
    s.prune(std::slice::from_ref(&tid), PruneStrategy::Delete).await?;
    ensure!(list(&s, &cfg(&tid)).await?.is_empty());
    Ok(())
}

/// Unlisted threads untouched.
async fn test_prune_preserves_other_threads(s: Saver) -> R {
    let (tid1, tid2) = (uuid4(), uuid4());
    setup_thread(&s, &tid1, 3, "").await?;
    setup_thread(&s, &tid2, 2, "").await?;
    // Snapshot tid2 before prune
    let pre: Vec<String> = list(&s, &cfg(&tid2)).await?.into_iter().map(|t| t.checkpoint.id).collect();
    s.prune(std::slice::from_ref(&tid1), PruneStrategy::KeepLatest).await?;
    // tid2 should be fully intact — same checkpoint IDs
    let post: Vec<String> = list(&s, &cfg(&tid2)).await?.into_iter().map(|t| t.checkpoint.id).collect();
    ensure!(post == pre, "tid2 changed: {pre:?} -> {post:?}");
    Ok(())
}

/// Empty thread_ids no error.
async fn test_prune_empty_list_noop(s: Saver) -> R {
    s.prune(&[], PruneStrategy::KeepLatest).await?;
    Ok(())
}

/// Missing threads no error.
async fn test_prune_nonexistent_noop(s: Saver) -> R {
    s.prune(&[uuid4()], PruneStrategy::KeepLatest).await?;
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_prune_keep_latest_single_thread,
        test_prune_keep_latest_multiple_threads,
        test_prune_keep_latest_across_namespaces,
        test_prune_keep_latest_preserves_writes,
        test_prune_delete_all,
        test_prune_preserves_other_threads,
        test_prune_empty_list_noop,
        test_prune_nonexistent_noop,
    ]
}
