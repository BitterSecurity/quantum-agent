//! `spec/test_list.py`: LIST capability tests (`list` with filters, `before`, `limit`).

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use super::util::*;
use quantum_agent_checkpoint::base::{CheckpointConfig, CheckpointTuple, Saver};
use quantum_agent_checkpoint::value::Error;

/// `_setup_list_data`: 4 checkpoints on one thread, sources input/loop alternating.
struct Data {
    thread_id: String,
    checkpoint_ids: Vec<String>,
}

async fn setup_list_data(s: &Saver) -> Result<Data, Error> {
    let tid = uuid4();
    let mut ids = Vec::new();
    let mut parent = None;
    for i in 0..4 {
        let cp = generate_checkpoint();
        ids.push(cp.id.clone());
        let source = if i % 2 == 0 { "input" } else { "loop" };
        parent = Some(put(s, &child_of(&tid, "", parent.as_ref()), cp, generate_metadata(source, i, json!({})), json!({})).await?);
    }
    Ok(Data { thread_id: tid, checkpoint_ids: ids })
}

/// `saver.alist(config, filter=…, before=…, limit=…)`.
async fn alist(s: &Saver, config: &CheckpointConfig, filter: Option<Value>, before: Option<&CheckpointConfig>, limit: Option<usize>) -> Result<Vec<CheckpointTuple>, Error> {
    let filter: Option<Map<String, Value>> = filter.and_then(|f| f.as_object().cloned());
    s.list_tuples(Some(config), filter.as_ref(), before, limit).await
}

/// No filters returns all checkpoints for the thread.
async fn test_list_all(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    ensure!(list(&s, &cfg(&data.thread_id)).await?.len() == 4);
    Ok(())
}

/// Filter by thread_id — other threads not returned.
async fn test_list_by_thread(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    // List for a non-existent thread
    ensure!(list(&s, &cfg(&uuid4())).await?.is_empty());
    // List for actual thread
    ensure!(list(&s, &cfg(&data.thread_id)).await?.len() == 4);
    Ok(())
}

/// Filter by checkpoint_ns.
async fn test_list_by_namespace(s: Saver) -> R {
    let tid = uuid4();
    put(&s, &generate_config(&tid, "", None), generate_checkpoint(), md(0), json!({})).await?;
    put(&s, &generate_config(&tid, "child:1", None), generate_checkpoint(), md(0), json!({})).await?;
    ensure!(list(&s, &generate_config(&tid, "", None)).await?.len() == 1);
    ensure!(list(&s, &generate_config(&tid, "child:1", None)).await?.len() == 1);
    Ok(())
}

/// Newest first (descending checkpoint_id).
async fn test_list_ordering(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    let results: Vec<String> = list(&s, &cfg(&data.thread_id)).await?.into_iter().map(|t| t.checkpoint.id).collect();
    // Should be in reverse order (newest first)
    let expected: Vec<String> = data.checkpoint_ids.iter().rev().cloned().collect();
    ensure!(results == expected);
    Ok(())
}

/// filter={'source': 'input'} returns only input checkpoints.
async fn test_list_metadata_filter_single_key(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    let results = alist(&s, &cfg(&data.thread_id), Some(json!({"source": "input"})), None, None).await?;
    ensure!(results.len() == 2, "Expected 2 'input' checkpoints (steps 0,2), got {}", results.len());
    for t in &results {
        ensure!(t.metadata["source"] == "input");
    }
    Ok(())
}

/// filter={'step': 1} returns matching checkpoints.
async fn test_list_metadata_filter_step(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    let results = alist(&s, &cfg(&data.thread_id), Some(json!({"step": 1})), None, None).await?;
    ensure!(results.len() == 1);
    ensure!(results[0].metadata["step"] == 1);
    Ok(())
}

/// Pagination cursor — only checkpoints before the given one.
async fn test_list_before(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    let ids = &data.checkpoint_ids;
    // Use the 3rd checkpoint as the 'before' cursor (index 2)
    let before = generate_config(&data.thread_id, "", Some(&ids[2]));
    let results = alist(&s, &cfg(&data.thread_id), None, Some(&before), None).await?;
    // Should only include checkpoints before ids[2]
    let result_ids: BTreeSet<String> = results.into_iter().map(|t| t.checkpoint.id).collect();
    ensure!(!result_ids.contains(&ids[2]));
    ensure!(!result_ids.contains(&ids[3]));
    ensure!(result_ids == BTreeSet::from([ids[0].clone(), ids[1].clone()]), "Expected {{ids[0], ids[1]}}, got {result_ids:?}");
    Ok(())
}

/// limit=1, limit=N.
async fn test_list_limit(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    ensure!(alist(&s, &cfg(&data.thread_id), None, None, Some(1)).await?.len() == 1);
    ensure!(alist(&s, &cfg(&data.thread_id), None, None, Some(2)).await?.len() == 2);
    Ok(())
}

/// Pagination with limit.
async fn test_list_limit_plus_before(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    let ids = &data.checkpoint_ids;
    let before = generate_config(&data.thread_id, "", Some(&ids[3]));
    let results = alist(&s, &cfg(&data.thread_id), None, Some(&before), Some(1)).await?;
    ensure!(results.len() == 1);
    ensure!(results[0].checkpoint.id == ids[2]);
    Ok(())
}

/// thread_id + metadata filter combined.
async fn test_list_combined_thread_and_filter(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    let results = alist(&s, &cfg(&data.thread_id), Some(json!({"source": "loop"})), None, None).await?;
    ensure!(results.len() == 2, "Expected 2 'loop' checkpoints (steps 1,3), got {}", results.len());
    for t in &results {
        ensure!(t.metadata["source"] == "loop");
    }
    Ok(())
}

/// No matches returns empty.
async fn test_list_empty_result(s: Saver) -> R {
    ensure!(alist(&s, &cfg(&uuid4()), Some(json!({"source": "nonexistent"})), None, None).await?.is_empty());
    Ok(())
}

/// pending_writes in listed tuples.
async fn test_list_includes_pending_writes(s: Saver) -> R {
    let tid = uuid4();
    let stored = put(&s, &cfg(&tid), generate_checkpoint(), md(0), json!({})).await?;
    put_writes(&s, &stored, &[("ch", json!("val"))], &uuid4(), "").await?;
    let results = list(&s, &cfg(&tid)).await?;
    ensure!(results.len() == 1);
    let pw = &results[0].pending_writes;
    ensure!(pw.len() == 1, "Expected 1 write, got {}", pw.len());
    let (_, c, v) = w3(&pw[0]);
    ensure!(c == "ch", "channel mismatch: {c:?}");
    ensure!(v == "val", "value mismatch: {v}");
    Ok(())
}

/// Root namespace checkpoint listed correctly.
async fn test_list_multiple_namespaces(s: Saver) -> R {
    let tid = uuid4();
    for ns in ["", "child:1", "child:2"] {
        put(&s, &generate_config(&tid, ns, None), generate_checkpoint(), md(0), json!({})).await?;
    }
    // List with root namespace filter — should return exactly the root checkpoint
    let n = list(&s, &generate_config(&tid, "", None)).await?.len();
    ensure!(n == 1, "Expected 1 root checkpoint, got {n}");
    Ok(())
}

/// filter with multiple keys — all must match.
async fn test_list_metadata_filter_multiple_keys(s: Saver) -> R {
    let tid = uuid4();
    // Create checkpoints with different metadata combos
    for (source, step) in [("input", 1), ("loop", 1), ("input", 2)] {
        put(&s, &cfg(&tid), generate_checkpoint(), generate_metadata(source, step, json!({})), json!({})).await?;
    }
    let results = alist(&s, &cfg(&tid), Some(json!({"source": "input", "step": 2})), None, None).await?;
    ensure!(results.len() == 1, "Expected 1 match for source=input+step=2, got {}", results.len());
    ensure!(results[0].metadata["source"] == "input");
    ensure!(results[0].metadata["step"] == 2);
    Ok(())
}

/// Multi-key filter that matches nothing returns empty.
async fn test_list_metadata_filter_no_match(s: Saver) -> R {
    let data = setup_list_data(&s).await?;
    ensure!(alist(&s, &cfg(&data.thread_id), Some(json!({"source": "update", "step": 99})), None, None).await?.is_empty());
    Ok(())
}

/// Custom (non-standard) metadata keys are filterable.
async fn test_list_metadata_custom_keys(s: Saver) -> R {
    let tid = uuid4();
    put(&s, &cfg(&tid), generate_checkpoint(), generate_metadata("loop", 0, json!({"score": 42, "run_id": "run-abc"})), json!({})).await?;
    put(&s, &cfg(&tid), generate_checkpoint(), generate_metadata("loop", 0, json!({"score": 99, "run_id": "run-xyz"})), json!({})).await?;
    // Filter by custom key
    let results = alist(&s, &cfg(&tid), Some(json!({"score": 42})), None, None).await?;
    ensure!(results.len() == 1);
    ensure!(results[0].metadata["score"] == 42);
    ensure!(results[0].metadata["run_id"] == "run-abc");
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_list_all,
        test_list_by_thread,
        test_list_by_namespace,
        test_list_ordering,
        test_list_metadata_filter_single_key,
        test_list_metadata_filter_step,
        test_list_metadata_filter_multiple_keys,
        test_list_metadata_filter_no_match,
        test_list_metadata_custom_keys,
        test_list_before,
        test_list_limit,
        test_list_limit_plus_before,
        test_list_combined_thread_and_filter,
        test_list_empty_result,
        test_list_includes_pending_writes,
        test_list_multiple_namespaces,
    ]
}
