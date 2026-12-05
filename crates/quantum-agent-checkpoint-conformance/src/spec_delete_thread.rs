//! `spec/test_delete_thread.py`: DELETE_THREAD capability tests.

use serde_json::json;

use super::util::*;
use quantum_agent_checkpoint::base::Saver;

/// All checkpoints gone after delete.
async fn test_delete_thread_removes_checkpoints(s: Saver) -> R {
    let tid = uuid4();
    let mut parent = None;
    for i in 0..3 {
        parent = Some(put(&s, &child_of(&tid, "", parent.as_ref()), generate_checkpoint(), md(i), json!({})).await?);
    }
    // Pre-delete: verify data exists
    ensure!(s.get_tuple(&cfg(&tid)).await?.is_some(), "Pre-delete: checkpoint should exist");
    s.delete_thread(&tid).await?;
    ensure!(s.get_tuple(&cfg(&tid)).await?.is_none());
    ensure!(list(&s, &cfg(&tid)).await?.is_empty());
    Ok(())
}

/// Pending writes gone after delete.
async fn test_delete_thread_removes_writes(s: Saver) -> R {
    let tid = uuid4();
    let stored = put(&s, &cfg(&tid), generate_checkpoint(), md(0), json!({})).await?;
    put_writes(&s, &stored, &[("ch", json!("val"))], &uuid4(), "").await?;
    // Pre-delete: verify writes exist
    let pre = s.get_tuple(&cfg(&tid)).await?;
    ensure!(pre.is_some(), "Pre-delete: checkpoint should exist");
    let n = pre.unwrap().pending_writes.len();
    ensure!(n == 1, "Pre-delete: expected 1 write, got {n}");
    s.delete_thread(&tid).await?;
    ensure!(s.get_tuple(&cfg(&tid)).await?.is_none());
    Ok(())
}

/// Root + child namespaces both removed.
async fn test_delete_thread_removes_all_namespaces(s: Saver) -> R {
    let tid = uuid4();
    for ns in ["", "child:1"] {
        put(&s, &generate_config(&tid, ns, None), generate_checkpoint(), md(0), json!({})).await?;
    }
    // Pre-delete: verify each namespace has data
    for ns in ["", "child:1"] {
        ensure!(s.get_tuple(&generate_config(&tid, ns, None)).await?.is_some(), "Pre-delete: namespace '{ns}' should have data");
    }
    s.delete_thread(&tid).await?;
    for ns in ["", "child:1"] {
        ensure!(s.get_tuple(&generate_config(&tid, ns, None)).await?.is_none());
    }
    Ok(())
}

/// Other threads untouched.
async fn test_delete_thread_preserves_other_threads(s: Saver) -> R {
    let (tid1, tid2) = (uuid4(), uuid4());
    for tid in [&tid1, &tid2] {
        put(&s, &cfg(tid), generate_checkpoint(), md(0), json!({})).await?;
    }
    s.delete_thread(&tid1).await?;
    ensure!(s.get_tuple(&cfg(&tid1)).await?.is_none());
    ensure!(s.get_tuple(&cfg(&tid2)).await?.is_some());
    Ok(())
}

/// No error for missing thread.
async fn test_delete_thread_nonexistent_noop(s: Saver) -> R {
    // Should not raise (`Saver::delete_thread` has no error to raise; a custom saver's is dropped)
    s.delete_thread(&uuid4()).await?;
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_delete_thread_removes_checkpoints,
        test_delete_thread_removes_writes,
        test_delete_thread_removes_all_namespaces,
        test_delete_thread_preserves_other_threads,
        test_delete_thread_nonexistent_noop,
    ]
}
