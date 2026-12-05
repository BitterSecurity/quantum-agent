//! `spec/test_put_writes.py`: PUT_WRITES capability tests (`put_writes` + pending writes).

use std::collections::BTreeSet;

use serde_json::json;

use super::util::*;
use quantum_agent_checkpoint::base::Saver;
use quantum_agent_checkpoint::value::{ERROR, INTERRUPT};

/// Write stored, visible in get_tuple pending_writes.
async fn test_put_writes_basic(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let task_id = uuid4();
    put_writes(&s, &stored, &[("channel1", json!("value1"))], &task_id, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    // Verify exact write tuple: (task_id, channel, value)
    let matching: Vec<_> = tup.pending_writes.iter().map(w3).filter(|w| w.0 == task_id && w.1 == "channel1").collect();
    ensure!(matching.len() == 1, "Expected 1 write, got {}", matching.len());
    ensure!(matching[0].2 == "value1", "Value mismatch: {}", matching[0].2);
    Ok(())
}

/// Multiple (channel, value) pairs in a single call.
async fn test_put_writes_multiple_writes_same_task(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let task_id = uuid4();
    let writes = [("ch1", json!("v1")), ("ch2", json!("v2")), ("ch3", json!("v3"))];
    put_writes(&s, &stored, &writes, &task_id, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let pw = tup.unwrap().pending_writes;
    ensure!(pw.len() == 3, "Expected 3 writes, got {}", pw.len());
    let channels: BTreeSet<&str> = pw.iter().map(|w| w.channel.as_str()).collect();
    ensure!(channels == BTreeSet::from(["ch1", "ch2", "ch3"]), "Expected exact channels, got {channels:?}");
    // Verify values per channel
    for (ch, val) in &writes {
        let m: Vec<_> = pw.iter().map(w3).filter(|w| w.0 == task_id && w.1 == *ch).collect();
        ensure!(m.len() == 1, "Expected 1 write for {ch}, got {}", m.len());
        ensure!(&m[0].2 == val, "Value mismatch for {ch}: {}", m[0].2);
    }
    Ok(())
}

/// Different task_ids produce separate writes.
async fn test_put_writes_multiple_tasks(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let (t1, t2) = (uuid4(), uuid4());
    put_writes(&s, &stored, &[("ch", json!("from_t1"))], &t1, "").await?;
    put_writes(&s, &stored, &[("ch", json!("from_t2"))], &t2, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let pw = tup.unwrap().pending_writes;
    ensure!(pw.len() == 2, "Expected 2 writes, got {}", pw.len());
    // Verify values per task
    let w1: Vec<_> = pw.iter().map(w3).filter(|w| w.0 == t1 && w.1 == "ch").collect();
    let w2: Vec<_> = pw.iter().map(w3).filter(|w| w.0 == t2 && w.1 == "ch").collect();
    ensure!(w1.len() == 1, "Expected 1 write from t1, got {}", w1.len());
    ensure!(w2.len() == 1, "Expected 1 write from t2, got {}", w2.len());
    ensure!(w1[0].2 == "from_t1", "t1 value: {}", w1[0].2);
    ensure!(w2[0].2 == "from_t2", "t2 value: {}", w2[0].2);
    Ok(())
}

/// task_id in pending_writes matches what was passed to put_writes.
async fn test_put_writes_preserves_task_id(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let task_id = uuid4();
    put_writes(&s, &stored, &[("ch", json!("val"))], &task_id, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    ensure!(tup.unwrap().pending_writes.iter().any(|w| w.task_id == task_id));
    Ok(())
}

/// Channel name + value round-trip.
async fn test_put_writes_preserves_channel_and_value(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let task_id = uuid4();
    put_writes(&s, &stored, &[("my_channel", json!({"data": 123}))], &task_id, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    let m: Vec<_> = tup.pending_writes.iter().map(w3).filter(|w| w.0 == task_id && w.1 == "my_channel").collect();
    ensure!(m.len() == 1, "Expected 1 write, got {}", m.len());
    ensure!(m[0].2 == json!({"data": 123}), "Value mismatch: {}", m[0].2);
    Ok(())
}

/// task_path parameter accepted without error.
async fn test_put_writes_task_path(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    put_writes(&s, &stored, &[("ch", json!("v"))], &uuid4(), "a:b:c").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    ensure!(tup.unwrap().pending_writes.len() == 1);
    Ok(())
}

/// Duplicate (task_id, idx) doesn't duplicate writes.
async fn test_put_writes_idempotent(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let task_id = uuid4();
    put_writes(&s, &stored, &[("ch", json!("val"))], &task_id, "").await?;
    put_writes(&s, &stored, &[("ch", json!("val"))], &task_id, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let pw = tup.unwrap().pending_writes;
    ensure!(pw.len() == 1, "Expected exactly 1 write total, got {}", pw.len());
    // Should not have duplicated
    ensure!(pw.iter().filter(|w| w.task_id == task_id && w.channel == "ch").count() == 1);
    Ok(())
}

/// ERROR and INTERRUPT channels handled correctly.
async fn test_put_writes_special_channels(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let task_id = uuid4();
    put_writes(&s, &stored, &[(ERROR, json!("something went wrong")), (INTERRUPT, json!({"reason": "human_input"}))], &task_id, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let pw = tup.unwrap().pending_writes;
    let channels: BTreeSet<&str> = pw.iter().map(|w| w.channel.as_str()).collect();
    ensure!(channels.contains(ERROR));
    ensure!(channels.contains(INTERRUPT));
    // Verify values
    let err: Vec<_> = pw.iter().map(w3).filter(|w| w.0 == task_id && w.1 == ERROR).collect();
    ensure!(err.len() == 1, "Expected 1 ERROR write, got {}", err.len());
    ensure!(err[0].2 == "something went wrong", "ERROR value: {}", err[0].2);
    let int: Vec<_> = pw.iter().map(w3).filter(|w| w.0 == task_id && w.1 == INTERRUPT).collect();
    ensure!(int.len() == 1, "Expected 1 INTERRUPT write, got {}", int.len());
    ensure!(int[0].2 == json!({"reason": "human_input"}), "INTERRUPT value: {}", int[0].2);
    Ok(())
}

/// Writes isolated by checkpoint_ns.
async fn test_put_writes_across_namespaces(s: Saver) -> R {
    let tid = uuid4();
    // Root namespace checkpoint + write
    let stored_root = put(&s, &generate_config(&tid, "", None), generate_checkpoint(), md(0), json!({})).await?;
    put_writes(&s, &stored_root, &[("ch", json!("root_val"))], &uuid4(), "").await?;
    // Child namespace checkpoint + write
    let stored_child = put(&s, &generate_config(&tid, "child:1", None), generate_checkpoint(), md(0), json!({})).await?;
    put_writes(&s, &stored_child, &[("ch", json!("child_val"))], &uuid4(), "").await?;

    // Verify isolation — root should have exactly 1 write with root_val
    let tup_root = s.get_tuple(&stored_root).await?;
    ensure!(tup_root.is_some());
    let tup_root = tup_root.unwrap();
    let root_ch: Vec<_> = tup_root.pending_writes.iter().map(w3).filter(|w| w.1 == "ch").collect();
    ensure!(root_ch.len() == 1, "Expected 1 root write, got {}", root_ch.len());
    ensure!(root_ch[0].2 == "root_val", "Root value: {}", root_ch[0].2);
    // Child should have exactly 1 write with child_val
    let tup_child = s.get_tuple(&stored_child).await?;
    ensure!(tup_child.is_some());
    let tup_child = tup_child.unwrap();
    let child_ch: Vec<_> = tup_child.pending_writes.iter().map(w3).filter(|w| w.1 == "ch").collect();
    ensure!(child_ch.len() == 1, "Expected 1 child write, got {}", child_ch.len());
    ensure!(child_ch[0].2 == "child_val", "Child value: {}", child_ch[0].2);
    Ok(())
}

/// New checkpoint starts with fresh pending_writes.
async fn test_put_writes_cleared_on_next_checkpoint(s: Saver) -> R {
    let tid = uuid4();
    let stored1 = put(&s, &cfg(&tid), generate_checkpoint(), md(0), json!({})).await?;
    put_writes(&s, &stored1, &[("ch", json!("old_write"))], &uuid4(), "").await?;
    // New checkpoint
    let stored2 = put(&s, &child_of(&tid, "", Some(&stored1)), generate_checkpoint(), md(1), json!({})).await?;
    let tup = s.get_tuple(&stored2).await?;
    ensure!(tup.is_some());
    // New checkpoint should have no pending writes
    ensure!(tup.unwrap().pending_writes.is_empty());
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_put_writes_basic,
        test_put_writes_multiple_writes_same_task,
        test_put_writes_multiple_tasks,
        test_put_writes_preserves_task_id,
        test_put_writes_preserves_channel_and_value,
        test_put_writes_task_path,
        test_put_writes_idempotent,
        test_put_writes_special_channels,
        test_put_writes_across_namespaces,
        test_put_writes_cleared_on_next_checkpoint,
    ]
}
