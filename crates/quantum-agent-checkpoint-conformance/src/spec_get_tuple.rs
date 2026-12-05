//! `spec/test_get_tuple.py`: GET_TUPLE capability tests.

use serde_json::{Value, json};

use super::util::*;
use quantum_agent_checkpoint::base::Saver;

/// Missing thread returns None.
async fn test_get_tuple_nonexistent_returns_none(s: Saver) -> R {
    ensure!(s.get_tuple(&cfg(&uuid4())).await?.is_none());
    Ok(())
}

/// Returns newest checkpoint when no checkpoint_id in config.
async fn test_get_tuple_latest_when_no_checkpoint_id(s: Saver) -> R {
    let tid = uuid4();
    let mut ids = Vec::new();
    let mut parent = None;
    for i in 0..3 {
        let cp = generate_checkpoint();
        ids.push(cp.id.clone());
        parent = Some(put(&s, &child_of(&tid, "", parent.as_ref()), cp, md(i), json!({})).await?);
    }
    // Get without checkpoint_id — should return the latest
    let tup = s.get_tuple(&cfg(&tid)).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    ensure!(&tup.checkpoint.id == ids.last().unwrap());
    ensure!(tup.metadata["step"] == 2, "Expected latest step=2, got {}", tup.metadata["step"]);
    Ok(())
}

/// Returns exact match when checkpoint_id specified.
async fn test_get_tuple_specific_checkpoint_id(s: Saver) -> R {
    let tid = uuid4();
    let cp1 = generate_checkpoint();
    let id1 = cp1.id.clone();
    let stored1 = put(&s, &cfg(&tid), cp1, md(0), json!({})).await?;
    put(&s, &child_of(&tid, "", Some(&stored1)), generate_checkpoint(), md(1), json!({})).await?;
    // Fetch the first one specifically
    let tup = s.get_tuple(&stored1).await?;
    ensure!(tup.is_some());
    ensure!(tup.unwrap().checkpoint.id == id1);
    Ok(())
}

/// tuple.config has thread_id, checkpoint_ns, checkpoint_id.
async fn test_get_tuple_config_structure(s: Saver) -> R {
    let tid = uuid4();
    let cp = generate_checkpoint();
    let id = cp.id.clone();
    let stored = put(&s, &cfg(&tid), cp, md(0), json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let conf = tup.unwrap().config;
    ensure!(conf.thread_id == tid);
    ensure!(conf.checkpoint_ns.is_empty(), "Expected checkpoint_ns='', got {:?}", conf.checkpoint_ns);
    ensure!(conf.checkpoint_id.as_deref() == Some(id.as_str()));
    Ok(())
}

/// All Checkpoint fields present.
async fn test_get_tuple_checkpoint_fields(s: Saver) -> R {
    let cp = checkpoint_with(json!({"k": "v"}), json!({"k": 1}));
    let id = cp.id.clone();
    let stored = put(&s, &cfg(&uuid4()), cp, md(0), json!({"k": 1})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let c = tup.unwrap().checkpoint;
    ensure!(c.id == id, "id mismatch: {:?} != {id:?}", c.id);
    ensure!(c.v == 1, "Expected v=1, got {}", c.v);
    ensure!(!c.ts.is_empty(), "ts should be non-empty");
    let vals = Value::Object(values_of(&c));
    ensure!(vals == json!({"k": "v"}), "channel_values: {vals}");
    // `channel_versions` / `versions_seen` are struct fields: always present
    Ok(())
}

/// metadata populated correctly.
async fn test_get_tuple_metadata(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), generate_metadata("input", -1, json!({})), json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let m = tup.unwrap().metadata;
    ensure!(m["source"] == "input");
    ensure!(m["step"] == -1);
    Ok(())
}

/// parent_config when parent exists, None otherwise.
async fn test_get_tuple_parent_config(s: Saver) -> R {
    let tid = uuid4();
    // First checkpoint — no parent
    let stored1 = put(&s, &cfg(&tid), generate_checkpoint(), md(0), json!({})).await?;
    let tup1 = s.get_tuple(&stored1).await?;
    ensure!(tup1.is_some());
    ensure!(tup1.unwrap().parent_config.is_none());
    // Second checkpoint — has parent
    let stored2 = put(&s, &child_of(&tid, "", Some(&stored1)), generate_checkpoint(), md(1), json!({})).await?;
    let tup2 = s.get_tuple(&stored2).await?;
    ensure!(tup2.is_some());
    let p = tup2.unwrap().parent_config;
    ensure!(p.is_some());
    ensure!(p.unwrap().checkpoint_id == stored1.checkpoint_id);
    Ok(())
}

/// pending_writes from put_writes visible.
async fn test_get_tuple_pending_writes(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    let task_id = uuid4();
    put_writes(&s, &stored, &[("ch", json!("val"))], &task_id, "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let pw = tup.unwrap().pending_writes;
    ensure!(pw.len() == 1, "Expected 1 write, got {}", pw.len());
    let (t, c, v) = w3(&pw[0]);
    ensure!(t == task_id, "task_id mismatch: {t:?}");
    ensure!(c == "ch", "channel mismatch: {c:?}");
    ensure!(v == "val", "value mismatch: {v}");
    Ok(())
}

/// pending_writes come back in writes_sort_key order, not put or task_id order.
async fn test_get_tuple_pending_writes_in_writes_sort_key_order(s: Saver) -> R {
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), md(0), json!({})).await?;
    put_writes(&s, &stored, &[("ch", json!("b"))], "00000000-0000-0000-0000-000000000000", "~pull, 02").await?;
    put_writes(&s, &stored, &[("ch", json!("a1")), ("ch", json!("a2"))], "ffffffff-ffff-ffff-ffff-ffffffffffff", "~pull, 01").await?;
    put_writes(&s, &stored, &[("ch", json!("input"))], "88888888-8888-8888-8888-888888888888", "").await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let values: Vec<Value> = tup.unwrap().pending_writes.iter().map(|w| w3(w).2).collect();
    ensure!(
        values == [json!("input"), json!("a1"), json!("a2"), json!("b")],
        "Expected writes_sort_key order ['input', 'a1', 'a2', 'b'], got {values:?}. Put order gives ['b', 'a1', 'a2', 'input'], task_id order gives ['b', 'input', 'a1', 'a2']."
    );
    Ok(())
}

/// checkpoint_ns filtering.
async fn test_get_tuple_respects_namespace(s: Saver) -> R {
    let tid = uuid4();
    let cp_root = generate_checkpoint();
    let root_id = cp_root.id.clone();
    let stored_root = put(&s, &generate_config(&tid, "", None), cp_root, md(0), json!({})).await?;
    let cp_child = generate_checkpoint();
    let child_id = cp_child.id.clone();
    let stored_child = put(&s, &generate_config(&tid, "child:1", None), cp_child, md(0), json!({})).await?;
    let tup_root = s.get_tuple(&stored_root).await?;
    ensure!(tup_root.is_some());
    ensure!(tup_root.unwrap().checkpoint.id == root_id);
    let tup_child = s.get_tuple(&stored_child).await?;
    ensure!(tup_child.is_some());
    ensure!(tup_child.unwrap().checkpoint.id == child_id);
    Ok(())
}

/// Specific but missing checkpoint_id returns None.
async fn test_get_tuple_nonexistent_checkpoint_id(s: Saver) -> R {
    let tid = uuid4();
    let nonexistent_id = uuid4();
    // Put one checkpoint so the thread exists
    put(&s, &cfg(&tid), generate_checkpoint(), md(0), json!({})).await?;
    // Ask for a non-existent checkpoint_id
    ensure!(s.get_tuple(&generate_config(&tid, "", Some(&nonexistent_id))).await?.is_none());
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_get_tuple_nonexistent_returns_none,
        test_get_tuple_latest_when_no_checkpoint_id,
        test_get_tuple_specific_checkpoint_id,
        test_get_tuple_config_structure,
        test_get_tuple_checkpoint_fields,
        test_get_tuple_metadata,
        test_get_tuple_parent_config,
        test_get_tuple_pending_writes,
        test_get_tuple_pending_writes_in_writes_sort_key_order,
        test_get_tuple_respects_namespace,
        test_get_tuple_nonexistent_checkpoint_id,
    ]
}
