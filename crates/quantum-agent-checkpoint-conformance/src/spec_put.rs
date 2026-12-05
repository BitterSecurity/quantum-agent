//! `spec/test_put.py`: PUT capability tests (`put` + `get_tuple` round-trip).

use serde_json::{Value, json};

use super::util::*;
use quantum_agent_checkpoint::base::Saver;

/// put returns a config with thread_id, checkpoint_ns, checkpoint_id.
async fn test_put_returns_config(s: Saver) -> R {
    let config = cfg(&uuid4());
    let cp = checkpoint_with(json!({"k": "v"}), json!({"k": 1}));
    let id = cp.id.clone();
    let result = put(&s, &config, cp, md(0), json!({"k": 1})).await?;
    // the Rust config always carries thread_id and checkpoint_ns; only their values can differ
    ensure!(result.thread_id == config.thread_id);
    ensure!(result.checkpoint_ns == config.checkpoint_ns);
    ensure!(result.checkpoint_id.is_some());
    ensure!(result.checkpoint_id.as_deref() == Some(id.as_str()));
    Ok(())
}

/// put then get_tuple returns identical checkpoint.
async fn test_put_roundtrip(s: Saver) -> R {
    let config = cfg(&uuid4());
    let cp = checkpoint_with(json!({"msg": "hello"}), json!({"msg": 1}));
    let id = cp.id.clone();
    let stored = put(&s, &config, cp, generate_metadata("input", -1, json!({})), json!({"msg": 1})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    ensure!(tup.checkpoint.id == id);
    ensure!(Value::Object(values_of(&tup.checkpoint)) == json!({"msg": "hello"}));
    Ok(())
}

/// Various types (str, int, list, dict) round-trip correctly.
async fn test_put_preserves_channel_values(s: Saver) -> R {
    let values = json!({"str_val": "hello", "int_val": 42, "list_val": [1, 2, 3], "dict_val": {"nested": true}});
    let versions = json!({"str_val": 1, "int_val": 1, "list_val": 1, "dict_val": 1});
    let cp = checkpoint_with(values.clone(), versions.clone());
    let stored = put(&s, &cfg(&uuid4()), cp, md(0), versions).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let got = values_of(&tup.unwrap().checkpoint);
    for (k, v) in values.as_object().unwrap() {
        ensure!(got.get(k) == Some(v), "channel_values[{k}]: expected {v}, got {:?}", got.get(k));
    }
    Ok(())
}

/// ChannelVersions round-trip correctly.
async fn test_put_preserves_channel_versions(s: Saver) -> R {
    let versions = json!({"a": 1, "b": 2});
    let cp = checkpoint_with(json!({"a": "x", "b": "y"}), versions.clone());
    let stored = put(&s, &cfg(&uuid4()), cp, md(0), versions.clone()).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    // Compare version values — checkpointers may convert int to str
    for (k, expected) in versions.as_object().unwrap() {
        let actual = tup.checkpoint.channel_versions.get(k);
        ensure!(actual.is_some(), "channel_versions[{k}] missing");
        ensure!(ver_head(actual.unwrap()) == ver_head(expected), "channel_versions[{k}]: expected {expected}, got {}", actual.unwrap());
    }
    Ok(())
}

/// versions_seen dict round-trips.
async fn test_put_preserves_versions_seen(s: Saver) -> R {
    let vs = json!({"node1": {"ch": 1}, "node2": {"ch": 2}});
    let mut cp = generate_checkpoint();
    cp.versions_seen = imap(vs.clone()).into_iter().map(|(k, v)| (k, imap(v))).collect();
    let stored = put(&s, &cfg(&uuid4()), cp, md(0), json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    for node in vs.as_object().unwrap().keys() {
        ensure!(tup.checkpoint.versions_seen.contains_key(node), "versions_seen[{node}] missing");
    }
    Ok(())
}

/// Metadata source, step, parents, and custom keys round-trip.
async fn test_put_preserves_metadata(s: Saver) -> R {
    let m = generate_metadata("loop", 3, json!({"custom_key": "custom_value"}));
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), m, json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    ensure!(tup.metadata["source"] == "loop");
    ensure!(tup.metadata["step"] == 3);
    ensure!(tup.metadata.get("custom_key") == Some(&json!("custom_value")));
    Ok(())
}

/// checkpoint_ns='' works.
async fn test_put_root_namespace(s: Saver) -> R {
    let config = generate_config(&uuid4(), "", None);
    let stored = put(&s, &config, generate_checkpoint(), md(0), json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    ensure!(tup.unwrap().config.checkpoint_ns.is_empty());
    Ok(())
}

/// checkpoint_ns='child:abc' works.
async fn test_put_child_namespace(s: Saver) -> R {
    let config = generate_config(&uuid4(), "child:abc", None);
    let stored = put(&s, &config, generate_checkpoint(), md(0), json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    ensure!(tup.unwrap().config.checkpoint_ns == "child:abc");
    Ok(())
}

/// Config without checkpoint_ns defaults to ''.
async fn test_put_default_namespace(s: Saver) -> R {
    // `CheckpointConfig` has no "missing namespace" state: its default is ""
    let config = quantum_agent_checkpoint::base::CheckpointConfig { thread_id: uuid4(), ..Default::default() };
    let stored = put(&s, &config, generate_checkpoint(), md(0), json!({})).await?;
    ensure!(s.get_tuple(&stored).await?.is_some());
    Ok(())
}

/// Sequential puts on same thread, all retrievable.
async fn test_put_multiple_checkpoints_same_thread(s: Saver) -> R {
    let tid = uuid4();
    let mut ids = Vec::new();
    let mut parent = None;
    for i in 0..3 {
        let config = child_of(&tid, "", parent.as_ref());
        let cp = generate_checkpoint();
        ids.push(cp.id.clone());
        parent = Some(put(&s, &config, cp, md(i), json!({})).await?);
    }
    // All three should be retrievable
    for cid in &ids {
        let tup = s.get_tuple(&generate_config(&tid, "", Some(cid))).await?;
        ensure!(tup.is_some(), "checkpoint {cid} not found");
        ensure!(&tup.unwrap().checkpoint.id == cid);
    }
    Ok(())
}

/// Different thread_ids don't interfere.
async fn test_put_multiple_threads_isolated(s: Saver) -> R {
    let (tid1, tid2) = (uuid4(), uuid4());
    put(&s, &cfg(&tid1), checkpoint_with(json!({"x": "thread1"}), json!({"x": 1})), md(0), json!({"x": 1})).await?;
    put(&s, &cfg(&tid2), checkpoint_with(json!({"x": "thread2"}), json!({"x": 1})), md(0), json!({"x": 1})).await?;
    let tup1 = s.get_tuple(&cfg(&tid1)).await?;
    let tup2 = s.get_tuple(&cfg(&tid2)).await?;
    ensure!(tup1.is_some() && tup2.is_some());
    ensure!(values_of(&tup1.unwrap().checkpoint).get("x") == Some(&json!("thread1")));
    ensure!(values_of(&tup2.unwrap().checkpoint).get("x") == Some(&json!("thread2")));
    Ok(())
}

/// parent checkpoint_id tracked correctly.
async fn test_put_parent_config(s: Saver) -> R {
    let tid = uuid4();
    let stored1 = put(&s, &cfg(&tid), generate_checkpoint(), md(0), json!({})).await?;
    // Second checkpoint — its config carries the parent checkpoint_id
    let stored2 = put(&s, &child_of(&tid, "", Some(&stored1)), generate_checkpoint(), md(1), json!({})).await?;
    let tup = s.get_tuple(&stored2).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    ensure!(tup.parent_config.is_some());
    ensure!(tup.parent_config.unwrap().checkpoint_id == stored1.checkpoint_id);
    Ok(())
}

/// Only updated channels need new blobs; unchanged channels loaded from prior versions.
async fn test_put_incremental_channel_update(s: Saver) -> R {
    let tid = uuid4();
    // Checkpoint 1: both channels are new
    let cp1 = checkpoint_with(json!({"a": "v1", "b": "v2"}), json!({"a": 1, "b": 1}));
    let stored1 = put(&s, &cfg(&tid), cp1, md(0), json!({"a": 1, "b": 1})).await?;
    // Checkpoint 2: only 'a' is updated
    let cp2 = checkpoint_with(json!({"a": "v1_updated", "b": "v2"}), json!({"a": 2, "b": 1}));
    let stored2 = put(&s, &child_of(&tid, "", Some(&stored1)), cp2, md(1), json!({"a": 2})).await?;
    // cp2 should reconstruct full channel_values from blobs at mixed versions
    let tup2 = s.get_tuple(&stored2).await?;
    ensure!(tup2.is_some());
    let v2 = values_of(&tup2.unwrap().checkpoint);
    ensure!(v2.get("a") == Some(&json!("v1_updated")), "a: expected 'v1_updated', got {:?}", v2.get("a"));
    ensure!(v2.get("b") == Some(&json!("v2")), "b: expected 'v2', got {:?}", v2.get("b"));
    // cp1 should still return original values
    let tup1 = s.get_tuple(&stored1).await?;
    ensure!(tup1.is_some());
    let v1 = values_of(&tup1.unwrap().checkpoint);
    ensure!(v1.get("a") == Some(&json!("v1")));
    ensure!(v1.get("b") == Some(&json!("v2")));
    Ok(())
}

/// A channel that appears for the first time in a later checkpoint.
async fn test_put_new_channel_added(s: Saver) -> R {
    let tid = uuid4();
    let stored1 = put(&s, &cfg(&tid), checkpoint_with(json!({"a": "v1"}), json!({"a": 1})), md(0), json!({"a": 1})).await?;
    // Checkpoint 2: 'b' is brand new, 'a' is unchanged
    let cp2 = checkpoint_with(json!({"a": "v1", "b": "new_channel"}), json!({"a": 1, "b": 1}));
    let stored2 = put(&s, &child_of(&tid, "", Some(&stored1)), cp2, md(1), json!({"b": 1})).await?;
    let tup2 = s.get_tuple(&stored2).await?;
    ensure!(tup2.is_some());
    let v = values_of(&tup2.unwrap().checkpoint);
    ensure!(v.get("a") == Some(&json!("v1")), "a: expected 'v1', got {:?}", v.get("a"));
    ensure!(v.get("b") == Some(&json!("new_channel")), "b: expected 'new_channel', got {:?}", v.get("b"));
    Ok(())
}

/// Channel no longer in channel_versions should not appear in loaded values.
async fn test_put_channel_removed(s: Saver) -> R {
    let tid = uuid4();
    let cp1 = checkpoint_with(json!({"a": "v1", "b": "v2"}), json!({"a": 1, "b": 1}));
    let stored1 = put(&s, &cfg(&tid), cp1, md(0), json!({"a": 1, "b": 1})).await?;
    // Checkpoint 2: 'b' dropped from channel_versions
    let cp2 = checkpoint_with(json!({"a": "v1_updated"}), json!({"a": 2}));
    let stored2 = put(&s, &child_of(&tid, "", Some(&stored1)), cp2, md(1), json!({"a": 2})).await?;
    let tup2 = s.get_tuple(&stored2).await?;
    ensure!(tup2.is_some());
    let v = values_of(&tup2.unwrap().checkpoint);
    ensure!(v.get("a") == Some(&json!("v1_updated")));
    ensure!(!v.contains_key("b"), "'b' should not be present, got {v:?}");
    Ok(())
}

/// run_id in metadata round-trips correctly.
async fn test_put_preserves_run_id(s: Saver) -> R {
    let run_id = uuid4();
    let m = generate_metadata("loop", 0, json!({"run_id": run_id}));
    let stored = put(&s, &cfg(&uuid4()), generate_checkpoint(), m, json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let got = tup.unwrap().metadata.get("run_id").cloned();
    ensure!(got == Some(json!(run_id)), "run_id: expected {run_id:?}, got {got:?}");
    Ok(())
}

/// versions_seen values (not just keys) round-trip correctly.
async fn test_put_preserves_versions_seen_values(s: Saver) -> R {
    let vs = json!({"node1": {"ch_a": 1, "ch_b": 2}, "node2": {"ch_a": 3}});
    let mut cp = generate_checkpoint();
    cp.versions_seen = imap(vs.clone()).into_iter().map(|(k, v)| (k, imap(v))).collect();
    let stored = put(&s, &cfg(&uuid4()), cp, md(0), json!({})).await?;
    let tup = s.get_tuple(&stored).await?;
    ensure!(tup.is_some());
    let tup = tup.unwrap();
    for (node, expected) in vs.as_object().unwrap() {
        let actual = tup.checkpoint.versions_seen.get(node);
        ensure!(actual.is_some(), "versions_seen[{node}] missing");
        for (ch, ev) in expected.as_object().unwrap() {
            let av = actual.unwrap().get(ch);
            ensure!(av.is_some(), "versions_seen[{node}][{ch}] missing");
            ensure!(ver_head(av.unwrap()) == ver_head(ev), "versions_seen[{node}][{ch}]: expected {ev}, got {}", av.unwrap());
        }
    }
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_put_returns_config,
        test_put_roundtrip,
        test_put_preserves_channel_values,
        test_put_preserves_channel_versions,
        test_put_preserves_versions_seen,
        test_put_preserves_metadata,
        test_put_root_namespace,
        test_put_child_namespace,
        test_put_default_namespace,
        test_put_multiple_checkpoints_same_thread,
        test_put_multiple_threads_isolated,
        test_put_parent_config,
        test_put_incremental_channel_update,
        test_put_new_channel_added,
        test_put_channel_removed,
        test_put_preserves_run_id,
        test_put_preserves_versions_seen_values,
    ]
}
