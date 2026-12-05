//! `spec/test_delta_channel_history.py` (+ `spec/_delta_fixtures.py`): DELTA_CHANNEL_HISTORY
//! capability tests (`get_delta_channel_history` contract).

use serde_json::{Value, json};

use super::util::*;
use quantum_agent_checkpoint::base::{
    CheckpointConfig, DELTA_SNAPSHOT_KEY, DeltaHistory, Saver, delta_snapshot_of,
};
use quantum_agent_checkpoint::value::Error;

/// `_DeltaSnapshot(v)`, as the serializer stores it (msgpack ext 7).
fn snapshot(v: Value) -> Value {
    json!({ DELTA_SNAPSHOT_KEY: v })
}

/// `build_delta_chain`: a parent chain of `total_steps` checkpoints with a `_DeltaSnapshot` of
/// `channel` at `snapshots_at_steps`, and a write of the step index at every other step.
async fn build_delta_chain(s: &Saver, thread_id: &str, channel: &str, snapshots_at_steps: &[i64], total_steps: i64) -> Result<Vec<CheckpointConfig>, Error> {
    let mut stored: Vec<CheckpointConfig> = Vec::new();
    for step in 0..total_steps {
        let config = child_of(thread_id, "", stored.last());
        let snap = snapshots_at_steps.contains(&step);
        let (values, versions) = if snap { (json!({ channel: snapshot(json!(step)) }), json!({ channel: step + 1 })) } else { (json!({}), json!({})) };
        let cp = bare_checkpoint(values, versions.clone());
        let c = put(s, &config, cp, md(step), versions).await?;
        // Write a pending write for non-snapshot steps so the walk has something to collect.
        if !snap {
            put_writes(s, &c, &[(channel, json!(step))], &uuid4(), "").await?;
        }
        stored.push(c);
    }
    Ok(stored)
}

/// `aget_delta_channel_history(config=…, channels=…)`.
async fn history(s: &Saver, config: &CheckpointConfig, channels: &[&str]) -> Result<indexmap::IndexMap<String, DeltaHistory>, Error> {
    let chans: Vec<String> = channels.iter().map(|c| c.to_string()).collect();
    s.delta_channel_history(config, &chans).await
}

/// `[w[2] for w in result[ch]["writes"]]`.
fn write_values(h: &indexmap::IndexMap<String, DeltaHistory>, ch: &str) -> Result<Vec<Value>, String> {
    let e = h.get(ch).ok_or_else(|| format!("KeyError: {ch:?}"))?;
    Ok(e.writes.iter().map(|w| untyped(&w.value)).collect())
}

/// `result[ch].get("seed")`, loaded.
fn seed(h: &indexmap::IndexMap<String, DeltaHistory>, ch: &str) -> Result<Option<Value>, String> {
    let e = h.get(ch).ok_or_else(|| format!("KeyError: {ch:?}"))?;
    Ok(e.seed.as_ref().map(untyped))
}

/// Writes are returned oldest-to-newest.
async fn test_history_returns_writes_oldest_first(s: Saver) -> R {
    // 5 steps: snapshot at 0, writes at 1,2,3,4. Head is step 4; walk starts at step 3 and
    // collects writes from steps 1,2,3.
    let configs = build_delta_chain(&s, &uuid4(), "ch", &[0], 5).await?;
    let result = history(&s, configs.last().unwrap(), &["ch"]).await?;
    let values = write_values(&result, "ch")?;
    ensure!(values == [json!(1), json!(2), json!(3)], "Expected [1,2,3], got {values:?}");
    Ok(())
}

/// Seed is the value from the nearest ancestor with channel_values populated.
async fn test_history_seed_is_nearest_snapshot(s: Saver) -> R {
    // 6 steps: snapshots at 0 and 3, writes at 1,2,4,5. Walk from step 4 stops at step 3.
    let configs = build_delta_chain(&s, &uuid4(), "ch", &[0, 3], 6).await?;
    let result = history(&s, configs.last().unwrap(), &["ch"]).await?;
    let sd = seed(&result, "ch")?;
    ensure!(sd.is_some(), "Expected seed from snapshot at step 3");
    let sd = sd.unwrap();
    let actual = delta_snapshot_of(&sd).unwrap_or(&sd);
    ensure!(*actual == 3, "Expected seed value 3 (step 3), got {actual}");
    let values = write_values(&result, "ch")?;
    ensure!(values == [json!(4)], "Expected [4], got {values:?}");
    Ok(())
}

/// Target's own pending_writes are NOT included in the history.
async fn test_history_excludes_target_pending_writes(s: Saver) -> R {
    let configs = build_delta_chain(&s, &uuid4(), "ch", &[0], 3).await?;
    let head = configs.last().unwrap();
    // Add writes directly to the head checkpoint
    put_writes(&s, head, &[("ch", json!("extra"))], &uuid4(), "").await?;
    let result = history(&s, head, &["ch"]).await?;
    let values = write_values(&result, "ch")?;
    ensure!(!values.contains(&json!("extra")), "Target's writes should be excluded, got {values:?}");
    Ok(())
}

/// Multiple channels have independent walk termination.
async fn test_history_multi_channel(s: Saver) -> R {
    let tid = uuid4();
    let mut configs: Vec<CheckpointConfig> = Vec::new();
    for step in 0..5 {
        let config = child_of(&tid, "", configs.last());
        let (cv, cvs) = match step {
            1 => (json!({"a": snapshot(json!("snap_a"))}), json!({"a": step + 1})),
            3 => (json!({"b": snapshot(json!("snap_b"))}), json!({"b": step + 1})),
            _ => (json!({}), json!({})),
        };
        let c = put(&s, &config, bare_checkpoint(cv, cvs.clone()), md(step), cvs).await?;
        put_writes(&s, &c, &[("a", json!(step)), ("b", json!(step))], &uuid4(), "").await?;
        configs.push(c);
    }
    let result = history(&s, configs.last().unwrap(), &["a", "b"]).await?;
    let a = write_values(&result, "a")?;
    let b = write_values(&result, "b")?;
    ensure!(a == [json!(1), json!(2), json!(3)], "Expected a writes [1,2,3], got {a:?}");
    ensure!(b == [json!(3)], "Expected b writes [3], got {b:?}");
    Ok(())
}

/// Empty channels list returns empty mapping.
async fn test_history_empty_channels_returns_empty(s: Saver) -> R {
    let configs = build_delta_chain(&s, &uuid4(), "ch", &[0], 3).await?;
    let result = history(&s, configs.last().unwrap(), &[]).await?;
    ensure!(result.is_empty());
    Ok(())
}

/// Walk reaches root without finding seed — no 'seed' key in result.
async fn test_history_walk_to_root_no_seed(s: Saver) -> R {
    let configs = build_delta_chain(&s, &uuid4(), "ch", &[], 4).await?;
    let result = history(&s, configs.last().unwrap(), &["ch"]).await?;
    let sd = seed(&result, "ch")?;
    ensure!(sd.is_none(), "Expected no seed, got {sd:?}");
    Ok(())
}

/// Pre-delta plain value in channel_values acts as seed (migration case): a thread that used a
/// regular channel before switching to a delta channel has a plain value (not a
/// `_DeltaSnapshot`); the walk treats it as the seed and terminates there.
async fn test_history_migration_plain_value_as_seed(s: Saver) -> R {
    let tid = uuid4();
    let mut configs: Vec<CheckpointConfig> = Vec::new();
    for step in 0..4 {
        let config = child_of(&tid, "", configs.last());
        // Step 1: plain value (migration case — old checkpoint before delta)
        let (cv, cvs) = if step == 1 { (json!({"ch": [10, 20, 30]}), json!({"ch": step + 1})) } else { (json!({}), json!({})) };
        let c = put(&s, &config, bare_checkpoint(cv, cvs.clone()), md(step), cvs).await?;
        if step != 1 {
            put_writes(&s, &c, &[("ch", json!(step))], &uuid4(), "").await?;
        }
        configs.push(c);
    }
    let result = history(&s, configs.last().unwrap(), &["ch"]).await?;
    // Seed should be the plain value from step 1
    let sd = seed(&result, "ch")?;
    ensure!(sd.is_some(), "Expected seed from migration plain value at step 1");
    let sd = sd.unwrap();
    ensure!(sd == json!([10, 20, 30]), "Expected plain value [10,20,30], got {sd}");
    // Writes should be from step 2 only (between seed at step 1 and head's parent step 2)
    let values = write_values(&result, "ch")?;
    ensure!(values == [json!(2)], "Expected [2], got {values:?}");
    Ok(())
}

/// Writes stored AT the seed ancestor are included in `writes`: a stored value is the state
/// entering its checkpoint, so the writes under that same checkpoint produced its child and are
/// not subsumed by it. Only writes at ancestors older than the seed are subsumed.
async fn test_history_seed_ancestor_own_writes_are_replayed(s: Saver) -> R {
    let tid = uuid4();
    let mut configs: Vec<CheckpointConfig> = Vec::new();
    // Each step's write is labelled by the role it plays.
    let writes_by_step = ["older-than-seed", "at-seed", "after-seed", "pending-at-head"];
    // Steps 0 and 1 store a plain value; 1 is the nearest, so it is the seed.
    for step in 0..4i64 {
        let config = child_of(&tid, "", configs.last());
        let (cv, cvs) = match step {
            0 => (json!({"ch": [10]}), json!({"ch": step + 1})),
            1 => (json!({"ch": [10, 20]}), json!({"ch": step + 1})),
            _ => (json!({}), json!({})),
        };
        let c = put(&s, &config, bare_checkpoint(cv, cvs.clone()), md(step), cvs).await?;
        put_writes(&s, &c, &[("ch", json!(writes_by_step[step as usize]))], &uuid4(), "").await?;
        configs.push(c);
    }
    let result = history(&s, configs.last().unwrap(), &["ch"]).await?;
    let sd = seed(&result, "ch")?;
    ensure!(sd.is_some(), "Expected seed from plain value at step 1");
    let sd = sd.unwrap();
    ensure!(sd == json!([10, 20]), "Expected nearest plain value [10, 20], got {sd}");
    let values = write_values(&result, "ch")?;
    ensure!(values == [json!("at-seed"), json!("after-seed")], "Expected [\"at-seed\", \"after-seed\"], got {values:?}");
    Ok(())
}

/// Every uuid4 `build_delta_chain` tags its own writes with sorts between these two, so task_id
/// order is fixed and always disagrees with task_path order.
const TASK_ID_SORTS_FIRST: &str = "00000000-0000-0000-0000-000000000000";
const TASK_ID_SORTS_LAST: &str = "ffffffff-ffff-ffff-ffff-ffffffffffff";

/// Writes from parallel tasks replay in task_path order, not task_id order.
async fn test_history_orders_parallel_writes_by_task_path(s: Saver) -> R {
    let configs = build_delta_chain(&s, &uuid4(), "ch", &[0], 3).await?;
    let (step_1, head) = (&configs[1], &configs[2]);
    put_writes(&s, step_1, &[("ch", json!("second"))], TASK_ID_SORTS_FIRST, "~pull, 02").await?;
    put_writes(&s, step_1, &[("ch", json!("first"))], TASK_ID_SORTS_LAST, "~pull, 01").await?;
    let result = history(&s, head, &["ch"]).await?;
    let values = write_values(&result, "ch")?;
    ensure!(
        values == [json!(1), json!("first"), json!("second")],
        "Expected task_path order [1, 'first', 'second'], got {values:?}. Ordering by (task_id, idx) alone yields [1, 'second', 'first']."
    );
    Ok(())
}

/// Writes stored without a task_path (graph input) replay before task writes.
async fn test_history_orders_pathless_writes_first(s: Saver) -> R {
    let configs = build_delta_chain(&s, &uuid4(), "ch", &[0], 3).await?;
    let (step_1, head) = (&configs[1], &configs[2]);
    put_writes(&s, step_1, &[("ch", json!("from_node"))], TASK_ID_SORTS_FIRST, "~pull, a").await?;
    put_writes(&s, step_1, &[("ch", json!("from_input"))], TASK_ID_SORTS_LAST, "").await?;
    let result = history(&s, head, &["ch"]).await?;
    let values = write_values(&result, "ch")?;
    ensure!(values == [json!(1), json!("from_input"), json!("from_node")], "Expected pathless writes first, got {values:?}");
    Ok(())
}

pub(crate) fn all() -> Vec<(&'static str, TestFn)> {
    tests![
        test_history_returns_writes_oldest_first,
        test_history_seed_is_nearest_snapshot,
        test_history_excludes_target_pending_writes,
        test_history_multi_channel,
        test_history_empty_channels_returns_empty,
        test_history_walk_to_root_no_seed,
        test_history_migration_plain_value_as_seed,
        test_history_seed_ancestor_own_writes_are_replayed,
        test_history_orders_parallel_writes_by_task_path,
        test_history_orders_pathless_writes_first,
    ]
}
