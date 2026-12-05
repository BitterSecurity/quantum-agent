//! `DeltaChannel` bookkeeping (`pregel/_checkpoint.py`, `pregel/_loop.py`, `pregel/main.py`):
//! snapshot cadence counters (`counters_since_delta_snapshot`), forced snapshots, version bumps
//! for snapshotting an unchanged channel (`create_checkpoint` + `_mark_bumps_seen`), and the
//! synthetic task ids exit durability stores accumulated writes under.

use std::collections::{BTreeSet, HashMap, HashSet};

use indexmap::IndexMap;
use serde_json::{Value, json};

use crate::checkpoint::Ckpt;
use crate::base::*;
use crate::channels::{Chan, Channel, DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT, overwrite_of};

/// The metadata key of the cadence counters.
pub(crate) const COUNTERS_KEY: &str = "counters_since_delta_snapshot";
/// `SNAPSHOT_BUMPS`: the `versions_seen` entry recording what snapshot bumps advanced.
pub(crate) const SNAPSHOT_BUMPS: &str = "__snapshot_bumps__";

/// Per delta channel: (updates, supersteps) since its last snapshot.
pub(crate) type Counters = IndexMap<String, (i64, i64)>;

/// An exit-durability delta write: (step, task id, task path, channel, value).
pub(crate) type ExitWrite = (i64, String, String, String, CVal);

/// A loop's delta-channel state.
#[derive(Default)]
pub(crate) struct DeltaState {
    /// Delta channel names, in spec order (`_delta_channel_names`).
    pub names: Vec<String>,
    /// `_delta_channels_forced_snapshot`.
    pub forced: BTreeSet<String>,
    /// The channels the checkpoint being saved stores a snapshot of.
    pub snap_now: BTreeSet<String>,
    /// Exit durability: every delta write of this run, `(step, task id, task path, channel, value)`.
    pub exit_writes: Option<Vec<ExitWrite>>,
    /// `_stored_delta_writes`.
    pub stored: HashSet<(String, String)>,
    /// `_exit_command_writes`.
    pub exit_command: Vec<(String, CVal)>,
    /// `_exit_first_step`.
    pub exit_first_step: Option<i64>,
    /// `_resume_loaded_writes`.
    pub resume_loaded: Vec<(String, String, CVal)>,
    /// `_reapplied_task_ids`.
    pub reapplied: HashSet<String>,
    /// `_has_persisted_parent`, `_loaded_latest`.
    pub has_persisted_parent: bool,
    pub loaded_latest: bool,
    /// `checkpoint_id_saved` as loaded: the anchor (or stub) exit writes go on.
    pub initial_id: String,
    /// An update superstep's (updated channels, forced snapshots), for its checkpoint.
    pub update_args: Option<(BTreeSet<String>, BTreeSet<String>)>,
}

impl DeltaState {
    pub fn new(specs: &IndexMap<String, Channel>) -> Self {
        DeltaState {
            names: specs.iter().filter(|(_, c)| c.is_delta()).map(|(k, _)| k.clone()).collect(),
            ..Default::default()
        }
    }

    pub fn active(&self) -> bool {
        !self.names.is_empty()
    }
}

/// `metadata["counters_since_delta_snapshot"]` (stored tuples read back as lists).
pub(crate) fn counters_of(meta: &Value) -> Counters {
    meta.get(COUNTERS_KEY)
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .map(|(k, v)| {
                    let n = |i: usize| v.get(i).and_then(Value::as_i64).unwrap_or(0);
                    (k.clone(), (n(0), n(1)))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Store the non-zero counters, or drop the key when every counter is zero.
pub(crate) fn set_counters(meta: &mut Value, counters: &Counters) {
    let Value::Object(m) = meta else { return };
    let non_zero: serde_json::Map<String, Value> = counters
        .iter()
        .filter(|(_, c)| **c != (0, 0))
        .map(|(k, (u, s))| (k.clone(), json!([u, s])))
        .collect();
    if non_zero.is_empty() {
        m.remove(COUNTERS_KEY);
    } else {
        m.insert(COUNTERS_KEY.into(), Value::Object(non_zero));
    }
}

/// One superstep later: every delta channel's superstep count +1, its update count +1 if written.
pub(crate) fn advance(names: &[String], prev: &Counters, updated: &dyn Fn(&str) -> bool) -> Counters {
    names
        .iter()
        .map(|k| {
            let (u, s) = prev.get(k).copied().unwrap_or((0, 0));
            (k.clone(), (if updated(k) { u + 1 } else { u }, s + 1))
        })
        .collect()
}

/// `delta_channels_to_snapshot`: delta channels whose update count reached
/// `snapshot_frequency` or whose superstep count reached the global bound.
pub(crate) fn to_snapshot(
    specs: &IndexMap<String, Channel>,
    channels: &IndexMap<String, Chan>,
    counters: &Counters,
    versions: &IndexMap<String, Version>,
) -> BTreeSet<String> {
    specs
        .iter()
        .filter_map(|(k, spec)| {
            let freq = spec.snapshot_frequency()?;
            if !channels.get(k).is_some_and(Chan::is_available) || !versions.contains_key(k) {
                return None;
            }
            let (u, s) = counters.get(k).copied().unwrap_or((0, 0));
            (u >= freq || s >= DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT).then(|| k.clone())
        })
        .collect()
}

/// `delta_channels_with_pending_writes`: delta channels some of these writes touch.
pub(crate) fn with_pending<'a>(
    specs: &IndexMap<String, Channel>,
    writes: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<String> {
    writes
        .into_iter()
        .filter(|c| specs.get(*c).is_some_and(Channel::is_delta))
        .map(String::from)
        .collect()
}

/// `delta_channels_overwritten`: delta channels these writes set with an `Overwrite`.
pub(crate) fn overwritten<'a>(
    specs: &IndexMap<String, Channel>,
    writes: impl IntoIterator<Item = (&'a String, &'a CVal)>,
) -> BTreeSet<String> {
    writes
        .into_iter()
        .filter(|(c, v)| specs.get(*c).is_some_and(Channel::is_delta) && overwrite_of(v).is_some())
        .map(|(c, _)| c.clone())
        .collect()
}

/// `create_checkpoint`'s bumps: a snapshotted channel never written on this branch gets a
/// first version, and one whose version has not moved since the last stored checkpoint
/// (`stored`) the next one, so the saver stores its blob. Whoever had seen the old version
/// is advanced (`_mark_bumps_seen`).
pub(crate) fn bump(
    ckpt: &mut Ckpt,
    stored: &IndexMap<String, Version>,
    order: impl IntoIterator<Item = String>,
    snap: &BTreeSet<String>,
    trigger_to_nodes: &HashMap<String, Vec<String>>,
) {
    let mut bumped: Vec<(String, Option<Version>, Version)> = Vec::new();
    for k in order {
        if !snap.contains(&k) {
            continue;
        }
        match ckpt.versions.get(&k).copied() {
            None => {
                let v = next_version(0);
                ckpt.versions.insert(k.clone(), v);
                bumped.push((k, None, v));
            }
            Some(cur) if stored.get(&k) == Some(&cur) => {
                let v = next_version(cur);
                ckpt.versions.insert(k.clone(), v);
                bumped.push((k, Some(cur), v));
            }
            _ => {}
        }
    }
    mark_bumps_seen(&mut ckpt.seen, &bumped, trigger_to_nodes);
}

fn bump_keys(node: &str, channel: &str) -> (String, String) {
    (format!("{node}{NS_SEP}{channel}"), format!("{node}{NS_END}{channel}"))
}

/// `_mark_bumps_seen`.
pub(crate) fn mark_bumps_seen(
    seen: &mut IndexMap<String, IndexMap<String, Version>>,
    bumped: &[(String, Option<Version>, Version)],
    trigger_to_nodes: &HashMap<String, Vec<String>>,
) {
    if bumped.is_empty() {
        return;
    }
    for (k, old, _) in bumped {
        if old.is_none() {
            for node in trigger_to_nodes.get(k).into_iter().flatten() {
                seen.entry(node.clone()).or_default();
            }
        }
    }
    let mut marks = seen.get(SNAPSHOT_BUMPS).cloned().unwrap_or_default();
    for (node, s) in seen.iter_mut() {
        if node == SNAPSHOT_BUMPS {
            continue;
        }
        for (k, old, new) in bumped {
            if s.get(k).copied() != *old {
                continue;
            }
            let (advanced, read) = bump_keys(node, k);
            if let Some(o) = old
                && marks.get(&advanced) != Some(o)
            {
                marks.insert(read, *o);
            }
            marks.insert(advanced, *new);
            s.insert(k.clone(), *new);
        }
    }
    if !marks.is_empty() {
        seen.insert(SNAPSHOT_BUMPS.into(), marks);
    }
}

/// `versions_seen_without_bumps`: what the nodes really read.
pub(crate) fn seen_without_bumps(
    seen: &IndexMap<String, IndexMap<String, Version>>,
) -> IndexMap<String, IndexMap<String, Version>> {
    let Some(marks) = seen.get(SNAPSHOT_BUMPS).filter(|m| !m.is_empty()) else {
        return seen.clone();
    };
    let mut out = IndexMap::new();
    for (node, s) in seen {
        if node == SNAPSHOT_BUMPS {
            continue;
        }
        let mut o = IndexMap::new();
        for (k, v) in s {
            let (advanced, read) = bump_keys(node, k);
            if marks.get(&advanced) != Some(v) {
                o.insert(k.clone(), *v);
            } else if let Some(r) = marks.get(&read) {
                o.insert(k.clone(), *r);
            }
        }
        out.insert(node.clone(), o);
    }
    out
}

fn uuid_parts(task_id: &str) -> Vec<String> {
    let s = uuid::Uuid::parse_str(task_id).map(|u| u.to_string()).unwrap_or_else(|_| task_id.to_string());
    s.split('-').map(String::from).collect()
}

/// `exit_delta_task_id`: the superstep in the first group, so `ORDER BY task_id` is chronological.
pub(crate) fn exit_task_id(step: i64, task_id: &str) -> String {
    let p = uuid_parts(task_id);
    let synthetic = format!("{step:08}-{}-{}-{}-{}", p[1], p[2], p[3], p[4]);
    if synthetic == NULL_TASK_ID {
        return format!("{step:08}-0000-0000-0000-000000000001");
    }
    synthetic
}

/// `exit_delta_late_task_id`: sorts after every real task id, in step order.
pub(crate) fn exit_late_task_id(step: i64, task_id: &str) -> String {
    let p = uuid_parts(task_id);
    format!("ffffffff-{:04x}-{:04x}-{}-{}", step >> 16, step & 0xFFFF, p[3], p[4])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_ids() {
        let t = "1b4e28ba-2fa1-11d2-883f-0016d3cca427";
        assert_eq!(exit_task_id(3, t), "00000003-2fa1-11d2-883f-0016d3cca427");
        assert_eq!(exit_task_id(0, NULL_TASK_ID), "00000000-0000-0000-0000-000000000001");
        assert_eq!(exit_late_task_id(70000, t), "ffffffff-0001-1170-883f-0016d3cca427");
    }

    #[test]
    fn delta_channel_semantics() {
        let spec = Channel::delta_list_add(2).unwrap();
        assert!(Channel::delta_list_add(0).is_err());
        let l = |xs: &[i64]| CVal::json(json!(xs));
        // MISSING blob: `typ()`, available
        let mut c = Chan::from_checkpoint(&spec, None);
        assert_eq!(c.get().unwrap().to_value(), json!([]));
        assert!(c.update("k", vec![l(&[1]), l(&[2, 3])]).unwrap());
        assert_eq!(c.get().unwrap().to_value(), json!([1, 2, 3]));
        // an Overwrite wins over the other writes of the step; two are an error
        assert!(c.update("k", vec![l(&[9]), crate::channels::overwrite(json!([7]))]).unwrap());
        assert_eq!(c.get().unwrap().to_value(), json!([7]));
        let two = vec![crate::channels::overwrite(json!([1])), crate::channels::overwrite(json!([2]))];
        assert!(c.update("k", two).is_err());
        assert!(c.update("k", vec![crate::channels::overwrite(Value::Null)]).unwrap());
        assert_eq!(c.get().unwrap().to_value(), json!([]));
        // a snapshot seed, then replay from the last Overwrite
        let mut r = Chan::from_checkpoint(&spec, Some(&json!({"$delta_snapshot": [0]})));
        r.replay_writes(vec![l(&[1]), crate::channels::overwrite(json!([5])), l(&[6]), l(&[7])]).unwrap();
        assert_eq!(r.get().unwrap().to_value(), json!([5, 6, 7]));
        assert!(r.checkpoint().is_none());
        // a reducer channel reads a snapshot blob as its value
        let b = Chan::from_checkpoint(&Channel::list_add(), Some(&json!({"$delta_snapshot": [3]})));
        assert_eq!(b.get().unwrap().to_value(), json!([3]));
    }

    #[test]
    fn bumps_seen_roundtrip() {
        let v = |n: u64| (n as u128) << 64;
        let mut seen: IndexMap<String, IndexMap<String, Version>> = IndexMap::new();
        seen.insert("__interrupt__".into(), [("k".to_string(), v(2))].into_iter().collect());
        let before = seen.clone();
        mark_bumps_seen(&mut seen, &[("k".into(), Some(v(2)), v(3))], &HashMap::new());
        assert_eq!(seen["__interrupt__"]["k"], v(3));
        assert_eq!(seen_without_bumps(&seen), before);
    }
}
