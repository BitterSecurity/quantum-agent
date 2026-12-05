//! `test_utils.py`: checkpoint / config / metadata generators and assertion helpers.

use indexmap::IndexMap;
use serde_json::{Map, Value, json};

use quantum_agent_checkpoint::base::{
    Checkpoint, CheckpointConfig, CheckpointTuple, PendingWrite, Saver, Ts,
};
use quantum_agent_checkpoint::serde::{Typed, jsonplus};
use quantum_agent_checkpoint::value::{BoxFut, Error};
use quantum_agent_checkpoint::*;

pub(crate) struct Failure(pub(crate) String);

impl From<String> for Failure {
    fn from(m: String) -> Self {
        Failure(m)
    }
}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        Failure(format!("{}: {}", e.kind(), e.str_py()))
    }
}

pub(crate) type R = Result<(), Failure>;
/// A spec test.
pub(crate) type TestFn = fn(Saver) -> BoxFut<R>;

/// `assert cond, msg`.
macro_rules! ensure {
    ($c:expr) => {
        if !$c {
            return Err(format!("assertion failed: {}", stringify!($c)).into());
        }
    };
    ($c:expr, $($f:tt)+) => {
        if !$c {
            return Err(format!($($f)+).into());
        }
    };
}

/// `ALL_*_TESTS`: (name, test) in upstream order.
macro_rules! tests {
    ($($f:ident),* $(,)?) => {
        vec![$((stringify!($f), (|s| Box::pin($f(s)) as quantum_agent_checkpoint::value::BoxFut<$crate::util::R>) as $crate::util::TestFn)),*]
    };
}

/// `str(uuid4())`.
pub(crate) fn uuid4() -> String {
    uuid::Uuid::new_v4().to_string()
}

/// `serde.dumps_typed(v)` of a plain value.
pub(crate) fn typed(v: Value) -> Typed {
    Typed::new("msgpack", jsonplus::encode(&v))
}

/// `serde.loads_typed(t)`.
pub(crate) fn untyped(t: &Typed) -> Value {
    t.to_value()
}

/// A checkpoint's `channel_values`, loaded (`("empty", …)` blobs are absent, as upstream loads them).
pub(crate) fn values_of(c: &Checkpoint) -> Map<String, Value> {
    c.channel_values.iter().filter(|(_, t)| !t.is_empty_marker()).map(|(k, t)| (k.clone(), untyped(t))).collect()
}

/// A JSON object as an ordered map (`ChannelVersions`, …).
pub(crate) fn imap(v: Value) -> IndexMap<String, Value> {
    match v {
        Value::Object(m) => m.into_iter().collect(),
        _ => IndexMap::new(),
    }
}

/// `str(version).split(".")[0]`.
pub(crate) fn ver_head(v: &Value) -> String {
    let s = match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    s.split('.').next().unwrap_or_default().to_string()
}

/// `generate_checkpoint()`: v=1, a fresh `uuid6(clock_seq=-1)` id, now, no channels.
pub(crate) fn generate_checkpoint() -> Checkpoint {
    let mut extra = Map::new();
    extra.insert("pending_sends".into(), Value::Array(Vec::new()));
    Checkpoint { v: 1, id: quantum_agent_checkpoint::base::id::new_ckpt_id(-1), ts: Ts::now().text(), extra, ..Default::default() }
}

/// `generate_checkpoint(channel_values=…, channel_versions=…)`.
pub(crate) fn checkpoint_with(values: Value, versions: Value) -> Checkpoint {
    let mut cp = generate_checkpoint();
    cp.channel_values = imap(values).into_iter().map(|(k, v)| (k, typed(v))).collect();
    cp.channel_versions = imap(versions);
    cp
}

/// The bare `Checkpoint(v=1, id=uuid6(clock_seq=-1), ts="", …)` of the delta fixtures.
pub(crate) fn bare_checkpoint(values: Value, versions: Value) -> Checkpoint {
    Checkpoint {
        v: 1,
        id: quantum_agent_checkpoint::base::id::new_ckpt_id(-1),
        channel_values: imap(values).into_iter().map(|(k, v)| (k, typed(v))).collect(),
        channel_versions: imap(versions),
        ..Default::default()
    }
}

/// `generate_config(thread_id, checkpoint_ns=…, checkpoint_id=…)`.
pub(crate) fn generate_config(thread_id: &str, ns: &str, id: Option<&str>) -> CheckpointConfig {
    CheckpointConfig::new(thread_id, ns, id)
}

/// `generate_config(thread_id)` (root namespace, no id).
pub(crate) fn cfg(thread_id: &str) -> CheckpointConfig {
    CheckpointConfig::new(thread_id, "", None)
}

/// A config on `thread_id` whose `checkpoint_id` is `parent`'s (the next put's parent).
pub(crate) fn child_of(thread_id: &str, ns: &str, parent: Option<&CheckpointConfig>) -> CheckpointConfig {
    CheckpointConfig::new(thread_id, ns, parent.and_then(|p| p.checkpoint_id.as_deref()))
}

/// `generate_metadata(source, step, **extra)`.
pub(crate) fn generate_metadata(source: &str, step: i64, extra: Value) -> Value {
    let mut m = json!({"source": source, "step": step, "parents": {}});
    if let (Value::Object(o), Value::Object(x)) = (&mut m, extra) {
        o.extend(x);
    }
    m
}

/// `generate_metadata(step=…)`.
pub(crate) fn md(step: i64) -> Value {
    generate_metadata("loop", step, json!({}))
}

/// `await saver.aput(config, cp, md, new_versions)`.
pub(crate) async fn put(s: &Saver, config: &CheckpointConfig, cp: Checkpoint, metadata: Value, nv: Value) -> Result<CheckpointConfig, Error> {
    s.put_checkpoint(config, cp, &metadata, &imap(nv)).await
}

/// `await saver.aput_writes(config, writes, task_id, task_path)`.
pub(crate) async fn put_writes(s: &Saver, config: &CheckpointConfig, writes: &[(&str, Value)], task_id: &str, task_path: &str) -> Result<(), Error> {
    let w: Vec<(String, Typed)> = writes.iter().map(|(c, v)| (c.to_string(), typed(v.clone()))).collect();
    s.put_writes_typed(config, &w, task_id, task_path).await
}

/// `[t async for t in saver.alist(config)]`.
pub(crate) async fn list(s: &Saver, config: &CheckpointConfig) -> Result<Vec<CheckpointTuple>, Error> {
    s.list_tuples(Some(config), None, None, None).await
}

/// A write's (task id, channel, loaded value).
pub(crate) fn w3(w: &PendingWrite) -> (&str, &str, Value) {
    (&w.task_id, &w.channel, untyped(&w.value))
}
