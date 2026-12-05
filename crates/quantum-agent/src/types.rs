//! `langgraph.types`: commands, policies, snapshots, stream modes and stream parts.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::base::ROOT;
use crate::checkpoint::json_to_cval;

pub use crate::internal::channels::{overwrite, overwrite_of};
/// A node or tool returns a `Command` to update the state and route; build an
/// `update={…}` with [`Command::from_update`].
///
/// Upstream's `Command(resume=…)` and a `Command` given as run input are not this type: resume
/// with [`Input::Resume`](crate::pregel::Input::Resume) (typed graphs:
/// [`Compiled::resume`](crate::typed::Compiled::resume)), and put an input's `update` and `goto`
/// in [`RunOpts::command`](crate::pregel::RunOpts::command)
/// ([`RunCommand`](crate::pregel::RunCommand)).
#[doc(inline)]
pub use crate::internal::graph::Command;
pub use crate::internal::graph::{
    Goto, GotoForm, RefreshOn, RetryOn, RetryPolicy, TimeoutPolicy, default_retry_on,
};
pub use crate::internal::pregel::{
    Durability, GraphOutput, SnapshotTask, StateSnapshot, StateUpdate, TaskState,
};
pub use crate::internal::stream::{
    CheckpointEvent, MessageEvent, StreamMode, StreamPart, TaskEvent, TaskResultEvent,
};
pub use crate::internal::types::{CachePolicy, KeyFn};

impl Command {
    /// `Command(update=update)` (`_update_as_tuples`): an object is one write per key, the way
    /// a node's returned dict is written (an explicit dict, so `update_is_none()` is false even
    /// for `{}`); `null` is `update=None`; any other value is a write to the root channel
    /// (`__root__`).
    ///
    /// ```
    /// use quantum_agent::types::Command;
    /// use serde_json::json;
    ///
    /// let c = Command::from_update(json!({"todos": ["plan"], "done": false}));
    /// let keys: Vec<&str> = c.update.iter().map(|(k, _)| k.as_str()).collect();
    /// assert_eq!(keys, ["todos", "done"]);
    /// assert_eq!(c.update[0].1.to_value(), json!(["plan"]));
    /// assert!(!Command::from_update(json!({})).update_is_none());
    /// assert!(Command::from_update(json!(null)).update_is_none());
    /// assert_eq!(Command::from_update(json!(3)).update[0].0, "__root__");
    /// ```
    pub fn from_update(update: Value) -> Command {
        match update {
            Value::Null => Command::default(),
            Value::Object(m) => Command {
                update: m
                    .iter()
                    .map(|(k, v)| (k.clone(), json_to_cval(v)))
                    .collect(),
                update_dict: true,
                ..Command::default()
            },
            other => Command::new(vec![(ROOT.to_string(), json_to_cval(&other))], Vec::new()),
        }
    }
}

/// `langgraph.types.Interrupt`: an interrupt a node raised. `id` resumes it directly;
/// `response_schema` is the schema given to
/// [`NodeCtx::interrupt_with_schema`](crate::runtime::NodeCtx::interrupt_with_schema).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interrupt {
    pub value: Value,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<Value>,
}

impl Interrupt {
    /// Read an interrupt as the engine reports it (`{"value", "id"[, "response_schema"]}`, the
    /// items of [`GraphOutput::interrupts`] and [`StateSnapshot::interrupts`]); `None` for any
    /// other shape.
    pub fn from_value(v: &Value) -> Option<Interrupt> {
        Some(Interrupt {
            value: v.get("value")?.clone(),
            id: v.get("id")?.as_str()?.to_string(),
            response_schema: v.get("response_schema").filter(|s| !s.is_null()).cloned(),
        })
    }
}

fn typed(interrupts: &[crate::checkpoint::V]) -> Vec<Interrupt> {
    interrupts
        .iter()
        .filter_map(|i| Interrupt::from_value(i))
        .collect()
}

impl GraphOutput {
    /// [`GraphOutput::interrupts`] as [`Interrupt`]s (upstream `GraphOutput.interrupts`).
    pub fn typed_interrupts(&self) -> Vec<Interrupt> {
        typed(&self.interrupts)
    }
}

impl StateSnapshot {
    /// [`StateSnapshot::interrupts`] as [`Interrupt`]s (upstream `StateSnapshot.interrupts`).
    pub fn typed_interrupts(&self) -> Vec<Interrupt> {
        typed(&self.interrupts)
    }
}
