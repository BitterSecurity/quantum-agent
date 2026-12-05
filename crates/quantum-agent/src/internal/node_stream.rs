//! Public stream hooks for nodes that relay another graph's run (e.g. `RemoteGraph`), the
//! counterpart of upstream's `config["configurable"][CONFIG_KEY_STREAM]`: what the parent run
//! streams, and a way to put a part on its stream under any namespace.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::base::*;
use crate::graph::NodeCtx;
use crate::pregel::Event;
use crate::stream::{CheckpointEvent, MessageEvent, RAW_PAYLOAD_KEY, RELAYED_MODE_KEY, StreamMode};

impl NodeCtx {
    /// The run's stream modes when it streams subgraphs (`subgraphs=True`), else `None`
    /// (upstream sets `CONFIG_KEY_STREAM` only then).
    pub fn subgraph_stream_modes(&self) -> Option<Vec<StreamMode>> {
        self.env.as_ref()?.out.as_ref().filter(|o| o.cfg.subgraphs).map(|o| o.cfg.modes())
    }

    /// Put one part, in upstream's v1 payload form, on the run's stream under the absolute
    /// namespace `ns` (`stream((ns, mode, data))`): `values`, `updates` (including
    /// `{"__interrupt__": [...]}`), `custom`, `messages` (`[message, metadata]`), `checkpoints`,
    /// `tasks` and `debug` (each relayed verbatim in the mode it came in, see
    /// [`RAW_PAYLOAD_KEY`] / [`RELAYED_MODE_KEY`]).
    /// Returns false when the run does not stream subgraphs, the mode is not streamed, or the
    /// payload has an unexpected shape.
    pub fn forward_stream_part(&self, ns: Vec<String>, mode: &str, data: Value) -> bool {
        let Some(out) = self.env.as_ref().and_then(|e| e.out.as_ref()).filter(|o| o.cfg.subgraphs) else {
            return false;
        };
        let Some(m) = StreamMode::parse(mode).filter(|m| out.cfg.has(*m)) else {
            return false;
        };
        let entries = |o: serde_json::Map<String, Value>| -> Vec<(String, CVal)> { o.into_iter().map(|(k, v)| (k, CVal::json(v))).collect() };
        let ints = |v: Value| -> Vec<V> {
            match v {
                Value::Array(a) => a.into_iter().map(Arc::new).collect(),
                other => vec![Arc::new(other)],
            }
        };
        let events: Vec<Event> = match (m, data) {
            (StreamMode::Values, Value::Object(mut o)) => {
                let interrupts = o.shift_remove(INTERRUPT).map(ints);
                vec![Event::Values { state: entries(o), interrupts }]
            }
            (StreamMode::Updates, Value::Object(mut o)) => {
                if let Some(i) = o.shift_remove(INTERRUPT) {
                    vec![Event::Interrupt(ints(i))]
                } else {
                    let cached = o.shift_remove("__metadata__").and_then(|m| m.get("cached").and_then(Value::as_bool)).unwrap_or(false);
                    let mut evs = Vec::new();
                    for (node, w) in o {
                        let writes = match w {
                            Value::Null => None,
                            Value::Object(w) => Some(entries(w)),
                            Value::Array(items) => Some(
                                items
                                    .into_iter()
                                    .flat_map(|x| match x {
                                        Value::Object(o) => entries(o),
                                        _ => Vec::new(),
                                    })
                                    .collect(),
                            ),
                            _ => return false,
                        };
                        evs.push(Event::Updates { node, writes, cached });
                    }
                    evs
                }
            }
            (StreamMode::Custom, v) => vec![Event::Custom(Arc::new(v))],
            (StreamMode::Tools, v) => vec![Event::Tools(Box::new(v))],
            (m @ (StreamMode::Checkpoints | StreamMode::Tasks | StreamMode::Debug), Value::Object(p)) => vec![relayed(m.as_str(), p)],
            (StreamMode::Messages, Value::Array(mut a)) if a.len() == 2 => {
                let metadata = a.pop().unwrap_or(Value::Null);
                let message = a.pop().unwrap_or(Value::Null);
                vec![Event::Messages(Box::new(MessageEvent { message, metadata }))]
            }
            _ => return false,
        };
        let ns = Some(Arc::new(ns));
        for e in events {
            out.send(&ns, e);
        }
        true
    }
}

/// A `checkpoints` / `tasks` / `debug` item of another graph, carried verbatim in a checkpoint
/// event that emits it only in its own mode.
fn relayed(mode: &str, p: serde_json::Map<String, Value>) -> Event {
    Event::Checkpoint(Box::new(CheckpointEvent {
        step: p.get("step").and_then(Value::as_i64).unwrap_or(0),
        thread_id: String::new(),
        checkpoint_ns: String::new(),
        checkpoint_id: String::new(),
        parent_checkpoint_id: None,
        values: Vec::new(),
        metadata: json!({ RAW_PAYLOAD_KEY: Value::Object(p), RELAYED_MODE_KEY: mode }),
        next: Vec::new(),
        tasks: Vec::new(),
    }))
}
