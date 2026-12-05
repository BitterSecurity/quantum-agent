//! Graph and run options (`langgraph/types.py`).

use std::sync::Arc;

use crate::graph::NodeInput;

/// Cache key from a node input (`CachePolicy.key_func`, default: the whole input).
pub type KeyFn = Arc<dyn Fn(&NodeInput) -> String + Send + Sync>;

/// `CachePolicy(key_func=…, ttl=…)`.
#[derive(Clone, Default)]
pub struct CachePolicy {
    pub key_func: Option<KeyFn>,
    /// Seconds a cached result stays valid; `None` keeps it until cleared.
    pub ttl: Option<u64>,
}

impl CachePolicy {
    pub(crate) fn key(&self, input: &NodeInput) -> String {
        let raw = match &self.key_func {
            Some(f) => f(input),
            None => match input {
                NodeInput::State(s) => {
                    let m: serde_json::Map<String, serde_json::Value> =
                        s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect();
                    serde_json::Value::Object(m).to_string()
                }
                NodeInput::Arg(a) => a.to_string(),
            },
        };
        format!("{:032x}", xxhash_rust::xxh3::xxh3_128(raw.as_bytes()))
    }
}
