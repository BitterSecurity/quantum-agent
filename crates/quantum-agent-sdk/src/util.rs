//! Helpers shared by the resource clients.

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::errors::{Error, Result};
use crate::http::{Headers, Params};


/// Per-request `headers=` and `params=` (every upstream method takes both).
#[derive(Clone, Debug, Default)]
pub struct RequestOptions {
    pub headers: Option<Headers>,
    pub params: Option<Params>,
}

/// Python truthiness of a JSON value (`if metadata:`).
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A request body built key by key, in upstream's order.
#[derive(Default)]
pub(crate) struct Payload(pub(crate) Map<String, Value>);

impl Payload {
    pub(crate) fn new() -> Self {
        Payload(Map::new())
    }

    /// Always set (`payload[k] = v`).
    pub(crate) fn set(&mut self, k: &str, v: impl Serialize) -> &mut Self {
        self.0.insert(k.into(), serde_json::to_value(v).unwrap_or(Value::Null));
        self
    }

    /// Set when the value is truthy (`if v: payload[k] = v`).
    pub(crate) fn truthy<T: Serialize>(&mut self, k: &str, v: &Option<T>) -> &mut Self {
        if let Some(v) = v {
            let v = serde_json::to_value(v).unwrap_or(Value::Null);
            if truthy(&v) {
                self.0.insert(k.into(), v);
            }
        }
        self
    }

    /// Set when given (`if v is not None: payload[k] = v`).
    pub(crate) fn some<T: Serialize>(&mut self, k: &str, v: &Option<T>) -> &mut Self {
        if let Some(v) = v {
            let v = serde_json::to_value(v).unwrap_or(Value::Null);
            if !v.is_null() {
                self.0.insert(k.into(), v);
            }
        }
        self
    }

    /// Drop `None`s (`{k: v for k, v in payload.items() if v is not None}`).
    pub(crate) fn drop_nulls(mut self) -> Self {
        self.0.retain(|_, v| !v.is_null());
        self
    }

    pub(crate) fn value(self) -> Value {
        Value::Object(self.0)
    }
}

/// Convert a decoded JSON response to the declared return type.
pub(crate) fn conv<T: DeserializeOwned>(v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| Error::Decode(e.to_string()))
}

pub(crate) fn str_list<S: AsRef<str>>(xs: &[S]) -> Vec<String> {
    xs.iter().map(|s| s.as_ref().to_string()).collect()
}

/// `param` helper: `(name, value)`.
pub(crate) fn p(k: &str, v: impl Serialize) -> (String, Value) {
    (k.to_string(), serde_json::to_value(v).unwrap_or(Value::Null))
}
