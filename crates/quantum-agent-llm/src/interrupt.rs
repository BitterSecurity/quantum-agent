//! Human-in-the-loop interrupt payloads (`langgraph/prebuilt/interrupt.py`): what an agent passes
//! to `interrupt()` and what a human answers. They serialize to upstream's TypedDict shapes.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Which answers the human may give.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanInterruptConfig {
    pub allow_ignore: bool,
    pub allow_respond: bool,
    pub allow_edit: bool,
    pub allow_accept: bool,
}

/// An action awaiting review: its name and arguments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionRequest {
    pub action: String,
    pub args: Map<String, Value>,
}

/// `HumanInterrupt`: the value passed to `interrupt`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanInterrupt {
    pub action_request: ActionRequest,
    pub config: HumanInterruptConfig,
    pub description: Option<String>,
}

/// `HumanResponse`: the resume value (`type` = accept | ignore | response | edit; `args` = none,
/// a text, or an edited `ActionRequest`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanResponse {
    #[serde(rename = "type")]
    pub kind: HumanResponseKind,
    pub args: HumanResponseArgs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HumanResponseKind {
    Accept,
    Ignore,
    Response,
    Edit,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HumanResponseArgs {
    None,
    Text(String),
    Edit(ActionRequest),
}

impl HumanInterrupt {
    /// The JSON value to pass to `NodeCtx::interrupt` (upstream passes `[request]`).
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

impl HumanResponse {
    /// Read a resume value.
    pub fn from_value(v: &Value) -> Option<Self> {
        serde_json::from_value(v.clone()).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn shapes() {
        let r = HumanInterrupt {
            action_request: ActionRequest { action: "run".into(), args: json!({"cmd": "ls"}).as_object().cloned().unwrap() },
            config: HumanInterruptConfig { allow_ignore: true, allow_respond: true, allow_edit: false, allow_accept: true },
            description: None,
        };
        assert_eq!(r.to_value()["action_request"]["action"], "run");
        let a = HumanResponse::from_value(&json!({"type": "response", "args": "no"})).unwrap();
        assert_eq!(a.args, HumanResponseArgs::Text("no".into()));
        let e = HumanResponse::from_value(&json!({"type": "edit", "args": {"action": "run", "args": {}}})).unwrap();
        assert!(matches!(e.args, HumanResponseArgs::Edit(_)));
        let n = HumanResponse::from_value(&json!({"type": "accept", "args": null})).unwrap();
        assert_eq!(n.args, HumanResponseArgs::None);
    }
}
