//! `ValidationNode` (`langgraph/prebuilt/tool_validator.py`): validate the tool calls of the last
//! AI message against argument schemas without running anything. Each call gets a `ToolMessage`:
//! the validated arguments as compact JSON (`model_dump_json`), or the validation error with
//! `additional_kwargs={"is_error": True}`.

use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Value, json};

use super::messages::{self, ToolCall};
use super::schema::{self, FieldError};
use quantum_agent::checkpoint::value::CVal;
use quantum_agent::errors::{Fail, fail, key_error};
use quantum_agent::graph::{NodeFn, NodeInput, NodeOut, node_fn};
use quantum_agent::runtime::NodeCtx;

/// `format_error(errors, call, schema) -> content`.
pub type FormatError = Arc<dyn Fn(&[FieldError], &ToolCall, &Value) -> String + Send + Sync>;

/// `_default_format_error`: `repr(ValidationError)` and a request to fix it.
pub fn default_format_error(errors: &[FieldError], _call: &ToolCall, schema: &Value) -> String {
    format!("{}\n\nRespond after fixing all validation errors.", schema::format_validation_error(schema::title(schema), errors))
}

/// `ValidationNode(schemas, format_error=…)`: `schemas` maps a tool name to its object schema
/// (the schema's `title` names it in error messages).
#[derive(Clone)]
pub struct ValidationNode {
    schemas: IndexMap<String, Value>,
    format_error: FormatError,
}

impl ValidationNode {
    pub fn new(schemas: impl IntoIterator<Item = (String, Value)>) -> Self {
        ValidationNode { schemas: schemas.into_iter().collect(), format_error: Arc::new(default_format_error) }
    }

    pub fn with_format_error(mut self, f: FormatError) -> Self {
        self.format_error = f;
        self
    }

    /// Node options for this node (its class path in drawings).
    pub fn node_opts(&self) -> quantum_agent::graph::NodeOpts {
        quantum_agent::graph::NodeOpts { lc_id: Some(["langgraph", "prebuilt", "tool_validator", "ValidationNode"].map(String::from).to_vec()), ..Default::default() }
    }

    /// `graph.add_node(name, validation_node)`.
    pub fn add_to(self, g: &mut quantum_agent::graph::StateGraph, name: &str) -> Result<(), quantum_agent::errors::Fail> {
        let opts = self.node_opts();
        g.add_node_with(name, self.node(), opts)?;
        Ok(())
    }

    /// The node function (reads `messages`, writes `messages`).
    pub fn node(self) -> NodeFn {
        let me = Arc::new(self);
        node_fn(move |input: NodeInput, _ctx: NodeCtx| {
            let me = me.clone();
            async move { me.run(&input) }
        })
    }

    fn run(&self, input: &NodeInput) -> Result<NodeOut, Fail> {
        let msgs = match input {
            NodeInput::State(_) => input.get("messages").map(|m| messages::as_list(&m.value())).unwrap_or_default(),
            NodeInput::Arg(a) => match &**a {
                Value::Array(xs) => xs.clone(),
                other => other.get("messages").map(messages::as_list).unwrap_or_default(),
            },
        };
        let Some(last) = msgs.last() else {
            return Err(fail("ValueError", "No message found in input"));
        };
        if !messages::is_ai(last) {
            return Err(fail("ValueError", "Last message is not an AIMessage"));
        }
        let mut out = Vec::new();
        for call in messages::tool_calls(last) {
            let schema = self.schemas.get(&call.name).ok_or_else(|| key_error(&call.name))?;
            let mut m = match schema::validate(schema, &call.args) {
                Ok(v) => messages::tool(serde_json::to_string(&Value::Object(v)).unwrap_or_default(), call.id_str(), Some(&call.name)),
                Err(errs) => {
                    let mut m = messages::tool((self.format_error)(&errs, &call, schema), call.id_str(), Some(&call.name));
                    m["additional_kwargs"] = json!({"is_error": true});
                    m
                }
            };
            if let Some(o) = m.as_object_mut() {
                o.shift_remove("status");
            }
            out.push(Arc::new(m));
        }
        Ok(NodeOut::Update(vec![("messages".into(), CVal::Seq(Arc::new(out)))]))
    }
}
