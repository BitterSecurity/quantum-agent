//! Tools (`BaseTool`): a name, a description, JSON-schema arguments, and an async function that
//! may also read injected graph state, the store, and the runtime (`InjectedState`,
//! `InjectedStore`, `ToolRuntime`).

use std::future::Future;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::chat_model::ToolSpec;
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::Fail;
use quantum_agent::runtime::NodeCtx;
use quantum_agent::types::Command;

/// What a tool returns.
#[derive(Clone, Debug)]
pub enum ToolOutput {
    /// A result; strings become the `ToolMessage` content as is, other values `json.dumps(…)`.
    Content(Value),
    /// A ready `ToolMessage` dict.
    Message(Value),
    /// A `Command` (state update / goto / `parent` for the enclosing graph). Unless it targets
    /// the parent, its update must hold a `ToolMessage` for this call.
    Command(Command),
    /// Several `Command`s / `ToolMessage`s, exactly one of them answering this call.
    Many(Vec<ToolOutput>),
}

impl From<Value> for ToolOutput {
    fn from(v: Value) -> Self {
        ToolOutput::Content(v)
    }
}

impl From<String> for ToolOutput {
    fn from(s: String) -> Self {
        ToolOutput::Content(Value::String(s))
    }
}

impl From<&str> for ToolOutput {
    fn from(s: &str) -> Self {
        ToolOutput::Content(Value::String(s.to_string()))
    }
}

impl From<Command> for ToolOutput {
    fn from(c: Command) -> Self {
        ToolOutput::Command(c)
    }
}

/// `ToolRuntime`: what a running tool can reach besides its arguments.
#[derive(Clone)]
pub struct ToolRuntime {
    pub tool_call_id: String,
    /// The graph state the tool node received (or the state sent with the call).
    pub state: Value,
    /// The node context: `context()`, `write()` (custom stream), `interrupt()`, `store()`.
    pub ctx: NodeCtx,
}

impl ToolRuntime {
    /// `runtime.emit_output_delta(delta)`: a partial output chunk on the `tools` stream (a
    /// no-op unless the run streams `tools`).
    pub fn emit_output_delta(&self, delta: Value) {
        if self.ctx.tools_enabled() {
            self.ctx.emit_tool_event(serde_json::json!({"event": "tool-output-delta", "tool_call_id": self.tool_call_id, "delta": delta}));
        }
    }

    /// `runtime.store`.
    pub fn store(&self) -> Option<quantum_agent::store::base::Store> {
        self.ctx.store()
    }
}

/// Arguments the tool node fills in, hidden from the model (`_InjectedArgs`).
#[derive(Clone, Debug, Default)]
pub struct Injected {
    /// `(argument, state field)`: `None` injects the whole state (`InjectedState`).
    pub state: Vec<(String, Option<String>)>,
    /// State arguments that may be missing from the state (optional annotations).
    pub optional_state: Vec<String>,
    /// The argument that receives the store (`InjectedStore`); the store itself is
    /// [`ToolRuntime::store`], the argument only marks the requirement.
    pub store: Option<String>,
    /// The argument that receives the runtime (`ToolRuntime`); see `store`.
    pub runtime: Option<String>,
}

impl Injected {
    /// Every injected argument name.
    pub fn keys(&self) -> Vec<&str> {
        self.state.iter().map(|(a, _)| a.as_str()).chain(self.store.as_deref()).chain(self.runtime.as_deref()).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.state.is_empty() && self.store.is_none() && self.runtime.is_none()
    }
}

/// A tool (`BaseTool`).
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str {
        ""
    }
    /// JSON schema of the model-provided arguments (an object schema).
    fn args_schema(&self) -> &Value;
    /// Arguments injected by the tool node.
    fn injected(&self) -> &Injected;
    /// End the agent loop after this tool runs (`return_direct`).
    fn return_direct(&self) -> bool {
        false
    }
    /// Run with validated arguments (plus injected state arguments).
    fn invoke(&self, args: Map<String, Value>, rt: ToolRuntime) -> BoxFut<Result<ToolOutput, Fail>>;

    /// The tool as bound to a model.
    fn spec(&self) -> ToolSpec {
        ToolSpec { name: self.name().to_string(), description: self.description().to_string(), parameters: self.args_schema().clone() }
    }
}

pub type ToolRef = Arc<dyn Tool>;

type ToolFnBox = Arc<dyn Fn(Map<String, Value>, ToolRuntime) -> BoxFut<Result<ToolOutput, Fail>> + Send + Sync>;

/// A tool from an async closure (`@tool` on a function).
#[derive(Clone)]
pub struct FnTool {
    name: String,
    description: String,
    schema: Value,
    injected: Injected,
    return_direct: bool,
    f: ToolFnBox,
}

/// Make a tool from a name, a description, an argument schema and an async function.
pub fn tool_fn<F, Fut, O>(name: &str, description: &str, schema: Value, f: F) -> FnTool
where
    F: Fn(Map<String, Value>, ToolRuntime) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, Fail>> + Send + 'static,
    O: Into<ToolOutput>,
{
    let f = Arc::new(f);
    let mut schema = schema;
    if let Some(o) = schema.as_object_mut() {
        o.entry("title").or_insert_with(|| json!(name));
    }
    FnTool {
        name: name.to_string(),
        description: description.to_string(),
        schema,
        injected: Injected::default(),
        return_direct: false,
        f: Arc::new(move |a, rt| {
            let f = f.clone();
            Box::pin(async move { f(a, rt).await.map(Into::into) })
        }),
    }
}

impl FnTool {
    /// `arg: Annotated[…, InjectedState(field)]` (`None`: the whole state).
    pub fn inject_state(mut self, arg: &str, field: Option<&str>) -> Self {
        self.injected.state.push((arg.to_string(), field.map(String::from)));
        self
    }

    /// `arg: Annotated[BaseStore, InjectedStore()]`: the graph must have a store.
    pub fn inject_store(mut self, arg: &str) -> Self {
        self.injected.store = Some(arg.to_string());
        self
    }

    /// `arg: ToolRuntime`.
    pub fn inject_runtime(mut self, arg: &str) -> Self {
        self.injected.runtime = Some(arg.to_string());
        self
    }

    pub fn with_return_direct(mut self, on: bool) -> Self {
        self.return_direct = on;
        self
    }

    pub fn into_ref(self) -> ToolRef {
        Arc::new(self)
    }
}

impl Tool for FnTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn args_schema(&self) -> &Value {
        &self.schema
    }
    fn injected(&self) -> &Injected {
        &self.injected
    }
    fn return_direct(&self) -> bool {
        self.return_direct
    }
    fn invoke(&self, args: Map<String, Value>, rt: ToolRuntime) -> BoxFut<Result<ToolOutput, Fail>> {
        (self.f)(args, rt)
    }
}
