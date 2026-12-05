//! `ToolNode` and `tools_condition` (`langgraph/prebuilt/tool_node.py`).
//!
//! The node runs the tool calls of the last AI message in `messages_key` (or the single call of
//! a `ToolCallWithContext` sent with `Send`) concurrently and returns one `ToolMessage` per call,
//! or the tools' `Command`s.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use indexmap::IndexMap;
use serde_json::{Map, Value, json};

use super::messages::{self, ToolCall};
use super::schema::{self, FieldError};
use super::tool::{ToolOutput, ToolRef, ToolRuntime};
use quantum_agent::checkpoint::value::{BoxFut, CVal};
use quantum_agent::constants::{END, ROOT};
use quantum_agent::errors::{Fail, fail, key_error};
use quantum_agent::graph::message::REMOVE_ALL_MESSAGES;
use quantum_agent::graph::{NodeFn, NodeInput, NodeOut, PathFn, StateView, node_fn, path_fn};
use quantum_agent::pregel::is_tool_call_list;
use quantum_agent::pycompat::{py_isinstance, py_json_dumps, py_repr};
use quantum_agent::runtime::NodeCtx;
use quantum_agent::types::{Command, Goto};

/// `ToolCallWithContext["__type"]`.
pub const TOOL_CALL_WITH_CONTEXT: &str = "tool_call_with_context";

/// `ToolCallWithContext`: one tool call plus the state it was made in (a `Send` argument).
pub fn tool_call_with_context(call: &ToolCall, state: Value) -> Value {
    json!({"__type": TOOL_CALL_WITH_CONTEXT, "tool_call": call.to_json(), "state": state})
}

/// Content types a tool may return as a list of blocks (`TOOL_MESSAGE_BLOCK_TYPES`).
const BLOCK_TYPES: [&str; 8] = ["text", "image_url", "image", "json", "search_result", "custom_tool_call_output", "document", "file"];

/// `msg_content_output`: strings and content-block lists as is, anything else `json.dumps`.
pub fn msg_content_output(v: &Value) -> Value {
    let blocks = |a: &Vec<Value>| a.iter().all(|x| x.get("type").and_then(Value::as_str).is_some_and(|t| BLOCK_TYPES.contains(&t)));
    match v {
        Value::String(_) => v.clone(),
        Value::Array(a) if blocks(a) => v.clone(),
        other => Value::String(py_json_dumps(other)),
    }
}

/// A custom error handler: `Some(content)` handles the error, `None` raises it.
pub type ErrorHandlerFn = Arc<dyn Fn(&Fail) -> Option<String> + Send + Sync>;

/// Arguments for a tool call: the model's (injected keys removed) and the injected ones.
type SplitArgs = (Map<String, Value>, Map<String, Value>);

/// `handle_tool_errors`.
#[derive(Clone, Default)]
pub enum HandleToolErrors {
    /// Upstream's default: invalid arguments (`ToolInvocationError`) become an error message,
    /// other errors are raised.
    #[default]
    Default,
    /// `True`: every error becomes `"Error: {repr(e)}\n Please fix your mistakes."`;
    /// `False`: every error is raised.
    All(bool),
    /// A fixed message for every error.
    Message(String),
    /// Only these exception kinds (and subclasses) are handled, with the default template.
    Kinds(Vec<String>),
    /// A handler: `Some(content)` handles the error, `None` raises it.
    Fn(ErrorHandlerFn),
}

/// `ToolInvocationError`'s kind.
pub const TOOL_INVOCATION_ERROR: &str = "ToolInvocationError";

impl HandleToolErrors {
    /// The error message content, or `None` to raise (`_handle_tool_error` + type checks).
    fn content(&self, e: &Fail) -> Option<String> {
        let template = || format!("Error: {}\n Please fix your mistakes.", e.repr());
        match self {
            HandleToolErrors::Default => match e {
                Fail::Py(k, m) if *k == TOOL_INVOCATION_ERROR => Some(m.clone()),
                _ => None,
            },
            HandleToolErrors::All(true) => Some(template()),
            HandleToolErrors::All(false) => None,
            HandleToolErrors::Message(m) => Some(m.clone()),
            HandleToolErrors::Kinds(ks) => ks.iter().any(|k| py_isinstance(e.kind(), k)).then(template),
            HandleToolErrors::Fn(f) => f(e),
        }
    }
}

/// How the node was called (`input_type`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InputType {
    /// A list of messages (the state of a graph whose state is the list, or a `Send` arg):
    /// outputs are lists too.
    List,
    /// Graph state with a messages key.
    Dict,
    /// A `ToolCallWithContext` (or tool calls) sent with `Send`.
    ToolCalls,
}

/// `ToolNode(tools, handle_tool_errors=…, messages_key=…)`.
#[derive(Clone)]
pub struct ToolNode {
    tools: IndexMap<String, ToolRef>,
    handle: HandleToolErrors,
    messages_key: String,
    wrap: Option<ToolCallWrapper>,
}

/// `ToolCallRequest`: what a tool-call interceptor receives — the call, the registered tool
/// (`None` for an unknown tool: the interceptor may answer it itself), the state, the runtime.
#[derive(Clone)]
pub struct ToolCallRequest {
    pub tool_call: ToolCall,
    pub tool: Option<ToolRef>,
    pub state: Value,
    pub runtime: ToolRuntime,
}

impl ToolCallRequest {
    /// `request.override(tool_call=…, state=…)`: a new request with these replaced. A new state
    /// also replaces `runtime.state`, so the tool gets it through both `InjectedState` and
    /// `ToolRuntime` (langgraph-prebuilt 1.1.3).
    pub fn with_overrides(&self, tool_call: Option<ToolCall>, state: Option<Value>) -> Self {
        let mut r = self.clone();
        if let Some(c) = tool_call {
            r.tool_call = c;
        }
        if let Some(s) = state {
            r.runtime.state = s.clone();
            r.state = s;
        }
        r
    }
}

/// `execute(request)` handed to an interceptor: runs the tool (may be called several times).
pub type ToolExecute = Arc<dyn Fn(ToolCallRequest) -> BoxFut<Result<ToolOutput, Fail>> + Send + Sync>;

/// `wrap_tool_call` / `awrap_tool_call`: `(request, execute) -> ToolMessage | Command`.
pub type ToolCallWrapper = Arc<dyn Fn(ToolCallRequest, ToolExecute) -> BoxFut<Result<ToolOutput, Fail>> + Send + Sync>;

impl ToolNode {
    pub fn new(tools: impl IntoIterator<Item = ToolRef>) -> Self {
        ToolNode { tools: tools.into_iter().map(|t| (t.name().to_string(), t)).collect(), handle: HandleToolErrors::Default, messages_key: "messages".into(), wrap: None }
    }

    pub fn with_handle_tool_errors(mut self, h: HandleToolErrors) -> Self {
        self.handle = h;
        self
    }

    /// `wrap_tool_call=` (also `awrap_tool_call=`: Rust runs one async interceptor for both).
    pub fn with_wrap_tool_call(mut self, w: ToolCallWrapper) -> Self {
        self.wrap = Some(w);
        self
    }

    /// `await tool_node.ainvoke(input)` inside a node: run the tool calls of `input` (a state
    /// dict, a message list, a `ToolCallWithContext`, or tool calls) with this task's context.
    pub async fn ainvoke(&self, input: NodeInput, ctx: NodeCtx) -> Result<NodeOut, Fail> {
        self.run(input, ctx).await
    }

    pub fn with_messages_key(mut self, key: &str) -> Self {
        self.messages_key = key.to_string();
        self
    }

    pub fn tools_by_name(&self) -> &IndexMap<String, ToolRef> {
        &self.tools
    }

    pub fn messages_key(&self) -> &str {
        &self.messages_key
    }

    /// Node options for this node: its tool names (drawn as `__tools`).
    pub fn node_opts(&self) -> quantum_agent::graph::NodeOpts {
        quantum_agent::graph::NodeOpts {
            tools: Some(self.tools.keys().cloned().collect()),
            lc_id: Some(["langgraph", "prebuilt", "tool_node", "ToolNode"].map(String::from).to_vec()),
            ..Default::default()
        }
    }

    /// `graph.add_node(name, tool_node)`: the node with its options.
    pub fn add_to(self, g: &mut quantum_agent::graph::StateGraph, name: &str) -> Result<(), Fail> {
        let opts = self.node_opts();
        g.add_node_with(name, self.node(), opts)?;
        Ok(())
    }

    /// The node function.
    pub fn node(self) -> NodeFn {
        let me = Arc::new(self);
        node_fn(move |input: NodeInput, ctx: NodeCtx| {
            let me = me.clone();
            async move { me.run(input, ctx).await }
        })
    }

    /// `_parse_input` + `_extract_state`: the calls, the input type, and the state tools see.
    fn parse_input(&self, input: &NodeInput, ctx: &NodeCtx) -> Result<(Vec<ToolCall>, InputType, Value), Fail> {
        match input {
            NodeInput::Arg(a) => {
                if a.get("__type").and_then(Value::as_str) == Some(TOOL_CALL_WITH_CONTEXT) {
                    let call = ToolCall::from_json(&a["tool_call"]).ok_or_else(|| key_error("tool_call"))?;
                    return Ok((vec![call], InputType::ToolCalls, a.get("state").cloned().unwrap_or(Value::Null)));
                }
                if let Value::Array(xs) = &**a {
                    if is_tool_call_list(a) {
                        // a list of tool calls (a Send payload): the state this node would get
                        // from an edge (`CONFIG_KEY_READ_STATE`), else the state channels
                        // (`CONFIG_KEY_READ`), or `{}` without either
                        let calls = xs.iter().filter_map(ToolCall::from_json).collect();
                        let state = ctx.read_state().or_else(|| ctx.read_channels()).unwrap_or_else(|| json!({}));
                        return Ok((calls, InputType::ToolCalls, state));
                    }
                    return self.calls_from_list(a);
                }
                let state = (**a).clone();
                self.calls_from_state(&state)
            }
            NodeInput::State(s) => {
                // a graph whose state is the message list itself
                if let [(k, v)] = s.as_slice()
                    && k == ROOT
                {
                    return self.calls_from_list(&v.to_value());
                }
                let state = Value::Object(s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect());
                self.calls_from_state(&state)
            }
        }
    }

    fn calls_from_list(&self, list: &Value) -> Result<(Vec<ToolCall>, InputType, Value), Fail> {
        let msgs = messages::as_list(list);
        let last = messages::last_ai(&msgs).ok_or_else(|| fail("ValueError", "No AIMessage found in input"))?;
        Ok((messages::tool_calls(last), InputType::List, list.clone()))
    }

    fn calls_from_state(&self, state: &Value) -> Result<(Vec<ToolCall>, InputType, Value), Fail> {
        let msgs = state.get(&self.messages_key).map(messages::as_list).unwrap_or_default();
        if msgs.is_empty() {
            return Err(fail("ValueError", "No message found in input"));
        }
        let last = messages::last_ai(&msgs).ok_or_else(|| fail("ValueError", "No AIMessage found in input"))?;
        Ok((messages::tool_calls(last), InputType::Dict, state.clone()))
    }

    async fn run(&self, input: NodeInput, ctx: NodeCtx) -> Result<NodeOut, Fail> {
        let (calls, input_type, state) = self.parse_input(&input, &ctx)?;
        let futs: Vec<BoxFut<Result<ToolOutput, Fail>>> = calls
            .iter()
            .map(|c| {
                let rt = ToolRuntime { tool_call_id: c.id_str().to_string(), state: state.clone(), ctx: ctx.clone() };
                let (me, c) = (self.clone(), c.clone());
                Box::pin(async move { me.run_one(&c, input_type, rt).await }) as BoxFut<_>
            })
            .collect();
        let mut outputs = Vec::with_capacity(futs.len());
        for r in join_all(futs).await {
            outputs.push(r?);
        }
        Ok(self.combine(outputs, input_type))
    }

    /// `_combine_tool_outputs` (a list input gets list outputs: the root value).
    fn combine(&self, outputs: Vec<ToolOutput>, input_type: InputType) -> NodeOut {
        let mut flat = Vec::new();
        for o in outputs {
            match o {
                ToolOutput::Many(xs) => flat.extend(xs),
                other => flat.push(other),
            }
        }
        let key = if input_type == InputType::List { ROOT.to_string() } else { self.messages_key.clone() };
        let msg_update = |m: Vec<Value>| vec![(key.clone(), CVal::Seq(Arc::new(m.into_iter().map(Arc::new).collect())))];
        if !flat.iter().any(|o| matches!(o, ToolOutput::Command(_))) {
            let msgs = flat.into_iter().filter_map(|o| if let ToolOutput::Message(m) = o { Some(m) } else { None }).collect();
            return NodeOut::Update(msg_update(msgs));
        }
        let mut out = Vec::new();
        let mut parent: Option<Command> = None;
        for o in flat {
            match o {
                // upstream merges a parent command whose goto is a `list` of `Send`s (an empty
                // list too)
                ToolOutput::Command(c) if c.parent && c.goto_is_list() && c.goto.iter().all(|g| matches!(g, Goto::Send { .. } | Goto::SendTimeout { .. })) => match &mut parent {
                    Some(p) => p.goto.extend(c.goto),
                    None => parent = Some(Command { goto: c.goto, parent: true, goto_form: quantum_agent::types::GotoForm::List, ..Default::default() }),
                },
                ToolOutput::Command(c) => out.push(NodeOut::Command(c)),
                ToolOutput::Message(m) => out.push(NodeOut::Update(msg_update(vec![m]))),
                _ => {}
            }
        }
        if let Some(p) = parent {
            out.push(NodeOut::Command(p));
        }
        NodeOut::Many(out)
    }

    /// `_validate_tool_call`: an error message for an unknown tool.
    fn invalid_tool(&self, call: &ToolCall) -> Value {
        let names: Vec<&str> = self.tools.keys().map(String::as_str).collect();
        let content = format!("Error: {} is not a valid tool, try one of [{}].", call.name, names.join(", "));
        error_message(content, call)
    }

    /// `_inject_tool_args`: the model's arguments without injected keys, plus the injected state.
    fn inject(&self, call: &ToolCall, tool: &ToolRef, state: &Value, ctx: &NodeCtx) -> Result<SplitArgs, Fail> {
        let inj = tool.injected();
        let keys = inj.keys();
        let args: Map<String, Value> = call.args.as_object().map(|o| o.iter().filter(|(k, _)| !keys.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
        let mut injected = Map::new();
        // a list state becomes `{messages_key: list}` when the tool reads only that key
        let wrapped;
        let state = if let Value::Array(_) = state
            && !inj.state.is_empty()
        {
            let fields: Vec<Option<&String>> = inj.state.iter().map(|(_, f)| f.as_ref()).collect();
            if (fields.len() == 1 && fields[0] == Some(&self.messages_key)) || fields[0].is_none() {
                wrapped = json!({ self.messages_key.clone(): state.clone() });
                &wrapped
            } else {
                let mut msg = format!("Invalid input to ToolNode. Tool {} requires graph state dict as input.", call.name);
                let named: Vec<&str> = fields.iter().flatten().map(|s| s.as_str()).collect();
                if !named.is_empty() {
                    msg.push_str(&format!(" State should contain fields {}.", named.join(", ")));
                }
                return Err(fail("ValueError", msg));
            }
        } else {
            state
        };
        for (arg, field) in &inj.state {
            match field {
                None => {
                    injected.insert(arg.clone(), state.clone());
                }
                Some(f) => match state.get(f) {
                    Some(v) => {
                        injected.insert(arg.clone(), v.clone());
                    }
                    None if inj.optional_state.contains(arg) => {}
                    None => return Err(key_error(f)),
                },
            }
        }
        if inj.store.is_some() && ctx.store().is_none() {
            return Err(fail("ValueError", "Cannot inject store into tools with InjectedStore annotations - please compile your graph with a store."));
        }
        Ok((args, injected))
    }

    /// `_run_one` / `_execute_tool_async`: one call to a `ToolMessage` or `Command`s.
    async fn run_one(&self, call: &ToolCall, input_type: InputType, rt: ToolRuntime) -> Result<ToolOutput, Fail> {
        let req = ToolCallRequest { tool_call: call.clone(), tool: self.tools.get(&call.name).cloned(), state: rt.state.clone(), runtime: rt };
        let Some(wrap) = self.wrap.clone() else {
            return self.execute(req, input_type).await;
        };
        let me = Arc::new(self.clone());
        let execute: ToolExecute = Arc::new(move |r: ToolCallRequest| {
            let me = me.clone();
            Box::pin(async move { me.execute(r, input_type).await })
        });
        let call = req.tool_call.clone();
        match wrap(req, execute).await {
            Ok(o) => Ok(o),
            Err(e @ (Fail::Interrupt(_) | Fail::Parent(_))) => Err(e),
            // the interceptor raised: handled as a tool error
            Err(e) => match self.handle.content(&e) {
                Some(content) => Ok(ToolOutput::Message(error_message(content, &call))),
                None => Err(e),
            },
        }
    }

    /// `_execute_tool_async`: validate, inject, run, normalize one request.
    async fn execute(&self, req: ToolCallRequest, input_type: InputType) -> Result<ToolOutput, Fail> {
        let call = &req.tool_call;
        let Some(tool) = req.tool.clone() else {
            return Ok(ToolOutput::Message(self.invalid_tool(call)));
        };
        let rt = req.runtime.clone();
        let (args, injected) = self.inject(call, &tool, &rt.state, &rt.ctx)?;
        // `tools` stream mode (`StreamToolCallHandler`): the tool run's start, end and error
        let ctx = rt.ctx.clone();
        let tools_on = ctx.tools_enabled();
        let tcid = call.id.clone().unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        if tools_on {
            ctx.emit_tool_event(json!({"event": "tool-started", "tool_call_id": tcid, "tool_name": tool.name(), "input": Value::Object(args.clone())}));
        }
        let tool_error = |msg: String| {
            if tools_on {
                ctx.emit_tool_event(json!({"event": "tool-error", "tool_call_id": tcid, "message": msg}));
            }
        };
        let res: Result<ToolOutput, Fail> = async {
            let mut valid = match schema::validate(tool.args_schema(), &Value::Object(args.clone())) {
                Ok(v) => v,
                Err(errs) => {
                    tool_error(schema::format_validation_error(tool.name(), &errs));
                    return Err(invocation_error(&call.name, &errs, &call.args));
                }
            };
            valid.extend(injected);
            let rt = ToolRuntime { tool_call_id: rt.tool_call_id.clone(), state: rt.state.clone(), ctx: rt.ctx.clone() };
            let out = match tool.invoke(valid, rt).await {
                Ok(o) => o,
                // an interrupted tool is paused, not failed: no event
                Err(e @ Fail::Interrupt(_)) => return Err(e),
                Err(e) => {
                    tool_error(quantum_agent::stream::fail_str(&e));
                    return Err(e);
                }
            };
            if tools_on {
                ctx.emit_tool_event(json!({"event": "tool-finished", "tool_call_id": tcid, "output": formatted_output(&out, &tcid, tool.name())}));
            }
            self.normalize(out, call, input_type)
        }
        .await;
        match res {
            Ok(o) => Ok(o),
            Err(e @ (Fail::Interrupt(_) | Fail::Parent(_))) => Err(e),
            Err(e) => match self.handle.content(&e) {
                Some(content) => Ok(ToolOutput::Message(error_message(content, call))),
                None => Err(e),
            },
        }
    }

    /// `_normalize_tool_response`.
    fn normalize(&self, out: ToolOutput, call: &ToolCall, input_type: InputType) -> Result<ToolOutput, Fail> {
        match out {
            ToolOutput::Content(v) => Ok(ToolOutput::Message(messages::tool(msg_content_output(&v), call.id_str(), Some(&call.name)))),
            ToolOutput::Message(mut m) => {
                if let Some(o) = m.as_object_mut() {
                    let c = msg_content_output(o.get("content").unwrap_or(&Value::Null));
                    o.insert("content".into(), c);
                }
                Ok(ToolOutput::Message(m))
            }
            ToolOutput::Command(c) => self.validate_command(c, call, input_type, true).map(ToolOutput::Command),
            ToolOutput::Many(items) => {
                let expected = call.id_str();
                let mut count = 0;
                for it in &items {
                    match it {
                        ToolOutput::Message(m) if m.get("tool_call_id").and_then(Value::as_str) == Some(expected) => count += 1,
                        ToolOutput::Command(c) => {
                            count += self.command_messages(c).iter().filter(|m| messages::is_tool(m) && m.get("tool_call_id").and_then(Value::as_str) == Some(expected)).count()
                        }
                        ToolOutput::Message(_) => {}
                        _ => return Err(fail("TypeError", format!("Tool {} returned a list with invalid element types: expected all Command or ToolMessage", call.name))),
                    }
                }
                if count != 1 {
                    return Err(fail(
                        "ValueError",
                        format!("Tool {} returned a list with {count} messages bound to tool_call_id {}; expected exactly one terminating ToolMessage.", call.name, py_repr(&json!(expected))),
                    ));
                }
                let mut out = Vec::new();
                for it in items {
                    out.push(match it {
                        ToolOutput::Command(c) => ToolOutput::Command(self.validate_command(c, call, input_type, false)?),
                        ToolOutput::Message(mut m) => {
                            if let Some(o) = m.as_object_mut() {
                                let c = msg_content_output(o.get("content").unwrap_or(&Value::Null));
                                o.insert("content".into(), c);
                            }
                            ToolOutput::Message(m)
                        }
                        other => other,
                    });
                }
                Ok(ToolOutput::Many(out))
            }
        }
    }

    fn command_messages(&self, c: &Command) -> Vec<Value> {
        let key = if is_list_update(c) { ROOT } else { self.messages_key.as_str() };
        c.update.iter().filter(|(k, _)| *k == key).flat_map(|(_, v)| messages::as_list(&v.to_value())).collect()
    }

    /// `_validate_tool_command`: name the call's `ToolMessage`, and require one unless the command
    /// goes to the parent graph.
    fn validate_command(&self, mut c: Command, call: &ToolCall, input_type: InputType, require: bool) -> Result<Command, Fail> {
        // `update=None` passes; `update={}` still needs its ToolMessage
        if c.update_is_none() {
            return Ok(c);
        }
        let list_update = is_list_update(&c);
        let update_repr = || {
            if list_update {
                py_repr(&c.update.first().map(|(_, v)| v.to_value()).unwrap_or(Value::Null))
            } else {
                py_repr(&Value::Object(c.update.iter().map(|(k, v)| (k.clone(), v.to_value())).collect()))
            }
        };
        if !list_update && input_type == InputType::List {
            return Err(fail(
                "ValueError",
                format!("Tools can provide a dict in Command.update only when using dict with '{}' key as ToolNode input, got: {} for tool '{}'", self.messages_key, update_repr(), call.name),
            ));
        }
        if list_update && input_type != InputType::List {
            return Err(fail(
                "ValueError",
                format!("Tools can provide a list of messages in Command.update only when using list of messages as ToolNode input, got: {} for tool '{}'", update_repr(), call.name),
            ));
        }
        let msgs = self.command_messages(&c);
        if msgs.len() == 1 && msgs[0]["type"] == "remove" && msgs[0]["id"] == REMOVE_ALL_MESSAGES {
            return Ok(c);
        }
        let mut matched = false;
        let renamed: Vec<Value> = msgs
            .into_iter()
            .map(|mut m| {
                if messages::is_tool(&m) && m.get("tool_call_id").and_then(Value::as_str) == Some(call.id_str()) {
                    matched = true;
                    if let Some(o) = m.as_object_mut() {
                        o.insert("name".into(), json!(call.name));
                    }
                }
                m
            })
            .collect();
        if require && !c.parent && !matched {
            return Err(fail(
                "ValueError",
                format!(
                    "Expected to have a matching ToolMessage in Command.update for tool '{}', got: {}. Every tool call (LLM requesting to call a tool) in the message history MUST have a corresponding ToolMessage. You can fix it by modifying the tool to return {}.",
                    call.name,
                    py_repr(&Value::Array(renamed.clone())),
                    if input_type == InputType::Dict {
                        "`Command(update={\"messages\": [ToolMessage(\"Success\", tool_call_id=tool_call_id), ...]}, ...)`"
                    } else {
                        "`Command(update=[ToolMessage(\"Success\", tool_call_id=tool_call_id), ...], ...)`"
                    }
                ),
            ));
        }
        let key = if list_update { ROOT } else { self.messages_key.as_str() };
        if let Some(slot) = c.update.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = CVal::Seq(Arc::new(renamed.into_iter().map(Arc::new).collect()));
        }
        Ok(c)
    }
}

/// `Command(update=[…])`: a list update (the root value of a list-state graph) is written to
/// [`ROOT`] alone.
fn is_list_update(c: &Command) -> bool {
    matches!(c.update.as_slice(), [(k, _)] if k == ROOT)
}

/// `_format_output`: what a tool run reports at its end (a `ToolMessage` for plain content).
fn formatted_output(out: &ToolOutput, tool_call_id: &str, name: &str) -> Value {
    match out {
        ToolOutput::Content(v) => messages::tool(msg_content_output(v), tool_call_id, Some(name)),
        ToolOutput::Message(m) => m.clone(),
        ToolOutput::Command(c) => command_output(c),
        ToolOutput::Many(xs) => Value::Array(xs.iter().map(|x| formatted_output(x, tool_call_id, name)).collect()),
    }
}

/// A `Command` as a tool's reported output: its fields as given (`graph`: `Command.PARENT` or
/// `None`; `update`: `None`, the dict or the list-state value; `goto`: one target or a sequence;
/// a tool's command never resumes).
fn command_output(c: &Command) -> Value {
    let update = if c.update_is_none() {
        Value::Null
    } else if is_list_update(c) {
        c.update[0].1.to_value()
    } else {
        Value::Object(c.update.iter().map(|(k, v)| (k.clone(), v.to_value())).collect::<Map<String, Value>>())
    };
    let target = |g: &Goto| match g {
        Goto::Node(n) => json!(n),
        Goto::End => json!(END),
        Goto::Send { node, arg } => json!({"send": node, "arg": arg}),
        Goto::SendTimeout { node, arg, timeout } => json!({"send": node, "arg": arg, "timeout": timeout.to_json()}),
        Goto::Label(v) => v.clone(),
    };
    let goto = match (c.goto_form, c.goto.as_slice()) {
        (quantum_agent::types::GotoForm::One, [g]) => target(g),
        _ => Value::Array(c.goto.iter().map(target).collect()),
    };
    json!({"command": {"graph": if c.parent { json!("__parent__") } else { Value::Null }, "update": update, "goto": goto, "resume": null}})
}

/// An error `ToolMessage` for a call (`status="error"`).
fn error_message(content: String, call: &ToolCall) -> Value {
    let mut m = messages::tool(Value::String(content), call.id_str(), Some(&call.name));
    m["status"] = json!("error");
    m
}

/// `ToolInvocationError(name, source, kwargs, filtered_errors)`.
fn invocation_error(name: &str, errors: &[FieldError], kwargs: &Value) -> Fail {
    let detail = errors.iter().map(|e| format!("{}: {}", e.loc_str(), e.msg)).collect::<Vec<_>>().join("\n");
    let msg = format!("Error invoking tool '{name}' with kwargs {} with error:\n {detail}\n Please fix the error and try again.", py_repr(kwargs));
    Fail::Py(TOOL_INVOCATION_ERROR, msg)
}

/// Await futures concurrently, keeping their order.
pub(crate) async fn join_all<T>(futs: Vec<BoxFut<T>>) -> Vec<T> {
    struct JoinAll<T> {
        futs: Vec<Option<BoxFut<T>>>,
        out: Vec<Option<T>>,
    }
    impl<T> Unpin for JoinAll<T> {}
    impl<T> Future for JoinAll<T> {
        type Output = Vec<T>;
        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Vec<T>> {
            let me = &mut *self;
            let mut pending = false;
            for (i, slot) in me.futs.iter_mut().enumerate() {
                if let Some(f) = slot {
                    match f.as_mut().poll(cx) {
                        Poll::Ready(v) => {
                            me.out[i] = Some(v);
                            *slot = None;
                        }
                        Poll::Pending => pending = true,
                    }
                }
            }
            if pending { Poll::Pending } else { Poll::Ready(me.out.iter_mut().map(|x| x.take().expect("joined")).collect()) }
        }
    }
    let n = futs.len();
    JoinAll { futs: futs.into_iter().map(Some).collect(), out: (0..n).map(|_| None).collect() }.await
}

/// `tools_condition`: `"tools"` if the last message (of `messages_key`) has tool calls, else END.
pub fn tools_condition(messages_key: &str) -> PathFn {
    let key = messages_key.to_string();
    path_fn(move |s: &StateView| {
        // a graph whose state is the message list: `state[-1]`
        if let Some(root) = s.get(ROOT)? {
            let msgs = messages::as_list(&root.to_value());
            let last = msgs.last().ok_or_else(|| fail("IndexError", "list index out of range"))?;
            return Ok(vec![if messages::tool_calls(last).is_empty() { Goto::End } else { Goto::Node("tools".into()) }]);
        }
        // the last message only (no copy of the history)
        let last = match s.get(&key)? {
            Some(CVal::Seq(xs)) => xs.last().map(|m| (**m).clone()),
            Some(CVal::One(v)) => messages::as_list(&v).last().cloned(),
            None => None,
        };
        let Some(last) = last.as_ref() else {
            return Err(fail("ValueError", format!("No messages found in input state to tool_edge: {}", py_repr(&json!({})))));
        };
        Ok(vec![if messages::tool_calls(last).is_empty() { Goto::End } else { Goto::Node("tools".into()) }])
    })
}
