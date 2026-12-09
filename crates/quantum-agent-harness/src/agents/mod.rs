//! A model and tool loop on Quantum Agent. The caller selects every tool and middleware.
//! Middleware can add tools and state channels, run hooks as graph nodes, and wrap model or
//! tool calls. The graph shape and middleware hooks were inspired by LangChain's agent factory.

pub mod hitl;
pub mod limits;
pub mod messages;
pub mod structured;
pub mod todo;
pub mod trim;

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent::pycompat::py_repr;
use quantum_agent_llm::messages::ToolCall;
use quantum_agent_llm::{messages as lc_messages, *};
use serde_json::{Map, Value, json};

use self::messages::{msg_list, tool_message};
use self::structured::{
    ResponseFormat, SchemaSpec, StructuredOutputError, ToolStrategy,
    handle_structured_output_error, supports_provider_strategy,
};
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::fail;
use quantum_agent::graph::message::REMOVE_ALL_MESSAGES;
use quantum_agent::graph::{NodeFn, PathMap, StateView};
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest, ToolSpec};
use quantum_agent_llm::tool::{Tool, ToolOutput, ToolRef};
use quantum_agent_llm::tool_node::{ToolCallRequest, ToolCallWrapper, ToolExecute};

pub type Fut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A state update (`{key: value}`), in write order.
pub type StateUpdate = Vec<(String, Value)>;

/// `ModelRequest`: what a model call sends, as middleware sees and rewrites it.
#[derive(Clone)]
pub struct ModelCall {
    /// The conversation (no system message).
    pub messages: Arc<Vec<Value>>,
    /// The system message dict (`SystemMessage`), if any.
    pub system: Option<Value>,
    pub tools: Vec<ToolRef>,
    /// The graph state the model node received.
    pub state: Arc<Map<String, Value>>,
    pub ctx: NodeCtx,
    pub model: Arc<dyn ChatModel>,
    /// `tool_choice` (`None`: not sent).
    pub tool_choice: Option<Value>,
    /// `response_format` (the agent's, unless middleware overrides it).
    pub response_format: Option<ResponseFormat>,
    /// `model_settings`: extra bind keyword arguments.
    pub model_settings: Map<String, Value>,
    /// What else upstream reads off `request.model` (name, provider, profile).
    pub model_info: ModelInfo,
}

/// `ModelResponse` (+ the commands `ExtendedModelResponse`s added on the way out).
#[derive(Clone, Debug, Default)]
pub struct ModelResult {
    pub messages: Vec<Value>,
    /// `structured_response`.
    pub structured_response: Option<Value>,
    /// State updates from middleware (`ExtendedModelResponse.command`), inner first.
    pub commands: Vec<StateUpdate>,
}

/// The rest of the `wrap_model_call` chain.
#[derive(Clone, Copy)]
pub struct Next<'a> {
    chain: &'a [Arc<dyn Middleware>],
    base: &'a Base,
}

impl<'a> Next<'a> {
    /// `handler(request)`.
    pub fn run(self, req: ModelCall) -> Fut<'a, Result<ModelResult, Fail>> {
        match self.chain.split_first() {
            Some((m, rest)) => m.wrap_model_call(
                req,
                Next {
                    chain: rest,
                    base: self.base,
                },
            ),
            None => Box::pin(self.base.execute(req)),
        }
    }
}

/// What a middleware hook node returns.
pub type HookOut = Option<StateUpdate>;

/// `AgentMiddleware`. Hooks default to absent (no node / no wrapper).
pub trait Middleware: Send + Sync {
    fn name(&self) -> String;
    /// Tools the middleware adds (`self.tools`).
    fn tools(&self) -> Vec<ToolRef> {
        Vec::new()
    }
    /// State channels it adds (`state_schema`).
    fn channels(&self) -> Vec<(String, StateKey)> {
        Vec::new()
    }
    /// Private state keys (`PrivateStateAttr`): kept out of sub-agent inputs and outputs.
    fn private_keys(&self) -> Vec<String> {
        Vec::new()
    }
    /// State channels excluded from external graph input, while remaining
    /// available to middleware updates and checkpoints (`OmitFromInput`).
    fn omit_from_input(&self) -> Vec<String> {
        Vec::new()
    }
    /// Keys left out of the agent's output schema (`OmitFromOutput` and `PrivateStateAttr`).
    fn omit_from_output(&self) -> Vec<String> {
        self.private_keys()
    }
    fn has_before_agent(&self) -> bool {
        false
    }
    fn before_agent<'a>(
        &'a self,
        _state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async { Ok(None) })
    }
    fn has_before_model(&self) -> bool {
        false
    }
    fn before_model<'a>(
        &'a self,
        _state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async { Ok(None) })
    }
    fn has_after_model(&self) -> bool {
        false
    }
    fn after_model<'a>(
        &'a self,
        _state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async { Ok(None) })
    }
    fn has_after_agent(&self) -> bool {
        false
    }
    fn after_agent<'a>(
        &'a self,
        _state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async { Ok(None) })
    }
    fn has_wrap_model_call(&self) -> bool {
        false
    }
    fn wrap_model_call<'a>(
        &'a self,
        req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        next.run(req)
    }
    /// `wrap_tool_call`: `None` when the middleware has none.
    fn tool_wrapper(&self) -> Option<ToolCallWrapper> {
        None
    }
    /// A `SkillsMiddleware`'s sources (`_passed_skills_sources`): a custom one passed in
    /// `middleware=` takes the skills slot.
    fn skill_sources(&self) -> Option<Vec<String>> {
        None
    }
    /// `@hook_config(can_jump_to=[…])` of a hook (`"before_agent"`, `"before_model"`,
    /// `"after_model"`, `"after_agent"`): any of `"model"`, `"tools"`, `"end"`.
    fn can_jump_to(&self, _hook: &str) -> Vec<&'static str> {
        Vec::new()
    }
}

pub type MiddlewareRef = Arc<dyn Middleware>;

/// The innermost handler: bind tools, call the model, name the reply, read a structured
/// response (`_execute_model_async` with `_get_bound_model` and `_handle_model_output`).
pub struct Base {
    name: Option<String>,
    /// `structured_output_tools`: the output tools a `ToolStrategy` declared upfront, in order.
    structured_tools: Vec<(String, SchemaSpec)>,
    /// The agent's `response_format` (`initial_response_format`).
    initial: Option<ResponseFormat>,
    /// `tool_strategy_for_setup`.
    setup: Option<ToolStrategy>,
    /// The tool node's tools (unknown-tool check) and whether any middleware wraps tool calls.
    registered: Vec<String>,
    has_wrap_tool_call: bool,
}

/// The strategy `_get_bound_model` settles on.
enum Effective {
    None,
    Tool(ToolStrategy),
    Provider(structured::ProviderStrategy),
}

impl Base {
    fn effective(&self, req: &ModelCall) -> Effective {
        match &req.response_format {
            None => Effective::None,
            Some(ResponseFormat::Tool(t)) => Effective::Tool(t.clone()),
            Some(ResponseFormat::Provider(p)) => Effective::Provider(p.clone()),
            Some(ResponseFormat::Auto(spec)) => {
                if supports_provider_strategy(
                    req.model_info.name.as_deref(),
                    req.model_info.profile.as_ref(),
                    !req.tools.is_empty(),
                ) {
                    Effective::Provider(structured::ProviderStrategy {
                        schema_spec: spec.clone(),
                    })
                } else if let (Some(ResponseFormat::Auto(init)), Some(setup)) =
                    (&self.initial, &self.setup)
                    && init.name == spec.name
                {
                    Effective::Tool(setup.clone())
                } else {
                    Effective::Tool(ToolStrategy::new(spec.clone()))
                }
            }
        }
    }

    async fn execute(&self, req: ModelCall) -> Result<ModelResult, Fail> {
        if !self.has_wrap_tool_call {
            let unknown: Vec<String> = req
                .tools
                .iter()
                .map(|t| t.name().to_string())
                .filter(|n| !self.registered.contains(n))
                .collect();
            if !unknown.is_empty() {
                let mut avail = self.registered.clone();
                avail.sort();
                let q = |v: &[String]| py_repr(&json!(v));
                return Err(fail(
                    "ValueError",
                    include_str!("../prompts/dynamic_tool_error.txt")
                        .replace("{unknown_tool_names}", &q(&unknown))
                        .replace("{available_tool_names}", &q(&avail)),
                ));
            }
        }
        let eff = self.effective(&req);
        let mut specs: Vec<ToolSpec> = req.tools.iter().map(|t| t.spec()).collect();
        let mut kw: Map<String, Value> = Map::new();
        match &eff {
            Effective::Provider(p) => {
                kw.extend(p.to_model_kwargs());
                kw.extend(req.model_settings.clone());
                if req.model_info.openai_compatible {
                    kw.insert("strict".into(), json!(true));
                }
            }
            Effective::Tool(t) => {
                for spec in &t.schema_specs {
                    if !self.structured_tools.iter().any(|(n, _)| *n == spec.name) {
                        return Err(fail(
                            "ValueError",
                            format!(
                                "ToolStrategy specifies tool '{}' which wasn't declared in the original response format when creating the agent.",
                                spec.name
                            ),
                        ));
                    }
                }
                let narrowed: Vec<&str> = t.schema_specs.iter().map(|s| s.name.as_str()).collect();
                specs.extend(
                    self.structured_tools
                        .iter()
                        .filter(|(n, _)| narrowed.contains(&n.as_str()))
                        .map(|(_, s)| s.tool_spec()),
                );
                let choice = if self.structured_tools.is_empty() {
                    req.tool_choice.clone()
                } else {
                    Some(json!("any"))
                };
                if let Some(c) = choice {
                    kw.insert("tool_choice".into(), c);
                }
                kw.extend(req.model_settings.clone());
            }
            Effective::None => {
                if !specs.is_empty()
                    && let Some(c) = &req.tool_choice
                {
                    kw.insert("tool_choice".into(), c.clone());
                }
                kw.extend(req.model_settings.clone());
            }
        }
        // `model.bind_tools(tools, **kwargs)`: the keyword arguments ride with the call
        let model = req.model.clone();
        let mut msgs = Vec::with_capacity(req.messages.len() + 1);
        if let Some(s) = &req.system {
            msgs.push(s.clone());
        }
        msgs.extend(Arc::unwrap_or_clone(req.messages));
        model.bind_tools(&specs)?;
        let mreq = ModelRequest::new(msgs, specs)
            .with_bind_kwargs(kw)
            .with_stream(&req.ctx);
        let stream = mreq.stream_handle();
        let mut out = model.invoke(mreq).await?;
        stream.emit_final(&mut out);
        if let Some(o) = out.as_object_mut() {
            match &self.name {
                Some(n) => {
                    o.insert("name".into(), json!(n));
                }
                None => {
                    o.remove("name");
                }
            }
        }
        self.handle_output(out, &eff)
    }

    /// `_handle_model_output`.
    fn handle_output(&self, output: Value, eff: &Effective) -> Result<ModelResult, Fail> {
        let calls = lc_messages::tool_calls(&output);
        let plain = |m: Vec<Value>| ModelResult {
            messages: m,
            ..Default::default()
        };
        match eff {
            Effective::Provider(p) => {
                if !calls.is_empty() {
                    return Ok(plain(vec![output]));
                }
                match p.parse(&output) {
                    Ok(v) => Ok(ModelResult {
                        messages: vec![output],
                        structured_response: Some(v),
                        commands: Vec::new(),
                    }),
                    Err(e) => {
                        let name = if p.schema_spec.parse.is_some() {
                            p.schema_spec.name.clone()
                        } else {
                            "response_format".into()
                        };
                        Err(StructuredOutputError::Validation {
                            tool_name: name,
                            source: e,
                            ai_message: output,
                        }
                        .to_fail())
                    }
                }
            }
            Effective::Tool(t) if !calls.is_empty() => {
                let structured: Vec<&ToolCall> = calls
                    .iter()
                    .filter(|c| self.structured_tools.iter().any(|(n, _)| *n == c.name))
                    .collect();
                if structured.is_empty() {
                    return Ok(plain(vec![output]));
                }
                if structured.len() > 1 {
                    let names: Vec<String> = structured.iter().map(|c| c.name.clone()).collect();
                    let e = StructuredOutputError::Multiple {
                        tool_names: names,
                        ai_message: output.clone(),
                    };
                    let Some(msg) = handle_structured_output_error(&e, t) else {
                        return Err(e.to_fail());
                    };
                    let mut m = vec![output];
                    for c in &structured {
                        m.push(tool_message(
                            msg.clone(),
                            c.id_str(),
                            Some(&c.name),
                            "success",
                        ));
                    }
                    return Ok(plain(m));
                }
                let call = structured[0];
                let spec = &self
                    .structured_tools
                    .iter()
                    .find(|(n, _)| *n == call.name)
                    .expect("structured tool") // INFALLIBLE: filtered on this list above
                    .1;
                match spec.parse_value(&call.args) {
                    Ok(v) => {
                        let content = t.tool_message_content.clone().unwrap_or_else(|| {
                            format!("Returning structured response: {}", spec.display_value(&v))
                        });
                        Ok(ModelResult {
                            messages: vec![
                                output,
                                tool_message(content, call.id_str(), Some(&call.name), "success"),
                            ],
                            structured_response: Some(v),
                            commands: Vec::new(),
                        })
                    }
                    Err(src) => {
                        let e = StructuredOutputError::Validation {
                            tool_name: call.name.clone(),
                            source: src,
                            ai_message: output.clone(),
                        };
                        let Some(msg) = handle_structured_output_error(&e, t) else {
                            return Err(e.to_fail());
                        };
                        Ok(plain(vec![
                            output,
                            tool_message(msg, call.id_str(), Some(&call.name), "success"),
                        ]))
                    }
                }
            }
            _ => Ok(plain(vec![output])),
        }
    }
}

/// `create_quantum_agent` options.
#[derive(Clone, Default)]
pub struct AgentOpts {
    /// `system_prompt`: a system message dict (`SystemMessage(content=…)`).
    pub system: Option<Value>,
    pub tools: Vec<ToolRef>,
    pub middleware: Vec<MiddlewareRef>,
    /// `name=`: set on the agent's AI messages.
    pub name: Option<String>,
    /// `DeepAgentState`: `messages` as a `DeltaChannel` (else `add_messages`).
    pub delta_messages: bool,
    /// Output channels (`OutputAgentState` + middleware outputs).
    pub output: Vec<String>,
    /// `response_format=`.
    pub response_format: Option<ResponseFormat>,
    /// The model's identity for strategy selection and middleware (`model.model_name`,
    /// `model.profile`) and how to bind per-call keyword arguments.
    pub model_info: ModelInfo,
}

/// What `create_quantum_agent` and middleware read off the model object besides calling it.
#[derive(Clone, Default)]
pub struct ModelInfo {
    /// `model_name` / `model` / `model_id`.
    pub name: Option<String>,
    /// `_get_ls_params()["ls_provider"]` (e.g. `"openai"`): harness-profile lookup.
    pub provider: Option<String>,
    /// `model.profile` (`max_input_tokens`, `structured_output`, …).
    pub profile: Option<Map<String, Value>>,
    /// A `BaseChatOpenAI` (`ChatOpenAI` and OpenAI-compatible clients): structured output via
    /// the provider sets `strict=True`.
    pub openai_compatible: bool,
    /// The model's configured output limit (`max_tokens` / `max_completion_tokens`), reserved
    /// from the input budget.
    pub max_output_tokens: Option<i64>,
}

impl ModelInfo {
    /// What a model says about itself (`ChatModel::meta`): its name, the vendor behind it
    /// (`ls_provider`, so a Claude model reached through a gateway is `anthropic`), its profile
    /// (the gateway's limits and capabilities included) and its output limit.
    pub fn from_model(model: &dyn quantum_agent_llm::chat_model::ChatModel) -> Self {
        let m = model.meta();
        ModelInfo {
            name: m.name,
            provider: m.provider,
            profile: m.profile,
            openai_compatible: m.openai_compatible,
            max_output_tokens: m.max_output_tokens,
        }
    }

    /// A `ChatOpenAI` model: its name, the vendor behind it (`openai`, or the vendor of a
    /// gateway's alias), output limit and profile (the given one, else `ChatOpenAI.profile`).
    pub fn openai(
        model: &quantum_agent_llm::openai::ChatOpenAi,
        profile: Option<Map<String, Value>>,
    ) -> Self {
        let cfg = model.config();
        ModelInfo {
            name: Some(cfg.model.clone()),
            provider: Some(cfg.provider_tag().into()),
            profile: profile.or_else(|| model.profile()),
            openai_compatible: true,
            max_output_tokens: cfg.max_tokens.map(i64::from),
        }
    }

    /// `model.profile["max_input_tokens"]` (an int).
    pub fn max_input_tokens(&self) -> Option<i64> {
        self.profile
            .as_ref()
            .and_then(|p| p.get("max_input_tokens"))
            .and_then(|v| {
                if v.is_i64() || v.is_u64() {
                    v.as_i64()
                } else {
                    None
                }
            })
    }
}

pub(crate) fn state_map(input: &NodeInput) -> Map<String, Value> {
    match input {
        NodeInput::State(s) => s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect(),
        NodeInput::Arg(a) => a.as_object().cloned().unwrap_or_default(),
    }
}

fn to_update(u: StateUpdate) -> NodeOut {
    NodeOut::Update(u.into_iter().map(|(k, v)| (k, CVal::json(v))).collect())
}

/// `_patch_invalid_tool_calls`: an error `ToolMessage` for each unanswered invalid tool call.
fn patch_invalid_tool_calls(msgs: &[Value]) -> Option<Vec<Value>> {
    let mut answered: std::collections::HashSet<String> = msgs
        .iter()
        .filter(|m| lc_messages::is_tool(m))
        .filter_map(|m| {
            m.get("tool_call_id")
                .and_then(Value::as_str)
                .map(String::from)
        })
        .collect();
    if !msgs
        .iter()
        .filter(|m| lc_messages::is_ai(m))
        .filter_map(|m| m.get("invalid_tool_calls").and_then(Value::as_array))
        .flatten()
        .filter_map(|tc| tc.get("id").and_then(Value::as_str))
        .any(|id| !answered.contains(id))
    {
        return None;
    }
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        out.push(m.clone());
        if !lc_messages::is_ai(m) {
            continue;
        }
        for tc in m
            .get("invalid_tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(id) = tc.get("id").and_then(Value::as_str) else {
                continue;
            };
            if answered.contains(id) {
                continue;
            }
            let name = tc
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .unwrap_or("unknown");
            out.push(tool_message(format!("Tool call {name} with id {id} could not be executed - arguments were malformed or truncated."), id, Some(name), "error"));
            answered.insert(id.to_string());
        }
    }
    Some(out)
}

/// `_fetch_last_ai_and_tool_messages`.
fn last_ai_and_tools(msgs: &[Value]) -> (Option<&Value>, Vec<&Value>) {
    for i in (0..msgs.len()).rev() {
        if lc_messages::is_ai(&msgs[i]) {
            return (
                Some(&msgs[i]),
                msgs[i + 1..]
                    .iter()
                    .filter(|m| lc_messages::is_tool(m))
                    .collect(),
            );
        }
    }
    (None, Vec::new())
}

fn label(s: &str) -> Goto {
    if s == END {
        Goto::End
    } else {
        Goto::Label(json!(s))
    }
}

fn view_messages(s: &StateView) -> Result<Vec<Value>, Fail> {
    Ok(s.get("messages")?
        .map(|c| lc_messages::as_list(&c.to_value()))
        .unwrap_or_default())
}

/// The state's `jump_to`, if set.
fn view_jump(s: &StateView) -> Result<Option<String>, Fail> {
    Ok(s.get("jump_to")?.and_then(|c| match c.to_value() {
        Value::String(j) if !j.is_empty() => Some(j),
        _ => None,
    }))
}

/// `_resolve_jump`.
fn resolve_jump(jump: Option<&str>, model_dest: &str, end_dest: &str) -> Option<String> {
    match jump? {
        "model" => Some(model_dest.into()),
        "end" => Some(end_dest.into()),
        "tools" => Some("tools".into()),
        _ => None,
    }
}

struct Shared {
    model: Arc<dyn ChatModel>,
    system: Option<Value>,
    tools: Vec<ToolRef>,
    wrap_chain: Vec<MiddlewareRef>,
    base: Base,
    model_info: ModelInfo,
}

impl Shared {
    /// The `model` node (`amodel_node`).
    async fn model_node(&self, input: NodeInput, ctx: NodeCtx) -> Result<NodeOut, Fail> {
        let state = state_map(&input);
        let raw = msg_list(state.get("messages"));
        let (messages, repaired) = match patch_invalid_tool_calls(&raw) {
            Some(patched) => (Arc::new(patched), true),
            None => (Arc::new(raw), false),
        };
        let patched = repaired.then(|| messages.clone());
        let req = ModelCall {
            messages,
            system: self.system.clone(),
            tools: self.tools.clone(),
            state: Arc::new(state),
            ctx,
            model: self.model.clone(),
            tool_choice: None,
            response_format: self.base.initial.clone(),
            model_settings: Map::new(),
            model_info: self.model_info.clone(),
        };
        let res = Next {
            chain: &self.wrap_chain,
            base: &self.base,
        }
        .run(req)
        .await?;
        let msgs = if let Some(patched) = patched {
            let mut v = vec![lc_messages::remove(REMOVE_ALL_MESSAGES)];
            v.extend(Arc::unwrap_or_clone(patched));
            v.extend(res.messages);
            v
        } else {
            res.messages
        };
        // `_build_commands`
        let mut first = vec![(
            "messages".to_string(),
            CVal::Seq(Arc::new(msgs.into_iter().map(Arc::new).collect())),
        )];
        match res.structured_response {
            Some(v) => first.push(("structured_response".into(), CVal::json(v))),
            None if self.base.initial.is_some() => {
                first.push(("structured_response".into(), CVal::json(Value::Null)))
            }
            None => {}
        }
        if res.commands.is_empty() {
            return Ok(NodeOut::Update(first));
        }
        let mut outs = vec![NodeOut::Command(Command {
            update: first,
            update_dict: true,
            ..Default::default()
        })];
        for c in res.commands {
            outs.push(NodeOut::Command(Command {
                update: c.into_iter().map(|(k, v)| (k, CVal::json(v))).collect(),
                update_dict: true,
                ..Default::default()
            }));
        }
        Ok(NodeOut::Many(outs))
    }
}

/// `_add_middleware_edge`.
fn add_middleware_edge(
    g: &mut StateGraph,
    name: &str,
    default_dest: &str,
    model_dest: &str,
    end_dest: &str,
    can_jump_to: &[&str],
) -> Result<(), Fail> {
    if can_jump_to.is_empty() {
        g.add_edge(name, default_dest)?;
        return Ok(());
    }
    let mut dests = vec![default_dest.to_string()];
    if can_jump_to.contains(&"end") {
        dests.push(end_dest.into());
    }
    if can_jump_to.contains(&"tools") {
        dests.push("tools".into());
    }
    if can_jump_to.contains(&"model") && name != model_dest {
        dests.push(model_dest.into());
    }
    let (d, m, e) = (
        default_dest.to_string(),
        model_dest.to_string(),
        end_dest.to_string(),
    );
    g.add_conditional_edges(
        name,
        "jump_edge",
        path_fn(move |s| {
            let j = view_jump(s)?;
            Ok(vec![label(
                &resolve_jump(j.as_deref(), &m, &e).unwrap_or_else(|| d.clone()),
            )])
        }),
        PathMap::List(dests),
    )?;
    Ok(())
}

/// Build a model loop from the supplied tools and middleware. Both are empty by default.
pub fn create_quantum_agent(model: Arc<dyn ChatModel>, opts: AgentOpts) -> Result<Graph, Fail> {
    let mw = opts.middleware.clone();
    // response format: a bare schema is `AutoStrategy`, set up as a `ToolStrategy` upfront
    let setup: Option<ToolStrategy> = match &opts.response_format {
        Some(ResponseFormat::Auto(spec)) => Some(ToolStrategy::new(spec.clone())),
        Some(ResponseFormat::Tool(t)) => Some(t.clone()),
        _ => None,
    };
    let structured_tools: Vec<(String, SchemaSpec)> = setup
        .iter()
        .flat_map(|t| t.schema_specs.iter())
        .map(|s| (s.name.clone(), s.clone()))
        .collect();
    let structured_names: Vec<String> = structured_tools.iter().map(|(n, _)| n.clone()).collect();
    // tools: middleware tools (in middleware order), then the agent's own
    let mut all_tools: Vec<ToolRef> = mw.iter().flat_map(|m| m.tools()).collect();
    all_tools.extend(opts.tools.iter().cloned());
    let wrappers: Vec<ToolCallWrapper> = mw.iter().filter_map(|m| m.tool_wrapper()).collect();
    let has_tool_node = !all_tools.is_empty() || !wrappers.is_empty();
    {
        let mut names: Vec<String> = mw.iter().map(|m| m.name()).collect();
        names.sort();
        let n = names.len();
        names.dedup();
        if names.len() != n {
            return Err(fail(
                "AssertionError",
                "Please remove duplicate middleware instances.",
            ));
        }
    }
    // the tool node's `tools_by_name` (a later tool with the same name wins)
    let mut by_name: Vec<ToolRef> = Vec::new();
    for t in &all_tools {
        if let Some(slot) = by_name.iter_mut().find(|x| x.name() == t.name()) {
            *slot = t.clone();
        } else {
            by_name.push(t.clone());
        }
    }

    let shared = Arc::new(Shared {
        model: model.clone(),
        system: opts.system.clone(),
        tools: by_name.clone(),
        wrap_chain: mw
            .iter()
            .filter(|m| m.has_wrap_model_call())
            .cloned()
            .collect(),
        base: Base {
            name: opts.name.clone(),
            structured_tools,
            initial: opts.response_format.clone(),
            setup,
            registered: by_name.iter().map(|t| t.name().to_string()).collect(),
            has_wrap_tool_call: !wrappers.is_empty(),
        },
        model_info: opts.model_info.clone(),
    });

    // state: middleware schemas first, the base state last
    let mut schema: Vec<(String, StateKey)> = Vec::new();
    let msg_chan = if opts.delta_messages {
        Channel::delta_messages(50)?
    } else {
        Channel::messages()
    };
    schema.push(("messages".into(), msg_chan.into()));
    schema.push(("jump_to".into(), Channel::Ephemeral { guard: true }.into()));
    schema.push(("structured_response".into(), Channel::LastValue.into()));
    for m in &mw {
        for (k, c) in m.channels() {
            if !schema.iter().any(|(n, _)| *n == k) {
                schema.push((k, c));
            }
        }
    }
    // output schema: the given keys, else every key but the omitted ones (`_resolve_schema`)
    let output: Vec<String> = if opts.output.is_empty() {
        let omit: Vec<String> = mw.iter().flat_map(|m| m.omit_from_output()).collect();
        schema
            .iter()
            .map(|(k, _)| k.clone())
            .filter(|k| k != "jump_to" && !omit.contains(k))
            .collect()
    } else {
        opts.output.clone()
    };
    let omit_input: Vec<String> = mw.iter().flat_map(|m| m.omit_from_input()).collect();
    for key in &omit_input {
        if !schema.iter().any(|(name, _)| name == key) {
            return Err(fail(
                "ValueError",
                format!("input exclusion names unknown state channel: {key}"),
            ));
        }
    }
    let input: Vec<String> = schema
        .iter()
        .map(|(key, _)| key.clone())
        .filter(|key| !omit_input.contains(key))
        .collect();
    let mut g = StateGraph::new(schema);
    if !omit_input.is_empty() {
        let keys: Vec<&str> = input.iter().map(String::as_str).collect();
        g = g.with_input(&keys);
    }
    let keys: Vec<&str> = output.iter().map(String::as_str).collect();
    g = g.with_output(&keys);

    let s = shared.clone();
    g.add_node(
        "model",
        node_fn(move |i, c| {
            let s = s.clone();
            async move { s.model_node(i, c).await }
        }),
    )?;
    if has_tool_node {
        let mut tn = ToolNode::new(all_tools.clone());
        if !wrappers.is_empty() {
            tn = tn.with_wrap_tool_call(chain_tool_wrappers(wrappers));
        }
        tn.add_to(&mut g, "tools")?;
    }
    type HookFn = for<'a> fn(
        &'a dyn Middleware,
        &'a Map<String, Value>,
        &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>>;
    fn hook_node(m: MiddlewareRef, f: HookFn) -> NodeFn {
        node_fn(move |i: NodeInput, c: NodeCtx| {
            let m = m.clone();
            async move {
                let st = state_map(&i);
                let out = f(&*m, &st, &c).await?;
                Ok::<_, Fail>(match out {
                    Some(u) => to_update(u),
                    None => NodeOut::Update(Vec::new()),
                })
            }
        })
    }
    for m in &mw {
        if m.has_before_agent() {
            g.add_node(
                &format!("{}.before_agent", m.name()),
                hook_node(m.clone(), |m, s, c| m.before_agent(s, c)),
            )?;
        }
        if m.has_before_model() {
            g.add_node(
                &format!("{}.before_model", m.name()),
                hook_node(m.clone(), |m, s, c| m.before_model(s, c)),
            )?;
        }
        if m.has_after_model() {
            g.add_node(
                &format!("{}.after_model", m.name()),
                hook_node(m.clone(), |m, s, c| m.after_model(s, c)),
            )?;
        }
        if m.has_after_agent() {
            g.add_node(
                &format!("{}.after_agent", m.name()),
                hook_node(m.clone(), |m, s, c| m.after_agent(s, c)),
            )?;
        }
    }
    let with = |f: fn(&dyn Middleware) -> bool| -> Vec<MiddlewareRef> {
        mw.iter().filter(|m| f(m.as_ref())).cloned().collect()
    };
    let w_before_agent = with(|m| m.has_before_agent());
    let w_before_model = with(|m| m.has_before_model());
    let w_after_model = with(|m| m.has_after_model());
    let w_after_agent = with(|m| m.has_after_agent());
    let node = |m: &MiddlewareRef, hook: &str| format!("{}.{hook}", m.name());

    let entry = if let Some(m) = w_before_agent.first() {
        node(m, "before_agent")
    } else if let Some(m) = w_before_model.first() {
        node(m, "before_model")
    } else {
        "model".into()
    };
    let loop_entry = w_before_model
        .first()
        .map(|m| node(m, "before_model"))
        .unwrap_or_else(|| "model".into());
    let loop_exit = w_after_model
        .first()
        .map(|m| node(m, "after_model"))
        .unwrap_or_else(|| "model".into());
    let exit = w_after_agent
        .last()
        .map(|m| node(m, "after_agent"))
        .unwrap_or_else(|| END.into());

    g.add_edge(START, &entry)?;
    let has_wrap = !shared.wrap_chain.is_empty();
    if has_tool_node {
        let return_direct: Vec<(String, bool)> = by_name
            .iter()
            .map(|t| (t.name().to_string(), t.return_direct()))
            .collect();
        let mut dests = vec![loop_entry.clone()];
        if return_direct.iter().any(|(_, d)| *d) || !structured_names.is_empty() {
            dests.push(exit.clone());
        }
        let (me, ex, sn) = (loop_entry.clone(), exit.clone(), structured_names.clone());
        g.add_conditional_edges(
            "tools",
            "tools_to_model",
            path_fn(move |s| {
                let msgs = view_messages(s)?;
                let (ai, tms) = last_ai_and_tools(&msgs);
                let Some(ai) = ai else {
                    return Ok(vec![label(&me)]);
                };
                // every executed client-side tool returns directly: end
                let known = |n: &str| return_direct.iter().find(|(x, _)| x == n);
                let executed: Vec<String> = lc_messages::tool_calls(ai)
                    .iter()
                    .filter_map(|c| {
                        let by_msg = tms
                            .iter()
                            .find(|t| {
                                t.get("tool_call_id").and_then(Value::as_str) == Some(c.id_str())
                                    && t.get("name")
                                        .and_then(Value::as_str)
                                        .is_some_and(|n| known(n).is_some())
                            })
                            .and_then(|t| t.get("name").and_then(Value::as_str))
                            .map(String::from);
                        let n = by_msg.unwrap_or_else(|| c.name.clone());
                        known(&n).map(|_| n)
                    })
                    .collect();
                if !executed.is_empty()
                    && executed.iter().all(|n| known(n).is_some_and(|(_, d)| *d))
                {
                    return Ok(vec![label(&ex)]);
                }
                if tms.iter().any(|t| {
                    t.get("name")
                        .and_then(Value::as_str)
                        .is_some_and(|n| sn.iter().any(|x| x == n))
                        && t.get("status").and_then(Value::as_str) != Some("error")
                }) {
                    return Ok(vec![label(&ex)]);
                }
                Ok(vec![label(&me)])
            }),
            PathMap::List(dests),
        )?;
        let mut dests = vec!["tools".to_string(), exit.clone()];
        if opts.response_format.is_some() || loop_exit != "model" || has_wrap {
            dests.push(loop_entry.clone());
        }
        let (me, ex, sn) = (loop_entry.clone(), exit.clone(), structured_names.clone());
        g.add_conditional_edges(
            &loop_exit,
            "model_to_tools",
            path_fn(move |s| {
                if let Some(d) = resolve_jump(view_jump(s)?.as_deref(), &me, &ex) {
                    return Ok(vec![label(&d)]);
                }
                let msgs = view_messages(s)?;
                let (ai, tms) = last_ai_and_tools(&msgs);
                let Some(ai) = ai else {
                    return Ok(vec![label(&ex)]);
                };
                let calls = lc_messages::tool_calls(ai);
                if calls.is_empty() {
                    return Ok(vec![label(&ex)]);
                }
                let answered: Vec<&str> = tms
                    .iter()
                    .filter_map(|m| m.get("tool_call_id").and_then(Value::as_str))
                    .collect();
                let pending: Vec<&ToolCall> = calls
                    .iter()
                    .filter(|c| !answered.contains(&c.id_str()) && !sn.contains(&c.name))
                    .collect();
                if !pending.is_empty() {
                    return Ok(pending
                        .into_iter()
                        .map(|c| Goto::Send {
                            node: "tools".into(),
                            arg: json!([c.to_json()]),
                        })
                        .collect());
                }
                if s.get("structured_response")?
                    .is_some_and(|v| !v.to_value().is_null())
                {
                    return Ok(vec![label(&ex)]);
                }
                Ok(vec![label(&me)])
            }),
            PathMap::List(dests),
        )?;
    } else if !structured_names.is_empty() {
        let (me, ex) = (loop_entry.clone(), exit.clone());
        g.add_conditional_edges(
            &loop_exit,
            "model_to_model",
            path_fn(move |s| {
                if let Some(d) = resolve_jump(view_jump(s)?.as_deref(), &me, &ex) {
                    return Ok(vec![label(&d)]);
                }
                if s.get("structured_response")?
                    .is_some_and(|v| !v.to_value().is_null())
                {
                    return Ok(vec![label(&ex)]);
                }
                Ok(vec![label(&me)])
            }),
            PathMap::List(vec![loop_entry.clone(), exit.clone()]),
        )?;
    } else if loop_exit == "model" {
        g.add_edge("model", &exit)?;
    } else {
        add_middleware_edge(
            &mut g,
            &loop_exit,
            &exit,
            &loop_entry,
            &exit,
            &w_after_model[0].can_jump_to("after_model"),
        )?;
    }
    for w in w_before_agent.windows(2) {
        add_middleware_edge(
            &mut g,
            &node(&w[0], "before_agent"),
            &node(&w[1], "before_agent"),
            &loop_entry,
            &exit,
            &w[0].can_jump_to("before_agent"),
        )?;
    }
    if let Some(last) = w_before_agent.last() {
        add_middleware_edge(
            &mut g,
            &node(last, "before_agent"),
            &loop_entry,
            &loop_entry,
            &exit,
            &last.can_jump_to("before_agent"),
        )?;
    }
    for w in w_before_model.windows(2) {
        add_middleware_edge(
            &mut g,
            &node(&w[0], "before_model"),
            &node(&w[1], "before_model"),
            &loop_entry,
            &exit,
            &w[0].can_jump_to("before_model"),
        )?;
    }
    if let Some(last) = w_before_model.last() {
        add_middleware_edge(
            &mut g,
            &node(last, "before_model"),
            "model",
            &loop_entry,
            &exit,
            &last.can_jump_to("before_model"),
        )?;
    }
    if let Some(last) = w_after_model.last() {
        g.add_edge("model", &node(last, "after_model"))?;
        for i in (1..w_after_model.len()).rev() {
            add_middleware_edge(
                &mut g,
                &node(&w_after_model[i], "after_model"),
                &node(&w_after_model[i - 1], "after_model"),
                &loop_entry,
                &exit,
                &w_after_model[i].can_jump_to("after_model"),
            )?;
        }
    }
    if !w_after_agent.is_empty() {
        for i in (1..w_after_agent.len()).rev() {
            add_middleware_edge(
                &mut g,
                &node(&w_after_agent[i], "after_agent"),
                &node(&w_after_agent[i - 1], "after_agent"),
                &loop_entry,
                &exit,
                &w_after_agent[i].can_jump_to("after_agent"),
            )?;
        }
        add_middleware_edge(
            &mut g,
            &node(&w_after_agent[0], "after_agent"),
            END,
            &loop_entry,
            &exit,
            &w_after_agent[0].can_jump_to("after_agent"),
        )?;
    }
    g.compile(CompileOpts::default())
}

/// `_chain_tool_call_wrappers`: the first wrapper is outermost.
fn chain_tool_wrappers(ws: Vec<ToolCallWrapper>) -> ToolCallWrapper {
    let mut it = ws.into_iter().rev();
    let mut acc = it.next().expect("one wrapper");
    for outer in it {
        let inner = acc.clone();
        acc = Arc::new(move |req: ToolCallRequest, exec: ToolExecute| {
            let inner = inner.clone();
            let next: ToolExecute = Arc::new(move |r: ToolCallRequest| inner(r, exec.clone()));
            outer(req, next)
        });
    }
    acc
}

/// A system message dict.
pub fn system_message(content: Value) -> Value {
    let mut m = crate::agents::messages::message("system", content);
    m.remove("id");
    Value::Object(m)
}

/// `system_message.content_blocks`: string content as one text block.
pub fn content_blocks(system: Option<&Value>) -> Vec<Value> {
    match system.and_then(|s| s.get("content")) {
        Some(Value::String(s)) if s.is_empty() => Vec::new(),
        Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
        Some(Value::Array(a)) => a
            .iter()
            .map(|b| {
                if let Value::String(s) = b {
                    json!({"type": "text", "text": s})
                } else {
                    b.clone()
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `append_to_system_message(system_message, text)` (`deepagents/middleware/_utils.py`).
pub fn append_to_system(system: Option<&Value>, text: &str) -> Value {
    let mut blocks = content_blocks(system);
    let t = if blocks.is_empty() {
        text.to_string()
    } else {
        format!("\n\n{text}")
    };
    blocks.push(json!({"type": "text", "text": t}));
    system_message(Value::Array(blocks))
}

/// A tool with another description (`tool.model_copy(update={"description": …})`).
pub fn with_description(tool: ToolRef, description: String) -> ToolRef {
    struct Described(ToolRef, String);
    impl Tool for Described {
        fn name(&self) -> &str {
            self.0.name()
        }
        fn description(&self) -> &str {
            &self.1
        }
        fn args_schema(&self) -> &Value {
            self.0.args_schema()
        }
        fn injected(&self) -> &quantum_agent_llm::Injected {
            self.0.injected()
        }
        fn return_direct(&self) -> bool {
            self.0.return_direct()
        }
        fn invoke(
            &self,
            args: Map<String, Value>,
            rt: ToolRuntime,
        ) -> BoxFut<Result<ToolOutput, Fail>> {
            self.0.invoke(args, rt)
        }
    }
    Arc::new(Described(tool, description))
}
