//! `RemoteGraph` (port of `langgraph/pregel/remote.py`, LangGraph 1.2.22, MIT): a graph served
//! by a LangGraph Server, driven through [`quantum_agent_sdk`], that behaves like a local graph and
//! can be a node of a local [`crate::StateGraph`] ([`RemoteGraph::node`]).
//!
//! As a node it does what upstream's does: the parent task's config (thread id, user
//! configurable keys, metadata, tags) goes to the remote run, so the remote thread is the
//! parent's thread id (`if_not_exists="create"`); with a parent streaming `subgraphs`, the
//! remote run streams subgraphs too and its parts are relayed to the parent stream under the
//! task's namespace; an interrupt in the remote run interrupts the parent task; an `error`
//! event fails it (`RemoteException`); a `Command(graph=PARENT)` from the remote becomes a
//! parent command.
//!
//! `stream_events(version="v3")` is [`RemoteGraph::stream_events_v3`] over the SDK's v3
//! thread stream ([`quantum_agent_sdk::thread_stream`]).
//!
//! The sync methods are [`blocking::SyncRemoteGraph`]. Distributed tracing
//! (`distributed_tracing=True`): `stream` / `invoke` / `stream_events_v3` merge the current
//! trace's headers into the request headers (`_merge_tracing_headers`); the "current run tree"
//! is [`RemoteGraphOptions::trace_headers`] or, without one, the headers of the enclosing
//! [`trace_scope`]. `bulk_update_state` raises `NotImplementedError`, as upstream.

pub mod blocking;

use std::pin::Pin;
use std::sync::Arc;

use crate::draw::{DrawEdge, DrawGraph, DrawNode};
use crate::{CVal, Fail, Goto, NodeCtx, NodeFn, NodeInput, NodeOut, ParentCommand, node_fn};
use futures_util::{Stream, StreamExt};
use quantum_agent_sdk::assistants::GetGraphOptions;
use quantum_agent_sdk::runs::RunOptions;
use quantum_agent_sdk::threads::{ThreadGetState, ThreadHistory, ThreadUpdateState};
use quantum_agent_sdk::{ApiKey, Headers, Interrupts, Client, Params, RequestOptions, StreamMode, StreamModes, ThreadState};
use serde::Serialize;
use serde::ser::{SerializeSeq, Serializer};
use serde_json::{Map, Value, json};

const CONF: &str = "configurable";
const INTERRUPT: &str = "__interrupt__";
const NS_SEP: &str = "|";
const PARENT: &str = "__parent__";
/// Internal configurable keys never sent to the server (`_CONF_DROPLIST`).
const CONF_DROPLIST: [&str; 5] = ["checkpoint_map", "checkpoint_id", "checkpoint_ns", "__pregel_task_id", "__pregel_strict_resume"];

/// Errors of a remote graph call.
#[derive(Clone, Debug)]
pub enum RemoteError {
    /// No client (`ValueError: Async client is not initialized…`) or a bad config.
    Value(String),
    /// The SDK call failed.
    Sdk(quantum_agent_sdk::Error),
    /// The remote run sent an `error` event (`RemoteException(data)`).
    Remote(Value),
    /// The remote run was interrupted while called from a parent graph (`GraphInterrupt`).
    Interrupt(Vec<Value>),
    /// The remote run sent `Command(graph=PARENT)` (`ParentCommand`): the command's JSON.
    ParentCommand(Value),
    /// An option the v3 streaming path does not support (`NotImplementedError`).
    NotImplemented(String),
}

impl std::fmt::Display for RemoteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RemoteError::Value(m) => write!(f, "ValueError: {m}"),
            RemoteError::Sdk(e) => write!(f, "{e}"),
            RemoteError::Remote(v) => write!(f, "RemoteException: {v}"),
            RemoteError::Interrupt(i) => write!(f, "GraphInterrupt: {}", Value::Array(i.clone())),
            RemoteError::ParentCommand(c) => write!(f, "ParentCommand: {c}"),
            RemoteError::NotImplemented(m) => write!(f, "NotImplementedError: {m}"),
        }
    }
}

impl std::error::Error for RemoteError {}

impl From<quantum_agent_sdk::Error> for RemoteError {
    fn from(e: quantum_agent_sdk::Error) -> Self {
        RemoteError::Sdk(e)
    }
}

impl RemoteError {
    /// The upstream exception class name.
    pub fn python_name(&self) -> &'static str {
        match self {
            RemoteError::Value(_) => "ValueError",
            RemoteError::Sdk(e) => e.python_name(),
            RemoteError::Remote(_) => "RemoteException",
            RemoteError::Interrupt(_) => "GraphInterrupt",
            RemoteError::ParentCommand(_) => "ParentCommand",
            RemoteError::NotImplemented(_) => "NotImplementedError",
        }
    }

    /// As a node failure in a local graph.
    pub fn into_fail(self) -> Fail {
        match self {
            RemoteError::Interrupt(ints) => Fail::Interrupt(ints.into_iter().map(Arc::new).collect()),
            RemoteError::ParentCommand(c) => Fail::Parent(Box::new(ParentCommand { cmd: command_from_json(&c), graph: PARENT.into() })),
            RemoteError::Remote(v) => Fail::Py("RemoteException", py_repr(&v)),
            RemoteError::Value(m) => Fail::Py("ValueError", m),
            RemoteError::Sdk(e) => Fail::Py(e.python_name(), e.to_string()),
            RemoteError::NotImplemented(m) => Fail::Py("NotImplementedError", m),
        }
    }
}

pub type Result<T, E = RemoteError> = std::result::Result<T, E>;

/// Constructor options (`RemoteGraph(assistant_id, url=…, api_key=…, headers=…, client=…, config=…, name=…)`).
#[derive(Clone, Default)]
pub struct RemoteGraphOptions {
    pub url: Option<String>,
    pub api_key: ApiKey,
    pub headers: Option<Headers>,
    /// Use this client instead of creating one from `url`.
    pub client: Option<Client>,
    /// A `RunnableConfig` merged into every call's config.
    pub config: Option<Value>,
    /// Defaults to the assistant id.
    pub name: Option<String>,
    /// `distributed_tracing=`: send the current trace's headers (see [`trace_scope`]).
    pub distributed_tracing: bool,
    /// The current trace's headers (upstream: `ls.get_current_run_tree().to_headers()`, e.g.
    /// `langsmith-trace` and `baggage`); `None` = those of the enclosing [`trace_scope`].
    pub trace_headers: Option<TraceHeaders>,
}

/// Gives the current trace's propagation headers, if a trace is active.
pub type TraceHeaders = Arc<dyn Fn() -> Option<Headers> + Send + Sync>;

tokio::task_local! {
    static TRACE: Headers;
}

/// Run `fut` with `headers` as the current trace's propagation headers (the Rust stand-in
/// for an active LangSmith run tree): remote graphs with `distributed_tracing` called inside
/// send them.
pub async fn trace_scope<F: std::future::Future>(headers: Headers, fut: F) -> F::Output {
    TRACE.scope(headers, fut).await
}

/// `_merge_tracing_headers`: the trace's headers over `headers`; a `baggage` in both is
/// joined (`"{headers},{trace}"`). Without a current trace, `headers` unchanged.
pub fn merge_tracing_headers(headers: Option<Headers>, trace: Option<Headers>) -> Option<Headers> {
    let Some(mut tracing) = trace else { return headers };
    let Some(mut h) = headers.filter(|h| !h.is_empty()) else { return Some(tracing) };
    if let Some((_, b)) = h.iter().find(|(k, _)| k == "baggage")
        && let Some(slot) = tracing.iter_mut().find(|(k, _)| k == "baggage")
    {
        slot.1 = format!("{b},{}", slot.1);
    }
    for (k, v) in tracing {
        match h.iter_mut().find(|(hk, _)| *hk == k) {
            Some(slot) => slot.1 = v,
            None => h.push((k, v)),
        }
    }
    Some(h)
}

/// What a remote run is given: input values, or a `Command`.
#[derive(Clone, Debug)]
pub enum RemoteInput {
    Value(Value),
    Command(RemoteCommand),
}

impl From<Value> for RemoteInput {
    fn from(v: Value) -> Self {
        RemoteInput::Value(v)
    }
}

/// `langgraph.types.Command` (sent as `asdict(command)`: `goto` defaults to `[]`).
#[derive(Clone, Debug, Default)]
pub struct RemoteCommand {
    pub graph: Option<String>,
    pub update: Option<Value>,
    pub resume: Option<Value>,
    pub goto: Option<Value>,
}

impl RemoteCommand {
    /// `Command(resume=value)`.
    pub fn resume(v: impl Into<Value>) -> Self {
        RemoteCommand { resume: Some(v.into()), ..Default::default() }
    }
}

/// `version=` of `stream`/`invoke`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StreamVersion {
    #[default]
    V1,
    V2,
}

/// Keyword arguments of `stream` / `invoke`.
#[derive(Clone, Default)]
pub struct StreamOptions {
    /// Default `updates` for `stream`; `invoke` uses `values`.
    pub stream_mode: Option<StreamModes>,
    pub subgraphs: bool,
    pub interrupt_before: Option<Interrupts>,
    pub interrupt_after: Option<Interrupts>,
    pub context: Option<Value>,
    pub headers: Option<Headers>,
    pub params: Option<Params>,
    pub version: StreamVersion,
    /// Further `client.runs.stream` arguments (`**kwargs`): `multitask_strategy`, `durability`, ….
    pub run: RunOptions,
}

/// One item of `stream()`, in the shape upstream yields it.
#[derive(Clone, Debug, PartialEq)]
pub enum Chunk {
    /// v1, one mode, no subgraphs: the payload.
    Data(Value),
    /// v1, several modes, no subgraphs: the SSE part `(event, data, id)`.
    Part { event: String, data: Value, id: Option<String> },
    /// v1, one mode, subgraphs: `(ns, data)`.
    NsData(Vec<String>, Value),
    /// v1, several modes, subgraphs: `(ns, mode, data)`.
    NsModeData(Vec<String>, String, Value),
    /// v2: `{type, ns, data, interrupts}`.
    V2 { kind: String, ns: Vec<String>, data: Value, interrupts: Vec<Value> },
}

impl Chunk {
    /// The payload, whatever the shape.
    pub fn data(&self) -> &Value {
        match self {
            Chunk::Data(d) | Chunk::Part { data: d, .. } | Chunk::NsData(_, d) | Chunk::NsModeData(_, _, d) | Chunk::V2 { data: d, .. } => d,
        }
    }
}

impl Serialize for Chunk {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Chunk::Data(d) => d.serialize(s),
            Chunk::Part { event, data, id } => {
                let mut q = s.serialize_seq(Some(3))?;
                q.serialize_element(event)?;
                q.serialize_element(data)?;
                q.serialize_element(id)?;
                q.end()
            }
            Chunk::NsData(ns, d) => (ns, d).serialize(s),
            Chunk::NsModeData(ns, m, d) => (ns, m, d).serialize(s),
            Chunk::V2 { kind, ns, data, interrupts } => json!({"type": kind, "ns": ns, "data": data, "interrupts": interrupts}).serialize(s),
        }
    }
}

/// `invoke(version="v2")`: `GraphOutput(value, interrupts)`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GraphOutput {
    pub value: Value,
    pub interrupts: Vec<Value>,
}

/// What `invoke` returns.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum InvokeOutput {
    V1(Value),
    V2(GraphOutput),
}

/// `PregelTask` of a remote state.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PregelTask {
    pub id: String,
    pub name: String,
    /// Always empty for remote tasks.
    pub path: Vec<Value>,
    pub error: Option<String>,
    /// `Interrupt(value, id)`.
    pub interrupts: Vec<Value>,
    /// A subgraph's snapshot (`subgraphs=True`), or `{"configurable": checkpoint}`.
    pub state: Option<TaskState>,
    pub result: Option<Value>,
}

/// `PregelTask.state`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum TaskState {
    Snapshot(Box<StateSnapshot>),
    Config(Value),
}

/// `StateSnapshot` of a remote thread.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StateSnapshot {
    pub values: Value,
    pub next: Vec<String>,
    /// `{"configurable": {thread_id, checkpoint_ns, checkpoint_id, checkpoint_map}}`.
    pub config: Value,
    pub metadata: Value,
    pub created_at: Option<String>,
    pub parent_config: Option<Value>,
    pub tasks: Vec<PregelTask>,
    pub interrupts: Vec<Value>,
}

/// The parent run's stream, for a remote graph running as a node.
struct ParentStream {
    modes: Vec<String>,
    ctx: NodeCtx,
}

pub type ChunkStream<'a> = Pin<Box<dyn Stream<Item = Result<Chunk>> + Send + 'a>>;

/// A graph on a LangGraph Server, used like a local graph.
#[derive(Clone)]
pub struct RemoteGraph {
    pub assistant_id: String,
    pub name: String,
    pub config: Option<Value>,
    pub distributed_tracing: bool,
    trace_headers: Option<TraceHeaders>,
    client: Option<Client>,
}

impl RemoteGraph {
    /// `RemoteGraph(assistant_id, ...)`: `assistant_id` is an assistant id or a graph name.
    pub fn new(assistant_id: &str, o: RemoteGraphOptions) -> Result<Self> {
        let client = match (o.client, &o.url) {
            (Some(c), _) => Some(c),
            (None, Some(url)) => Some(quantum_agent_sdk::get_client(Some(url), o.api_key, o.headers, None)?),
            (None, None) => None,
        };
        Ok(RemoteGraph {
            assistant_id: assistant_id.to_string(),
            name: o.name.unwrap_or_else(|| assistant_id.to_string()),
            config: o.config,
            distributed_tracing: o.distributed_tracing,
            trace_headers: o.trace_headers,
            client,
        })
    }

    /// The request headers with the current trace's merged in, when `distributed_tracing`.
    fn traced(&self, headers: Option<Headers>) -> Option<Headers> {
        if !self.distributed_tracing {
            return headers;
        }
        let trace = match &self.trace_headers {
            Some(f) => f(),
            None => TRACE.try_with(Clone::clone).ok(),
        };
        merge_tracing_headers(headers, trace)
    }

    fn client(&self) -> Result<&Client> {
        self.client
            .as_ref()
            .ok_or_else(|| RemoteError::Value("Async client is not initialized: please provide `url` or `client` when initializing `RemoteGraph`.".into()))
    }

    /// `copy(update)`: a copy with the given attributes replaced (`assistant_id`, `name`,
    /// `config`, `distributed_tracing`); another key is an error, as upstream's constructor
    /// rejects it (`TypeError`).
    pub fn copy(&self, update: Value) -> Result<Self> {
        let mut c = self.clone();
        let Value::Object(m) = update else { return Err(RemoteError::Value("copy() update must be a dict".into())) };
        for (k, v) in m {
            match k.as_str() {
                "assistant_id" => c.assistant_id = v.as_str().map(String::from).ok_or_else(|| RemoteError::Value("assistant_id must be a str".into()))?,
                "name" => c.name = v.as_str().map(String::from).ok_or_else(|| RemoteError::Value("name must be a str".into()))?,
                "config" => c.config = (!v.is_null()).then_some(v),
                "distributed_tracing" => c.distributed_tracing = v.as_bool().unwrap_or(false),
                other => return Err(RemoteError::Value(format!("RemoteGraph.__init__() got an unexpected keyword argument '{other}'"))),
            }
        }
        Ok(c)
    }

    /// `bulk_update_state` / `abulk_update_state`: not implemented upstream either
    /// (`NotImplementedError`).
    pub async fn bulk_update_state(&self, _config: &Value, _updates: &[(Option<Value>, Option<String>)]) -> Result<Value> {
        Err(RemoteError::NotImplemented(String::new()))
    }

    /// `with_config`: a copy whose config is this one's merged with `config`.
    pub fn with_config(&self, config: Value) -> Self {
        let mut c = self.clone();
        c.config = Some(merge_configs(&[self.config.as_ref(), Some(&config)]));
        c
    }

    /// `get_graph(xray=…)`: `GET /assistants/{id}/graph` as a drawable graph.
    pub async fn get_graph(&self, xray: Value) -> Result<DrawGraph> {
        let g = self.client()?.assistants.get_graph(&self.assistant_id, GetGraphOptions { xray: Some(xray), ..Default::default() }).await?;
        Ok(drawable(&g))
    }

    /// `get_state(config, subgraphs=…)`.
    pub async fn get_state(&self, config: &Value, subgraphs: bool) -> Result<StateSnapshot> {
        let merged = merge_configs(&[self.config.as_ref(), Some(config)]);
        let thread_id = thread_id_of(&merged)?;
        let state = self
            .client()?
            .threads
            .get_state(&thread_id, ThreadGetState { checkpoint: get_checkpoint(Some(&merged)), subgraphs, ..Default::default() })
            .await?;
        Ok(create_state_snapshot(&state))
    }

    /// `get_state_history(config, filter=…, before=…, limit=…)` (limit defaults to 10).
    pub async fn get_state_history(&self, config: &Value, filter: Option<Value>, before: Option<&Value>, limit: Option<i64>) -> Result<Vec<StateSnapshot>> {
        let merged = merge_configs(&[self.config.as_ref(), Some(config)]);
        let thread_id = thread_id_of(&merged)?;
        let states = self
            .client()?
            .threads
            .get_history(
                &thread_id,
                ThreadHistory {
                    limit: Some(limit.filter(|l| *l != 0).unwrap_or(10)),
                    before: get_checkpoint(before),
                    metadata: filter,
                    checkpoint: get_checkpoint(Some(&merged)),
                    ..Default::default()
                },
            )
            .await?;
        Ok(states.iter().map(create_state_snapshot).collect())
    }

    /// `update_state(config, values, as_node=…)`: the new checkpoint's config.
    pub async fn update_state(&self, config: &Value, values: Value, as_node: Option<&str>) -> Result<Value> {
        let merged = merge_configs(&[self.config.as_ref(), Some(config)]);
        let thread_id = thread_id_of(&merged)?;
        let r = self
            .client()?
            .threads
            .update_state(&thread_id, values, ThreadUpdateState { as_node: as_node.map(String::from), checkpoint: get_checkpoint(Some(&merged)), ..Default::default() })
            .await?;
        Ok(config_of(&r.checkpoint.raw))
    }

    /// `stream(input, config, …)`: create a run (on `config.configurable.thread_id`, created if
    /// missing) and yield its parts in upstream's shapes.
    pub fn stream<'a>(&'a self, input: RemoteInput, config: Option<Value>, o: StreamOptions) -> ChunkStream<'a> {
        self.stream_inner(input, config, o, None)
    }

    /// `invoke(input, config, …)`: the last `values` payload (v1), or `GraphOutput` (v2);
    /// `None` if the run sent no values.
    pub async fn invoke(&self, input: RemoteInput, config: Option<Value>, o: StreamOptions) -> Result<Option<InvokeOutput>> {
        self.invoke_inner(input, config, o, None).await
    }

    async fn invoke_inner(&self, input: RemoteInput, config: Option<Value>, o: StreamOptions, parent: Option<ParentStream>) -> Result<Option<InvokeOutput>> {
        let version = o.version;
        let o = StreamOptions { stream_mode: Some(StreamModes::One(StreamMode::Values)), ..o };
        let mut s = self.stream_inner(input, config, o, parent);
        let mut last = None;
        while let Some(c) = s.next().await {
            last = Some(c?);
        }
        Ok(last.map(|c| match (version, c) {
            (StreamVersion::V2, Chunk::V2 { data, interrupts, .. }) => InvokeOutput::V2(GraphOutput { value: data, interrupts }),
            (_, c) => InvokeOutput::V1(c.data().clone()),
        }))
    }

    fn stream_inner<'a>(&'a self, input: RemoteInput, config: Option<Value>, o: StreamOptions, parent: Option<ParentStream>) -> ChunkStream<'a> {
        Box::pin(async_stream(move |tx| async move {
            let client = self.client()?;
            let merged = merge_configs(&[self.config.as_ref(), config.as_ref()]);
            let mut sanitized = sanitize_config(&merged);
            let (stream_modes, requested, req_single) = get_stream_modes(o.stream_mode.as_ref(), parent.as_ref().map(|p| p.modes.as_slice()));
            let (input, command) = match input {
                RemoteInput::Value(v) => (Some(v), None),
                RemoteInput::Command(c) => (None, Some(c)),
            };
            let thread_id = sanitized.get_mut(CONF).and_then(Value::as_object_mut).and_then(|c| c.shift_remove("thread_id")).and_then(|v| v.as_str().map(String::from));
            let caller_ns: Option<Vec<String>> = config
                .as_ref()
                .and_then(|c| c.get(CONF))
                .and_then(|c| c.get("checkpoint_ns"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|s| s.split(NS_SEP).map(String::from).collect());
            let run = RunOptions {
                input,
                command: command.map(|c| quantum_agent_sdk::Command {
                    goto: Some(c.goto.unwrap_or_else(|| json!([]))),
                    update: c.update,
                    resume: c.resume,
                }),
                config: Some(sanitized),
                context: o.context.clone(),
                stream_mode: Some(StreamModes::Many(stream_modes)),
                interrupt_before: o.interrupt_before.clone(),
                interrupt_after: o.interrupt_after.clone(),
                stream_subgraphs: o.subgraphs || parent.is_some(),
                if_not_exists: Some(quantum_agent_sdk::IfNotExists::Create),
                request: RequestOptions { headers: self.traced(o.headers.clone()), params: o.params.clone() },
                ..o.run.clone()
            };
            let mut parts = client.runs.stream(thread_id.as_deref(), &self.assistant_id, run);
            while let Some(part) = parts.next().await {
                let part = part?;
                let (mode, mut ns): (String, Vec<String>) = match part.event.split_once(NS_SEP) {
                    Some((m, rest)) => (m.to_string(), rest.split(NS_SEP).map(String::from).collect()),
                    None => (part.event.clone(), Vec::new()),
                };
                if mode == "command" && part.data.get("graph").and_then(Value::as_str) == Some(PARENT) {
                    return Err(RemoteError::ParentCommand(part.data));
                }
                if let Some(cns) = &caller_ns {
                    ns = cns.iter().cloned().chain(ns).collect();
                }
                if let Some(p) = &parent
                    && p.modes.contains(&mode)
                {
                    p.ctx.forward_stream_part(ns.clone(), &mode, part.data.clone());
                }
                if part.event.starts_with("updates") {
                    if let Some(ints) = part.data.get(INTERRUPT)
                        && caller_ns.is_some()
                    {
                        let ints = match ints {
                            Value::Array(a) => a.iter().map(interrupt_of).collect(),
                            other => vec![interrupt_of(other)],
                        };
                        return Err(RemoteError::Interrupt(ints));
                    }
                } else if part.event.starts_with("error") {
                    return Err(RemoteError::Remote(part.data));
                }
                if !requested.contains(&mode) {
                    continue;
                }
                if !o.subgraphs && part.event.contains(NS_SEP) && mode != "messages" {
                    continue;
                }
                let data = if part.event.starts_with("messages") { as_tuple(part.data) } else { part.data };
                let chunk = match o.version {
                    StreamVersion::V2 => {
                        let mut data = data;
                        let ints = match (&*mode, &mut data) {
                            ("values", Value::Object(m)) => match m.shift_remove(INTERRUPT) {
                                Some(Value::Array(a)) => a.iter().map(interrupt_of).collect(),
                                _ => Vec::new(),
                            },
                            _ => Vec::new(),
                        };
                        Chunk::V2 { kind: mode, ns, data, interrupts: ints }
                    }
                    StreamVersion::V1 if o.subgraphs => {
                        if req_single {
                            Chunk::NsData(ns, data)
                        } else {
                            Chunk::NsModeData(ns, mode, data)
                        }
                    }
                    StreamVersion::V1 if req_single => Chunk::Data(data),
                    StreamVersion::V1 => Chunk::Part { event: part.event, data, id: part.id },
                };
                if tx.send(Ok(chunk)).is_err() {
                    return Ok(());
                }
            }
            Ok(())
        }))
    }

    /// The options that make [`RemoteGraph::node`] a subgraph node, as upstream treats a
    /// `RemoteGraph` added with `add_node` (`find_subgraph_pregel`): its tasks report their
    /// namespace as `state` in checkpoints and streams, and `get_state(subgraphs=True)` asks the
    /// server for the run under that namespace. Use with `StateGraph::add_node_with`.
    pub fn node_opts(self: &Arc<Self>) -> crate::NodeOpts {
        crate::NodeOpts { subgraph_protocol: Some(Arc::new(RemoteSubgraph(self.clone()))), ..Default::default() }
    }

    /// This remote graph as a node of a local graph (`graph.add_node(remote_graph)`). The node
    /// invokes the remote graph with the parent state and the task's config, and returns the
    /// remote output values as its update. Add it with [`RemoteGraph::node_opts`] so the parent
    /// sees it as a subgraph.
    pub fn node(self: &Arc<Self>) -> NodeFn {
        let this = self.clone();
        node_fn(move |input: NodeInput, ctx: NodeCtx| {
            let this = this.clone();
            async move {
                let value = match &input {
                    NodeInput::State(s) => Value::Object(s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect()),
                    NodeInput::Arg(a) => (**a).clone(),
                };
                let config = task_config(&ctx);
                let parent = ctx
                    .subgraph_stream_modes()
                    .map(|modes| ParentStream { modes: modes.iter().map(|m| m.as_str().to_string()).collect(), ctx: ctx.clone() });
                let out = this.invoke_inner(RemoteInput::Value(value), Some(config), StreamOptions::default(), parent).await.map_err(RemoteError::into_fail)?;
                let update = match out {
                    Some(InvokeOutput::V1(Value::Object(m))) => m.into_iter().map(|(k, v)| (k, CVal::json(v))).collect(),
                    Some(InvokeOutput::V1(Value::Null)) | None => Vec::new(),
                    Some(other) => {
                        return Err(Fail::Py("InvalidUpdateError", format!("Expected dict, got {}", serde_json::to_string(&other).unwrap_or_default())));
                    }
                };
                Ok::<NodeOut, Fail>(NodeOut::Update(update))
            }
        })
    }
}

struct RemoteSubgraph(Arc<RemoteGraph>);

impl crate::SubgraphProtocol for RemoteSubgraph {
    fn get_state(&self, thread: String, checkpoint_ns: String) -> crate::BoxFut<std::result::Result<crate::StateSnapshot, Fail>> {
        let g = self.0.clone();
        Box::pin(async move {
            let config = json!({"configurable": {"thread_id": thread, "checkpoint_ns": checkpoint_ns}});
            let snap = g.get_state(&config, true).await.map_err(RemoteError::into_fail)?;
            // upstream `_create_state_snapshot` reads `state["checkpoint"]["thread_id"]`: a thread
            // with no checkpoint under this namespace fails there (UPSTREAM-FINDINGS.md #13)
            if snap.config["configurable"]["thread_id"].is_null() {
                return Err(Fail::Py("TypeError", "'NoneType' object is not subscriptable".into()));
            }
            Ok(engine_snapshot(&snap))
        })
    }
}

/// A remote `StateSnapshot` as the engine's.
fn engine_snapshot(s: &StateSnapshot) -> crate::StateSnapshot {
    let conf = |c: &Value, k: &str| c["configurable"][k].as_str().map(String::from);
    let tasks = s
        .tasks
        .iter()
        .map(|t| crate::SnapshotTask {
            id: t.id.clone(),
            name: t.name.clone(),
            path: String::new(),
            error: t.error.clone(),
            interrupts: t.interrupts.iter().cloned().map(Arc::new).collect(),
            state: t.state.as_ref().map(|st| match st {
                TaskState::Snapshot(sub) => crate::TaskState::Snapshot(Box::new(engine_snapshot(sub))),
                TaskState::Config(c) => crate::TaskState::Ns(conf(c, "checkpoint_ns").unwrap_or_default()),
            }),
            result: t.result.as_ref().and_then(Value::as_object).map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        })
        .collect();
    crate::StateSnapshot {
        values: s.values.as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), CVal::json(v.clone()))).collect()).unwrap_or_default(),
        next: s.next.clone(),
        checkpoint_id: conf(&s.config, "checkpoint_id"),
        checkpoint_ns: conf(&s.config, "checkpoint_ns").unwrap_or_default(),
        metadata: Some(s.metadata.clone()),
        parent_checkpoint_id: s.parent_config.as_ref().and_then(|p| conf(p, "checkpoint_id")),
        tasks,
        interrupts: s.interrupts.iter().cloned().map(Arc::new).collect(),
        created_at: s.created_at.clone(),
    }
}

/// `stream_events(version="v3")` keyword arguments.
#[derive(Clone, Default)]
pub struct StreamEventsOptions {
    /// Rejected (`NotImplementedError`), as upstream.
    pub interrupt_before: Option<Interrupts>,
    /// Rejected (`NotImplementedError`), as upstream.
    pub interrupt_after: Option<Interrupts>,
    pub headers: Option<Headers>,
    /// `run.start`'s `metadata`.
    pub metadata: Option<Value>,
}

/// `_AsyncRemoteGraphRunStream`: a remote run on the v3 thread stream, with the local
/// `GraphRunStream` surface (`output`, `interrupted`, `interrupts`, `values`, `extensions`,
/// raw events, `abort`).
pub struct RemoteRunStream {
    client: Client,
    sdk: quantum_agent_sdk::thread_stream::ThreadStream,
    pub run_id: String,
}

impl RemoteRunStream {
    /// The underlying SDK thread stream.
    pub fn sdk(&self) -> &quantum_agent_sdk::thread_stream::ThreadStream {
        &self.sdk
    }
    /// `await run.output()`: the final state values.
    pub async fn output(&self) -> Result<Value> {
        Ok(self.sdk.output().await?)
    }
    /// `await run.interrupted()` (non-blocking snapshot).
    pub fn interrupted(&self) -> bool {
        self.sdk.interrupted()
    }
    /// `await run.interrupts()` (non-blocking snapshot).
    pub fn interrupts(&self) -> Vec<quantum_agent_sdk::thread_stream::InterruptPayload> {
        self.sdk.interrupts()
    }
    /// `run.values`: state snapshots.
    pub fn values(&self) -> quantum_agent_sdk::thread_stream::EventStream {
        self.sdk.values()
    }
    /// `run.messages`: one chat-model stream per root message.
    pub fn messages(&self) -> quantum_agent_sdk::projections::ItemStream<quantum_agent_sdk::chat_stream::ChatModelStream> {
        self.sdk.messages()
    }
    /// `run.tool_calls`: tool executions (the `tools` channel).
    pub fn tool_calls(&self) -> quantum_agent_sdk::projections::ItemStream<quantum_agent_sdk::projections::ToolCallHandle> {
        self.sdk.tool_calls()
    }
    /// `run.subgraphs`: the direct child invocations.
    pub fn subgraphs(&self) -> quantum_agent_sdk::projections::ItemStream<quantum_agent_sdk::projections::ScopedStreamHandle> {
        self.sdk.subgraphs()
    }
    /// `run.extensions[name]` (`_ProjectionRegistry`): `values` is [`Self::values`];
    /// `updates` / `checkpoints` / `tasks` / `custom` yield the decoded `params.data`; any other
    /// name is a custom extension (`thread.extensions[name]`: the named events' data). The
    /// typed `messages` / `tool_calls` / `subgraphs` are [`Self::messages`] etc.
    pub fn extension(&self, name: &str) -> Result<quantum_agent_sdk::thread_stream::EventStream> {
        match name {
            "values" => Ok(self.sdk.values()),
            "updates" | "checkpoints" | "tasks" | "custom" => Ok(self.sdk.channel_data(name)),
            "messages" | "tool_calls" | "subgraphs" => Err(RemoteError::Value(format!("run.extensions['{name}'] is a typed projection: use run.{name}()"))),
            other => Ok(self.sdk.extension(other)?),
        }
    }
    /// The extension names (`iter(run.extensions)`).
    pub const EXTENSIONS: [&'static str; 8] = ["values", "messages", "tool_calls", "subgraphs", "updates", "checkpoints", "tasks", "custom"];
    /// `async for e in run`: every raw event.
    pub fn events(&self) -> quantum_agent_sdk::thread_stream::EventStream {
        self.sdk.events()
    }
    /// `abort()`: cancel the remote run (no wait) and close the stream.
    pub async fn abort(&self) {
        let _ = self
            .client
            .runs
            .cancel(self.sdk.thread_id(), &self.run_id, quantum_agent_sdk::runs::RunCancel::default())
            .await;
        self.sdk.close().await;
    }
    /// `__aexit__`.
    pub async fn close(&self) {
        self.sdk.close().await;
    }
}

impl RemoteGraph {
    /// `astream_events(input, config, version="v3")` (entered): start the run on the v3 thread
    /// stream of `config.configurable.thread_id` (a new thread without one). A `Command` input
    /// must be `Command(resume=…)`: the server resumes an interrupted thread with it.
    pub async fn stream_events_v3(&self, input: RemoteInput, config: Option<Value>, o: StreamEventsOptions) -> Result<RemoteRunStream> {
        for (name, set) in [("interrupt_before", o.interrupt_before.is_some()), ("interrupt_after", o.interrupt_after.is_some())] {
            if set {
                return Err(RemoteError::NotImplemented(format!("RemoteGraph.stream_events(version='v3') does not support `{name}=`.")));
            }
        }
        let client = self.client()?.clone();
        let mut sanitized = sanitize_config(&merge_configs(&[self.config.as_ref(), config.as_ref()]));
        let thread_id = sanitized.get_mut(CONF).and_then(Value::as_object_mut).and_then(|c| c.shift_remove("thread_id")).and_then(|v| v.as_str().map(String::from));
        let input = match input {
            RemoteInput::Value(v) => v,
            RemoteInput::Command(c) => {
                if c.goto.as_ref().is_some_and(truthy) || c.update.as_ref().is_some_and(truthy) {
                    return Err(RemoteError::NotImplemented(
                        "RemoteGraph v3 streaming supports `Command(resume=...)` only; `goto` / `update` are not supported by the v3 `run.start` path.".into(),
                    ));
                }
                c.resume.unwrap_or(Value::Null)
            }
        };
        let sdk = client.threads.stream(
            thread_id.as_deref(),
            &self.assistant_id,
            quantum_agent_sdk::thread_stream::ThreadStreamOptions { headers: self.traced(o.headers.clone()), ..Default::default() },
        );
        let r = match sdk.run_start(Some(input), Some(sanitized), o.metadata.clone(), None).await {
            Ok(r) => r,
            Err(e) => {
                sdk.close().await;
                return Err(e.into());
            }
        };
        let run_id = r.get("run_id").and_then(Value::as_str).unwrap_or_default().to_string();
        Ok(RemoteRunStream { client, sdk, run_id })
    }
}

/// A channel-backed stream from an async block that sends items.
fn async_stream<'a, F, Fut>(f: F) -> impl Stream<Item = Result<Chunk>> + Send + 'a
where
    F: FnOnce(tokio::sync::mpsc::UnboundedSender<Result<Chunk>>) -> Fut + Send + 'a,
    Fut: std::future::Future<Output = Result<()>> + Send + 'a,
{
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let err_tx = tx.clone();
    let producer = async move {
        if let Err(e) = f(tx).await {
            let _ = err_tx.send(Err(e));
        }
    };
    // drive the producer while the consumer polls: merge the producer (no items) with the receiver
    let prod = futures_util::stream::once(producer).filter_map(|_| async { None });
    let recv = futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|x| (x, rx)) });
    futures_util::stream::select(prod, recv)
}

/// The config a parent task gives its node (`RunnableConfig` of the task), as far as it reaches
/// the remote run: upstream's task config also has callables, the checkpointer, checkpoint
/// addressing and the task id, which `_sanitize_config` drops; what is left is the task
/// metadata, the thread id and (on a resumed task) `__pregel_resuming`.
/// `langgraph_triggers`/`langgraph_path` assume a pull task reached by an edge
/// (`branch:to:<node>`), which is what the engine schedules for `add_edge` destinations.
pub fn task_config(ctx: &NodeCtx) -> Value {
    let info = ctx.info();
    let mut conf = Map::new();
    conf.insert("thread_id".into(), json!(info.thread_id));
    conf.insert("checkpoint_ns".into(), json!(info.checkpoint_ns));
    if ctx.env().is_some_and(|e| e.resuming) {
        conf.insert("__pregel_resuming".into(), json!(true));
    }
    json!({
        "configurable": conf,
        "metadata": {
            "thread_id": info.thread_id,
            "langgraph_step": info.step,
            "langgraph_node": info.node,
            "langgraph_triggers": [format!("branch:to:{}", info.node)],
            "langgraph_path": ["__pregel_pull", info.node],
            "langgraph_checkpoint_ns": info.checkpoint_ns,
        },
    })
}

// ------------------------------------------------------------------------------ helpers

/// `merge_configs` (`langgraph._internal._config`): falsy values skipped; `metadata` and
/// `configurable` merged one level, `tags` concatenated, other keys replaced.
pub fn merge_configs(configs: &[Option<&Value>]) -> Value {
    let mut base = Map::new();
    for c in configs.iter().flatten() {
        let Some(c) = c.as_object() else { continue };
        for (k, v) in c {
            if !truthy(v) {
                continue;
            }
            match k.as_str() {
                "metadata" | CONF => {
                    let mut m = base.get(k).and_then(Value::as_object).cloned().unwrap_or_default();
                    if let Some(new) = v.as_object() {
                        for (nk, nv) in new {
                            m.insert(nk.clone(), nv.clone());
                        }
                    }
                    base.insert(k.clone(), Value::Object(m));
                }
                "tags" => {
                    let mut t = base.get(k).and_then(Value::as_array).cloned().unwrap_or_default();
                    t.extend(v.as_array().cloned().unwrap_or_default());
                    base.insert(k.clone(), Value::Array(t));
                }
                _ => {
                    base.insert(k.clone(), v.clone());
                }
            }
        }
    }
    base.entry(CONF.to_string()).or_insert_with(|| json!({}));
    Value::Object(base)
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `_sanitize_config_value`: primitives, and dicts/lists of them; anything else is dropped.
fn sanitize_value(v: &Value) -> Option<Value> {
    match v {
        Value::Null => None,
        Value::Object(o) => Some(Value::Object(o.iter().filter_map(|(k, x)| sanitize_value(x).map(|x| (k.clone(), x))).collect())),
        Value::Array(a) => Some(Value::Array(a.iter().filter_map(sanitize_value).collect())),
        other => Some(other.clone()),
    }
}

/// `_sanitize_config`: `recursion_limit`, string `tags`, sanitized `metadata` and
/// `configurable` (minus checkpoint addressing and task-internal keys).
pub fn sanitize_config(config: &Value) -> Value {
    let mut out = Map::new();
    if let Some(r) = config.get("recursion_limit") {
        out.insert("recursion_limit".into(), r.clone());
    }
    if let Some(Value::Array(tags)) = config.get("tags") {
        out.insert("tags".into(), Value::Array(tags.iter().filter(|t| t.is_string()).cloned().collect()));
    }
    if let Some(Value::Object(m)) = config.get("metadata") {
        out.insert("metadata".into(), Value::Object(m.iter().filter_map(|(k, v)| sanitize_value(v).map(|v| (k.clone(), v))).collect()));
    }
    if let Some(Value::Object(c)) = config.get(CONF) {
        out.insert(
            CONF.into(),
            Value::Object(c.iter().filter(|(k, _)| !CONF_DROPLIST.contains(&k.as_str())).filter_map(|(k, v)| sanitize_value(v).map(|v| (k.clone(), v))).collect()),
        );
    }
    Value::Object(out)
}

/// `_get_stream_modes`: (modes sent, modes requested, a single mode was requested). `updates`
/// is always sent (interrupts are seen there), `messages` is sent as `messages-tuple`, `events`
/// is dropped; the parent's modes are added.
fn get_stream_modes(stream_mode: Option<&StreamModes>, parent: Option<&[String]>) -> (Vec<StreamMode>, Vec<String>, bool) {
    let (mut updated, single): (Vec<String>, bool) = match stream_mode {
        Some(StreamModes::One(m)) => (vec![m.as_str().to_string()], true),
        Some(StreamModes::Many(ms)) if !ms.is_empty() => (ms.iter().map(|m| m.as_str().to_string()).collect(), false),
        _ => (vec!["updates".to_string()], true),
    };
    let mut requested = updated.clone();
    if let Some(p) = parent {
        updated.extend(p.iter().cloned());
    }
    if let Some(i) = updated.iter().position(|m| m == "messages") {
        updated.remove(i);
        updated.push("messages-tuple".into());
    }
    if let Some(i) = requested.iter().position(|m| m == "messages-tuple") {
        requested.remove(i);
        requested.push("messages".into());
    }
    if !updated.iter().any(|m| m == "updates") {
        updated.push("updates".into());
    }
    if let Some(i) = updated.iter().position(|m| m == "events") {
        updated.remove(i);
    }
    (updated.iter().filter_map(|m| StreamMode::parse(m)).collect(), requested, single)
}

/// `tuple(data)` of a `messages` payload: a dict becomes its keys.
fn as_tuple(v: Value) -> Value {
    match v {
        Value::Object(o) => Value::Array(o.keys().map(|k| json!(k)).collect()),
        other => other,
    }
}

/// `Interrupt(**i)`: `{value, id}`.
fn interrupt_of(v: &Value) -> Value {
    json!({"value": v.get("value").cloned().unwrap_or(Value::Null), "id": v.get("id").cloned().unwrap_or(Value::Null)})
}

fn thread_id_of(merged: &Value) -> Result<String> {
    merged
        .get(CONF)
        .and_then(|c| c.get("thread_id"))
        .and_then(Value::as_str)
        .map(String::from)
        .ok_or_else(|| RemoteError::Value("config.configurable.thread_id is required".into()))
}

/// `_get_checkpoint`: the checkpoint address keys of a config's `configurable`.
fn get_checkpoint(config: Option<&Value>) -> Option<Value> {
    let conf = config?.get(CONF)?.as_object()?;
    let mut cp = Map::new();
    for k in ["thread_id", "checkpoint_ns", "checkpoint_id", "checkpoint_map"] {
        if let Some(v) = conf.get(k) {
            cp.insert(k.into(), v.clone());
        }
    }
    (!cp.is_empty()).then_some(Value::Object(cp))
}

/// `_get_config`: a checkpoint address as a `RunnableConfig`.
fn config_of(cp: &Value) -> Value {
    json!({"configurable": {
        "thread_id": cp.get("thread_id").cloned().unwrap_or(Value::Null),
        "checkpoint_ns": cp.get("checkpoint_ns").cloned().unwrap_or(Value::Null),
        "checkpoint_id": cp.get("checkpoint_id").cloned().unwrap_or(Value::Null),
        "checkpoint_map": cp.get("checkpoint_map").cloned().filter(|m| !m.is_null()).unwrap_or_else(|| json!({})),
    }})
}

/// `_create_state_snapshot`.
pub fn create_state_snapshot(state: &ThreadState) -> StateSnapshot {
    let raw = &state.raw;
    let tasks: Vec<PregelTask> = raw
        .get("tasks")
        .and_then(Value::as_array)
        .map(|ts| {
            ts.iter()
                .map(|t| {
                    let st = t.get("state").filter(|s| truthy(s));
                    let cp = t.get("checkpoint").filter(|c| truthy(c));
                    PregelTask {
                        id: t.get("id").and_then(Value::as_str).unwrap_or_default().into(),
                        name: t.get("name").and_then(Value::as_str).unwrap_or_default().into(),
                        path: Vec::new(),
                        error: t.get("error").filter(|e| truthy(e)).map(|e| e.as_str().map_or_else(|| e.to_string(), String::from)),
                        interrupts: t.get("interrupts").and_then(Value::as_array).map(|a| a.iter().map(interrupt_of).collect()).unwrap_or_default(),
                        state: match (st, cp) {
                            (Some(s), _) => Some(TaskState::Snapshot(Box::new(create_state_snapshot(&ThreadState::from_value(s.clone()))))),
                            (None, Some(c)) => Some(TaskState::Config(json!({ "configurable": c }))),
                            _ => None,
                        },
                        result: t.get("result").cloned().filter(|r| !r.is_null()),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let interrupts = tasks.iter().flat_map(|t| t.interrupts.clone()).collect();
    StateSnapshot {
        values: raw.get("values").cloned().unwrap_or(Value::Null),
        next: state.next.clone(),
        config: config_of(raw.get("checkpoint").unwrap_or(&Value::Null)),
        metadata: raw.get("metadata").cloned().unwrap_or(Value::Null),
        created_at: state.created_at.clone(),
        parent_config: raw.get("parent_checkpoint").filter(|p| truthy(p)).map(config_of),
        tasks,
        interrupts,
    }
}

/// `get_graph`'s drawable graph from the server's JSON.
pub fn drawable(g: &Value) -> DrawGraph {
    let mut out = DrawGraph::default();
    for n in g.get("nodes").and_then(Value::as_array).into_iter().flatten() {
        let id = match n.get("id") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        let data = n.get("data");
        let name = match n.get("name").filter(|x| !x.is_null()) {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => match data {
                Some(Value::Object(d)) => d.get("name").and_then(Value::as_str).map(String::from).unwrap_or_else(|| id.clone()),
                _ => id.clone(),
            },
        };
        let metadata = n.get("metadata").and_then(Value::as_object).cloned();
        out.nodes.insert(id.clone(), DrawNode { id, name, metadata });
    }
    for e in g.get("edges").and_then(Value::as_array).into_iter().flatten() {
        out.edges.push(DrawEdge {
            source: e.get("source").and_then(Value::as_str).unwrap_or_default().into(),
            target: e.get("target").and_then(Value::as_str).unwrap_or_default().into(),
            data: e.get("data").and_then(Value::as_str).map(String::from),
            conditional: e.get("conditional").and_then(Value::as_bool).unwrap_or(false),
        });
    }
    out
}

/// A `Command` JSON (from a remote `command` event) as an engine command for the parent.
fn command_from_json(c: &Value) -> crate::Command {
    let update = match c.get("update") {
        Some(Value::Object(m)) => m.iter().map(|(k, v)| (k.clone(), CVal::json(v.clone()))).collect(),
        Some(Value::Array(pairs)) => pairs
            .iter()
            .filter_map(|p| match p.as_array().map(Vec::as_slice) {
                Some([k, v]) => k.as_str().map(|k| (k.to_string(), CVal::json(v.clone()))),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let one = |g: &Value| -> Option<Goto> {
        match g {
            Value::String(s) if s == crate::END => Some(Goto::End),
            Value::String(s) => Some(Goto::Node(s.clone())),
            Value::Object(o) => Some(Goto::Send {
                node: o.get("node").and_then(Value::as_str).unwrap_or_default().into(),
                arg: o.get("arg").or_else(|| o.get("input")).cloned().unwrap_or(Value::Null),
            }),
            _ => None,
        }
    };
    let (goto, goto_form) = match c.get("goto") {
        Some(Value::Array(a)) => (a.iter().filter_map(one).collect(), crate::GotoForm::List),
        Some(Value::Null) | None => (Vec::new(), crate::GotoForm::Auto),
        Some(g) => (one(g).into_iter().collect(), crate::GotoForm::One),
    };
    let update_dict = matches!(c.get("update"), Some(Value::Object(_)));
    crate::Command { update, goto, parent: true, goto_form, update_dict }
}

/// Python `repr` of a JSON payload, as `str(RemoteException(data))` shows it.
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => crate::py_str_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", crate::py_str_repr(k), py_repr(v))).collect::<Vec<_>>().join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracing_headers() {
        let h = |xs: &[(&str, &str)]| -> Headers { xs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect() };
        assert_eq!(merge_tracing_headers(Some(h(&[("a", "1")])), None), Some(h(&[("a", "1")])));
        assert_eq!(merge_tracing_headers(None, Some(h(&[("langsmith-trace", "t")]))), Some(h(&[("langsmith-trace", "t")])));
        let m = merge_tracing_headers(Some(h(&[("baggage", "x=1"), ("a", "1")])), Some(h(&[("langsmith-trace", "t"), ("baggage", "y=2")])));
        assert_eq!(m, Some(h(&[("baggage", "x=1,y=2"), ("a", "1"), ("langsmith-trace", "t")])));
    }

    #[tokio::test]
    async fn trace_scope_feeds_remote_graph() {
        let rg = RemoteGraph::new("g", RemoteGraphOptions { distributed_tracing: true, ..Default::default() }).unwrap();
        assert_eq!(rg.traced(None), None);
        let got = trace_scope(vec![("langsmith-trace".into(), "t".into())], async { rg.traced(None) }).await;
        assert_eq!(got, Some(vec![("langsmith-trace".to_string(), "t".to_string())]));
        let off = RemoteGraph::new("g", RemoteGraphOptions::default()).unwrap();
        assert_eq!(trace_scope(vec![("k".into(), "v".into())], async { off.traced(None) }).await, None);
    }

    #[test]
    fn merge_and_sanitize() {
        let a = json!({"configurable": {"x": 1}, "tags": ["a"], "metadata": {"m": 1}, "recursion_limit": 7});
        let b = json!({"configurable": {"thread_id": "t", "checkpoint_ns": "n:1", "__pregel_task_id": "x", "k": [1, null]}, "tags": ["b"], "metadata": {}});
        let m = merge_configs(&[Some(&a), Some(&b)]);
        assert_eq!(m["tags"], json!(["a", "b"]));
        assert_eq!(m["configurable"], json!({"x": 1, "thread_id": "t", "checkpoint_ns": "n:1", "__pregel_task_id": "x", "k": [1, null]}));
        let s = sanitize_config(&m);
        assert_eq!(s["configurable"], json!({"x": 1, "thread_id": "t", "k": [1]}));
        assert_eq!(s["recursion_limit"], json!(7));
        assert_eq!(merge_configs(&[None]), json!({"configurable": {}}));
    }

    #[test]
    fn stream_modes() {
        let (sent, req, single) = get_stream_modes(None, None);
        assert_eq!((sent, req, single), (vec![StreamMode::Updates], vec!["updates".to_string()], true));
        let (sent, req, single) = get_stream_modes(Some(&StreamModes::Many(vec![StreamMode::Messages, StreamMode::Values])), Some(&["custom".to_string()]));
        assert_eq!(sent, vec![StreamMode::Values, StreamMode::Custom, StreamMode::MessagesTuple, StreamMode::Updates]);
        assert_eq!(req, vec!["messages".to_string(), "values".to_string()]);
        assert!(!single);
    }

    #[test]
    fn snapshot_shape() {
        let st = ThreadState::from_value(json!({
            "values": {"a": 1}, "next": ["n"], "metadata": {"step": 1}, "created_at": "t",
            "checkpoint": {"thread_id": "t", "checkpoint_ns": "", "checkpoint_id": "c"},
            "parent_checkpoint": null,
            "tasks": [{"id": "i", "name": "n", "error": null, "interrupts": [{"value": 1, "id": "x"}], "checkpoint": {"checkpoint_ns": "n:i"}, "state": null}],
        }));
        let s = create_state_snapshot(&st);
        assert_eq!(s.config["configurable"]["checkpoint_map"], json!({}));
        assert_eq!(s.interrupts, vec![json!({"value": 1, "id": "x"})]);
        assert_eq!(s.tasks[0].state, Some(TaskState::Config(json!({"configurable": {"checkpoint_ns": "n:i"}}))));
        assert!(s.parent_config.is_none());
    }

    #[test]
    fn drawable_names() {
        let g = drawable(&json!({"nodes": [{"id": "a", "data": {"name": "A"}}, {"id": 2, "name": "two"}, {"id": "c", "data": "x"}], "edges": [{"source": "a", "target": "c", "conditional": true}]}));
        let names: Vec<&str> = g.nodes.values().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["A", "two", "c"]);
        assert!(g.edges[0].conditional);
    }
}
