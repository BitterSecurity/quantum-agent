//! `StateGraph`: build a graph from Rust node functions and compile it
//! (`langgraph/graph/state.py`, `graph/_branch.py`).
//!
//! Nodes are async functions `(NodeInput, NodeCtx) -> Result<NodeOut, Fail>`; a node returns
//! a state update or a [`Command`]. Conditional edges are path functions over a [`StateView`]:
//! the state as the source task sees it, i.e. the current channels with only that task's own
//! writes applied (upstream `local_read`, `fresh=True`).

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use serde_json::{Value, json};

use crate::base::*;
use crate::cache::BaseCache;
pub use crate::checkpoint::value::BoxFut;
use crate::types::CachePolicy;
use crate::channels::*;


/// A state update, in the order the node produced it: (key, value). Keys the node may not
/// write are dropped, as upstream `_get_updates` does.
pub type Update = Vec<(String, CVal)>;

/// `Command(update=…, goto=…, graph=…)` returned by a node (`types.py`).
#[derive(Clone, Debug, Default)]
pub struct Command {
    pub update: Update,
    pub goto: Vec<Goto>,
    /// `Command.PARENT`: apply in the parent graph.
    pub parent: bool,
    /// How `goto` was given. Upstream keeps the Python value (`goto="x"`, `goto=Send(…)`,
    /// `goto=[…]`, `goto=(…)`); routing treats them alike, but `_combine_tool_outputs` merges
    /// only parent commands whose `goto` is a `list` of `Send`s.
    pub goto_form: GotoForm,
    /// `update={}` given explicitly (a dict, even empty) rather than the default `update=None`.
    /// An empty `update` with this unset is `None` (`ToolNode` then skips its `ToolMessage`
    /// check, as upstream does only for `None`).
    pub update_dict: bool,
}

/// The Python shape of `Command.goto` ([`Command::goto_form`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GotoForm {
    /// Not stated: the default `()` when `goto` is empty, else a `list`.
    #[default]
    Auto,
    /// A single node name or `Send` (`goto="x"`, `goto=Send(…)`).
    One,
    /// A `list` (`goto=["x", Send(…)]`).
    List,
    /// A `tuple` (`goto=("x",)`).
    Tuple,
}

impl Command {
    /// `Command(update=…, goto=…)` with the given goto shape.
    pub fn new(update: Update, goto: Vec<Goto>) -> Self {
        Command { update, goto, ..Default::default() }
    }
    /// `goto` is a Python `list` (`isinstance(command.goto, list)`).
    pub fn goto_is_list(&self) -> bool {
        match self.goto_form {
            GotoForm::List => true,
            GotoForm::Auto => !self.goto.is_empty(),
            GotoForm::One | GotoForm::Tuple => false,
        }
    }
    /// `command.update is None`.
    pub fn update_is_none(&self) -> bool {
        self.update.is_empty() && !self.update_dict
    }
}

/// What a node returns.
#[derive(Clone, Debug)]
pub enum NodeOut {
    Update(Update),
    Command(Command),
    /// A list mixing updates and commands (`_get_updates` / `_control_branch` on a list).
    Many(Vec<NodeOut>),
    /// Any other returned value, as JSON (`_get_updates` on a non-dict): `None` writes nothing,
    /// a dict is an update, a graph whose state is one root value takes it as that value, and
    /// anything else fails with `InvalidUpdateError: Expected dict, got …`.
    Value(Value),
}

impl From<Update> for NodeOut {
    fn from(u: Update) -> Self {
        NodeOut::Update(u)
    }
}

impl From<Command> for NodeOut {
    fn from(c: Command) -> Self {
        NodeOut::Command(c)
    }
}

pub type NodeFn = Arc<dyn Fn(NodeInput, NodeCtx) -> BoxFut<Result<NodeOut, Fail>> + Send + Sync>;

/// Wrap an async closure as a node.
pub fn node_fn<F, Fut, O>(f: F) -> NodeFn
where
    F: Fn(NodeInput, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, Fail>> + Send + 'static,
    O: Into<NodeOut>,
{
    let f = Arc::new(f);
    Arc::new(move |i, c| {
        let f = f.clone();
        Box::pin(async move { f(i, c).await.map(Into::into) })
    })
}

/// A graph a node runs that is not a local compiled graph (`PregelProtocol`, e.g. a
/// `RemoteGraph`). The node's task namespace (`<node>:<task id>`, under the parent's) is where
/// that graph keeps its checkpoints for the parent's thread.
pub trait SubgraphProtocol: Send + Sync {
    /// `get_state({"configurable": {"thread_id": thread, "checkpoint_ns": checkpoint_ns}},
    /// subgraphs=True)`: the state of the run under the task's namespace.
    fn get_state(&self, thread: String, checkpoint_ns: String) -> BoxFut<Result<crate::pregel::StateSnapshot, Fail>>;
}

/// A destination: a node, END, a `Send`, or (from a path function) a label that the
/// branch's `path_map` resolves to a node.
#[derive(Clone, Debug)]
pub enum Goto {
    Node(String),
    End,
    Send {
        node: String,
        arg: Value,
    },
    Label(Value),
    /// `Send(node, arg, timeout=…)`: the pushed task runs under this timeout policy instead of
    /// the node's (`packet.timeout if packet.timeout is not None else proc.timeout`).
    SendTimeout {
        node: String,
        arg: Value,
        timeout: TimeoutPolicy,
    },
}

impl Goto {
    /// `Send(node, arg, timeout=policy)`: `ValueError` when a timeout is not greater than 0
    /// (`TimeoutPolicy.coerce`); a policy with neither timeout is no override (a plain `Send`).
    pub fn send_with_timeout(
        node: impl Into<String>,
        arg: Value,
        timeout: TimeoutPolicy,
    ) -> Result<Goto, Fail> {
        for (field, v) in [("run_timeout", timeout.run), ("idle_timeout", timeout.idle)] {
            if v.is_some_and(|s| s <= 0.0) {
                return Err(fail(
                    "ValueError",
                    format!("{field} must be greater than 0"),
                ));
            }
        }
        Ok(if timeout.run.is_none() && timeout.idle.is_none() {
            Goto::Send {
                node: node.into(),
                arg,
            }
        } else {
            Goto::SendTimeout {
                node: node.into(),
                arg,
                timeout,
            }
        })
    }
}

impl TimeoutPolicy {
    /// The policy as stored in a checkpoint (`TimeoutPolicy` dataclass fields).
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "run_timeout": self.run,
            "idle_timeout": self.idle,
            "refresh_on": match self.refresh_on { RefreshOn::Auto => "auto", RefreshOn::Heartbeat => "heartbeat" },
        })
    }
    /// `TimeoutPolicy.coerce` of a stored policy (a dict of its fields, or a number = run timeout).
    pub fn from_json(v: &Value) -> Option<TimeoutPolicy> {
        let p = match v {
            Value::Number(n) => TimeoutPolicy {
                run: n.as_f64(),
                ..Default::default()
            },
            Value::Object(o) => TimeoutPolicy {
                run: o.get("run_timeout").and_then(Value::as_f64),
                idle: o.get("idle_timeout").and_then(Value::as_f64),
                refresh_on: if o.get("refresh_on").and_then(Value::as_str) == Some("heartbeat") {
                    RefreshOn::Heartbeat
                } else {
                    RefreshOn::Auto
                },
            },
            _ => return None,
        };
        (p.run.is_some() || p.idle.is_some()).then_some(p)
    }
}

pub type PathFn = Arc<dyn Fn(&StateView) -> Result<Vec<Goto>, Fail> + Send + Sync>;

/// Wrap a closure as a path function.
pub fn path_fn<F>(f: F) -> PathFn
where
    F: Fn(&StateView) -> Result<Vec<Goto>, Fail> + Send + Sync + 'static,
{
    Arc::new(f)
}

/// An async path function (upstream accepts `async def route(state)` as a branch path). It
/// gets an owned copy of the view the sync form borrows, so it can hold it across `.await`.
pub type AsyncPathFn = Arc<dyn Fn(OwnedStateView) -> BoxFut<Result<Vec<Goto>, Fail>> + Send + Sync>;

/// Wrap an async closure as a path function.
pub fn async_path_fn<F, Fut>(f: F) -> AsyncPathFn
where
    F: Fn(OwnedStateView) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Vec<Goto>, Fail>> + Send + 'static,
{
    Arc::new(move |v| Box::pin(f(v)))
}

/// `path_map` of `add_conditional_edges`.
#[derive(Clone, Debug, Default)]
pub enum PathMap {
    /// Return values are node names.
    #[default]
    None,
    /// `["a", "b"]`: allowed destinations, each mapping to itself.
    List(Vec<String>),
    /// `{label: node}`.
    Map(Vec<(Value, String)>),
}

impl PathMap {
    fn ends(&self) -> Option<Vec<(Value, String)>> {
        match self {
            PathMap::None => None,
            PathMap::List(l) => Some(
                l.iter()
                    .map(|n| (Value::String(n.clone()), n.clone()))
                    .collect(),
            ),
            PathMap::Map(m) => Some(m.clone()),
        }
    }
}

/// A node's input: the state (available state channels) for a regular task, or the
/// `Send` argument for a task scheduled by `Send`.
#[derive(Clone, Debug)]
pub enum NodeInput {
    State(Arc<Vec<(String, CVal)>>),
    Arg(V),
}

/// A borrowed value from a node input.
pub enum InputRef<'a> {
    C(&'a CVal),
    J(&'a Value),
}

impl InputRef<'_> {
    /// Python `len(x)` for lists, dicts and strings.
    pub fn len(&self) -> Option<usize> {
        match self {
            InputRef::C(CVal::Seq(s)) => Some(s.len()),
            InputRef::C(CVal::One(v)) => json_len(v),
            InputRef::J(v) => json_len(v),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == Some(0)
    }
    pub fn value(&self) -> Value {
        match self {
            InputRef::C(c) => c.to_value(),
            InputRef::J(v) => (*v).clone(),
        }
    }
}

fn json_len(v: &Value) -> Option<usize> {
    match v {
        Value::Array(a) => Some(a.len()),
        Value::Object(o) => Some(o.len()),
        Value::String(s) => Some(s.chars().count()),
        _ => None,
    }
}

impl NodeInput {
    /// `state.get(key)`.
    pub fn get(&self, key: &str) -> Option<InputRef<'_>> {
        match self {
            NodeInput::State(s) => s
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| InputRef::C(v)),
            NodeInput::Arg(a) => a.get(key).map(InputRef::J),
        }
    }
}

/// Reads a task's state on demand (see [`NodeCtx::read_state`]).
pub(crate) type StateReader = Arc<dyn Fn() -> Value + Send + Sync>;

pub(crate) struct CtxInner {
    pub(crate) resume: Vec<V>,
    pub(crate) null_resume: Arc<Mutex<Option<V>>>,
    pub(crate) interrupts_seen: usize,
    /// Control writes made while the node runs (`RESUME`), in order.
    pub(crate) writes: Vec<(String, CVal)>,
    /// The node's runnable tags (`NodeOpts::tags`), inherited by chat-model calls.
    pub(crate) tags: Arc<Vec<String>>,
    /// The node's `metadata=` (merged into its run metadata).
    pub(crate) node_metadata: Option<Arc<serde_json::Map<String, Value>>>,
    /// Reads the state channels as of the step start (`CONFIG_KEY_READ`, fresh): set for a
    /// task sent a list of tool calls (`ToolNode` reads its state so).
    /// `CONFIG_KEY_READ_STATE` (a Send task only).
    pub(crate) state_reader: Option<StateReader>,
    /// `CONFIG_KEY_READ` restricted to the state channels (a non-Send task given tool calls).
    pub(crate) channel_reader: Option<StateReader>,
}

/// Where a task runs (`Runtime.execution_info` + scratchpad step/stop).
#[derive(Clone, Debug, Default)]
pub struct TaskInfo {
    pub node: String,
    pub task_id: String,
    /// `"<node>:<task_id>"` (the task's checkpoint namespace).
    pub checkpoint_ns: String,
    pub checkpoint_id: String,
    pub thread_id: String,
    pub step: i64,
    pub stop: i64,
    /// 1 on the first attempt, then 2, 3… on retries.
    pub attempt: u32,
    /// `execution_info.run_id`: [`crate::pregel::RunOpts::run_id`] (`config["run_id"]`).
    pub run_id: Option<String>,
    /// `execution_info.node_first_attempt_time`: Unix seconds when the first attempt started.
    pub node_first_attempt_time: Option<f64>,
}

/// `runtime.ServerInfo`: set when LangGraph Server runs the graph (`None` otherwise).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ServerInfo {
    pub assistant_id: String,
    pub graph_id: String,
    /// The authenticated user (`langgraph_sdk.auth.types.BaseUser`): a JSON object with at
    /// least `identity` (`user.identity` / `user["identity"]`).
    pub user: Option<Value>,
}

impl ServerInfo {
    /// `_build_server_info(config, …)`: from `configurable` (`assistant_id`, `graph_id`,
    /// `langgraph_auth_user` when it has an `identity`); `None` when all three are absent, an
    /// absent id is `""`.
    pub fn from_configurable(conf: &serde_json::Map<String, Value>) -> Option<ServerInfo> {
        let id = |k: &str| conf.get(k).filter(|v| !v.is_null());
        let user = conf
            .get("langgraph_auth_user")
            .filter(|u| u.get("identity").is_some())
            .cloned();
        let (a, g) = (id("assistant_id"), id("graph_id"));
        if a.is_none() && g.is_none() && user.is_none() {
            return None;
        }
        let s = |v: Option<&Value>| match v {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) if crate::base::truthy(&Value::Number(n.clone())) => {
                n.to_string()
            }
            Some(Value::Bool(true)) => "True".to_string(),
            _ => String::new(),
        };
        Some(ServerInfo {
            assistant_id: s(a),
            graph_id: s(g),
            user,
        })
    }
    /// `user.identity`.
    pub fn user_identity(&self) -> Option<&str> {
        self.user.as_ref()?.get("identity")?.as_str()
    }
}

/// `TimeoutPolicy(run_timeout=…, idle_timeout=…)` (seconds, per attempt). An idle timeout is
/// pushed back by `NodeCtx::heartbeat`.
#[derive(Clone, Debug, Default)]
pub struct TimeoutPolicy {
    pub run: Option<f64>,
    pub idle: Option<f64>,
    /// `refresh_on`: which signals push the idle deadline back. `Auto` (default): heartbeats and
    /// the node's own progress — stream-writer output, task calls, streamed messages; `Heartbeat`:
    /// only `heartbeat()`.
    pub refresh_on: RefreshOn,
}

/// `TimeoutPolicy.refresh_on`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RefreshOn {
    #[default]
    Auto,
    Heartbeat,
}

/// Failure context given to a node-level error handler (`errors.NodeError`).
#[derive(Clone, Debug)]
pub struct NodeError {
    pub node: String,
    pub error: Fail,
}

/// Run-scoped cooperative draining (`runtime.RunControl`).
#[derive(Default, Debug)]
pub struct RunControl {
    reason: Mutex<Option<String>>,
    /// [`RunControl::request_cancel`]'s reason.
    cancel: Mutex<Option<String>>,
    cancel_notify: tokio::sync::Notify,
    /// Checkpoint/write saves submitted by the run (and its subgraphs) not finished yet.
    saves: std::sync::atomic::AtomicUsize,
    saves_idle: tokio::sync::Notify,
}

/// Counts a submitted save until it finishes (or is aborted).
struct SaveGuard(Arc<RunControl>);

impl Drop for SaveGuard {
    fn drop(&mut self) {
        if self
            .0
            .saves
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst)
            == 1
        {
            self.0.saves_idle.notify_waiters();
        }
    }
}

impl RunControl {
    /// Cancel the run (the server's run cancellation, upstream's task cancel): at its next await
    /// point the run stops its node tasks, waits for the checkpoint and write saves already
    /// submitted, and `invoke` fails with `CancelledError` (message: `reason`).
    pub fn request_cancel(&self, reason: &str) {
        *self.cancel.lock().unwrap() = Some(reason.to_string());
        self.cancel_notify.notify_waiters();
    }
    pub fn cancel_requested(&self) -> bool {
        self.cancel.lock().unwrap().is_some()
    }
    pub fn cancel_reason(&self) -> Option<String> {
        self.cancel.lock().unwrap().clone()
    }
    /// Resolves once [`RunControl::request_cancel`] was called.
    pub async fn cancelled(&self) {
        loop {
            let n = self.cancel_notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.cancel_requested() {
                return;
            }
            n.await;
        }
    }
    /// A save the run submits: counted (from now) until it finishes.
    pub(crate) fn tracked<F: std::future::Future>(
        self: Arc<Self>,
        f: F,
    ) -> impl std::future::Future<Output = F::Output> {
        self.saves.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let guard = SaveGuard(self);
        async move {
            let _g = guard;
            f.await
        }
    }
    /// Wait until every submitted save finished.
    pub async fn wait_saves(&self) {
        loop {
            let n = self.saves_idle.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.saves.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                return;
            }
            n.await;
        }
    }

    pub fn request_drain(&self, reason: &str) {
        *self.reason.lock().unwrap() = Some(reason.to_string());
    }
    pub fn drain_requested(&self) -> bool {
        self.reason.lock().unwrap().is_some()
    }
    pub fn drain_reason(&self) -> Option<String> {
        self.reason.lock().unwrap().clone()
    }
}

/// `xxh3_128_hexdigest` of the task namespace (+ `|answered`): an interrupt's id (`types._interrupt_id`).
pub fn interrupt_id(ns: &str, answered: usize) -> String {
    let s = if answered > 0 {
        format!("{ns}|{answered}")
    } else {
        ns.to_string()
    };
    format!("{:032x}", xxhash_rust::xxh3::xxh3_128(s.as_bytes()))
}

/// What a task's run metadata is made of (upstream: the task config's metadata and
/// `checkpoint_map`): the run's metadata, the checkpoint map, and the task's `langgraph_*` keys.
/// Built only when used (a subgraph run, [`NodeCtx::run_metadata`]): most tasks never need it.
#[derive(Clone, Default)]
pub(crate) struct TaskMeta {
    pub(crate) run_meta: Option<Arc<serde_json::Map<String, Value>>>,
    pub(crate) merge: crate::pregel::MetadataMerge,
    pub(crate) user_map: Option<Arc<serde_json::Map<String, Value>>>,
    pub(crate) ns: String,
    pub(crate) ckpt_id: String,
    pub(crate) step: i64,
    pub(crate) name: String,
    pub(crate) triggers: Vec<String>,
    pub(crate) path: String,
    pub(crate) task_ns: String,
    pub(crate) built: std::sync::OnceLock<Arc<serde_json::Map<String, Value>>>,
}

impl TaskMeta {
    /// The task's run metadata (upstream's task config always carries these: a subgraph records
    /// them, and its `checkpoint_map` as `parents`), with or without run metadata.
    pub(crate) fn get(&self) -> &Arc<serde_json::Map<String, Value>> {
        self.built.get_or_init(|| {
            let mut m = self.run_meta.as_deref().cloned().unwrap_or_default();
            let mut map = m
                .get("checkpoint_map")
                .and_then(Value::as_object)
                .cloned()
                .or_else(|| self.user_map.as_deref().cloned())
                .unwrap_or_default();
            map.insert(self.ns.clone(), Value::String(self.ckpt_id.clone()));
            m.insert("checkpoint_ns".into(), Value::String(self.task_ns.clone()));
            m.insert("checkpoint_map".into(), Value::Object(map));
            m.insert("langgraph_step".into(), Value::from(self.step));
            m.insert("langgraph_node".into(), Value::String(self.name.clone()));
            m.insert("langgraph_triggers".into(), serde_json::json!(self.triggers));
            m.insert("langgraph_path".into(), crate::stream::path_json(&self.path));
            m.insert("langgraph_checkpoint_ns".into(), Value::String(self.task_ns.clone()));
            Arc::new(m)
        })
    }
}

/// A value a caller attaches to a run ([`crate::pregel::RunOpts::run_context`]).
pub type RunContext = Arc<dyn std::any::Any + Send + Sync>;

tokio::task_local! {
    static RUN_CONTEXT: Option<RunContext>;
}

/// The run context of the run whose task is executing (`None` outside a run, or when the run
/// has none). Task calls and subgraph runs inside the task see the same value.
pub fn current_run_context() -> Option<RunContext> {
    RUN_CONTEXT.try_with(|c| c.clone()).ok().flatten()
}

/// `f` under the given run context.
pub(crate) async fn with_run_context<F: std::future::Future>(ctx: Option<RunContext>, f: F) -> F::Output {
    RUN_CONTEXT.scope(ctx, f).await
}

/// What a node needs to start a subgraph run in the same thread: the parent run's
/// checkpointer and resume state (upstream passes these through `config["configurable"]`).
#[derive(Clone)]
pub struct RunEnv {
    pub saver: crate::checkpoint::Saver,
    pub thread: String,
    pub durability: crate::pregel::Durability,
    pub recursion_limit: i64,
    /// The parent is resuming (its first step after an interrupt, or a retry): subgraphs
    /// continue from their own checkpoint instead of starting over (`CONFIG_KEY_RESUMING`).
    pub resuming: bool,
    pub resume_map: Option<Arc<serde_json::Map<String, Value>>>,
    /// The parent's unconsumed `Command(resume=…)` value, shared down the subgraph chain.
    pub null_resume: Arc<Mutex<Option<V>>>,
    /// The run's stream, if events from nodes and subgraphs reach it.
    pub(crate) out: Option<crate::stream::StreamOut>,
    /// This graph's namespace as stream parts carry it (`None` for the root graph).
    pub(crate) out_ns: Option<Arc<Vec<String>>>,
    /// Where this task's task calls go (the loop running it), and its path.
    pub(crate) calls: Option<tokio::sync::mpsc::UnboundedSender<crate::func::CallReq>>,
    pub(crate) call_path: String,
    /// `previous`: the entrypoint's last save value on this thread.
    pub(crate) previous: Option<CVal>,
    /// The run's store (a parent's, else the graph's own).
    pub(crate) store: Option<crate::store::Store>,
    /// What a subgraph run by this task records as run metadata (`RunOpts::metadata`), made on
    /// first use (see [`TaskMeta`]).
    pub(crate) meta: TaskMeta,
    /// [`crate::pregel::RunOpts::run_context`], re-established around the task.
    pub(crate) run_context: Option<RunContext>,
    /// The node's `add_node(metadata=…)` (part of [`NodeCtx::run_metadata`]).
    pub(crate) node_metadata: Option<serde_json::Map<String, Value>>,
    /// The task's `config["metadata"]`, made on first use (see [`NodeCtx::run_metadata`]).
    pub(crate) config_metadata: std::sync::OnceLock<serde_json::Map<String, Value>>,
    /// `runtime.server_info` (the run's, else the parent run's).
    pub(crate) server_info: Option<Arc<ServerInfo>>,
    /// The run's tags (`config["tags"]`): every task's tags start with them.
    pub(crate) tags: Arc<Vec<String>>,
    /// `config["max_concurrency"]` (subgraphs run with the parent's config).
    pub(crate) max_concurrency: Option<usize>,
    pub(crate) model_streaming: crate::stream::ModelStreaming,
}

/// What a running node can ask of the runtime.
#[derive(Clone)]
pub struct NodeCtx {
    pub(crate) inner: Arc<Mutex<CtxInner>>,
    info: Arc<TaskInfo>,
    context: Option<V>,
    control: Arc<RunControl>,
    node_error: Option<Arc<NodeError>>,
    pub(crate) last_beat: Arc<Mutex<std::time::Instant>>,
    /// The node's timeout policy refreshes on progress (`refresh_on="auto"`).
    pub(crate) refresh_auto: bool,
    pub(crate) env: Option<Arc<RunEnv>>,
    /// Subgraph calls made by this task so far, across retries (`scratchpad.subgraph_counter`).
    pub(crate) subgraphs: Arc<std::sync::atomic::AtomicUsize>,
    /// Task calls made so far, across retries (`scratchpad.call_counter`).
    pub(crate) calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl NodeCtx {
    /// `runtime.stream_writer(value)` / `get_stream_writer()`: emit a `custom` stream part.
    /// A no-op unless the run streams `custom` (from a subgraph: only with `subgraphs`).
    pub fn write(&self, value: Value) {
        self.progress();
        if let Some(env) = &self.env
            && let Some(out) = &env.out
            && out.cfg.has(crate::stream::StreamMode::Custom)
        {
            out.send(&env.out_ns, crate::pregel::Event::Custom(Arc::new(value)));
        }
    }

    /// `runtime.heartbeat()`: the node is alive; pushes back its idle timeout.
    pub fn heartbeat(&self) {
        *self.last_beat.lock().unwrap() = std::time::Instant::now();
    }

    /// Progress the node makes on its own (`refresh_on="auto"`): pushes the idle deadline back.
    pub(crate) fn progress(&self) {
        if self.refresh_auto {
            self.heartbeat();
        }
    }

    pub(crate) fn new(
        info: Arc<TaskInfo>,
        resume: Vec<V>,
        null_resume: Arc<Mutex<Option<V>>>,
        context: Option<V>,
        control: Arc<RunControl>,
        node_error: Option<Arc<NodeError>>,
    ) -> Self {
        NodeCtx {
            inner: Arc::new(Mutex::new(CtxInner {
                resume,
                null_resume,
                interrupts_seen: 0,
                writes: Vec::new(),
                tags: Arc::default(),
                node_metadata: None,
                state_reader: None,
                channel_reader: None,
            })),
            info,
            context,
            control,
            node_error,
            last_beat: Arc::new(Mutex::new(std::time::Instant::now())),
            refresh_auto: false,
            env: None,
            subgraphs: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    pub(crate) fn with_call_counter(mut self, c: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        self.calls = c;
        self
    }

    /// A write the node makes besides its return value (`CONFIG_KEY_SEND`).
    pub(crate) fn push_write(&self, channel: &str, v: CVal) {
        self.inner.lock().unwrap().writes.push((channel.to_string(), v));
    }

    /// `config["configurable"][CONFIG_KEY_SEND](writes)`: add `(channel, value)` writes to this
    /// task's writes (before the node's own output), to any channel of the graph (e.g. a state key
    /// the node's return does not name, or `__pregel_tasks` with `{"send": node, "arg": …}`).
    pub fn send(&self, writes: Vec<(String, Value)>) {
        let mut g = self.inner.lock().unwrap();
        g.writes.extend(writes.into_iter().map(|(c, v)| (c, crate::checkpoint::json_to_cval(&v))));
    }

    /// `task(...)` call: start the task now; await the returned future for its result.
    pub fn call(&self, task: &Arc<crate::func::TaskDef>, input: Value) -> crate::func::TaskFuture {
        self.progress();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let sent = self.env.as_ref().and_then(|env| {
            let calls = env.calls.as_ref()?;
            let idx = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Some(calls.send(crate::func::CallReq {
                parent_id: self.info.task_id.clone(),
                parent_path: env.call_path.clone(),
                idx,
                def: task.clone(),
                input,
                reply: tx,
            }))
        });
        if !matches!(sent, Some(Ok(()))) {
            let (tx2, rx2) = tokio::sync::oneshot::channel();
            let _ = tx2.send(Err(fail("RuntimeError", "Called task outside of a running graph")));
            return crate::func::TaskFuture { rx: rx2 };
        }
        crate::func::TaskFuture { rx }
    }

    /// `runtime.store` / `get_store()`.
    pub fn store(&self) -> Option<crate::store::Store> {
        self.env.as_ref().and_then(|e| e.store.clone())
    }

    /// `previous`: what the entrypoint saved on its last run on this thread.
    pub fn previous(&self) -> Option<Value> {
        self.env.as_ref().and_then(|e| e.previous.as_ref()).map(CVal::to_value)
    }

    pub(crate) fn with_subgraph_counter(mut self, c: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        self.subgraphs = c;
        self
    }

    pub(crate) fn with_env(mut self, env: Arc<RunEnv>) -> Self {
        self.env = Some(env);
        self
    }

    /// The run environment (checkpointer, thread, resume state), for starting subgraphs.
    pub fn env(&self) -> Option<&RunEnv> {
        self.env.as_deref()
    }

    pub fn node(&self) -> &str {
        &self.info.node
    }
    /// `runtime.execution_info` (+ step/stop).
    pub fn info(&self) -> &TaskInfo {
        &self.info
    }
    /// `runtime.server_info`: set when LangGraph Server runs the graph
    /// ([`crate::pregel::RunOpts::server_info`]); subgraphs see their parent run's.
    pub fn server_info(&self) -> Option<&ServerInfo> {
        self.env.as_ref()?.server_info.as_deref()
    }
    /// `config["metadata"]` inside the node: the run's metadata ([`crate::pregel::RunOpts::metadata`];
    /// a subgraph's tasks inherit their parent task's, with the parent task's `checkpoint_ns`),
    /// `thread_id` (copied from the configurable, as `ensure_config` does), the task's
    /// `langgraph_step` / `langgraph_node` / `langgraph_triggers` / `langgraph_path` /
    /// `langgraph_checkpoint_ns`, and the node's `add_node(metadata=…)`.
    pub fn run_metadata(&self) -> Option<&serde_json::Map<String, Value>> {
        let e = self.env.as_ref()?;
        Some(e.config_metadata.get_or_init(|| {
            // the task's run metadata minus what only checkpoints carry (its own namespace, the
            // checkpoint map), plus the configurable's thread_id and the node's metadata
            let mut m = (**e.meta.get()).clone();
            m.shift_remove("checkpoint_map");
            match e.meta.run_meta.as_deref().and_then(|r| r.get("checkpoint_ns")) {
                Some(ns) => {
                    m.insert("checkpoint_ns".into(), ns.clone());
                }
                None => {
                    m.shift_remove("checkpoint_ns");
                }
            }
            if !e.thread.is_empty() && !m.contains_key("thread_id") {
                m.insert("thread_id".into(), Value::String(e.thread.clone()));
            }
            if let Some(nm) = &e.node_metadata {
                m.extend(nm.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            m
        }))
    }
    /// `runtime.execution_info.run_id`.
    pub fn run_id(&self) -> Option<&str> {
        self.info.run_id.as_deref()
    }
    /// `runtime.context`.
    pub fn context(&self) -> Option<&Value> {
        self.context.as_deref()
    }
    /// `runtime.control`.
    pub fn control(&self) -> &RunControl {
        &self.control
    }
    pub(crate) fn control_arc(&self) -> Arc<RunControl> {
        self.control.clone()
    }
    /// The failure this error-handler task handles.
    pub fn node_error(&self) -> Option<&NodeError> {
        self.node_error.as_deref()
    }

    /// `interrupt(value)` (`types.py#L1023-L1058`): the resume value for this interrupt if the
    /// run is being resumed, else `Err(Fail::Interrupt)` which pauses the graph.
    pub fn interrupt(&self, value: Value) -> Result<V, Fail> {
        self.interrupt_with(value, None)
    }

    /// `interrupt(value, response_schema=…)`: the schema (a JSON schema dict) travels with the
    /// interrupt for the client (`Interrupt.response_schema`). Upstream validates a resume value
    /// only against a Python type (pydantic `TypeAdapter`); a dict schema is not validated, as here.
    pub fn interrupt_with_schema(&self, value: Value, response_schema: Value) -> Result<V, Fail> {
        self.interrupt_with(value, Some(response_schema))
    }

    fn interrupt_with(&self, value: Value, response_schema: Option<Value>) -> Result<V, Fail> {
        let mut g = self.inner.lock().unwrap();
        let idx = g.interrupts_seen;
        g.interrupts_seen += 1;
        if idx < g.resume.len() {
            let v = g.resume[idx].clone();
            let sofar = Value::Array(g.resume[..=idx].iter().map(|x| (**x).clone()).collect());
            g.writes.push((RESUME.into(), CVal::json(sofar)));
            return Ok(v);
        }
        let null = g.null_resume.lock().unwrap().take();
        match null {
            Some(v) => {
                g.resume.push(v.clone());
                let all = Value::Array(g.resume.iter().map(|x| (**x).clone()).collect());
                g.writes.push((RESUME.into(), CVal::json(all)));
                Ok(v)
            }
            None => {
                let id = interrupt_id(&self.info.checkpoint_ns, g.resume.len());
                let mut i = json!({ "value": value, "id": id });
                if let Some(s) = response_schema.filter(|s| !s.is_null()) {
                    i["response_schema"] = s;
                }
                Err(Fail::Interrupt(vec![Arc::new(i)]))
            }
        }
    }

    pub(crate) fn take_writes(&self) -> Vec<(String, CVal)> {
        std::mem::take(&mut self.inner.lock().unwrap().writes)
    }
}

/// A subgraph node's checkpointer (`compile(checkpointer=…)` of the child).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubCheckpointer {
    /// `None`: use the parent's, with a history per parent task.
    Inherit,
    /// `False`: no checkpoints.
    Off,
    /// `True`: one persistent history per thread, under the node's name.
    Own,
}

/// The namespace of a `checkpointer=True` subgraph: the task ids removed.
pub fn strip_task_ids(ns: &str) -> String {
    ns.split(NS_SEP)
        .map(|p| p.split(NS_END).next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join(NS_SEP)
}

/// A compiled graph used as a node: it runs as a nested Pregel loop in the parent task's
/// namespace, with the node input as its input and its output as the node's update.
pub fn subgraph(g: Arc<Graph>, ckpt: SubCheckpointer) -> NodeFn {
    node_fn(move |input: NodeInput, ctx: NodeCtx| {
        let g = g.clone();
        async move {
            let env = ctx
                .env()
                .cloned()
                .ok_or_else(|| fail("RuntimeError", "subgraph without a run environment"))?;
            // the n-th subgraph call of a task (e.g. a retry) gets its own namespace: `…|n`
            let cnt = ctx
                .subgraphs
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let base = if cnt > 0 {
                format!("{}{NS_SEP}{cnt}", ctx.info().checkpoint_ns)
            } else {
                ctx.info().checkpoint_ns.clone()
            };
            let ns = match ckpt {
                SubCheckpointer::Own => strip_task_ids(&base),
                _ => base,
            };
            let saver = match ckpt {
                SubCheckpointer::Off => crate::checkpoint::Saver::null(),
                _ => env.saver.clone(),
            };
            let value = match &input {
                NodeInput::State(s) => {
                    Value::Object(s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
                }
                NodeInput::Arg(a) => (**a).clone(),
            };
            let out = crate::pregel::run_nested(&g, saver, &env, &ns, value, &ctx).await?;
            // a graph whose output is one value (an entrypoint's return, a low-level graph's one
            // output channel) returns it bare: the parent's writers take it as the node's return
            // value (a dict updates the state; anything else is `InvalidUpdateError`)
            if g.single_io || matches!(&g.raw_io, Some(r) if matches!(r.output, crate::low_level::Channels::One(_))) {
                return Ok(NodeOut::Value(out.into_iter().next().map_or(Value::Null, |(_, v)| v.to_value())));
            }
            Ok(NodeOut::Update(out))
        }
    })
}

/// Which built-in exception kinds a retry should match (`RetryPolicy.retry_on`).
#[derive(Clone)]
pub enum RetryOn {
    /// `default_retry_on`: everything except programming errors (ValueError, TypeError,
    /// LookupError, RuntimeError, OSError other than ConnectionError, …).
    Default,
    /// `retry_on=(Kind, …)`: the error is one of these kinds or a subclass.
    Kinds(Vec<String>),
    Fn(Arc<dyn Fn(&Fail) -> bool + Send + Sync>),
}

/// `RetryPolicy` (`types.py`).
#[derive(Clone)]
pub struct RetryPolicy {
    pub initial_interval: f64,
    pub backoff_factor: f64,
    pub max_interval: f64,
    pub max_attempts: u32,
    pub jitter: bool,
    pub retry_on: RetryOn,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy {
            initial_interval: 0.5,
            backoff_factor: 2.0,
            max_interval: 128.0,
            max_attempts: 3,
            jitter: true,
            retry_on: RetryOn::Default,
        }
    }
}

impl RetryPolicy {
    /// `_should_retry_on`.
    pub fn matches(&self, e: &Fail) -> bool {
        let kind = match e {
            Fail::Py(k, _) => *k,
            Fail::Interrupt(_) | Fail::Parent(_) => return false,
        };
        match &self.retry_on {
            RetryOn::Default => default_retry_on(kind),
            RetryOn::Kinds(ks) => ks.iter().any(|k| py_isinstance(kind, k)),
            RetryOn::Fn(f) => f(e),
        }
    }

    /// Seconds to wait before retry number `attempts` (1 = first retry).
    pub fn interval(&self, attempts: u32) -> f64 {
        let i = (self.initial_interval * self.backoff_factor.powi(attempts as i32 - 1))
            .min(self.max_interval);
        if self.jitter { i + rand_unit() } else { i }
    }
}

fn rand_unit() -> f64 {
    (uuid::Uuid::new_v4().as_u128() % 1_000_000) as f64 / 1_000_000.0
}

/// Parent of a built-in Python exception kind (enough of the hierarchy for `retry_on`).
fn py_parent(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "ZeroDivisionError" | "OverflowError" | "FloatingPointError" => "ArithmeticError",
        "ModuleNotFoundError" => "ImportError",
        "KeyError" | "IndexError" => "LookupError",
        "UnboundLocalError" => "NameError",
        "NotImplementedError" | "RecursionError" => "RuntimeError",
        "GraphRecursionError" => "RecursionError",
        "UnicodeError" | "ValidationError" => "ValueError",
        "ConnectionError" | "FileNotFoundError" | "PermissionError" | "TimeoutError"
        | "BlockingIOError" => "OSError",
        "ConnectionResetError"
        | "ConnectionRefusedError"
        | "ConnectionAbortedError"
        | "BrokenPipeError" => "ConnectionError",
        "BaseException" => return None,
        "Exception" => "BaseException",
        _ => "Exception",
    })
}

/// `isinstance(exc, base)` for kinds by name.
pub fn py_isinstance(kind: &str, base: &str) -> bool {
    let mut k = Some(kind);
    while let Some(c) = k {
        if c == base {
            return true;
        }
        k = py_parent(c);
    }
    false
}

/// `default_retry_on` (`_internal/_retry.py`).
pub fn default_retry_on(kind: &str) -> bool {
    if py_isinstance(kind, "ConnectionError") {
        return true;
    }
    const NO: [&str; 12] = [
        "ValueError",
        "TypeError",
        "ArithmeticError",
        "ImportError",
        "LookupError",
        "NameError",
        "SyntaxError",
        "RuntimeError",
        "ReferenceError",
        "StopIteration",
        "StopAsyncIteration",
        "OSError",
    ];
    !NO.iter().any(|b| py_isinstance(kind, b))
}

/// One key of a state schema.
#[derive(Clone, Debug)]
pub enum StateKey {
    Channel(Channel),
    Managed(Managed),
}

impl From<Channel> for StateKey {
    fn from(c: Channel) -> Self {
        StateKey::Channel(c)
    }
}

impl From<Reducer> for StateKey {
    fn from(r: Reducer) -> Self {
        StateKey::Channel(r.into())
    }
}

impl From<Managed> for StateKey {
    fn from(m: Managed) -> Self {
        StateKey::Managed(m)
    }
}

/// A managed value: computed per task from the step counter, never stored (`langgraph.managed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Managed {
    RemainingSteps,
    IsLastStep,
}

impl Managed {
    pub(crate) fn value(&self, step: i64, stop: i64) -> CVal {
        match self {
            Managed::RemainingSteps => CVal::json(json!(stop - step)),
            Managed::IsLastStep => CVal::json(json!(step == stop - 1)),
        }
    }
}

/// The state a conditional edge reads: channels as of the step start plus the source
/// task's own writes, computed per key on demand.
pub struct StateView<'a> {
    pub(crate) fresh: &'a rustc_hash::FxHashMap<String, Chan>,
    pub(crate) own: &'a [(String, CVal)],
}

impl StateView<'_> {
    /// The source task's own writes, in write order.
    #[doc(hidden)]
    pub fn own(&self) -> &[(String, CVal)] {
        self.own
    }

    /// An owned copy (the channels as this task saw them, plus its writes).
    pub fn to_owned_view(&self) -> OwnedStateView {
        OwnedStateView { fresh: self.fresh.clone(), own: self.own.to_vec() }
    }

    /// The value of `key`, or `None` if the channel is empty or not a state key.
    pub fn get(&self, key: &str) -> Result<Option<CVal>, Fail> {
        let Some(ch) = self.fresh.get(key) else {
            return Ok(None);
        };
        let mut ch = ch.clone();
        let own: Vec<CVal> = self
            .own
            .iter()
            .filter(|(c, _)| c == key)
            .map(|(_, v)| v.clone())
            .collect();
        ch.update(key, own)?;
        Ok(ch.get())
    }
}

/// What an async path function reads: [`StateView`] without the borrow.
pub struct OwnedStateView {
    fresh: rustc_hash::FxHashMap<String, Chan>,
    own: Vec<(String, CVal)>,
}

impl OwnedStateView {
    pub fn view(&self) -> StateView<'_> {
        StateView { fresh: &self.fresh, own: &self.own }
    }

    /// The value of `key` ([`StateView::get`]).
    pub fn get(&self, key: &str) -> Result<Option<CVal>, Fail> {
        self.view().get(key)
    }
}

#[derive(Clone)]
pub struct Branch {
    pub name: String,
    pub path: PathFn,
    /// Set for an async path function (`path` is then unused).
    pub path_async: Option<AsyncPathFn>,
    /// Resolved `path_map`: label -> node. `None`: return values are node names.
    pub ends: Option<Vec<(Value, String)>>,
}

impl Branch {
    /// `BranchSpec._finish`: return values to destinations.
    pub(crate) fn resolve(&self, gotos: Vec<Goto>) -> Result<Vec<Goto>, Fail> {
        let mut out = Vec::with_capacity(gotos.len());
        for g in gotos {
            let label = match g {
                Goto::Send { .. } | Goto::SendTimeout { .. } => {
                    out.push(g);
                    continue;
                }
                Goto::End => Value::String(END.into()),
                Goto::Node(n) => Value::String(n),
                Goto::Label(v) => v,
            };
            let dest = match &self.ends {
                Some(m) => match m.iter().find(|(l, _)| py_eq(l, &label)) {
                    Some((_, n)) => Value::String(n.clone()),
                    None => {
                        return Err(match &label {
                            Value::String(k) => key_error(k),
                            other => fail("KeyError", repr_value(other)),
                        });
                    }
                },
                None => label,
            };
            match dest {
                Value::String(s) if s == START => {
                    return Err(fail(
                        "ValueError",
                        "Branch did not return a valid destination",
                    ));
                }
                Value::String(s) if s == END => out.push(Goto::End),
                Value::String(s) => out.push(Goto::Node(s)),
                Value::Null => {
                    return Err(fail(
                        "ValueError",
                        "Branch did not return a valid destination",
                    ));
                }
                other => {
                    return Err(fail(
                        "TypeError",
                        format!("unsupported destination {other}"),
                    ));
                }
            }
        }
        if out
            .iter()
            .any(|g| matches!(g, Goto::Send { node, .. } | Goto::SendTimeout { node, .. } if node == END))
        {
            return Err(fail(
                "InvalidUpdateError",
                "Cannot send a packet to the END node",
            ));
        }
        Ok(out)
    }
}

/// Python `==` between two JSON values (1 == 1.0 == True).
pub fn py_eq(a: &Value, b: &Value) -> bool {
    let n = |v: &Value| match v {
        Value::Bool(b) => Some(*b as u8 as f64),
        Value::Number(x) => x.as_f64(),
        _ => None,
    };
    match (n(a), n(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// `repr()` of a JSON value, as Python prints it inside an exception.
pub fn repr_value(v: &Value) -> String {
    match v {
        Value::String(s) => py_str_repr(s),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => other.to_string(),
    }
}

#[derive(Clone)]
pub struct Node {
    pub name: String,
    pub func: Option<NodeFn>,
    pub triggers: Vec<String>,
    pub is_start: bool,
    /// Keys the node reads (its input schema); `None` reads the state schema.
    pub input_keys: Option<Vec<String>>,
    /// Writers after the node's own output: `branch:to:X`, join channels, branches.
    pub branch_writes: Vec<String>,
    pub join_writes: Vec<String>,
    pub branches: Vec<Branch>,
    pub retry: Vec<RetryPolicy>,
    /// Node-level error handler: run in the same step when this node fails.
    pub error_handler: Option<Arc<Node>>,
    pub cache: Option<CachePolicy>,
    pub timeout: Option<TimeoutPolicy>,
    /// Set when the node is a compiled graph (for state snapshots of subgraphs).
    pub subgraph: Option<(Arc<Graph>, SubCheckpointer)>,
    /// Set when the node runs another graph that is not a local compiled graph (e.g. a
    /// `RemoteGraph`): its tasks are subgraph tasks (`node.subgraphs`) in snapshots and streams.
    pub subgraph_protocol: Option<Arc<dyn SubgraphProtocol>>,
    /// Declared `Command` destinations (`destinations=`): drawn as conditional edges.
    pub ends: Option<Vec<String>>,
    /// `add_node(metadata=…)`: drawn on the node, and part of its tasks' run metadata.
    pub metadata: Option<serde_json::Map<String, Value>>,
    /// The node runnable's `tools_by_name` (a `ToolNode`): drawn as `__tools`.
    pub tools: Option<Vec<String>>,
    /// The node runnable's LangChain class path (`to_json()["id"]`), when not a plain function.
    pub lc_id: Option<Vec<String>>,
    /// The node's runnable tags (`NodeOpts::tags`; a `with_config` binding when set).
    pub tags: Vec<String>,
    /// The tags of the node's tasks' config (`PregelNode.tags`, `NodeBuilder.meta(*tags)`):
    /// `TAG_HIDDEN` hides its tasks from the stream.
    pub task_tags: Vec<String>,
    /// `NodeBuilder.subscribe_only(c)`: the input is `c`'s bare value, and the node does not run
    /// while `c` is empty (`input_keys` = `[c]`).
    pub single_input: bool,
}

/// A compiled graph.
#[derive(Clone)]
pub struct Graph {
    /// Every channel a node may write: state keys, input/output keys, node-private keys.
    pub state: IndexMap<String, Channel>,
    /// The state schema's keys (what a node reads by default).
    pub state_keys: Vec<String>,
    /// Keys the graph input may set (input schema).
    pub input_keys: Vec<String>,
    /// The output schema's keys (what `invoke()` returns).
    pub output_keys: Vec<String>,
    /// Keys `stream()` reports in `values`/`updates`: every schema channel, in registration order.
    pub stream_keys: Vec<String>,
    pub nodes: IndexMap<String, Arc<Node>>,
    pub(crate) chan_specs: IndexMap<String, Channel>,
    pub(crate) trigger_to_nodes: HashMap<String, Vec<String>>,
    pub interrupt_before: Vec<String>,
    pub interrupt_after: Vec<String>,
    /// Managed values by key (in the state schema, never stored).
    pub managed: IndexMap<String, Managed>,
    pub cache: Option<Arc<dyn BaseCache>>,
    /// `store=`.
    pub store: Option<crate::store::Store>,
    /// An entrypoint: input is `START`'s value, output and `values` are `END`'s value.
    pub single_io: bool,
    /// What the state schema's type says about its JSON schema (`StateGraph::with_schema_info`).
    pub schema_info: Option<Arc<SchemaInfo>>,
    /// `step_timeout`: seconds a superstep may run; then its unfinished tasks are cancelled and
    /// the run fails with `TimeoutError` (finished tasks keep their writes).
    pub step_timeout: Option<f64>,
    /// `context_schema`: the JSON schema of the run context (`get_context_jsonschema`).
    pub context_schema: Option<Value>,
    /// `stream_transformers` ([`CompileOpts::transformers`]).
    pub stream_transformers: Vec<crate::run_stream::TransformerFactory>,
    /// A low-level [`crate::low_level::Pregel`] graph: no `START` node; the input goes to these
    /// input channels, the output and `values` are these channels (one bare value or a dict).
    pub raw_io: Option<crate::low_level::RawIo>,
}

impl Graph {
    /// `Pregel.copy(update)`: the same graph; the caller changes the fields it overrides.
    pub fn copy(&self) -> Graph {
        self.clone()
    }

    /// `graph.channels`: every channel of the compiled graph — state keys, `__start__`,
    /// `__pregel_tasks`, `branch:to:<node>`, join barriers — by name, read-only.
    pub fn channels(&self) -> &IndexMap<String, Channel> {
        &self.chan_specs
    }

    /// `Pregel.input_channels`: `__start__` for a `StateGraph` or an entrypoint, else the
    /// low-level graph's own.
    pub fn input_channels(&self) -> crate::low_level::Channels {
        match &self.raw_io {
            Some(r) => r.input.clone(),
            None => crate::low_level::Channels::One(START.to_string()),
        }
    }

    /// `Pregel.output_channels`: the output schema's keys (one root value, or an entrypoint's
    /// `__end__`, as a single channel).
    pub fn output_channels(&self) -> crate::low_level::Channels {
        match &self.raw_io {
            Some(r) => r.output.clone(),
            None => Self::channels_of(&self.output_keys, self.single_io),
        }
    }

    /// `Pregel.stream_channels`: what `values` and `updates` report; `None` for a low-level
    /// graph built without `stream_channels` (it reports every channel).
    pub fn stream_channels(&self) -> Option<crate::low_level::Channels> {
        match &self.raw_io {
            Some(r) => r.stream_given.then(|| r.stream.clone()),
            None => Some(Self::channels_of(&self.stream_keys, self.single_io)),
        }
    }

    fn channels_of(keys: &[String], single: bool) -> crate::low_level::Channels {
        match keys {
            [k] if single || k == ROOT => crate::low_level::Channels::One(k.clone()),
            ks => crate::low_level::Channels::Many(ks.to_vec()),
        }
    }

    /// `Pregel.node_error_handler_map`: each node with an error handler, to the handler's node.
    pub fn node_error_handler_map(&self) -> IndexMap<String, String> {
        self.nodes.iter().filter_map(|(k, n)| n.error_handler.as_ref().map(|h| (k.clone(), h.name.clone()))).collect()
    }

    /// `get_context_jsonschema()`: the context schema, or `None` without one.
    pub fn get_context_jsonschema(&self) -> Option<Value> {
        self.context_schema.clone()
    }
}

/// The state schema's type information for `get_input_jsonschema`/`get_output_jsonschema`
/// (upstream reads it from the Python class: its name, docstring, field annotations).
#[derive(Clone, Debug, Default)]
pub struct SchemaInfo {
    /// The class name (schema `title`; default `LangGraphInput`/`LangGraphOutput`).
    pub title: Option<String>,
    /// The class docstring (`description`).
    pub description: Option<String>,
    /// `@deprecated` class (`deprecated: true`).
    pub deprecated: bool,
    /// `$defs` of referenced models.
    pub defs: Option<serde_json::Map<String, Value>>,
    /// Field schemas that differ from what the channel implies (e.g. `Sequence[BaseMessage]`).
    pub fields: serde_json::Map<String, Value>,
    /// Managed keys are fields too (a TypedDict with `RemainingSteps` lists them).
    pub include_managed: bool,
    /// `NotRequired[...]` fields.
    pub not_required: Vec<String>,
}

/// Per-node options (`add_node` keyword arguments).
#[derive(Default, Clone)]
pub struct NodeOpts {
    /// Run only once nothing else is left to run (`defer=True`).
    pub defer: bool,
    /// The node's input schema keys (`input_schema=`). Keys that are not state keys become
    /// private channels.
    pub input: Option<Vec<String>>,
    /// Declared `Command` destinations (`destinations=` / return annotation), validated at compile.
    pub ends: Option<Vec<String>>,
    /// `retry_policy=`: the first matching policy applies.
    pub retry: Option<Vec<RetryPolicy>>,
    /// `error_handler=`: a node run with the failed node's input when this node raises.
    pub error_handler: Option<NodeFn>,
    /// The node is this compiled graph (set by `add_subgraph`).
    pub subgraph: Option<(Arc<Graph>, SubCheckpointer)>,
    /// The node runs this other graph (upstream: any `PregelProtocol` the node wraps, found by
    /// `find_subgraph_pregel`, e.g. `RemoteGraph`). Its tasks report a `state` in checkpoints,
    /// `get_state` and the `checkpoints`/`debug` streams, as a compiled subgraph's do.
    pub subgraph_protocol: Option<Arc<dyn SubgraphProtocol>>,
    /// `cache_policy=`.
    pub cache: Option<CachePolicy>,
    /// `timeout=`.
    pub timeout: Option<TimeoutPolicy>,
    /// Tags of the node's runnable (`RunnableLambda(f).with_config(tags=[…])`): chat-model
    /// calls inside the node inherit them (`TAG_NOSTREAM` stops their `messages` chunks).
    pub tags: Vec<String>,
    /// `metadata=`: drawn on the node and merged into its tasks' run metadata (`messages`).
    pub metadata: Option<serde_json::Map<String, Value>>,
    /// The runnable's tool names when it is a `ToolNode` (drawn as `__tools`).
    pub tools: Option<Vec<String>>,
    /// The runnable's LangChain class path for drawings (`ToolNode`, `ValidationNode`, …).
    pub lc_id: Option<Vec<String>>,
}

/// `set_node_defaults(...)`: applied to nodes that do not set their own.
#[derive(Default, Clone)]
pub struct NodeDefaults {
    pub retry: Option<Vec<RetryPolicy>>,
    pub error_handler: Option<NodeFn>,
    pub cache: Option<CachePolicy>,
    pub timeout: Option<TimeoutPolicy>,
}

#[derive(Default, Clone)]
pub struct CompileOpts {
    pub interrupt_before: Vec<String>,
    pub interrupt_after: Vec<String>,
    /// `cache=`: where cache-policy nodes keep their results.
    pub cache: Option<Arc<dyn BaseCache>>,
    /// `store=`: the long-term store nodes reach as `runtime.store`.
    pub store: Option<crate::store::Store>,
    /// `compile(transformers=[...])`: stream transformer factories every `stream_events` (v3)
    /// run of the graph gets, after the built-in ones and before the call's own.
    pub transformers: Vec<crate::run_stream::TransformerFactory>,
}

/// Graph builder (`StateGraph`). Methods validate as upstream does at the same call.
#[derive(Default)]
pub struct StateGraph {
    state: IndexMap<String, Channel>,
    state_keys: Vec<String>,
    input_keys: Option<Vec<String>>,
    output_keys: Option<Vec<String>>,
    nodes: IndexMap<String, (NodeFn, NodeOpts)>,
    edges: Vec<(String, String)>,
    waiting: Vec<(Vec<String>, String)>,
    branches: Vec<(String, Branch)>,
    managed: IndexMap<String, Managed>,
    defaults: NodeDefaults,
    schema_info: Option<Arc<SchemaInfo>>,
    /// `StateGraph(state, context_schema=…)` as a JSON schema.
    context_schema: Option<Value>,
}

impl StateGraph {
    /// The state schema's type information (class name, docstring, field types) for the
    /// graph's JSON schemas.
    /// `StateGraph(…, context_schema=…)`: the run context's JSON schema.
    pub fn with_context_schema(mut self, schema: Value) -> Self {
        self.context_schema = Some(schema);
        self
    }

    pub fn with_schema_info(mut self, info: SchemaInfo) -> Self {
        self.schema_info = Some(Arc::new(info));
        self
    }

    /// A managed state key (`Annotated[int, RemainingSteps]`), in schema order.
    pub fn with_managed(mut self, key: &str, m: Managed) -> Self {
        self.managed.insert(key.to_string(), m);
        if !self.state_keys.iter().any(|k| k == key) {
            self.state_keys.push(key.to_string());
        }
        self
    }

    /// `set_node_defaults(retry_policy=…, error_handler=…)`.
    pub fn set_node_defaults(&mut self, d: NodeDefaults) -> &mut Self {
        self.defaults = d;
        self
    }

    /// A graph over a state schema: each key is a channel or a managed value, in schema order.
    pub fn new<I, K, C>(state: I) -> Self
    where
        I: IntoIterator<Item = (K, C)>,
        K: Into<String>,
        C: Into<StateKey>,
    {
        let mut g = StateGraph::default();
        for (k, c) in state {
            let k: String = k.into();
            match c.into() {
                StateKey::Channel(ch) => {
                    g.state.insert(k.clone(), ch);
                }
                StateKey::Managed(m) => {
                    g.managed.insert(k.clone(), m);
                }
            }
            g.state_keys.push(k);
        }
        g
    }

    /// `MessagesState`: `{messages: add_messages}`.
    pub fn messages_state() -> Self {
        StateGraph::new([("messages", Channel::messages())])
    }

    /// Register keys of another schema; new keys become `LastValue` channels
    /// (`_add_schema`: a later plain key never replaces an earlier channel).
    fn add_keys(&mut self, keys: &[String]) {
        for k in keys {
            // a managed key of the state schema is read as a managed value, not a channel
            if self.managed.contains_key(k) {
                continue;
            }
            self.state.entry(k.clone()).or_insert(Channel::LastValue);
        }
    }

    /// `StateGraph(state, input_schema=…)`.
    pub fn with_input(mut self, keys: &[&str]) -> Self {
        let keys: Vec<String> = keys.iter().map(|s| s.to_string()).collect();
        self.add_keys(&keys);
        self.input_keys = Some(keys);
        self
    }

    /// `StateGraph(state, output_schema=…)`.
    pub fn with_output(mut self, keys: &[&str]) -> Self {
        let keys: Vec<String> = keys.iter().map(|s| s.to_string()).collect();
        self.add_keys(&keys);
        self.output_keys = Some(keys);
        self
    }

    /// `add_node` (`graph/state.py#L667-L926`).
    pub fn add_node(&mut self, name: &str, f: NodeFn) -> Result<&mut Self, Fail> {
        self.add_node_with(name, f, NodeOpts::default())
    }

    /// `add_node(name, f, defer=…, input_schema=…, destinations=…)`.
    pub fn add_node_with(
        &mut self,
        name: &str,
        f: NodeFn,
        opts: NodeOpts,
    ) -> Result<&mut Self, Fail> {
        if self.nodes.contains_key(name) {
            return Err(fail(
                "ValueError",
                format!("Node `{name}` already present."),
            ));
        }
        if name == START || name == END {
            return Err(fail("ValueError", format!("Node `{name}` is reserved.")));
        }
        if name.contains('|') || name.contains(':') {
            return Err(fail(
                "ValueError",
                format!("'{name}' is a reserved character"),
            ));
        }
        // a node may share its name with a state key: nodes and channels are separate namespaces
        // upstream (its writers use `branch:to:<node>`)
        if let Some(keys) = &opts.input {
            self.add_keys(keys);
        }
        let f = if opts.tags.is_empty() && opts.metadata.is_none() {
            f
        } else {
            // the node's runnable tags (chat-model calls inside it inherit them) and metadata
            let tags = Arc::new(opts.tags.clone());
            let md = opts.metadata.clone().map(Arc::new);
            let inner = f;
            node_fn(move |i, ctx: NodeCtx| {
                // the task's config tags: the run's, then the node's (`merge_configs`)
                // (a task the loop runs has them already)
                let run = ctx.tags();
                if !run.ends_with(&tags) {
                    ctx.set_tags(if run.is_empty() {
                        tags.clone()
                    } else {
                        Arc::new(run.iter().chain(tags.iter()).cloned().collect())
                    });
                }
                ctx.set_node_metadata(md.clone());
                inner(i, ctx)
            })
        };
        self.nodes.insert(name.to_string(), (f, opts));
        Ok(self)
    }

    /// `add_node(name, compiled_graph)`: a subgraph node.
    pub fn add_subgraph(&mut self, name: &str, g: Arc<Graph>, ckpt: SubCheckpointer, mut opts: NodeOpts) -> Result<&mut Self, Fail> {
        opts.subgraph = Some((g.clone(), ckpt));
        self.add_node_with(name, subgraph(g, ckpt), opts)
    }

    /// `add_sequence([(name, node), …])`: add the nodes and chain them with edges.
    pub fn add_sequence(&mut self, nodes: Vec<(String, NodeFn)>) -> Result<&mut Self, Fail> {
        if nodes.is_empty() {
            return Err(fail("ValueError", "Sequence requires at least one node."));
        }
        let mut prev: Option<String> = None;
        for (name, f) in nodes {
            if self.nodes.contains_key(&name) {
                return Err(fail(
                    "ValueError",
                    format!(
                        "Node names must be unique: node with the name '{name}' already exists."
                    ),
                ));
            }
            self.add_node(&name, f)?;
            if let Some(p) = &prev {
                self.add_edge(p, &name)?;
            }
            prev = Some(name);
        }
        Ok(self)
    }

    /// `add_edge(src, dst)` (`graph/state.py#L928-L980`).
    pub fn add_edge(&mut self, src: &str, dst: &str) -> Result<&mut Self, Fail> {
        if src == END {
            return Err(fail("ValueError", "END cannot be a start node"));
        }
        if dst == START {
            return Err(fail("ValueError", "START cannot be an end node"));
        }
        let e = (src.to_string(), dst.to_string());
        if !self.edges.contains(&e) {
            self.edges.push(e);
        }
        Ok(self)
    }

    /// `set_entry_point(node)` = `add_edge(START, node)`.
    pub fn set_entry_point(&mut self, node: &str) -> Result<&mut Self, Fail> {
        self.add_edge(START, node)
    }

    /// `set_finish_point(node)` = `add_edge(node, END)`.
    pub fn set_finish_point(&mut self, node: &str) -> Result<&mut Self, Fail> {
        self.add_edge(node, END)
    }

    /// `add_edge([src…], dst)`: wait for all sources (AND join).
    pub fn add_waiting_edge(&mut self, srcs: &[&str], dst: &str) -> Result<&mut Self, Fail> {
        for s in srcs {
            if *s == END {
                return Err(fail("ValueError", "END cannot be a start node"));
            }
            if !self.nodes.contains_key(*s) {
                return Err(fail("ValueError", format!("Need to add_node `{s}` first")));
            }
        }
        if dst == START {
            return Err(fail("ValueError", "START cannot be an end node"));
        }
        if dst != END && !self.nodes.contains_key(dst) {
            return Err(fail(
                "ValueError",
                format!("Need to add_node `{dst}` first"),
            ));
        }
        self.waiting.push((
            srcs.iter().map(|s| s.to_string()).collect(),
            dst.to_string(),
        ));
        Ok(self)
    }

    /// `add_conditional_edges(src, path, path_map)`; `name` is the path function's name
    /// (two branches with the same name on one node are an error).
    pub fn add_conditional_edges(
        &mut self,
        src: &str,
        name: &str,
        path: PathFn,
        map: PathMap,
    ) -> Result<&mut Self, Fail> {
        if self
            .branches
            .iter()
            .any(|(f, b)| f == src && b.name == name)
        {
            return Err(fail(
                "ValueError",
                format!("Branch with name `{name}` already exists for node `{src}`"),
            ));
        }
        self.branches.push((
            src.to_string(),
            Branch {
                name: name.to_string(),
                path,
                path_async: None,
                ends: map.ends(),
            },
        ));
        Ok(self)
    }

    /// `add_conditional_edges(src, async_path, path_map)`: the same, with an async path function.
    pub fn add_conditional_edges_async(
        &mut self,
        src: &str,
        name: &str,
        path: AsyncPathFn,
        map: PathMap,
    ) -> Result<&mut Self, Fail> {
        let unused: PathFn = Arc::new(|_: &StateView| Ok(Vec::new()));
        self.add_conditional_edges(src, name, unused, map)?;
        self.branches.last_mut().expect("just added").1.path_async = Some(path);
        Ok(self)
    }

    /// `set_conditional_entry_point(path, path_map)`.
    pub fn set_conditional_entry_point(
        &mut self,
        name: &str,
        path: PathFn,
        map: PathMap,
    ) -> Result<&mut Self, Fail> {
        self.add_conditional_edges(START, name, path, map)
    }

    /// `compile()` (`graph/state.py#L1177-L1401`): validate, then build channels and nodes.
    pub fn compile(&self, opts: CompileOpts) -> Result<Graph, Fail> {
        let user = &self.nodes;
        let mut sources: Vec<&str> = self.edges.iter().map(|(s, _)| s.as_str()).collect();
        for (ss, _) in &self.waiting {
            sources.extend(ss.iter().map(String::as_str));
        }
        sources.extend(self.branches.iter().map(|(f, _)| f.as_str()));
        for (name, (_, o)) in user {
            if o.ends.is_some() {
                sources.push(name);
            }
        }
        for s in &sources {
            if *s != START && !user.contains_key(*s) {
                return Err(fail(
                    "ValueError",
                    format!("Found edge starting at unknown node '{s}'"),
                ));
            }
        }
        if !sources.contains(&START) {
            return Err(fail(
                "ValueError",
                "Graph must have an entrypoint: add at least one edge from START to another node",
            ));
        }
        let mut targets: Vec<&str> = self.edges.iter().map(|(_, d)| d.as_str()).collect();
        targets.extend(self.waiting.iter().map(|(_, d)| d.as_str()));
        for (from, b) in &self.branches {
            for (label, e) in b.ends.iter().flatten() {
                if e != END && !user.contains_key(e) {
                    let cond = match label {
                        Value::String(s) => s.clone(),
                        other => repr_value(other),
                    };
                    return Err(fail(
                        "ValueError",
                        format!("At '{from}' node, '{cond}' branch found unknown target '{e}'"),
                    ));
                }
            }
        }
        for (_, o) in user.values() {
            targets.extend(o.ends.iter().flatten().map(String::as_str));
        }
        for t in targets {
            if t != END && !user.contains_key(t) {
                return Err(fail(
                    "ValueError",
                    format!("Found edge ending at unknown node `{t}`"),
                ));
            }
        }
        for n in opts.interrupt_before.iter().chain(&opts.interrupt_after) {
            // `"*"`: every node (`All`)
            if n != "*" && !user.contains_key(n) {
                return Err(fail(
                    "ValueError",
                    format!("Interrupt node `{n}` not found"),
                ));
            }
        }

        let mut chan_specs: IndexMap<String, Channel> = IndexMap::new();
        for (k, c) in &self.state {
            chan_specs.insert(k.clone(), c.clone());
        }
        chan_specs.insert(START.into(), Channel::Ephemeral { guard: true });
        chan_specs.insert(TASKS.into(), Channel::Topic { accumulate: false });
        let blank = |name: &str,
                     func: Option<NodeFn>,
                     trigger: String,
                     is_start: bool,
                     input_keys: Option<Vec<String>>| Node {
            name: name.to_string(),
            func,
            triggers: vec![trigger],
            is_start,
            input_keys,
            branch_writes: Vec::new(),
            join_writes: Vec::new(),
            branches: Vec::new(),
            retry: Vec::new(),
            error_handler: None,
            cache: None,
            timeout: None,
            subgraph: None,
            subgraph_protocol: None,
            ends: None,
            metadata: None,
            tools: None,
            lc_id: None,
            tags: Vec::new(),
            task_tags: Vec::new(),
            single_input: false,
        };
        let mut nodes: IndexMap<String, Node> = IndexMap::new();
        nodes.insert(START.into(), blank(START, None, START.into(), true, None));
        // error handlers are nodes of their own (`__error_handler__<node>`, or the shared
        // `__default_error_handler__` from set_node_defaults), only ever scheduled on failure
        let default_retry = self.defaults.retry.clone().unwrap_or_default();
        let mut handlers: IndexMap<String, Arc<Node>> = IndexMap::new();
        let mut handler_of: HashMap<String, String> = HashMap::new();
        for (name, (_, o)) in user {
            let (hname, hf) = match (&o.error_handler, &self.defaults.error_handler) {
                (Some(h), _) => (format!("__error_handler__{name}"), h.clone()),
                (None, Some(h)) => ("__default_error_handler__".to_string(), h.clone()),
                (None, None) => continue,
            };
            handler_of.insert(name.clone(), hname.clone());
            if !handlers.contains_key(&hname) {
                let mut h = blank(
                    &hname,
                    Some(hf),
                    format!("branch:to:{hname}"),
                    false,
                    o.input.clone(),
                );
                h.retry = default_retry.clone();
                h.timeout = self.defaults.timeout.clone();
                handlers.insert(hname, Arc::new(h));
            }
        }
        for (name, (f, o)) in user {
            // a deferred node waits for the run to settle (`graph/state.py#L1529-L1534`)
            let trigger = if o.defer {
                Channel::LastValueAfterFinish
            } else {
                Channel::Ephemeral { guard: false }
            };
            chan_specs.insert(format!("branch:to:{name}"), trigger);
            nodes.insert(
                name.clone(),
                blank(
                    name,
                    Some(f.clone()),
                    format!("branch:to:{name}"),
                    false,
                    o.input.clone(),
                ),
            );
        }
        for (name, (_, o)) in user {
            let n = &mut nodes[name.as_str()];
            n.retry = o.retry.clone().unwrap_or_else(|| default_retry.clone());
            n.ends = o.ends.clone();
            n.cache = o.cache.clone().or_else(|| self.defaults.cache.clone());
            n.timeout = o.timeout.clone().or_else(|| self.defaults.timeout.clone());
            n.subgraph = o.subgraph.clone();
            n.subgraph_protocol = o.subgraph_protocol.clone();
            n.metadata = o.metadata.clone();
            n.tools = o.tools.clone();
            n.lc_id = o.lc_id.clone();
            n.tags = o.tags.clone();
            n.error_handler = handler_of.get(name).map(|h| handlers[h.as_str()].clone());
        }
        for (hname, h) in &handlers {
            chan_specs.insert(
                format!("branch:to:{hname}"),
                Channel::Ephemeral { guard: false },
            );
            nodes.insert(hname.clone(), (**h).clone());
        }
        for (src, dst) in &self.edges {
            if dst != END {
                nodes[src.as_str()]
                    .branch_writes
                    .push(format!("branch:to:{dst}"));
            }
        }
        for (starts, end) in &self.waiting {
            let chan = format!("join:{}:{end}", starts.join("+"));
            let names = starts.iter().cloned().collect();
            let deferred = user.get(end.as_str()).is_some_and(|(_, o)| o.defer);
            chan_specs.insert(
                chan.clone(),
                if deferred {
                    Channel::NamedBarrierAfterFinish(names)
                } else {
                    Channel::NamedBarrier(names)
                },
            );
            if end != END {
                nodes[end.as_str()].triggers.push(chan.clone());
            }
            for s in starts {
                nodes[s.as_str()].join_writes.push(chan.clone());
            }
        }
        for (from, b) in &self.branches {
            nodes[from.as_str()].branches.push(b.clone());
        }
        let mut trigger_to_nodes: HashMap<String, Vec<String>> = HashMap::new();
        for n in nodes.values() {
            for t in &n.triggers {
                trigger_to_nodes
                    .entry(t.clone())
                    .or_default()
                    .push(n.name.clone());
            }
        }
        Ok(Graph {
            state: self.state.clone(),
            state_keys: self.state_keys.clone(),
            input_keys: self
                .input_keys
                .clone()
                .unwrap_or_else(|| self.state_keys.clone()),
            output_keys: self
                .output_keys
                .clone()
                .unwrap_or_else(|| self.state_keys.clone()),
            stream_keys: self.state.keys().cloned().collect(),
            nodes: nodes.into_iter().map(|(k, v)| (k, Arc::new(v))).collect(),
            chan_specs,
            trigger_to_nodes,
            interrupt_before: opts.interrupt_before,
            interrupt_after: opts.interrupt_after,
            managed: self.managed.clone(),
            cache: opts.cache,
            store: opts.store,
            single_io: false,
            schema_info: self.schema_info.clone(),
            step_timeout: None,
            context_schema: self.context_schema.clone(),
            stream_transformers: opts.transformers,
            raw_io: None,
        })
    }
}
