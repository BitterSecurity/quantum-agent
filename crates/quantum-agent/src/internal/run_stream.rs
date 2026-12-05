//! `stream_events(version="v3")`: a run as protocol events through a transformer pipeline
//! (`langgraph/stream/`: `StreamMux`, `StreamChannel`, `transformers.py`, `run_stream.py`).
//!
//! Every stream part becomes a [`ProtocolEvent`] (`method` = mode, `namespace`, `seq`). The
//! root [`Mux`] runs each event through its transformers, which fill projections
//! ([`StreamChannel`]s: `values`, `lifecycle`, `subgraphs`, ...), then appends it to the main
//! log unless a transformer suppressed it. Subgraphs get a child mux with fresh transformers,
//! scoped to their namespace, reachable as [`SubgraphRunStream`] handles.
//!
//! Upstream pulls the graph forward as the caller reads (no thread) and buffers a projection
//! only once subscribed. Here the run is driven by a tokio task and every projection buffers
//! from the start; what each projection receives is the same.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};
use tokio::sync::Notify;

use crate::base::*;
use crate::checkpoint::Saver;
use crate::graph::Graph;
use crate::pregel::{Event, Input, RunOpts, invoke};
use crate::chat_stream::{ChatModelStream, message_to_events};
use crate::stream::{StreamCfg, StreamMode, StreamPart};

// ------------------------------------------------------------------------------ events

/// `ProtocolEvent`: `{type: "event", seq, method, params: {namespace, timestamp, data, interrupts}}`.
#[derive(Clone, Debug)]
pub struct ProtocolEvent {
    /// Set by the root mux when the event enters its log (shared with child logs).
    seq: Arc<AtomicU64>,
    pub method: String,
    pub namespace: Vec<String>,
    /// Wall-clock milliseconds (not monotonic: order by `seq`).
    pub timestamp: u64,
    pub data: Value,
    /// `values` events: the interrupts raised in the step.
    pub interrupts: Option<Vec<V>>,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default()
}

impl ProtocolEvent {
    pub fn new(method: impl Into<String>, namespace: Vec<String>, data: Value) -> Self {
        ProtocolEvent {
            seq: Arc::new(AtomicU64::new(0)),
            method: method.into(),
            namespace,
            timestamp: now_ms(),
            data,
            interrupts: None,
        }
    }

    /// `convert_to_protocol_event`.
    pub fn from_part(p: StreamPart) -> Self {
        let mut e = ProtocolEvent::new(p.mode.as_str(), p.ns, p.data);
        if p.mode == StreamMode::Values {
            e.interrupts = Some(p.interrupts);
        }
        e
    }

    pub fn seq(&self) -> Option<u64> {
        match self.seq.load(Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        }
    }

    /// The wire form.
    pub fn to_json(&self) -> Value {
        let mut params = Map::new();
        params.insert("namespace".into(), json!(self.namespace));
        params.insert("timestamp".into(), json!(self.timestamp));
        params.insert("data".into(), self.data.clone());
        if let Some(i) = &self.interrupts {
            params.insert("interrupts".into(), Value::Array(i.iter().map(|v| (**v).clone()).collect()));
        }
        let mut m = Map::new();
        m.insert("type".into(), json!("event"));
        if let Some(s) = self.seq() {
            m.insert("seq".into(), json!(s));
        }
        m.insert("method".into(), json!(self.method));
        m.insert("params".into(), Value::Object(params));
        Value::Object(m)
    }
}

// ------------------------------------------------------------------------------ channels

struct ChanState<T> {
    items: VecDeque<(u64, T)>,
    closed: bool,
    error: Option<String>,
}

/// `StreamChannel`: a drainable queue of a projection's items. Clones share the queue.
pub struct StreamChannel<T> {
    state: Arc<Mutex<ChanState<T>>>,
    notify: Arc<Notify>,
    stamps: Arc<AtomicU64>,
}

impl<T> Clone for StreamChannel<T> {
    fn clone(&self) -> Self {
        StreamChannel { state: self.state.clone(), notify: self.notify.clone(), stamps: self.stamps.clone() }
    }
}

impl<T: Clone> StreamChannel<T> {
    fn new(stamps: Arc<AtomicU64>) -> Self {
        StreamChannel {
            state: Arc::new(Mutex::new(ChanState { items: VecDeque::new(), closed: false, error: None })),
            notify: Arc::new(Notify::new()),
            stamps,
        }
    }

    pub(crate) fn push(&self, item: T) {
        let stamp = self.stamps.fetch_add(1, Ordering::Relaxed) + 1;
        let mut g = self.state.lock().unwrap();
        if !g.closed {
            g.items.push_back((stamp, item));
        }
        drop(g);
        self.notify.notify_waiters();
    }

    fn close(&self) {
        self.state.lock().unwrap().closed = true;
        self.notify.notify_waiters();
    }

    fn fail(&self, err: &str) {
        let mut g = self.state.lock().unwrap();
        if !g.closed {
            g.error = Some(err.to_string());
            g.closed = true;
        }
        drop(g);
        self.notify.notify_waiters();
    }

    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }

    /// The error the run ended with, once closed.
    pub fn error(&self) -> Option<String> {
        self.state.lock().unwrap().error.clone()
    }

    /// The next item without waiting.
    pub fn try_next(&self) -> Option<T> {
        self.state.lock().unwrap().items.pop_front().map(|(_, x)| x)
    }

    fn peek_stamp(&self) -> Option<u64> {
        self.state.lock().unwrap().items.front().map(|(s, _)| *s)
    }

    /// The next item; `None` once the channel is closed and drained (see [`Self::error`]).
    pub async fn next(&self) -> Option<T> {
        loop {
            let waiter = self.notify.notified();
            tokio::pin!(waiter);
            waiter.as_mut().enable();
            {
                let mut g = self.state.lock().unwrap();
                if let Some((_, x)) = g.items.pop_front() {
                    return Some(x);
                }
                if g.closed {
                    return None;
                }
            }
            waiter.await;
        }
    }

    /// Every remaining item, waiting for the channel to close.
    pub async fn collect(&self) -> Vec<T> {
        let mut out = Vec::new();
        while let Some(x) = self.next().await {
            out.push(x);
        }
        out
    }
}

// ------------------------------------------------------------------------------ transformers

/// What a transformer can do while handling an event: push into this mux's projections.
pub struct Emit<'a> {
    mux: &'a mut MuxCore,
}

impl Emit<'_> {
    /// Push `item` to projection `key`; a named (wired) projection also puts a protocol
    /// event into the main log (`StreamMux._forward`), bypassing the transformers.
    pub fn push(&mut self, key: &str, item: Value) {
        self.mux.push_projection(key, item);
    }

    /// The mux's scope (the namespace it runs within).
    pub fn scope(&self) -> &[String] {
        &self.mux.scope
    }
}

/// A projection a transformer declares in `init`.
pub struct ProjectionSpec {
    pub key: String,
    /// Forward pushes to the main log as `method` (`StreamChannel(name=…)`).
    pub wire_name: Option<String>,
}

/// `StreamTransformer`: observes protocol events and builds projections.
pub trait StreamTransformer: Send {
    /// Stream modes the graph must emit for this transformer.
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        Vec::new()
    }
    /// `_native = True`: wired projections forward under their own name, not `custom:<name>`.
    fn native(&self) -> bool {
        false
    }
    /// `before_builtins`.
    fn before_builtins(&self) -> bool {
        false
    }
    /// The projections this transformer pushes to.
    fn init(&mut self) -> Vec<ProjectionSpec>;
    /// Handle an event; `false` keeps it out of the main log.
    fn process(&mut self, event: &mut ProtocolEvent, out: &mut Emit) -> bool;
    /// The run ended normally.
    fn finalize(&mut self, _out: &mut Emit) {}
    /// The run ended with an error.
    fn fail(&mut self, _err: &RunEnd, _out: &mut Emit) {}
}

/// `(scope) -> transformer`: a fresh instance per mux (children included).
pub type TransformerFactory = Arc<dyn Fn(&[String]) -> Box<dyn StreamTransformer> + Send + Sync>;

/// How a run (or the part of it a mux sees) ended with an error.
#[derive(Clone, Debug)]
pub struct RunEnd {
    /// `failed`, `interrupted` or `drained` (`_status_from_exception`).
    pub status: &'static str,
    pub error: Option<String>,
    pub fail: Option<Fail>,
}

impl RunEnd {
    fn from_fail(f: &Fail) -> Self {
        match f {
            Fail::Interrupt(_) => RunEnd { status: "interrupted", error: None, fail: Some(f.clone()) },
            Fail::Py("GraphDrained", _) => RunEnd { status: "drained", error: None, fail: Some(f.clone()) },
            other => RunEnd { status: "failed", error: Some(fail_str(other)), fail: Some(f.clone()) },
        }
    }
}

/// `str(exc)`.
pub fn fail_str(f: &Fail) -> String {
    match f {
        Fail::Py("KeyError", m) => py_str_repr(m),
        Fail::Py(_, m) => m.clone(),
        Fail::Interrupt(_) | Fail::Parent(_) => String::new(),
    }
}

/// `str(exc)` from the `repr(exc)` an error write stores (`Kind('msg')`).
pub fn error_str_from_repr(repr: &str) -> String {
    let Some(open) = repr.find('(') else {
        return repr.to_string();
    };
    let kind = &repr[..open];
    let inner = repr[open + 1..].strip_suffix(')').unwrap_or(&repr[open + 1..]);
    if kind == "KeyError" {
        return inner.to_string();
    }
    let q = inner.chars().next();
    match q {
        Some(c @ ('\'' | '"')) if inner.len() >= 2 && inner.ends_with(c) => {
            let body = &inner[1..inner.len() - 1];
            let mut out = String::new();
            let mut it = body.chars();
            while let Some(ch) = it.next() {
                if ch == '\\' {
                    match it.next() {
                        Some('n') => out.push('\n'),
                        Some('t') => out.push('\t'),
                        Some('r') => out.push('\r'),
                        Some(o) => out.push(o),
                        None => {}
                    }
                } else {
                    out.push(ch);
                }
            }
            out
        }
        _ => inner.to_string(),
    }
}

/// `ValuesTransformer` / `UpdatesTransformer` / `CustomTransformer` / `CheckpointsTransformer`
/// / `DebugTransformer` / `TasksTransformer`: events of one mode at the mux's own scope.
pub struct ScopedTransformer {
    mode: StreamMode,
    scope: Vec<String>,
}

impl ScopedTransformer {
    pub fn factory(mode: StreamMode) -> TransformerFactory {
        Arc::new(move |scope: &[String]| Box::new(ScopedTransformer { mode, scope: scope.to_vec() }) as Box<dyn StreamTransformer>)
    }
}

impl StreamTransformer for ScopedTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![self.mode]
    }
    fn native(&self) -> bool {
        true
    }
    fn init(&mut self) -> Vec<ProjectionSpec> {
        vec![ProjectionSpec { key: self.mode.as_str().into(), wire_name: None }]
    }
    fn process(&mut self, event: &mut ProtocolEvent, out: &mut Emit) -> bool {
        if event.method == self.mode.as_str() && event.namespace == self.scope {
            out.push(self.mode.as_str(), event.data.clone());
        }
        true
    }
}

fn parse_ns_segment(seg: &str) -> (String, Option<String>) {
    match seg.split_once(':') {
        Some((n, t)) => (n.to_string(), Some(t.to_string())),
        None => (seg.to_string(), None),
    }
}

/// `_terminal_from_result`.
fn terminal_from_result(data: &Value) -> (&'static str, Option<String>) {
    if data["interrupts"].as_array().is_some_and(|a| !a.is_empty()) {
        return ("interrupted", None);
    }
    match &data["error"] {
        Value::Null => ("completed", None),
        Value::String(s) if s.is_empty() => ("completed", None),
        Value::String(s) => ("failed", Some(error_str_from_repr(s))),
        other => ("failed", Some(other.to_string())),
    }
}

/// `_TasksLifecycleBase`: subgraph discovery from `tasks` events.
#[derive(Default)]
struct TasksLifecycle {
    seen: HashSet<Vec<String>>,
    /// tracked namespace -> the parent task whose result closes it
    open: Vec<(Vec<String>, String)>,
    lc_by_ns: HashMap<Vec<String>, Option<String>>,
    pending_tool_calls: HashMap<String, String>,
}

struct Started {
    ns: Vec<String>,
    graph_name: Option<String>,
    trigger_call_id: Option<String>,
    cause: Option<Value>,
}

impl TasksLifecycle {
    /// A task start: the namespace to announce, if first seen and tracked.
    fn on_start(&mut self, ns: &[String], data: &Value, track: impl Fn(&[String]) -> bool) -> Option<Started> {
        self.lc_by_ns
            .entry(ns.to_vec())
            .or_insert_with(|| data["metadata"]["lc_agent_name"].as_str().map(String::from));
        if let Some(tid) = data["id"].as_str() {
            let input = &data["input"];
            let tc = match input {
                Value::Object(m) => m.get("tool_call").and_then(|t| t["id"].as_str()).map(String::from),
                Value::Array(a) => a.iter().find_map(|t| t["id"].as_str().map(String::from)),
                _ => None,
            };
            if let Some(tc) = tc {
                self.pending_tool_calls.insert(tid.to_string(), tc);
            }
        }
        if !track(ns) || self.seen.contains(ns) {
            return None;
        }
        self.seen.insert(ns.to_vec());
        let (parsed, trigger) = parse_ns_segment(ns.last().map(String::as_str).unwrap_or_default());
        let child_lc = data["metadata"]["lc_agent_name"].as_str().map(String::from);
        let is_subagent = child_lc.is_some();
        let graph_name = if is_subagent { child_lc } else { (!parsed.is_empty()).then_some(parsed) };
        let cause = match (&trigger, is_subagent) {
            (Some(t), true) => self
                .pending_tool_calls
                .get(t)
                .map(|tc| json!({"type": "toolCall", "tool_call_id": tc})),
            _ => None,
        };
        if let Some(t) = &trigger {
            self.open.push((ns.to_vec(), t.clone()));
        }
        Some(Started { ns: ns.to_vec(), graph_name, trigger_call_id: trigger, cause })
    }

    /// A task result: the tracked children it closes.
    fn on_result(&mut self, ns: &[String], data: &Value) -> Vec<(Vec<String>, &'static str, Option<String>)> {
        let Some(rid) = data["id"].as_str() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        self.open.retain(|(child, parent)| {
            if child.len() == ns.len() + 1 && child[..ns.len()] == *ns && parent == rid {
                let (s, e) = terminal_from_result(data);
                out.push((child.clone(), s, e));
                false
            } else {
                true
            }
        });
        out
    }
}

/// `LifecycleTransformer`: `lifecycle` payloads for subgraphs at every depth below the scope.
struct LifecycleTransformer {
    scope: Vec<String>,
    base: TasksLifecycle,
}

impl LifecycleTransformer {
    fn track(scope: &[String], ns: &[String]) -> bool {
        ns.len() > scope.len() && ns[..scope.len()] == *scope
    }
}

impl StreamTransformer for LifecycleTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Tasks]
    }
    fn native(&self) -> bool {
        true
    }
    fn init(&mut self) -> Vec<ProjectionSpec> {
        vec![ProjectionSpec { key: "lifecycle".into(), wire_name: Some("lifecycle".into()) }]
    }
    fn process(&mut self, event: &mut ProtocolEvent, out: &mut Emit) -> bool {
        if event.method != "tasks" {
            return true;
        }
        let ns = &event.namespace;
        if event.data.get("result").is_some() {
            for (child, status, error) in self.base.on_result(ns, &event.data) {
                out.push("lifecycle", lifecycle_terminal(&child, status, error));
            }
        } else {
            let scope = self.scope.clone();
            if let Some(s) = self.base.on_start(ns, &event.data, |n| Self::track(&scope, n))
                && let Some(t) = s.trigger_call_id
            {
                let mut p = Map::new();
                p.insert("event".into(), json!("started"));
                p.insert("namespace".into(), json!(s.ns));
                if let Some(g) = s.graph_name {
                    p.insert("graph_name".into(), json!(g));
                }
                p.insert("trigger_call_id".into(), json!(t));
                if let Some(c) = s.cause {
                    p.insert("cause".into(), c);
                }
                out.push("lifecycle", Value::Object(p));
            }
        }
        false
    }
    fn finalize(&mut self, out: &mut Emit) {
        for (ns, _) in std::mem::take(&mut self.base.open) {
            out.push("lifecycle", lifecycle_terminal(&ns, "completed", None));
        }
    }
    fn fail(&mut self, err: &RunEnd, out: &mut Emit) {
        for (ns, _) in std::mem::take(&mut self.base.open) {
            out.push("lifecycle", lifecycle_terminal(&ns, err.status, err.error.clone()));
        }
    }
}

fn lifecycle_terminal(ns: &[String], status: &str, error: Option<String>) -> Value {
    let mut p = Map::new();
    p.insert("event".into(), json!(status));
    p.insert("namespace".into(), json!(ns));
    if let Some(e) = error {
        p.insert("error".into(), json!(e));
    }
    Value::Object(p)
}

// ------------------------------------------------------------------------------ messages

/// `MessagesTransformer`: one [`ChatModelStream`] per chat-model call (protocol events routed
/// by `run_id`) or per whole message a node returned (replayed with `message_to_events`), at
/// the mux's own level. Tool messages are left to the state.
struct MessagesTransformer {
    log: StreamChannel<ChatModelStream>,
    by_run: HashMap<String, ChatModelStream>,
    ignored: HashSet<String>,
}

impl MessagesTransformer {
    fn new(stamps: Arc<AtomicU64>) -> Self {
        MessagesTransformer { log: StreamChannel::new(stamps), by_run: HashMap::new(), ignored: HashSet::new() }
    }

    fn process(&mut self, data: &Value) {
        let (Some(payload), meta) = (data.get(0), data.get(1).cloned().unwrap_or(Value::Null)) else { return };
        let node = meta.get("langgraph_node").and_then(Value::as_str).map(String::from);
        let run_id = meta.get("run_id").map(|r| r.as_str().map(String::from).unwrap_or_else(|| r.to_string())).unwrap_or_default();
        if let Some(ev) = payload.get("event").and_then(Value::as_str) {
            if ev == "message-start" {
                if payload.get("role").and_then(Value::as_str) == Some("tool") {
                    self.ignored.insert(run_id);
                    return;
                }
                let mid = payload.get("message_id").and_then(|m| (!m.is_null()).then(|| m.as_str().map(String::from).unwrap_or_else(|| m.to_string())));
                let s = ChatModelStream::new(Vec::new(), node, mid);
                self.by_run.insert(run_id, s.clone());
                self.log.push(s.clone());
                s.dispatch(payload);
            } else if self.ignored.contains(&run_id) {
                if ev == "message-finish" {
                    self.ignored.remove(&run_id);
                }
            } else if let Some(s) = self.by_run.get(&run_id).cloned() {
                s.dispatch(payload);
                if ev == "message-finish" {
                    self.by_run.remove(&run_id);
                }
            }
            return;
        }
        let t = payload.get("type").and_then(Value::as_str).unwrap_or("");
        if crate::stream::is_message(payload) && t != "AIMessageChunk" && t != "tool" {
            let id = payload.get("id").and_then(Value::as_str).map(String::from);
            let s = ChatModelStream::new(Vec::new(), node, id.clone());
            for e in message_to_events(payload, id.as_deref()) {
                s.dispatch(&e);
            }
            self.log.push(s);
        }
    }

    fn finalize(&mut self) {
        // a call that never sent `message-finish` (a custom `ChatModel` that skipped
        // `emit_final`): end it so `output()` returns instead of waiting past the run
        for s in self.by_run.values() {
            s.end_unfinished();
        }
        self.by_run.clear();
        self.ignored.clear();
        self.log.close();
    }

    fn fail(&mut self, err: &str) {
        for s in self.by_run.values() {
            s.fail(err);
        }
        self.by_run.clear();
        self.ignored.clear();
        self.log.fail(err);
    }
}

// ------------------------------------------------------------------------------ tool calls

/// `ToolCallStream`: one tool call of the `tools` channel — its input, output deltas, and its
/// output or error once completed. Clones share state.
#[derive(Clone)]
pub struct ToolCallStream(Arc<Mutex<ToolCallState>>);

#[derive(Default, Debug, Clone)]
pub struct ToolCallState {
    pub tool_call_id: String,
    pub tool_name: String,
    pub input: Option<Value>,
    pub output_deltas: Vec<Value>,
    pub output: Option<Value>,
    pub error: Option<String>,
    pub completed: bool,
}

impl ToolCallStream {
    /// A snapshot of the call so far.
    pub fn state(&self) -> ToolCallState {
        self.0.lock().unwrap().clone()
    }
}

/// `_normalize_tool_output`: a `ToolMessage`'s content, else the output as is.
fn normalize_tool_output(v: Option<&Value>) -> Value {
    match v {
        Some(m) if m.get("type").and_then(Value::as_str) == Some("tool") => m.get("content").cloned().unwrap_or(Value::Null),
        Some(v) => v.clone(),
        None => Value::Null,
    }
}

/// `ToolCallTransformer` (`langgraph.prebuilt._tool_call_transformer`): register it to stream
/// `tools` and get `RunStream::tool_calls()` (one [`ToolCallStream`] per `tool-started`). The
/// `tools` events stay in the main log.
pub struct ToolCallTransformer;

impl ToolCallTransformer {
    pub fn factory() -> TransformerFactory {
        Arc::new(|_scope: &[String]| Box::new(ToolCallTransformer) as Box<dyn StreamTransformer>)
    }
}

impl StreamTransformer for ToolCallTransformer {
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Tools]
    }
    fn native(&self) -> bool {
        true
    }
    fn init(&mut self) -> Vec<ProjectionSpec> {
        Vec::new()
    }
    fn process(&mut self, _event: &mut ProtocolEvent, _out: &mut Emit) -> bool {
        true
    }
}

/// The `tool_calls` projection of a mux (fed by `tools` events at its own level).
struct ToolCallsRouter {
    log: StreamChannel<ToolCallStream>,
    active: HashMap<String, ToolCallStream>,
}

impl ToolCallsRouter {
    fn process(&mut self, data: &Value) {
        let Some(id) = data.get("tool_call_id").and_then(Value::as_str).map(String::from) else { return };
        match data.get("event").and_then(Value::as_str) {
            Some("tool-started") => {
                let s = ToolCallStream(Arc::new(Mutex::new(ToolCallState {
                    tool_call_id: id.clone(),
                    tool_name: data.get("tool_name").and_then(Value::as_str).unwrap_or("").into(),
                    input: data.get("input").cloned(),
                    ..Default::default()
                })));
                self.active.insert(id, s.clone());
                self.log.push(s);
            }
            Some("tool-output-delta") => {
                if let Some(s) = self.active.get(&id) {
                    s.0.lock().unwrap().output_deltas.push(data.get("delta").cloned().unwrap_or(Value::Null));
                }
            }
            Some("tool-finished") => {
                if let Some(s) = self.active.remove(&id) {
                    let mut st = s.0.lock().unwrap();
                    st.output = Some(normalize_tool_output(data.get("output")));
                    st.completed = true;
                }
            }
            Some("tool-error") => {
                if let Some(s) = self.active.remove(&id) {
                    let mut st = s.0.lock().unwrap();
                    st.error = Some(data.get("message").and_then(Value::as_str).unwrap_or("").into());
                    st.completed = true;
                }
            }
            _ => {}
        }
    }

    fn finalize(&mut self) {
        for s in self.active.values() {
            let mut st = s.0.lock().unwrap();
            if !st.completed {
                st.completed = true;
            }
        }
        self.active.clear();
        self.log.close();
    }

    fn fail(&mut self, msg: &str) {
        for s in self.active.values() {
            let mut st = s.0.lock().unwrap();
            if !st.completed {
                st.error = Some(msg.to_string());
                st.completed = true;
            }
        }
        self.active.clear();
        self.log.fail(msg);
    }
}

// ------------------------------------------------------------------------------ mux

/// What a run stream (root or subgraph) tracks from its own-scope `values` events.
#[derive(Default)]
struct RunState {
    latest: Option<Value>,
    interrupted: bool,
    interrupts: Vec<V>,
    /// Subgraph handles: status, error.
    status: &'static str,
    error: Option<String>,
    seen_terminal: bool,
    /// The run's error (root).
    fail: Option<Fail>,
}

struct Projection {
    chan: StreamChannel<Value>,
    method: Option<String>,
}

struct MuxCore {
    scope: Vec<String>,
    assign_seq: bool,
    seq: u64,
    stamps: Arc<AtomicU64>,
    log: StreamChannel<ProtocolEvent>,
    projections: HashMap<String, Projection>,
    order: Vec<String>,
    /// The first projection key two transformers registered (`try_stream_events` fails on it).
    conflict: Option<String>,
}

impl MuxCore {
    fn push_projection(&mut self, key: &str, item: Value) {
        let Some(p) = self.projections.get(key) else {
            return;
        };
        p.chan.push(item.clone());
        if let Some(method) = p.method.clone() {
            // `_forward`: straight into the log, namespace [], bypassing transformers
            let e = ProtocolEvent::new(method, Vec::new(), item);
            if self.assign_seq {
                self.seq += 1;
                e.seq.store(self.seq, Ordering::Relaxed);
            }
            self.log.push(e);
        }
    }
}

struct SubgraphEntry {
    mux: Box<Mux>,
    handle: SubgraphRunStream,
}

/// `StreamMux`.
pub(crate) struct Mux {
    core: MuxCore,
    factories: Arc<Vec<TransformerFactory>>,
    transformers: Vec<(Box<dyn StreamTransformer>, bool)>,
    // `SubgraphTransformer` (built in: it owns the child muxes)
    sub_base: TasksLifecycle,
    children: Vec<(Vec<String>, SubgraphEntry)>,
    subgraphs: StreamChannel<SubgraphRunStream>,
    // `MessagesTransformer` (built in: its projection holds `ChatModelStream`s)
    messages: MessagesTransformer,
    tool_calls: ToolCallsRouter,
    state: Arc<Mutex<RunState>>,
}

impl Mux {
    fn new(factories: Arc<Vec<TransformerFactory>>, scope: Vec<String>, assign_seq: bool, stamps: Arc<AtomicU64>) -> Self {
        let mut core = MuxCore {
            scope: scope.clone(),
            assign_seq,
            seq: 0,
            stamps: stamps.clone(),
            log: StreamChannel::new(stamps.clone()),
            projections: HashMap::new(),
            order: Vec::new(),
            conflict: None,
        };
        let built: Vec<Box<dyn StreamTransformer>> = factories.iter().map(|f| f(&scope)).collect();
        let (mut pre, mut rest): (Vec<_>, Vec<_>) = (Vec::new(), Vec::new());
        for t in built {
            if t.before_builtins() { pre.push(t) } else { rest.push(t) }
        }
        let mut transformers = Vec::new();
        for mut t in pre.into_iter().chain(rest) {
            let native = t.native();
            for spec in t.init() {
                // `_register`: a key another transformer (or a built-in projection) owns
                if core.projections.contains_key(&spec.key) || matches!(spec.key.as_str(), "messages" | "subgraphs") {
                    core.conflict.get_or_insert_with(|| spec.key.clone());
                }
                let method = spec.wire_name.map(|n| if native { n } else { format!("custom:{n}") });
                core.order.push(spec.key.clone());
                core.projections.insert(spec.key, Projection { chan: StreamChannel::new(stamps.clone()), method });
            }
            transformers.push((t, native));
        }
        Mux {
            core,
            factories,
            transformers,
            sub_base: TasksLifecycle::default(),
            children: Vec::new(),
            subgraphs: StreamChannel::new(stamps.clone()),
            messages: MessagesTransformer::new(stamps.clone()),
            tool_calls: ToolCallsRouter { log: StreamChannel::new(stamps), active: HashMap::new() },
            state: Arc::new(Mutex::new(RunState { status: "started", ..Default::default() })),
        }
    }

    fn modes(&self) -> Vec<StreamMode> {
        let mut m: Vec<StreamMode> = self.transformers.iter().flat_map(|(t, _)| t.required_stream_modes()).collect();
        m.push(StreamMode::Tasks); // subgraph discovery
        m.push(StreamMode::Messages); // `MessagesTransformer`
        m.sort_by_key(|x| x.as_str());
        m.dedup();
        m
    }

    fn channels(&self) -> HashMap<String, StreamChannel<Value>> {
        self.core.projections.iter().map(|(k, p)| (k.clone(), p.chan.clone())).collect()
    }

    /// `_observe_event`.
    fn observe(&self, e: &ProtocolEvent) {
        if e.method == "values" && e.namespace == self.core.scope {
            let mut s = self.state.lock().unwrap();
            s.latest = Some(e.data.clone());
            if let Some(i) = &e.interrupts
                && !i.is_empty()
            {
                s.interrupted = true;
                s.interrupts.extend(i.iter().cloned());
            }
        }
    }

    fn push(&mut self, mut e: ProtocolEvent) {
        let mut keep = true;
        for (t, _) in self.transformers.iter_mut() {
            if !t.process(&mut e, &mut Emit { mux: &mut self.core }) {
                keep = false;
            }
        }
        // `MessagesTransformer.process` (own level only)
        if e.method == "messages" && e.namespace == self.core.scope {
            self.messages.process(&e.data);
        }
        // `ToolCallTransformer.process` (own level only)
        if e.method == "tools" && e.namespace == self.core.scope {
            self.tool_calls.process(&e.data);
        }
        // `SubgraphTransformer.process`
        if e.method == "tasks" {
            let scope = self.core.scope.clone();
            let ns = e.namespace.clone();
            if e.data.get("result").is_some() {
                for (child, status, error) in self.sub_base.on_result(&ns, &e.data) {
                    self.terminal(&child, status, error, None);
                }
            } else if let Some(s) = self.sub_base.on_start(&ns, &e.data, |n| n.len() == scope.len() + 1 && n[..scope.len()] == *scope) {
                let child = Mux::new(self.factories.clone(), s.ns.clone(), false, self.core.stamps.clone());
                let handle = SubgraphRunStream {
                    run: RunStream::from_mux(&child),
                    path: s.ns.clone(),
                    graph_name: s.graph_name,
                    trigger_call_id: s.trigger_call_id,
                };
                self.subgraphs.push(handle.clone());
                self.children.push((s.ns, SubgraphEntry { mux: Box::new(child), handle }));
            }
            keep = false;
        }
        let depth = self.core.scope.len();
        if e.namespace.len() > depth
            && let Some((_, entry)) = self.children.iter_mut().find(|(p, _)| *p == e.namespace[..depth + 1])
            && !entry.mux.core.log.is_closed()
        {
            entry.mux.observe(&e);
            entry.mux.push(e.clone());
        }
        if keep {
            if self.core.assign_seq {
                self.core.seq += 1;
                e.seq.store(self.core.seq, Ordering::Relaxed);
            }
            self.core.log.push(e);
        }
    }

    /// Mark a child handle terminal once, then close or fail its mux.
    fn terminal(&mut self, ns: &[String], status: &'static str, error: Option<String>, end: Option<&RunEnd>) {
        let Some((_, entry)) = self.children.iter_mut().find(|(p, _)| p == ns) else {
            return;
        };
        {
            let mut s = entry.handle.run.state.lock().unwrap();
            if s.seen_terminal {
                return;
            }
            s.status = status;
            if error.is_some() && s.error.is_none() {
                s.error = error.clone();
            }
            s.seen_terminal = true;
        }
        if entry.mux.core.log.is_closed() {
            return;
        }
        match (status, end) {
            (_, Some(end)) => entry.mux.fail(end),
            ("failed", None) => {
                let msg = error.unwrap_or_else(|| "Subgraph failed".into());
                entry.mux.fail(&RunEnd { status: "failed", error: Some(msg.clone()), fail: Some(Fail::Py("RuntimeError", msg)) })
            }
            _ => entry.mux.close(),
        }
    }

    fn close(&mut self) {
        for (t, _) in self.transformers.iter_mut() {
            t.finalize(&mut Emit { mux: &mut self.core });
        }
        // `SubgraphTransformer.finalize`: open children complete
        for (ns, _) in std::mem::take(&mut self.sub_base.open) {
            self.terminal(&ns, "completed", None, None);
        }
        let all: Vec<Vec<String>> = self.children.iter().map(|(p, _)| p.clone()).collect();
        for ns in all {
            self.terminal(&ns, "completed", None, None);
        }
        for p in self.core.projections.values() {
            p.chan.close();
        }
        self.subgraphs.close();
        self.messages.finalize();
        self.tool_calls.finalize();
        self.core.log.close();
    }

    fn fail(&mut self, end: &RunEnd) {
        for (t, _) in self.transformers.iter_mut() {
            t.fail(end, &mut Emit { mux: &mut self.core });
        }
        self.sub_base.open.clear();
        let all: Vec<Vec<String>> = self.children.iter().map(|(p, _)| p.clone()).collect();
        for ns in all {
            let Some((_, entry)) = self.children.iter_mut().find(|(p, _)| *p == ns) else { continue };
            {
                let mut s = entry.handle.run.state.lock().unwrap();
                if !s.seen_terminal {
                    s.status = end.status;
                    if end.error.is_some() && s.error.is_none() {
                        s.error = end.error.clone();
                    }
                    s.seen_terminal = true;
                }
            }
            if !entry.mux.core.log.is_closed() {
                entry.mux.fail(end);
            }
        }
        let msg = end.error.clone().unwrap_or_else(|| end.status.to_string());
        self.state.lock().unwrap().fail = end.fail.clone();
        for p in self.core.projections.values() {
            p.chan.fail(&msg);
        }
        self.subgraphs.fail(&msg);
        self.messages.fail(&msg);
        self.tool_calls.fail(&msg);
        self.core.log.fail(&msg);
    }
}

// ------------------------------------------------------------------------------ run streams

/// One [`RunStream::interleave`] item.
#[derive(Clone)]
pub enum Interleaved {
    /// A projection's value (`values`, `updates`, a custom channel, …).
    Value(Value),
    /// A chat-model call as it starts (`run.messages`).
    Message(ChatModelStream),
    /// A direct-child subgraph as it starts (`run.subgraphs`).
    Subgraph(SubgraphRunStream),
    /// A tool call as it starts (`run.tool_calls`).
    ToolCall(ToolCallStream),
}

impl Interleaved {
    pub fn to_json(&self) -> Value {
        match self {
            Interleaved::Value(v) => v.clone(),
            Interleaved::Message(m) => json!({"node": m.node(), "message_id": m.message_id()}),
            Interleaved::Subgraph(s) => json!({"path": s.path, "graph_name": s.graph_name}),
            Interleaved::ToolCall(c) => {
                let s = c.state();
                json!({"tool_call_id": s.tool_call_id, "tool_name": s.tool_name, "input": s.input})
            }
        }
    }
}

/// `GraphRunStream`: a run's protocol events and projections.
#[derive(Clone)]
pub struct RunStream {
    events: StreamChannel<ProtocolEvent>,
    projections: HashMap<String, StreamChannel<Value>>,
    subgraphs: StreamChannel<SubgraphRunStream>,
    messages: StreamChannel<ChatModelStream>,
    tool_calls: StreamChannel<ToolCallStream>,
    state: Arc<Mutex<RunState>>,
    driver: Option<Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>>,
    shared: Option<Arc<Mutex<Mux>>>,
}

impl RunStream {
    fn from_mux(m: &Mux) -> Self {
        RunStream {
            events: m.core.log.clone(),
            projections: m.channels(),
            subgraphs: m.subgraphs.clone(),
            messages: m.messages.log.clone(),
            tool_calls: m.tool_calls.log.clone(),
            state: m.state.clone(),
            driver: None,
            shared: None,
        }
    }

    /// The error the run (or this subgraph) ended with.
    pub fn failure(&self) -> Option<Fail> {
        self.state.lock().unwrap().fail.clone()
    }

    /// The main event log (`for event in run`).
    pub fn events(&self) -> &StreamChannel<ProtocolEvent> {
        &self.events
    }

    /// A projection by key (`run.extensions[key]`).
    pub fn extension(&self, key: &str) -> Option<&StreamChannel<Value>> {
        self.projections.get(key)
    }

    /// `run.values`: the state after each step, at this run's own level.
    pub fn values(&self) -> &StreamChannel<Value> {
        &self.projections["values"]
    }

    /// `run.lifecycle`.
    pub fn lifecycle(&self) -> &StreamChannel<Value> {
        &self.projections["lifecycle"]
    }

    /// `run.subgraphs`: direct-child subgraph handles as they start.
    /// `run.messages`: one [`ChatModelStream`] per chat-model call or returned message, at this
    /// run's own level.
    /// `run.tool_calls` (with [`ToolCallTransformer`] registered): one [`ToolCallStream`] per
    /// tool call at this run's own level.
    pub fn tool_calls(&self) -> &StreamChannel<ToolCallStream> {
        &self.tool_calls
    }

    pub fn messages(&self) -> &StreamChannel<ChatModelStream> {
        &self.messages
    }

    pub fn subgraphs(&self) -> &StreamChannel<SubgraphRunStream> {
        &self.subgraphs
    }

    /// Projection keys.
    pub fn extension_keys(&self) -> Vec<String> {
        let mut k: Vec<String> = self.projections.keys().cloned().collect();
        k.sort();
        k
    }

    /// Wait for the run's end (for a subgraph handle: its own end).
    pub async fn done(&self) {
        while !self.events.is_closed() {
            let n = self.events.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.events.is_closed() {
                break;
            }
            n.await;
        }
    }

    fn result<T>(&self, f: impl FnOnce(&RunState) -> T) -> Result<T, Fail> {
        let s = self.state.lock().unwrap();
        if let Some(e) = &s.fail {
            return Err(e.clone());
        }
        if let Some(err) = self.events.error()
            && s.status == "failed"
        {
            return Err(Fail::Py("RuntimeError", err));
        }
        Ok(f(&s))
    }

    /// (latest own-level state, interrupted, interrupts) without waiting.
    pub fn values_latest(&self) -> (Value, bool, Vec<V>) {
        let s = self.state.lock().unwrap();
        (s.latest.clone().unwrap_or(Value::Null), s.interrupted, s.interrupts.clone())
    }

    /// `run.output`: the last own-level state (waits for the end; the run's error, if any).
    pub async fn output(&self) -> Result<Option<Value>, Fail> {
        self.done().await;
        self.result(|s| s.latest.clone())
    }

    /// `run.interrupted`.
    pub async fn interrupted(&self) -> Result<bool, Fail> {
        self.done().await;
        self.result(|s| s.interrupted)
    }

    /// `run.interrupts`.
    pub async fn interrupts(&self) -> Result<Vec<V>, Fail> {
        self.done().await;
        self.result(|s| s.interrupts.clone())
    }

    /// `run.interleave(*names)`: the next item across projections, in push order — any
    /// projection key, plus the native `messages`, `subgraphs` and `tool_calls` channels.
    pub async fn interleave(&self, names: &[&str]) -> Option<(String, Interleaved)> {
        loop {
            let mut waiters = Vec::new();
            let mut best: Option<(u64, &str)> = None;
            let mut open = false;
            for &n in names {
                let (stamp, notify, closed) = match n {
                    "messages" => (self.messages.peek_stamp(), self.messages.notify.clone(), self.messages.is_closed()),
                    "subgraphs" => (self.subgraphs.peek_stamp(), self.subgraphs.notify.clone(), self.subgraphs.is_closed()),
                    "tool_calls" => (self.tool_calls.peek_stamp(), self.tool_calls.notify.clone(), self.tool_calls.is_closed()),
                    _ => match self.projections.get(n) {
                        Some(c) => (c.peek_stamp(), c.notify.clone(), c.is_closed()),
                        None => continue,
                    },
                };
                waiters.push(notify);
                if let Some(s) = stamp
                    && best.is_none_or(|(b, _)| s < b)
                {
                    best = Some((s, n));
                }
                open |= !closed;
            }
            let mut notified: Vec<_> = waiters.iter().map(|n| Box::pin(n.notified())).collect();
            for n in notified.iter_mut() {
                n.as_mut().enable();
            }
            // (re-check after registering: an item pushed in between is not missed)
            if best.is_none() {
                for &n in names {
                    let s = match n {
                        "messages" => self.messages.peek_stamp(),
                        "subgraphs" => self.subgraphs.peek_stamp(),
                        "tool_calls" => self.tool_calls.peek_stamp(),
                        _ => self.projections.get(n).and_then(|c| c.peek_stamp()),
                    };
                    if let Some(s) = s
                        && best.is_none_or(|(b, _)| s < b)
                    {
                        best = Some((s, n));
                    }
                }
            }
            if let Some((_, name)) = best {
                let item = match name {
                    "messages" => self.messages.try_next().map(Interleaved::Message),
                    "subgraphs" => self.subgraphs.try_next().map(Interleaved::Subgraph),
                    "tool_calls" => self.tool_calls.try_next().map(Interleaved::ToolCall),
                    _ => self.projections[name].try_next().map(Interleaved::Value),
                };
                if let Some(item) = item {
                    return Some((name.to_string(), item));
                }
                continue;
            }
            if !open {
                return None;
            }
            futures_select(notified).await;
        }
    }

    /// [`Self::interleave`] with each item as JSON: `messages` items are `{node, message_id}`
    /// of each `ChatModelStream` as it starts, `subgraphs` items `{path, graph_name}`,
    /// `tool_calls` items the call's state so far.
    pub async fn interleave_next(&self, names: &[&str]) -> Option<(String, Value)> {
        let (name, item) = self.interleave(names).await?;
        Some((name, item.to_json()))
    }

    /// `run.abort()`: stop the run and close the streams.
    pub fn abort(&self) {
        if let Some(d) = &self.driver
            && let Some(h) = d.lock().unwrap().take()
        {
            h.abort();
        }
        if let Some(m) = &self.shared {
            let mut m = m.lock().unwrap();
            if !m.core.log.is_closed() {
                m.close();
            }
        }
    }
}

async fn futures_select(mut fs: Vec<std::pin::Pin<Box<tokio::sync::futures::Notified<'_>>>>) {
    std::future::poll_fn(|cx| {
        for f in fs.iter_mut() {
            if f.as_mut().poll(cx).is_ready() {
                return std::task::Poll::Ready(());
            }
        }
        std::task::Poll::Pending
    })
    .await
}

use std::future::Future;

/// `SubgraphRunStream`: a handle on a subgraph run inside the root run.
#[derive(Clone)]
pub struct SubgraphRunStream {
    pub run: RunStream,
    /// Its namespace (`node:task_id` per level).
    pub path: Vec<String>,
    pub graph_name: Option<String>,
    pub trigger_call_id: Option<String>,
}

impl SubgraphRunStream {
    /// `started`, `completed`, `failed`, `interrupted` or `drained`.
    pub fn status(&self) -> &'static str {
        self.run.state.lock().unwrap().status
    }
    pub fn error(&self) -> Option<String> {
        self.run.state.lock().unwrap().error.clone()
    }
}

/// The transformers every v3 run has: values, lifecycle (+ subgraphs, built in).
/// (`MessagesTransformer` comes with the LLM layer.)
pub fn default_transformers() -> Vec<TransformerFactory> {
    vec![
        ScopedTransformer::factory(StreamMode::Values),
        Arc::new(|scope: &[String]| {
            Box::new(LifecycleTransformer { scope: scope.to_vec(), base: TasksLifecycle::default() }) as Box<dyn StreamTransformer>
        }),
    ]
}

/// `graph.stream_events(input, config, version="v3", transformers=[...])`: run on a tokio task;
/// read the returned stream's events and projections as they arrive.
pub fn stream_events(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    input: Input,
    opts: RunOpts,
    transformers: Vec<TransformerFactory>,
) -> RunStream {
    match try_stream_events(g, saver, thread, input, opts, transformers) {
        Ok(run) => run,
        Err(f) => {
            // the run never starts: its streams close with the error
            let mux = Mux::new(Arc::new(default_transformers()), Vec::new(), true, Arc::new(AtomicU64::new(0)));
            let mut run = RunStream::from_mux(&mux);
            let shared = Arc::new(Mutex::new(mux));
            shared.lock().unwrap().fail(&RunEnd::from_fail(&f));
            run.shared = Some(shared);
            run
        }
    }
}

/// [`stream_events`] that fails as upstream's call does when two transformers register the same
/// projection key (`ValueError`), before the run starts.
pub fn try_stream_events(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    input: Input,
    opts: RunOpts,
    transformers: Vec<TransformerFactory>,
) -> Result<RunStream, Fail> {
    // `[Values, Messages, Lifecycle, Subgraph, *compiled, *extra]`
    let mut factories = default_transformers();
    factories.extend(g.stream_transformers.iter().cloned());
    factories.extend(transformers);
    let mux = Mux::new(Arc::new(factories), Vec::new(), true, Arc::new(AtomicU64::new(0)));
    if let Some(k) = &mux.core.conflict {
        return Err(fail("ValueError", format!("Transformer returned projection keys that conflict with already-registered keys: {}", crate::pycompat::py_repr(&Value::String(k.clone())))));
    }
    let cfg = StreamCfg::new(&mux.modes()).with_subgraphs(true).with_messages_v2(true);
    let mut run = RunStream::from_mux(&mux);
    let shared = Arc::new(Mutex::new(mux));
    run.shared = Some(shared.clone());
    let (g, saver, thread) = (g.clone(), saver.clone(), thread.to_string());
    let opts = RunOpts { stream: cfg, ..opts };
    let handle = tokio::spawn(async move {
        let m = shared.clone();
        let mut sink = move |e: Event| {
            let mut mux = m.lock().unwrap();
            for p in e.parts(&cfg) {
                let ev = ProtocolEvent::from_part(p);
                mux.observe(&ev);
                mux.push(ev);
            }
        };
        let res = invoke(&g, &saver, &thread, input, &opts, &mut sink).await;
        let mut mux = shared.lock().unwrap();
        match res {
            Ok(()) => mux.close(),
            Err(f) => mux.fail(&RunEnd::from_fail(&f)),
        }
    });
    run.driver = Some(Arc::new(Mutex::new(Some(handle))));
    Ok(run)
}
