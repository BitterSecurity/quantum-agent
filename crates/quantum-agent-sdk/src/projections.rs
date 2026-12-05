//! Typed projections of the v3 thread stream (`_async/stream.py` `_MessagesProjection`,
//! `_ToolCallsProjection`, `_SubgraphsProjection`, `_ExtensionsProjection`, `ScopedStreamHandle`,
//! `ToolCallHandle`, `interleave_projections`; `stream/decoders.py`).
//!
//! - [`ThreadStream::messages`]: one [`ChatModelStream`] per root-namespace `message-start`.
//! - [`ThreadStream::tool_calls`]: one [`ToolCallHandle`] per root-namespace `tool-started`
//!   (output deltas, then the output or the tool's error).
//! - [`ThreadStream::subgraphs`]: one [`ScopedStreamHandle`] per direct child invocation
//!   (discovered from its `tasks` events or its `lifecycle: started`), which buffers its own
//!   `messages` / `tools` / `tasks` events so they can be read after the parent projection
//!   finished, and has the same projections scoped to its namespace.
//! - [`ThreadStream::extension`]: the `params.data` of one named custom channel.
//! - [`ThreadStream::interleave_projections`]: several of the above (plus `values`,
//!   `updates`, `checkpoints`, `tasks`) from one subscription, in server order.
//!
//! As upstream, the decoders run while the projection is iterated: drain the projection (or
//! iterate it concurrently) before awaiting what an item carries (a message's text, a tool
//! call's output).

use std::collections::{HashSet, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures_core::Stream;
use futures_util::StreamExt;
use indexmap::IndexMap;
use serde_json::Value;
use tokio::sync::Notify;

use crate::chat_stream::{ChatModelStream, Projection};
use crate::errors::{Error, Result};
use crate::thread_stream::{EventStream, Shared, SubscribeParams, Terminal, ThreadStream, compute_union_filter, infer_channel};

/// A boxed stream of projection items.
pub type ItemStream<T> = Pin<Box<dyn Stream<Item = T> + Send>>;

/// Channel names `interleave_projections` decodes itself (`SUPPORTED_INTERLEAVE_CHANNELS`).
pub const SUPPORTED_INTERLEAVE_CHANNELS: [&str; 7] = ["values", "messages", "tool_calls", "subgraphs", "updates", "checkpoints", "tasks"];
/// Protocol channels that are not valid interleave names (`RESERVED_INTERLEAVE_CHANNELS`).
pub const RESERVED_INTERLEAVE_CHANNELS: [&str; 3] = ["lifecycle", "tools", "input"];

const TOOL_STREAM_CLOSED: &str = "Tool call stream closed before terminal tool event.";

pub(crate) fn event_ns(e: &Value) -> Vec<String> {
    e.pointer("/params/namespace").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

fn method(e: &Value) -> Option<&str> {
    e.get("method").and_then(Value::as_str)
}

fn data(e: &Value) -> Option<&Value> {
    e.pointer("/params/data")
}

fn has_prefix(ns: &[String], prefix: &[String]) -> bool {
    ns.len() >= prefix.len() && ns[..prefix.len()] == *prefix
}

/// `_exact_namespace_params`.
pub(crate) fn exact_namespace_params(channels: &[&str], ns: &[String]) -> SubscribeParams {
    SubscribeParams { channels: channels.iter().map(|c| c.to_string()).collect(), namespaces: Some(vec![ns.to_vec()]), depth: Some(0) }
}

/// `_subgraph_subscription_params`: tasks + messages + tools + lifecycle under `scope`, any depth.
fn subgraph_params(scope: &[String]) -> SubscribeParams {
    SubscribeParams { channels: ["messages", "tasks", "tools", "lifecycle"].iter().map(|c| c.to_string()).collect(), namespaces: Some(vec![scope.to_vec()]), depth: None }
}

fn message_event_id(d: &Value) -> Option<String> {
    let id = d.get("id").filter(|v| crate::util::truthy(v)).or_else(|| d.get("message_id")).filter(|v| !v.is_null())?;
    Some(id.as_str().map_or_else(|| id.to_string(), String::from))
}

/// `_message_route_key`.
fn route_key(d: &Value, fallback: Option<&str>) -> String {
    match message_event_id(d).as_deref().or(fallback) {
        Some(id) => format!("message:{id}"),
        None => "__single__".into(),
    }
}

fn node_of(d: &Value) -> Option<String> {
    d.get("metadata").and_then(Value::as_object).and_then(|m| m.get("langgraph_node")).and_then(Value::as_str).map(String::from)
}

// ---------------------------------------------------------------------------- inbox

/// An unbounded queue whose items can be drained and re-queued (`asyncio.Queue` as the
/// scoped handles use it); `None` is the end-of-stream sentinel.
#[derive(Default)]
pub(crate) struct Inbox {
    q: Mutex<VecDeque<Option<Value>>>,
    n: Notify,
}

impl Inbox {
    pub(crate) fn put(&self, v: Option<Value>) {
        self.q.lock().unwrap().push_back(v);
        self.n.notify_one();
    }
    pub(crate) async fn get(&self) -> Option<Value> {
        loop {
            if let Some(x) = self.q.lock().unwrap().pop_front() {
                return x;
            }
            self.n.notified().await;
        }
    }
    fn drain(&self) -> Vec<Option<Value>> {
        self.q.lock().unwrap().drain(..).collect()
    }
}

// ----------------------------------------------------------------------- tool calls

struct ToolCallInner {
    key: u64,
    tool_call_id: String,
    name: String,
    input: Value,
    namespace: Vec<String>,
    proj: Projection<String, Value>,
    deltas_taken: AtomicBool,
}

/// One tool execution on the `tools` channel (`ToolCallHandle`).
#[derive(Clone)]
pub struct ToolCallHandle {
    inner: Arc<ToolCallInner>,
}

impl std::fmt::Debug for ToolCallHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolCallHandle").field("tool_call_id", &self.inner.tool_call_id).field("name", &self.inner.name).finish()
    }
}

static NEXT_KEY: AtomicU64 = AtomicU64::new(1);

impl ToolCallHandle {
    pub fn new(tool_call_id: &str, name: &str, input: Value, namespace: Vec<String>) -> Self {
        ToolCallHandle {
            inner: Arc::new(ToolCallInner {
                key: NEXT_KEY.fetch_add(1, Ordering::Relaxed),
                tool_call_id: tool_call_id.into(),
                name: name.into(),
                input,
                namespace,
                proj: Projection::new(),
                deltas_taken: AtomicBool::new(false),
            }),
        }
    }
    pub(crate) fn key(&self) -> u64 {
        self.inner.key
    }
    pub fn tool_call_id(&self) -> &str {
        &self.inner.tool_call_id
    }
    /// The tool's name (`""` when the event had none).
    pub fn name(&self) -> &str {
        &self.inner.name
    }
    /// The tool's input (`null` when the event had none).
    pub fn input(&self) -> &Value {
        &self.inner.input
    }
    pub fn namespace(&self) -> &[String] {
        &self.inner.namespace
    }
    /// Whether the call finished or failed.
    pub fn done(&self) -> bool {
        self.inner.proj.done()
    }
    /// The call's error, once failed.
    pub fn error(&self) -> Option<Error> {
        self.inner.proj.error()
    }
    /// `await handle.output`: the tool's output, or its error.
    pub async fn output(&self) -> Result<Value> {
        self.inner.proj.get().await
    }
    /// `handle.deltas`: the output deltas before the terminal event (single consumer: a second
    /// call is an error). Ends at the terminal event; errors surface through [`Self::output`].
    pub fn deltas(&self) -> Result<ItemStream<String>> {
        if self.inner.deltas_taken.swap(true, Ordering::SeqCst) {
            return Err(Error::Runtime("ToolCallHandle.deltas can only be iterated by a single consumer.".into()));
        }
        Ok(Box::pin(self.inner.proj.deltas().take_while(|r| std::future::ready(r.is_ok())).filter_map(|r| async move { r.ok() })))
    }
    pub(crate) fn push_delta(&self, d: &str) {
        if !self.done() {
            self.inner.proj.push(d.to_string());
        }
    }
    pub(crate) fn finish(&self, output: Value) {
        if !self.done() {
            self.inner.proj.complete(output);
        }
    }
    pub(crate) fn fail(&self, e: Error) {
        if !self.done() {
            self.inner.proj.fail(e);
        }
    }
}

// ------------------------------------------------------------------------- decoders

/// `DataDecoder`: `params.data` of one method, optionally of one namespace only.
struct DataDecoder {
    method: String,
    namespace: Option<Vec<String>>,
}

impl DataDecoder {
    fn feed(&self, e: &Value) -> Option<Value> {
        if method(e) != Some(self.method.as_str()) {
            return None;
        }
        if let Some(ns) = &self.namespace
            && event_ns(e) != *ns
        {
            return None;
        }
        data(e).filter(|d| !d.is_null()).cloned()
    }
}

/// `MessagesDecoder`.
struct MessagesDecoder {
    namespace: Vec<String>,
    active: IndexMap<String, ChatModelStream>,
}

impl MessagesDecoder {
    fn new(namespace: Vec<String>) -> Self {
        MessagesDecoder { namespace, active: IndexMap::new() }
    }
    fn feed(&mut self, e: &Value) -> Option<ChatModelStream> {
        if method(e) != Some("messages") || event_ns(e) != self.namespace {
            return None;
        }
        let d = data(e).filter(|d| d.is_object())?;
        route_message(&mut self.active, &self.namespace, d, true)
    }
}

/// The per-event body shared by the message projections: a `message-start` opens a stream,
/// other events go to the stream with their route key (or the only one).
/// `single_key_only`: `MessagesDecoder` uses the lone stream only for an id-less event; the
/// inbox drains (`_drain_inbox`, `_HandleMessagesProjection`) use it for any unrouted event.
fn route_message(active: &mut IndexMap<String, ChatModelStream>, ns: &[String], d: &Value, single_key_only: bool) -> Option<ChatModelStream> {
    if d.get("event").and_then(Value::as_str) == Some("message-start") {
        let id = message_event_id(d);
        let key = route_key(d, id.as_deref());
        let s = ChatModelStream::new(ns.to_vec(), node_of(d), id);
        active.insert(key, s.clone());
        s.dispatch(d);
        return Some(s);
    }
    let key = route_key(d, None);
    let s = match active.get(&key) {
        Some(s) => s.clone(),
        None if active.len() == 1 && (!single_key_only || key == "__single__") => active[0].clone(),
        None => return None,
    };
    s.dispatch(d);
    if matches!(d.get("event").and_then(Value::as_str), Some("message-finish" | "error")) {
        active.retain(|_, c| *c != s);
    }
    None
}

/// `ToolCallsDecoder`.
struct ToolCallsDecoder {
    namespace: Vec<String>,
    active: IndexMap<String, ToolCallHandle>,
}

impl ToolCallsDecoder {
    fn new(namespace: Vec<String>) -> Self {
        ToolCallsDecoder { namespace, active: IndexMap::new() }
    }
    fn feed(&mut self, e: &Value) -> Option<ToolCallHandle> {
        if method(e) != Some("tools") || event_ns(e) != self.namespace {
            return None;
        }
        route_tool(&mut self.active, &self.namespace, data(e)?)
    }
}

fn route_tool(active: &mut IndexMap<String, ToolCallHandle>, ns: &[String], d: &Value) -> Option<ToolCallHandle> {
    let id = d.get("tool_call_id")?.as_str()?.to_string();
    match d.get("event").and_then(Value::as_str) {
        Some("tool-started") => {
            let name = d.get("tool_name").and_then(Value::as_str).unwrap_or("");
            let h = ToolCallHandle::new(&id, name, d.get("input").cloned().unwrap_or(Value::Null), ns.to_vec());
            active.insert(id, h.clone());
            Some(h)
        }
        Some("tool-output-delta") => {
            if let (Some(h), Some(delta)) = (active.get(&id), d.get("delta").and_then(Value::as_str)) {
                h.push_delta(delta);
            }
            None
        }
        Some("tool-finished") => {
            if let Some(h) = active.shift_remove(&id) {
                h.finish(d.get("output").cloned().unwrap_or(Value::Null));
            }
            None
        }
        Some("tool-error") => {
            if let Some(h) = active.shift_remove(&id) {
                let msg = d.get("message").filter(|m| crate::util::truthy(m)).map(|m| m.as_str().map_or_else(|| m.to_string(), String::from));
                h.fail(Error::Runtime(msg.unwrap_or_else(|| "Tool call errored".into())));
            }
            None
        }
        _ => None,
    }
}

/// A child invocation's status (`SubgraphStatus`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SubgraphStatus {
    Started,
    Completed,
    Failed,
    Interrupted,
}

/// `_terminal_from_tasks_result`.
fn terminal_from_result(d: &Value) -> (SubgraphStatus, Option<String>) {
    if d.get("interrupts").is_some_and(crate::util::truthy) {
        return (SubgraphStatus::Interrupted, None);
    }
    match d.get("error").filter(|e| crate::util::truthy(e)) {
        Some(e) => (SubgraphStatus::Failed, Some(e.as_str().map_or_else(|| e.to_string(), String::from))),
        None => (SubgraphStatus::Completed, None),
    }
}

fn parse_segment(seg: &str) -> (String, Option<String>) {
    match seg.split_once(':') {
        Some((n, t)) => (n.to_string(), Some(t.to_string())),
        None => (seg.to_string(), None),
    }
}

/// `SubgraphsDecoder`.
struct SubgraphsDecoder {
    thread: ThreadStream,
    scope: Vec<String>,
    active: IndexMap<Vec<String>, ScopedStreamHandle>,
    seen: HashSet<Vec<String>>,
}

impl SubgraphsDecoder {
    fn new(thread: ThreadStream, scope: Vec<String>) -> Self {
        SubgraphsDecoder { thread, scope, active: IndexMap::new(), seen: HashSet::new() }
    }
    fn is_direct_child(&self, ns: &[String]) -> bool {
        ns.len() == self.scope.len() + 1 && has_prefix(ns, &self.scope)
    }
    fn feed(&mut self, e: &Value) -> Option<ScopedStreamHandle> {
        let d = data(e).filter(|d| d.is_object())?;
        let ns = event_ns(e);
        if let Some(child) = self.active.values().find(|c| has_prefix(&ns, &c.inner.path)) {
            child.push_event(e);
        }
        match method(e) {
            Some("tasks") if d.get("result").is_some() => {
                self.apply_result(&ns, d);
                None
            }
            Some("tasks") if self.is_direct_child(&ns) => self.discover(ns),
            Some("lifecycle") if d.get("event").and_then(Value::as_str) == Some("started") && self.is_direct_child(&ns) => self.discover(ns),
            _ => None,
        }
    }
    fn discover(&mut self, path: Vec<String>) -> Option<ScopedStreamHandle> {
        if !self.seen.insert(path.clone()) {
            return None;
        }
        let (name, trigger) = parse_segment(path.last().map_or("", |s| s.as_str()));
        let h = ScopedStreamHandle::new(self.thread.clone(), path.clone(), (!name.is_empty()).then_some(name), trigger);
        self.active.insert(path, h.clone());
        Some(h)
    }
    fn apply_result(&mut self, ns: &[String], d: &Value) {
        let Some(rid) = d.get("id").filter(|v| crate::util::truthy(v)).and_then(Value::as_str) else { return };
        let done: Vec<Vec<String>> = self
            .active
            .iter()
            .filter(|(p, h)| p[..p.len() - 1] == *ns && h.inner.trigger_call_id.as_deref() == Some(rid))
            .map(|(p, _)| p.clone())
            .collect();
        for p in done {
            if let Some(h) = self.active.shift_remove(&p) {
                let (st, err) = terminal_from_result(d);
                h.finish(st, err);
            }
        }
    }
}

/// `ExtensionsDecoder`: whole `data` dicts of `custom` events named `name`.
fn extension_item(name: &str, e: &Value) -> Option<Value> {
    if method(e) != Some("custom") {
        return None;
    }
    let d = data(e).filter(|d| d.is_object())?;
    (d.get("name").and_then(Value::as_str) == Some(name)).then(|| d.clone())
}

// -------------------------------------------------------------------- scoped handles

struct ScopedInner {
    thread: ThreadStream,
    path: Vec<String>,
    graph_name: Option<String>,
    trigger_call_id: Option<String>,
    status: Mutex<(SubgraphStatus, Option<String>)>,
    messages: Inbox,
    tools: Inbox,
    tasks: Inbox,
    descendants: Mutex<IndexMap<Vec<String>, ScopedStreamHandle>>,
    iterated: Mutex<HashSet<&'static str>>,
}

/// A discovered child invocation (`ScopedStreamHandle`): its namespace, graph name, the task
/// id that triggered it, its status, and projections scoped to it.
#[derive(Clone)]
pub struct ScopedStreamHandle {
    inner: Arc<ScopedInner>,
}

impl std::fmt::Debug for ScopedStreamHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopedStreamHandle").field("path", &self.inner.path).field("status", &self.status()).finish()
    }
}

impl ScopedStreamHandle {
    fn new(thread: ThreadStream, path: Vec<String>, graph_name: Option<String>, trigger_call_id: Option<String>) -> Self {
        ScopedStreamHandle {
            inner: Arc::new(ScopedInner {
                thread,
                path,
                graph_name,
                trigger_call_id,
                status: Mutex::new((SubgraphStatus::Started, None)),
                messages: Inbox::default(),
                tools: Inbox::default(),
                tasks: Inbox::default(),
                descendants: Mutex::new(IndexMap::new()),
                iterated: Mutex::new(HashSet::new()),
            }),
        }
    }
    /// `handle.path` / `handle.namespace`.
    pub fn path(&self) -> &[String] {
        &self.inner.path
    }
    pub fn namespace(&self) -> &[String] {
        &self.inner.path
    }
    pub fn graph_name(&self) -> Option<&str> {
        self.inner.graph_name.as_deref()
    }
    pub fn trigger_call_id(&self) -> Option<&str> {
        self.inner.trigger_call_id.as_deref()
    }
    pub fn status(&self) -> SubgraphStatus {
        self.inner.status.lock().unwrap().0
    }
    pub fn error(&self) -> Option<String> {
        self.inner.status.lock().unwrap().1.clone()
    }

    fn inbox(&self, kind: &str) -> &Inbox {
        match kind {
            "messages" => &self.inner.messages,
            "tools" => &self.inner.tools,
            _ => &self.inner.tasks,
        }
    }

    /// `_push_event`.
    fn push_event(&self, e: &Value) {
        let Some(m @ ("messages" | "tools" | "tasks")) = method(e) else { return };
        self.inbox(m).put(Some(e.clone()));
        let ns = event_ns(e);
        let ds: Vec<ScopedStreamHandle> = self.inner.descendants.lock().unwrap().iter().filter(|(p, _)| has_prefix(&ns, p)).map(|(_, h)| h.clone()).collect();
        for d in ds {
            d.push_event(e);
        }
    }

    /// `_register_descendant`: forward the already buffered events of `h`'s namespace too.
    fn register_descendant(&self, h: &ScopedStreamHandle) {
        self.inner.descendants.lock().unwrap().insert(h.inner.path.clone(), h.clone());
        for kind in ["messages", "tools", "tasks"] {
            let inbox = self.inbox(kind);
            for item in inbox.drain() {
                inbox.put(item.clone());
                if let Some(e) = item
                    && has_prefix(&event_ns(&e), &h.inner.path)
                {
                    h.inbox(kind).put(Some(e));
                }
            }
        }
    }

    fn unregister_descendant(&self, path: &[String]) {
        self.inner.descendants.lock().unwrap().shift_remove(path);
    }

    /// `_mark_iterated`: an inbox got a consumer; a finished handle ends it right away.
    fn mark_iterated(&self, kind: &'static str) {
        self.inner.iterated.lock().unwrap().insert(kind);
        if self.status() != SubgraphStatus::Started {
            self.inbox(kind).put(None);
        }
    }

    /// `_finish`.
    fn finish(&self, status: SubgraphStatus, error: Option<String>) {
        {
            let mut st = self.inner.status.lock().unwrap();
            if st.0 != SubgraphStatus::Started {
                return;
            }
            *st = (status, error);
        }
        let kinds: Vec<&'static str> = self.inner.iterated.lock().unwrap().iter().copied().collect();
        for k in ["messages", "tools", "tasks"] {
            if kinds.contains(&k) {
                self.inbox(k).put(None);
            }
        }
    }

    /// `handle.messages`: the child's own messages (namespace = the handle's).
    pub fn messages(&self) -> ItemStream<ChatModelStream> {
        let h = self.clone();
        Box::pin(async_stream::stream! {
            h.mark_iterated("messages");
            let mut active: IndexMap<String, ChatModelStream> = IndexMap::new();
            while let Some(e) = h.inner.messages.get().await {
                if event_ns(&e) != h.inner.path {
                    continue;
                }
                let Some(d) = data(&e).filter(|d| d.is_object()) else { continue };
                if let Some(s) = route_message(&mut active, &h.inner.path, d, false) {
                    yield s;
                }
            }
        })
    }

    /// `handle.tool_calls`: the child's own tool calls.
    pub fn tool_calls(&self) -> ItemStream<ToolCallHandle> {
        let h = self.clone();
        Box::pin(async_stream::stream! {
            h.mark_iterated("tools");
            let mut active: IndexMap<String, ToolCallHandle> = IndexMap::new();
            loop {
                let Some(e) = h.inner.tools.get().await else {
                    for t in active.values() {
                        t.fail(Error::Runtime(TOOL_STREAM_CLOSED.into()));
                    }
                    return;
                };
                if event_ns(&e) != h.inner.path {
                    continue;
                }
                let Some(d) = data(&e).filter(|d| d.is_object()) else { continue };
                if let Some(t) = route_tool(&mut active, &h.inner.path, d) {
                    yield t;
                }
            }
        })
    }

    /// `handle.subgraphs` (`handle.subagents`): the child's direct children, from its `tasks`.
    pub fn subgraphs(&self) -> ItemStream<ScopedStreamHandle> {
        let h = self.clone();
        Box::pin(async_stream::stream! {
            h.mark_iterated("tasks");
            let mut seen: HashSet<Vec<String>> = HashSet::new();
            let mut active: IndexMap<Vec<String>, ScopedStreamHandle> = IndexMap::new();
            let scope = h.inner.path.clone();
            loop {
                let Some(e) = h.inner.tasks.get().await else {
                    for c in active.values() {
                        if c.status() == SubgraphStatus::Started {
                            c.finish(SubgraphStatus::Completed, None);
                        }
                    }
                    return;
                };
                let ns = event_ns(&e);
                let Some(d) = data(&e).filter(|d| d.is_object()) else { continue };
                if d.get("result").is_some() {
                    let Some(rid) = d.get("id").filter(|v| crate::util::truthy(v)).and_then(Value::as_str) else { continue };
                    let done: Vec<Vec<String>> = active.iter().filter(|(p, c)| p[..p.len() - 1] == *ns && c.inner.trigger_call_id.as_deref() == Some(rid)).map(|(p, _)| p.clone()).collect();
                    for p in done {
                        if let Some(c) = active.shift_remove(&p) {
                            let (st, err) = terminal_from_result(d);
                            c.finish(st, err);
                            h.unregister_descendant(&p);
                        }
                    }
                    continue;
                }
                if !(ns.len() == scope.len() + 1 && has_prefix(&ns, &scope)) || !seen.insert(ns.clone()) {
                    continue;
                }
                let (name, trigger) = parse_segment(ns.last().map_or("", |s| s.as_str()));
                let c = ScopedStreamHandle::new(h.inner.thread.clone(), ns.clone(), (!name.is_empty()).then_some(name), trigger);
                active.insert(ns, c.clone());
                h.register_descendant(&c);
                yield c;
            }
        })
    }

    /// `handle.extensions[name]`: the child's custom events named `name`.
    pub fn extension(&self, name: &str) -> Result<EventStream> {
        self.inner.thread.extension_at(name, &self.inner.path)
    }
}

// ------------------------------------------------------------------- thread surface

/// An `interleave_projections` item.
#[derive(Clone, Debug)]
pub enum ProjectionItem {
    /// `values` / `updates` / `checkpoints` / `tasks` payloads and extension dicts.
    Data(Value),
    Message(ChatModelStream),
    ToolCall(ToolCallHandle),
    Subgraph(ScopedStreamHandle),
}

/// `validate_interleave_channels`.
pub fn validate_interleave_channels<S: AsRef<str>>(channels: &[S]) -> Result<()> {
    for ch in channels {
        let ch = ch.as_ref();
        if RESERVED_INTERLEAVE_CHANNELS.contains(&ch) {
            let hint = if ch == "tools" { " (use \"tool_calls\")" } else { "" };
            return Err(Error::Value(format!(
                "'{ch}' is not a valid interleave_projections channel{hint}. Supported channels: {}, or an extension name.",
                SUPPORTED_INTERLEAVE_CHANNELS.join(", ")
            )));
        }
    }
    Ok(())
}

/// The terminal error of the run, if it already ended with one.
fn terminal_error(sh: &Shared) -> Option<Error> {
    match sh.terminal() {
        Some(Terminal::Errored(e)) => Some(e),
        _ => None,
    }
}

fn terminal_failed(sh: &Shared) -> bool {
    matches!(sh.terminal(), Some(Terminal::Errored(_)))
}

/// Unregisters message streams from the session's active set on drop.
struct ActiveMessages {
    sh: Arc<Shared>,
    keys: Vec<u64>,
}

impl Drop for ActiveMessages {
    fn drop(&mut self) {
        self.sh.unregister_messages(&self.keys);
    }
}

/// `_ToolCallsProjection` teardown: fail what is still running, unregister.
struct ToolCallsGuard {
    sh: Arc<Shared>,
    dec: ToolCallsDecoder,
    keys: Vec<u64>,
}

impl Drop for ToolCallsGuard {
    fn drop(&mut self) {
        let err = terminal_error(&self.sh).unwrap_or_else(|| Error::Runtime(TOOL_STREAM_CLOSED.into()));
        for h in self.dec.active.values() {
            h.fail(err.clone());
        }
        self.sh.unregister_tools(&self.keys);
    }
}

/// `_SubgraphsProjection` teardown: finish children with the run's terminal status, end the
/// root messages inbox.
struct SubgraphsGuard {
    sh: Arc<Shared>,
    dec: SubgraphsDecoder,
    root_inbox: Option<Arc<Inbox>>,
}

impl Drop for SubgraphsGuard {
    fn drop(&mut self) {
        let status = if terminal_failed(&self.sh) { SubgraphStatus::Failed } else { SubgraphStatus::Completed };
        for h in self.dec.active.values() {
            if h.status() == SubgraphStatus::Started {
                h.finish(status, None);
            }
        }
        if let Some(i) = &self.root_inbox {
            i.put(None);
        }
    }
}

enum InterleaveDecoder {
    Data(DataDecoder),
    Messages(MessagesDecoder),
    ToolCalls(ToolCallsDecoder),
    Extension(String),
}

/// `_finalize_interleave_decoders`.
struct InterleaveGuard {
    sh: Arc<Shared>,
    decoders: IndexMap<String, InterleaveDecoder>,
    subgraphs: Option<SubgraphsDecoder>,
    tool_keys: Vec<u64>,
    message_keys: Vec<u64>,
}

impl Drop for InterleaveGuard {
    fn drop(&mut self) {
        if let Some(InterleaveDecoder::ToolCalls(d)) = self.decoders.get("tool_calls") {
            let err = terminal_error(&self.sh).unwrap_or_else(|| Error::Runtime(TOOL_STREAM_CLOSED.into()));
            for h in d.active.values() {
                h.fail(err.clone());
            }
        }
        self.sh.unregister_tools(&self.tool_keys);
        self.sh.unregister_messages(&self.message_keys);
        if let Some(sg) = &self.subgraphs {
            let status = if terminal_failed(&self.sh) { SubgraphStatus::Failed } else { SubgraphStatus::Completed };
            for h in sg.active.values() {
                if h.status() == SubgraphStatus::Started {
                    h.finish(status, None);
                }
            }
        }
    }
}

impl ThreadStream {
    /// `thread.messages`: one [`ChatModelStream`] per root-namespace message. After
    /// [`Self::subgraphs`] ran, the root messages it saw are replayed from its inbox instead.
    pub fn messages(&self) -> ItemStream<ChatModelStream> {
        let this = self.clone();
        Box::pin(async_stream::stream! {
            let mut guard = ActiveMessages { sh: this.sh.clone(), keys: Vec::new() };
            let root_inbox = this.sh.root_messages_inbox.lock().unwrap().clone();
            if let Some(inbox) = root_inbox {
                let mut active: IndexMap<String, ChatModelStream> = IndexMap::new();
                while let Some(e) = inbox.get().await {
                    let Some(d) = data(&e).filter(|d| d.is_object()) else { continue };
                    let was: Vec<u64> = active.values().map(ChatModelStream::key).collect();
                    if let Some(s) = route_message(&mut active, &[], d, false) {
                        this.sh.register_message(&s);
                        guard.keys.push(s.key());
                        yield s;
                    } else {
                        let now: HashSet<u64> = active.values().map(ChatModelStream::key).collect();
                        let gone: Vec<u64> = was.into_iter().filter(|k| !now.contains(k)).collect();
                        this.sh.unregister_messages(&gone);
                    }
                }
                return;
            }
            let mut dec = MessagesDecoder::new(Vec::new());
            let mut events = this.subscribe(exact_namespace_params(&["messages"], &[]));
            while let Some(e) = events.next().await {
                if let Some(s) = dec.feed(&e) {
                    this.sh.register_message(&s);
                    guard.keys.push(s.key());
                    yield s;
                }
            }
        })
    }

    /// `thread.tool_calls`: one [`ToolCallHandle`] per root-namespace tool call. Calls still
    /// running when the projection ends fail (with the run's error if it failed).
    pub fn tool_calls(&self) -> ItemStream<ToolCallHandle> {
        let this = self.clone();
        Box::pin(async_stream::stream! {
            let mut guard = ToolCallsGuard { sh: this.sh.clone(), dec: ToolCallsDecoder::new(Vec::new()), keys: Vec::new() };
            let mut events = this.subscribe(exact_namespace_params(&["tools"], &[]));
            while let Some(e) = events.next().await {
                if let Some(h) = guard.dec.feed(&e) {
                    this.sh.register_tool(&h);
                    guard.keys.push(h.key());
                    yield h;
                }
            }
        })
    }

    /// `thread.subgraphs` (`thread.subagents`): the root's direct child invocations.
    pub fn subgraphs(&self) -> ItemStream<ScopedStreamHandle> {
        let this = self.clone();
        Box::pin(async_stream::stream! {
            let root_inbox = this.sh.activate_root_messages_inbox();
            let mut guard = SubgraphsGuard { sh: this.sh.clone(), dec: SubgraphsDecoder::new(this.clone(), Vec::new()), root_inbox: Some(root_inbox.clone()) };
            let mut events = this.subscribe(subgraph_params(&[]));
            while let Some(e) = events.next().await {
                if method(&e) == Some("messages") && event_ns(&e).is_empty() {
                    root_inbox.put(Some(e.clone()));
                }
                if let Some(h) = guard.dec.feed(&e) {
                    yield h;
                }
            }
        })
    }

    /// `thread.extensions[name]`: the `params.data` dicts of the custom channel `name`.
    pub fn extension(&self, name: &str) -> Result<EventStream> {
        self.extension_at(name, &[])
    }

    pub(crate) fn extension_at(&self, name: &str, ns: &[String]) -> Result<EventStream> {
        if name.is_empty() {
            return Err(Error::Value("extension name must be non-empty.".into()));
        }
        let params = SubscribeParams { channels: vec![format!("custom:{name}")], namespaces: (!ns.is_empty()).then(|| vec![ns.to_vec()]), depth: None };
        let name = name.to_string();
        let s = self.subscribe(params);
        Ok(Box::pin(s.filter_map(move |e| std::future::ready(extension_item(&name, &e)))))
    }

    /// `thread.interleave_projections(channels)`: `(channel, item)` pairs from one shared
    /// subscription, in server order. `channels`: `values`, `messages`, `tool_calls`,
    /// `subgraphs`, `updates`, `checkpoints`, `tasks`, or extension names.
    pub fn interleave_projections<S: AsRef<str>>(&self, channels: &[S]) -> Result<ItemStream<(String, ProjectionItem)>> {
        validate_interleave_channels(channels)?;
        let mut decoders: IndexMap<String, InterleaveDecoder> = IndexMap::new();
        let mut subgraphs = None;
        let mut params: Vec<SubscribeParams> = Vec::new();
        for ch in channels {
            let ch = ch.as_ref();
            match ch {
                "values" => {
                    decoders.insert(ch.into(), InterleaveDecoder::Data(DataDecoder { method: "values".into(), namespace: None }));
                    params.push(SubscribeParams::channels(&["values"]));
                }
                "updates" | "checkpoints" | "tasks" => {
                    decoders.insert(ch.into(), InterleaveDecoder::Data(DataDecoder { method: ch.into(), namespace: Some(Vec::new()) }));
                    params.push(exact_namespace_params(&[ch], &[]));
                }
                "messages" => {
                    decoders.insert(ch.into(), InterleaveDecoder::Messages(MessagesDecoder::new(Vec::new())));
                    params.push(exact_namespace_params(&["messages"], &[]));
                }
                "tool_calls" => {
                    decoders.insert(ch.into(), InterleaveDecoder::ToolCalls(ToolCallsDecoder::new(Vec::new())));
                    params.push(exact_namespace_params(&["tools"], &[]));
                }
                "subgraphs" => {
                    subgraphs = Some(SubgraphsDecoder::new(self.clone(), Vec::new()));
                    params.push(subgraph_params(&[]));
                }
                other => {
                    if other.is_empty() {
                        return Err(Error::Value("extension name must be non-empty.".into()));
                    }
                    decoders.insert(other.into(), InterleaveDecoder::Extension(other.into()));
                    params.push(SubscribeParams::channels(&[format!("custom:{other}")]));
                }
            }
        }
        let this = self.clone();
        Ok(Box::pin(async_stream::stream! {
            if params.is_empty() {
                return;
            }
            let merged = compute_union_filter(&params);
            let mut g = InterleaveGuard { sh: this.sh.clone(), decoders, subgraphs, tool_keys: Vec::new(), message_keys: Vec::new() };
            let mut events = this.subscribe(merged);
            while let Some(e) = events.next().await {
                if let Some(sg) = g.subgraphs.as_mut()
                    && let Some(h) = sg.feed(&e)
                {
                    yield ("subgraphs".to_string(), ProjectionItem::Subgraph(h));
                }
                let public = match infer_channel(&e) {
                    Some(w) if w == "tools" => "tool_calls".to_string(),
                    Some(w) => w.strip_prefix("custom:").map_or(w.clone(), String::from),
                    None => continue,
                };
                if public == "subgraphs" {
                    continue;
                }
                let item = match g.decoders.get_mut(&public) {
                    Some(InterleaveDecoder::Data(d)) => d.feed(&e).map(ProjectionItem::Data),
                    Some(InterleaveDecoder::Messages(d)) => d.feed(&e).map(|s| {
                        this.sh.register_message(&s);
                        g.message_keys.push(s.key());
                        ProjectionItem::Message(s)
                    }),
                    Some(InterleaveDecoder::ToolCalls(d)) => d.feed(&e).map(|h| {
                        this.sh.register_tool(&h);
                        g.tool_keys.push(h.key());
                        ProjectionItem::ToolCall(h)
                    }),
                    Some(InterleaveDecoder::Extension(n)) => extension_item(n, &e).map(ProjectionItem::Data),
                    None => None,
                };
                if let Some(item) = item {
                    yield (public, item);
                }
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn interleave_validation() {
        assert!(validate_interleave_channels(&["values", "progress"]).is_ok());
        let e = validate_interleave_channels(&["tools"]).unwrap_err();
        assert!(e.to_string().contains("(use \"tool_calls\")"));
    }

    #[test]
    fn message_routing() {
        let mut d = MessagesDecoder::new(vec![]);
        let ev = |data: Value| json!({"method": "messages", "params": {"namespace": [], "data": data}});
        let s = d.feed(&ev(json!({"event": "message-start", "id": "a"}))).unwrap();
        assert!(d.feed(&ev(json!({"event": "content-block-delta", "index": 0, "id": "a", "delta": {"type": "text-delta", "text": "x"}}))).is_none());
        // an id-less event goes to the only stream
        d.feed(&ev(json!({"event": "content-block-delta", "index": 0, "delta": {"type": "text-delta", "text": "y"}})));
        assert_eq!(s.text().deltas_so_far(), ["x", "y"]);
        d.feed(&ev(json!({"event": "message-finish", "id": "a"})));
        assert!(d.active.is_empty() && s.done());
        assert!(d.feed(&json!({"method": "messages", "params": {"namespace": ["sub"], "data": {"event": "message-start"}}})).is_none());
    }

    #[test]
    fn tool_routing() {
        let mut d = ToolCallsDecoder::new(vec![]);
        let ev = |data: Value| json!({"method": "tools", "params": {"namespace": [], "data": data}});
        let h = d.feed(&ev(json!({"event": "tool-started", "tool_call_id": "c", "tool_name": "f", "input": {"a": 1}}))).unwrap();
        d.feed(&ev(json!({"event": "tool-output-delta", "tool_call_id": "c", "delta": "p"})));
        d.feed(&ev(json!({"event": "tool-error", "tool_call_id": "c", "message": "boom"})));
        assert!(matches!(h.error(), Some(Error::Runtime(m)) if m == "boom"));
        assert!(h.deltas().is_ok() && h.deltas().is_err());
    }
}
