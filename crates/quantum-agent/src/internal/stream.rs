//! Stream modes (`stream_mode=…`, `subgraphs=…`) and the parts a run streams
//! (`pregel/main.py` `_output`, `pregel/debug.py`).
//!
//! The loop raises [`Event`]s only for the modes asked for; [`Event::parts`] turns one into the
//! stream parts a caller sees: `{type, ns, data, interrupts}` (upstream's `version="v2"` shape;
//! v1's tuples are the same content). `debug` is `checkpoints` and `tasks` in a wrapper.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};

use crate::base::*;
use crate::pregel::{Event, SnapshotTask, TaskState};

/// `StreamMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamMode {
    Values,
    Updates,
    Checkpoints,
    Tasks,
    Debug,
    Custom,
    Messages,
    /// Tool-call lifecycle events (`StreamToolCallHandler`).
    Tools,
}

impl StreamMode {
    pub fn as_str(self) -> &'static str {
        match self {
            StreamMode::Values => "values",
            StreamMode::Updates => "updates",
            StreamMode::Checkpoints => "checkpoints",
            StreamMode::Tasks => "tasks",
            StreamMode::Debug => "debug",
            StreamMode::Custom => "custom",
            StreamMode::Messages => "messages",
            StreamMode::Tools => "tools",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "values" => StreamMode::Values,
            "updates" => StreamMode::Updates,
            "checkpoints" => StreamMode::Checkpoints,
            "tasks" => StreamMode::Tasks,
            "debug" => StreamMode::Debug,
            "custom" => StreamMode::Custom,
            "messages" => StreamMode::Messages,
            "tools" => StreamMode::Tools,
            _ => return None,
        })
    }

    fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// The streaming callback handlers a task carries: the `messages` handler
/// (`StreamMessagesHandler`, or `StreamMessagesHandlerV2`) and the `tools` handler
/// (`StreamToolCallHandler`). Subgraphs inherit their parent's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[doc(hidden)]
pub enum ModelStreaming {
    #[default]
    Off,
    /// A streaming handler (`_should_stream`): the call streams chunks.
    Chunks,
    /// A v2 handler (`_should_use_protocol_streaming`): the call streams protocol events and
    /// returns the message assembled from them.
    Events,
}

/// What a run streams: a set of modes, and whether subgraphs stream too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamCfg {
    modes: u8,
    pub subgraphs: bool,
    /// `messages` uses the v2 handler (`StreamMessagesHandlerV2`, set by `stream_events` v3):
    /// chat models stream protocol events, node outputs skip `ToolMessage`s.
    pub messages_v2: bool,
}

impl Default for StreamCfg {
    /// `values` and `updates` (what `invoke` needs), no subgraphs.
    fn default() -> Self {
        StreamCfg::new(&[StreamMode::Values, StreamMode::Updates])
    }
}

impl StreamCfg {
    pub fn new(modes: &[StreamMode]) -> Self {
        StreamCfg {
            modes: modes.iter().fold(0, |m, x| m | x.bit()),
            subgraphs: false,
            messages_v2: false,
        }
    }

    /// Use the v2 `messages` handler (protocol events).
    pub fn with_messages_v2(mut self, on: bool) -> Self {
        self.messages_v2 = on;
        self
    }

    pub fn with_subgraphs(mut self, on: bool) -> Self {
        self.subgraphs = on;
        self
    }

    pub fn has(&self, m: StreamMode) -> bool {
        self.modes & m.bit() != 0
    }

    pub fn modes(&self) -> Vec<StreamMode> {
        use StreamMode::*;
        [Values, Updates, Checkpoints, Tasks, Debug, Custom, Messages, Tools]
            .into_iter()
            .filter(|m| self.has(*m))
            .collect()
    }

    pub(crate) fn model_streaming(&self) -> ModelStreaming {
        if self.has(StreamMode::Messages) && self.messages_v2 {
            ModelStreaming::Events
        } else if self.has(StreamMode::Messages) || self.has(StreamMode::Tools) {
            ModelStreaming::Chunks
        } else {
            ModelStreaming::Off
        }
    }

    /// The loop builds checkpoint events (for `checkpoints` or `debug`).
    pub(crate) fn checkpoints(&self) -> bool {
        self.has(StreamMode::Checkpoints) || self.has(StreamMode::Debug)
    }

    /// The loop builds task events (for `tasks` or `debug`).
    pub(crate) fn tasks(&self) -> bool {
        self.has(StreamMode::Tasks) || self.has(StreamMode::Debug)
    }

    /// Events reach the root from elsewhere (node writers, subgraphs): they go through a channel.
    pub(crate) fn needs_channel(&self) -> bool {
        self.subgraphs || self.has(StreamMode::Custom) || self.has(StreamMode::Messages) || self.has(StreamMode::Tools)
    }
}

/// `CheckpointPayload` (`map_debug_checkpoint`).
#[derive(Clone, Debug)]
pub struct CheckpointEvent {
    /// `debug`'s step for it (the step that saved it).
    pub step: i64,
    pub thread_id: String,
    pub checkpoint_ns: String,
    pub checkpoint_id: String,
    pub parent_checkpoint_id: Option<String>,
    pub values: Vec<(String, CVal)>,
    pub metadata: Value,
    pub next: Vec<String>,
    pub tasks: Vec<SnapshotTask>,
}

/// `TaskPayload` (`map_debug_tasks`): a task about to run.
#[derive(Clone, Debug)]
pub struct TaskEvent {
    pub step: i64,
    pub id: String,
    pub name: String,
    pub input: Value,
    pub triggers: Vec<String>,
}

/// `TaskResultPayload` (`map_debug_task_results`): a task's writes once it ended.
#[derive(Clone, Debug)]
pub struct TaskResultEvent {
    pub step: i64,
    pub id: String,
    pub name: String,
    /// `repr` of the error it raised.
    pub error: Option<String>,
    /// Writes to stream keys; repeated writes to one channel as `{"$writes": [...]}`.
    pub result: Vec<(String, Value)>,
    pub interrupts: Vec<V>,
}

/// One streamed item: `{type, ns, data, interrupts}`.
#[derive(Clone, Debug)]
pub struct StreamPart {
    /// The subgraph path (`node:task_id` per level); empty for the root graph.
    pub ns: Vec<String>,
    pub mode: StreamMode,
    pub data: Value,
    /// `values` parts: interrupts raised in the step (upstream folds them into data in v1).
    pub interrupts: Vec<V>,
}

impl StreamPart {
    /// Upstream's v2 dict.
    pub fn to_v2(&self) -> Value {
        let mut m = Map::new();
        m.insert("type".into(), json!(self.mode.as_str()));
        m.insert("ns".into(), json!(self.ns));
        m.insert("data".into(), self.data.clone());
        if self.mode == StreamMode::Values {
            m.insert(
                "interrupts".into(),
                Value::Array(self.interrupts.iter().map(|v| (**v).clone()).collect()),
            );
        }
        Value::Object(m)
    }

    /// Upstream's v1 payload (`values` carry interrupts under `__interrupt__`).
    pub fn v1_data(&self) -> Value {
        match (&self.mode, &self.data) {
            (StreamMode::Values, Value::Object(m)) if !self.interrupts.is_empty() => {
                let mut m = m.clone();
                m.insert(
                    INTERRUPT.into(),
                    Value::Array(self.interrupts.iter().map(|v| (**v).clone()).collect()),
                );
                Value::Object(m)
            }
            _ => self.data.clone(),
        }
    }
}

/// A single-channel payload (an entrypoint's `END`/`START`, a task's `RETURN`).
pub fn is_single(state: &[(String, CVal)]) -> bool {
    matches!(state, [(k, _)] if k == END || k == START || k == RETURN || k == crate::base::ROOT)
}

/// A task's `updates` payload (`map_output_updates`): its writes as a dict, or, when it wrote a
/// channel more than once, a list of one-key dicts in write order.
pub fn updates_json(writes: &[(String, CVal)]) -> Value {
    let mut keys = HashSet::new();
    if writes.iter().all(|(k, _)| keys.insert(k.as_str())) || is_single(writes) {
        return state_json(writes);
    }
    Value::Array(
        writes
            .iter()
            .map(|(k, v)| {
                let mut m = Map::new();
                m.insert(k.clone(), v.to_value());
                Value::Object(m)
            })
            .collect(),
    )
}

/// A state as stream payload; single-channel reads give the bare value (`read_channel`).
pub fn state_json(state: &[(String, CVal)]) -> Value {
    if is_single(state) {
        return state[0].1.to_value();
    }
    Value::Object(state.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
}

fn ints_json(ints: &[V]) -> Value {
    Value::Array(ints.iter().map(|v| (**v).clone()).collect())
}

fn task_json(t: &SnapshotTask, thread_id: &str) -> Value {
    // a subgraph task's state: `{"configurable": {thread_id, checkpoint_ns}}` (`map_debug_checkpoint`)
    let state = match &t.state {
        Some(TaskState::Ns(ns)) => {
            json!({"configurable": {"thread_id": thread_id, "checkpoint_ns": ns}})
        }
        Some(TaskState::Snapshot(_)) | None => Value::Null,
    };
    if let Some(e) = &t.error {
        return json!({"id": t.id, "name": t.name, "error": e, "state": state});
    }
    match &t.result {
        Some(r) if !r.is_empty() => json!({
            "id": t.id, "name": t.name,
            "result": Value::Object(r.iter().cloned().collect()),
            "interrupts": ints_json(&t.interrupts), "state": state,
        }),
        _ => {
            json!({"id": t.id, "name": t.name, "interrupts": ints_json(&t.interrupts), "state": state})
        }
    }
}

/// A `metadata` key carrying a checkpoint payload verbatim: set by
/// [`crate::graph::NodeCtx::forward_stream_part`] for a checkpoint relayed from another graph
/// (e.g. a remote one), so [`CheckpointEvent::payload`] reports it as received.
pub const RAW_PAYLOAD_KEY: &str = "__lg_relayed_payload__";
/// With [`RAW_PAYLOAD_KEY`]: the stream mode the relayed part came in (`checkpoints`, `tasks`,
/// or `debug` with the whole debug item as payload); only that mode's part is emitted. Relayed
/// task items travel in a checkpoint event too (the task event types have no payload slot).
pub const RELAYED_MODE_KEY: &str = "__lg_relayed_mode__";

impl CheckpointEvent {
    pub fn payload(&self) -> Value {
        if let Some(raw) = self.metadata.get(RAW_PAYLOAD_KEY) {
            return raw.clone();
        }
        let cfg = |id: &str|
            json!({"configurable": {"thread_id": self.thread_id, "checkpoint_ns": self.checkpoint_ns, "checkpoint_id": id}});
        json!({
            "config": cfg(&self.checkpoint_id),
            "parent_config": self.parent_checkpoint_id.as_deref().map(cfg),
            "values": state_json(&self.values),
            "metadata": self.metadata,
            "next": self.next,
            "tasks": self.tasks.iter().map(|t| task_json(t, &self.thread_id)).collect::<Vec<_>>(),
        })
    }
}

impl TaskEvent {
    pub fn payload(&self) -> Value {
        json!({"id": self.id, "name": self.name, "input": self.input, "triggers": self.triggers})
    }
}

impl TaskResultEvent {
    pub fn payload(&self) -> Value {
        json!({
            "id": self.id, "name": self.name, "error": self.error,
            "result": Value::Object(self.result.iter().cloned().collect()),
            "interrupts": ints_json(&self.interrupts),
        })
    }
}

pub use quantum_agent_checkpoint::time::utc_now_iso;

fn debug_part(ns: &[String], step: i64, kind: &str, payload: Value) -> StreamPart {
    StreamPart {
        ns: ns.to_vec(),
        mode: StreamMode::Debug,
        data: json!({"step": step, "timestamp": utc_now_iso(), "type": kind, "payload": payload}),
        interrupts: Vec::new(),
    }
}

impl Event {
    /// The stream parts this event yields under `cfg` (`_emit` + `_output`).
    pub fn parts(&self, cfg: &StreamCfg) -> Vec<StreamPart> {
        let mut out = Vec::new();
        self.parts_into(&[], cfg, &mut out);
        out
    }

    fn parts_into(&self, ns: &[String], cfg: &StreamCfg, out: &mut Vec<StreamPart>) {
        let part = |mode, data| StreamPart { ns: ns.to_vec(), mode, data, interrupts: Vec::new() };
        match self {
            Event::Sub { ns, event } => event.parts_into(ns, cfg, out),
            Event::Values { state, interrupts } => {
                if cfg.has(StreamMode::Values) {
                    let ints = interrupts.clone().unwrap_or_default();
                    let data = if !ints.is_empty() && is_single(state) { json!({}) } else { state_json(state) };
                    out.push(StreamPart { ns: ns.to_vec(), mode: StreamMode::Values, data, interrupts: ints });
                }
            }
            Event::Updates { node, writes, cached } => {
                if cfg.has(StreamMode::Updates) {
                    let w = writes.as_ref().map_or(Value::Null, |w| updates_json(w));
                    let mut m = Map::new();
                    m.insert(node.clone(), w);
                    if *cached {
                        m.insert("__metadata__".into(), json!({"cached": true}));
                    }
                    out.push(part(StreamMode::Updates, Value::Object(m)));
                }
            }
            Event::Interrupt(ints) => {
                if cfg.has(StreamMode::Updates) {
                    out.push(part(StreamMode::Updates, json!({ INTERRUPT: ints_json(ints) })));
                }
            }
            Event::Checkpoint(c) => {
                // relayed from another graph: one part of the mode it came in, verbatim
                if let Some(Value::String(mode)) = c.metadata.get(RELAYED_MODE_KEY) {
                    let raw = c.metadata.get(RAW_PAYLOAD_KEY).cloned().unwrap_or(Value::Null);
                    match mode.as_str() {
                        "checkpoints" if cfg.has(StreamMode::Checkpoints) => {
                            out.push(part(StreamMode::Checkpoints, raw))
                        }
                        "tasks" if cfg.has(StreamMode::Tasks) => {
                            out.push(part(StreamMode::Tasks, raw))
                        }
                        "debug" if cfg.has(StreamMode::Debug) => {
                            out.push(part(StreamMode::Debug, raw))
                        }
                        _ => {}
                    }
                    return;
                }
                let (cp, dbg) = (cfg.has(StreamMode::Checkpoints), cfg.has(StreamMode::Debug));
                if cp || dbg {
                    // one payload: cloned only when both modes take it
                    let p = c.payload();
                    if cp && dbg {
                        out.push(part(StreamMode::Checkpoints, p.clone()));
                    } else if cp {
                        out.push(part(StreamMode::Checkpoints, p));
                        return;
                    }
                    out.push(debug_part(ns, c.step, "checkpoint", p));
                }
            }
            Event::Task(t) => {
                let (tk, dbg) = (cfg.has(StreamMode::Tasks), cfg.has(StreamMode::Debug));
                if tk || dbg {
                    let p = t.payload();
                    if tk && dbg {
                        out.push(part(StreamMode::Tasks, p.clone()));
                    } else if tk {
                        out.push(part(StreamMode::Tasks, p));
                        return;
                    }
                    out.push(debug_part(ns, t.step, "task", p));
                }
            }
            Event::TaskResult(t) => {
                let (tk, dbg) = (cfg.has(StreamMode::Tasks), cfg.has(StreamMode::Debug));
                if tk || dbg {
                    let p = t.payload();
                    if tk && dbg {
                        out.push(part(StreamMode::Tasks, p.clone()));
                    } else if tk {
                        out.push(part(StreamMode::Tasks, p));
                        return;
                    }
                    out.push(debug_part(ns, t.step, "task_result", p));
                }
            }
            Event::Custom(v) => {
                if cfg.has(StreamMode::Custom) {
                    out.push(part(StreamMode::Custom, (**v).clone()));
                }
            }
            Event::Messages(m) => {
                if cfg.has(StreamMode::Messages) {
                    out.push(part(StreamMode::Messages, json!([m.message, m.metadata])));
                }
            }
            Event::Tools(p) => {
                if cfg.has(StreamMode::Tools) {
                    out.push(part(StreamMode::Tools, (**p).clone()));
                }
            }
        }
    }
}

/// Where events from node writers and subgraphs go: the root loop's channel, and the namespace
/// to tag them with (`None` at the root).
#[derive(Clone)]
pub(crate) struct StreamOut {
    pub(crate) tx: tokio::sync::mpsc::UnboundedSender<Event>,
    pub(crate) cfg: StreamCfg,
    /// `messages` mode state, shared by the run and its subgraphs.
    msgs: Arc<MsgState>,
}

/// `StreamMessagesHandler` state: ids already seen (node inputs and emitted messages), and the
/// path and triggers of each task (for the metadata).
#[derive(Default)]
struct MsgState {
    seen: Mutex<HashSet<String>>,
    tasks: Mutex<HashMap<String, (Value, Value)>>,
}

impl StreamOut {
    pub(crate) fn new(tx: tokio::sync::mpsc::UnboundedSender<Event>, cfg: StreamCfg) -> Self {
        StreamOut { tx, cfg, msgs: Arc::default() }
    }

    /// Remember a task's path and triggers for `messages` metadata.
    pub(crate) fn register_task(&self, id: &str, path: &str, triggers: &[String]) {
        if self.cfg.has(StreamMode::Messages) {
            self.msgs.tasks.lock().unwrap().insert(id.to_string(), (path_json(path), json!(triggers)));
        }
    }

    pub(crate) fn send(&self, ns: &Option<Arc<Vec<String>>>, e: Event) {
        let e = match ns {
            Some(ns) => Event::Sub { ns: ns.to_vec(), event: Box::new(e) },
            None => e,
        };
        let _ = self.tx.send(e);
    }
}

// ------------------------------------------------------------------------------ messages mode

/// `messages` stream item: a message (or chat model chunk) and its metadata
/// (`langgraph_step`, `langgraph_node`, `langgraph_triggers`, `langgraph_path`, …).
#[derive(Clone, Debug)]
pub struct MessageEvent {
    pub message: Value,
    pub metadata: Value,
}

/// LangChain message `type`s: a dict with one of these and `content` counts as a message.
const MESSAGE_TYPES: [&str; 13] = [
    "human", "ai", "tool", "system", "function", "chat", "remove", "AIMessageChunk", "HumanMessageChunk",
    "SystemMessageChunk", "ToolMessageChunk", "ChatMessageChunk", "FunctionMessageChunk",
];

/// A message dict (upstream: a `BaseMessage` object; Rust has no separate message type, so every
/// message-shaped dict counts).
pub fn is_message(v: &Value) -> bool {
    v.get("type").and_then(Value::as_str).is_some_and(|t| MESSAGE_TYPES.contains(&t)) && v.get("content").is_some()
}

/// A message object (upstream: a `BaseMessage` instance, which `messages` streams from node
/// outputs; a plain dict is not streamed). A Rust message is a dict, so the object shape decides:
/// a message dict with `response_metadata` (every `BaseMessage` dump has it, and
/// `quantum_agent_llm::messages` builds messages so), or a `RemoveMessage` (`type: "remove"`). A bare
/// `{type, content, …}` dict is a plain dict.
pub fn is_message_object(v: &Value) -> bool {
    is_message(v) && (v.get("response_metadata").is_some() || v.get("type").and_then(Value::as_str) == Some("remove"))
}

/// `TAG_NOSTREAM`: a chat-model call with this tag streams no `messages` items.
pub const TAG_NOSTREAM: &str = "nostream";
/// `TAG_HIDDEN`.
pub const TAG_HIDDEN: &str = "langsmith:hidden";

/// `filter_to_user_tags`: drop `seq:step:*` bookkeeping tags; `None` when none remain.
pub fn filter_to_user_tags(tags: &[String]) -> Option<Vec<String>> {
    let f: Vec<String> = tags.iter().filter(|t| !t.starts_with("seq:step")).cloned().collect();
    (!f.is_empty()).then_some(f)
}

/// A task path as upstream's tuple: `~__pregel_pull, n` → `["__pregel_pull", "n"]`,
/// `~__pregel_push, 0000000002, 0000000000` → `["__pregel_push", 2, false]`, calls nest their
/// caller's path and end in `true`.
pub(crate) fn path_json(path: &str) -> Value {
    let s = path.strip_prefix('~').unwrap_or(path);
    let parts: Vec<&str> = s.split(", ").collect();
    let num = |x: &str| {
        x.parse::<i64>().map(Value::from).unwrap_or_else(|_| json!(x))
    };
    match parts.as_slice() {
        [PULL, rest @ ..] => json!([PULL, rest.join(", ")]),
        [PUSH, idx, flag] if idx.chars().all(|c| c.is_ascii_digit()) => {
            json!([PUSH, num(idx), *flag == "True" || flag.chars().any(|c| c != '0')])
        }
        [PUSH, inner @ .., idx, flag] if *flag == "True" => {
            json!([PUSH, path_json(&inner.join(", ")), num(idx), true])
        }
        _ => Value::Array(parts.iter().map(|x| json!(x)).collect()),
    }
}

impl crate::graph::NodeCtx {
    fn messages_out(&self) -> Option<&StreamOut> {
        self.env.as_ref()?.out.as_ref().filter(|o| o.cfg.has(StreamMode::Messages))
    }

    /// The run streams `messages` from this task.
    pub fn messages_enabled(&self) -> bool {
        self.messages_out().is_some()
    }

    #[doc(hidden)]
    pub fn model_streaming(&self) -> ModelStreaming {
        self.env.as_ref().map_or(ModelStreaming::Off, |e| e.model_streaming)
    }

    /// The run streams `tools` from this task (`StreamToolCallHandler` attached).
    pub fn tools_enabled(&self) -> bool {
        self.env.as_ref().and_then(|e| e.out.as_ref()).is_some_and(|o| o.cfg.has(StreamMode::Tools))
    }

    /// Emit one `tools` payload (`StreamToolCallHandler._start/_end/_error`, `writer`).
    pub fn emit_tool_event(&self, payload: Value) {
        if let Some(env) = &self.env
            && let Some(out) = &env.out
            && out.cfg.has(StreamMode::Tools)
        {
            out.send(&env.out_ns, Event::Tools(Box::new(payload)));
        }
    }

    /// The run streams `messages` with the v2 handler (`stream_events` v3): chat models emit
    /// protocol events ([`crate::chat_stream`]).
    pub fn messages_v2(&self) -> bool {
        self.messages_out().is_some_and(|o| o.cfg.messages_v2)
    }

    /// The node's runnable tags (`NodeOpts::tags`).
    pub fn tags(&self) -> Arc<Vec<String>> {
        self.inner.lock().unwrap().tags.clone()
    }

    pub(crate) fn set_tags(&self, tags: Arc<Vec<String>>) {
        self.inner.lock().unwrap().tags = tags;
    }

    pub(crate) fn set_node_metadata(&self, md: Option<Arc<Map<String, Value>>>) {
        self.inner.lock().unwrap().node_metadata = md;
    }

    pub(crate) fn set_state_reader(&self, r: crate::graph::StateReader) {
        self.inner.lock().unwrap().state_reader = Some(r);
    }

    pub(crate) fn set_channel_reader(&self, r: crate::graph::StateReader) {
        self.inner.lock().unwrap().channel_reader = Some(r);
    }

    /// `CONFIG_KEY_READ_STATE`: on a Send task, the state its node would get from an edge (its
    /// input schema's channels as of the step start, managed values included; the root value of
    /// a graph whose state is one value). `None` on every other task, including the tasks of a
    /// graph running inside a Send task, so it never reads its parent's state.
    pub fn read_state(&self) -> Option<Value> {
        let r = self.inner.lock().unwrap().state_reader.clone();
        r.map(|f| f())
    }

    /// The state channels as of the step start (`CONFIG_KEY_READ` with `fresh=True`, channels
    /// only), provided to a non-Send task given a list of tool calls.
    pub fn read_channels(&self) -> Option<Value> {
        let r = self.inner.lock().unwrap().channel_reader.clone();
        r.map(|f| f())
    }

    /// A message id counts as already streamed (`seen.add`).
    pub fn messages_mark_seen(&self, id: &str) {
        if let Some(out) = self.messages_out() {
            out.msgs.seen.lock().unwrap().insert(id.to_string());
        }
    }

    /// `StreamMessagesHandlerV2.on_stream_event`: a chat-model protocol event as a `messages`
    /// item, with `run_id` in its metadata; a `message-start` id counts as seen.
    pub fn emit_protocol_event(&self, event: Value, metadata: Value) {
        let Some(out) = self.messages_out() else { return;
        };
        if event.get("event").and_then(Value::as_str) == Some("message-start")
            && let Some(id) = event.get("message_id").and_then(Value::as_str)
        {
            out.msgs.seen.lock().unwrap().insert(id.to_string());
        }
        let ns = self.env.as_ref().and_then(|e| e.out_ns.clone());
        out.send(&ns, Event::Messages(Box::new(MessageEvent { message: event, metadata })));
    }

    /// The metadata of this task's `messages` items.
    pub fn message_metadata(&self) -> Value {
        let info = self.info();
        let (path, triggers) = self
            .messages_out()
            .and_then(|o| o.msgs.tasks.lock().unwrap().get(&info.task_id).cloned())
            .unwrap_or((Value::Null, json!([])));
        let mut m = json!({
            // the graph run's callback metadata (`add_metadata({"ls_integration": "langgraph"})`)
            "ls_integration": "langgraph",
            "thread_id": info.thread_id,
            "langgraph_step": info.step,
            "langgraph_node": info.node,
            "langgraph_triggers": triggers,
            "langgraph_path": path,
            "langgraph_checkpoint_ns": info.checkpoint_ns,
        });
        // `metadata.update(proc.metadata)`
        let node_md = self.inner.lock().unwrap().node_metadata.clone();
        if let (Some(md), Some(o)) = (node_md, m.as_object_mut()) {
            for (k, v) in md.iter() {
                o.insert(k.clone(), v.clone());
            }
        }
        m
    }

    /// Stream `msg` in `messages` mode with `metadata` (`StreamMessagesHandler._emit`): with
    /// `dedupe`, a message whose id was already seen is skipped. A message without an id gets a
    /// fresh one (written into `msg`, as upstream mutates the object).
    pub fn emit_message_with(&self, msg: &mut Value, metadata: Value, dedupe: bool) {
        let Some(out) = self.messages_out() else { return;
        };
        if Self::should_emit(out, msg, dedupe) {
            let ns = self.env.as_ref().and_then(|e| e.out_ns.clone());
            out.send(&ns, Event::Messages(Box::new(MessageEvent { message: msg.clone(), metadata })));
        }
    }

    /// [`Self::emit_message_with`] for a message the caller gives up: streamed without a copy.
    #[doc(hidden)]
    pub fn emit_message_owned(&self, mut msg: Value, metadata: Value, dedupe: bool) {
        let Some(out) = self.messages_out() else { return;
        };
        if Self::should_emit(out, &mut msg, dedupe) {
            let ns = self.env.as_ref().and_then(|e| e.out_ns.clone());
            out.send(&ns, Event::Messages(Box::new(MessageEvent { message: msg, metadata })));
        }
    }

    fn should_emit(out: &StreamOut, msg: &mut Value, dedupe: bool) -> bool {
        let mut seen = out.msgs.seen.lock().unwrap();
        match msg.get("id").and_then(Value::as_str) {
            Some(id) if seen.contains(id) => !dedupe,
            Some(id) => {
                seen.insert(id.to_string());
                true
            }
            None => {
                let id = uuid::Uuid::new_v4().to_string();
                seen.insert(id.clone());
                if let Some(o) = msg.as_object_mut() {
                    o.insert("id".into(), Value::String(id));
                }
                true
            }
        }
    }

    /// [`Self::emit_message_with`] with this task's metadata.
    pub fn emit_message(&self, msg: &mut Value, dedupe: bool) {
        if self.messages_enabled() {
            let meta = self.message_metadata();
            self.emit_message_with(msg, meta, dedupe);
        }
    }

    /// `on_chain_start`: messages in the node input count as seen.
    pub(crate) fn messages_see_input(&self, input: &crate::graph::NodeInput) {
        let Some(out) = self.messages_out() else { return;
        };
        if self.task_hidden() {
            return;
        }
        fn ids<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
            let one = |x: &'a Value, out: &mut Vec<&'a str>| {
                if is_message(x)
                    && let Some(id) = x.get("id").and_then(Value::as_str)
                {
                    out.push(id);
                }
            };
            match v {
                Value::Array(a) => a.iter().for_each(|x| one(x, out)),
                other => one(other, out),
            }
        }
        let mut found: Vec<&str> = Vec::new();
        match input {
            crate::graph::NodeInput::State(s) => {
                for (_, c) in s.iter() {
                    match c {
                        CVal::Seq(xs) => xs.iter().for_each(|x| {
                            if !x.is_array() {
                                ids(x, &mut found)
                            }
                        }),
                        CVal::One(v) => ids(v, &mut found),
                    }
                }
            }
            crate::graph::NodeInput::Arg(a) => {
                if let Value::Object(o) = &**a {
                    o.values().for_each(|v| ids(v, &mut found));
                }
            }
        }
        let mut seen = out.msgs.seen.lock().unwrap();
        seen.extend(found.into_iter().map(String::from));
    }

    /// `on_chain_end`: messages a node returned (in an update or a Command's update) that were
    /// not seen yet are streamed.
    /// The task's config tags (the run's) include `TAG_HIDDEN`.
    fn task_hidden(&self) -> bool {
        self.env
            .as_ref()
            .is_some_and(|e| e.tags.iter().any(|t| t == TAG_HIDDEN))
    }

    pub(crate) fn messages_emit_output(&self, out: &mut crate::graph::NodeOut) {
        // `on_chain_end` skips a task tagged `TAG_HIDDEN`
        if !self.messages_enabled() || self.task_hidden() {
            return;
        }
        let meta = self.message_metadata();
        self.emit_out(out, &meta);
    }

    fn emit_out(&self, out: &mut crate::graph::NodeOut, meta: &Value) {
        use crate::graph::NodeOut;
        match out {
            NodeOut::Update(u) => self.emit_update(u, meta),
            NodeOut::Command(c) => self.emit_update(&mut c.update, meta),
            NodeOut::Many(items) => items.iter_mut().for_each(|i| self.emit_out(i, meta)),
            NodeOut::Value(_) => {}
        }
    }

    fn emit_update(&self, u: &mut [(String, CVal)], meta: &Value) {
        // the v2 handler leaves tool results to the state (`StreamMessagesHandlerV2`)
        let v2 = self.messages_v2();
        let emits = |x: &Value| {
            is_message_object(x) && !(v2 && x.get("type").and_then(Value::as_str) == Some("tool"))
        };
        for (_, c) in u.iter_mut() {
            match c {
                CVal::Seq(xs) => {
                    if !xs.iter().any(|x| emits(x)) {
                        continue;
                    }
                    for x in Arc::make_mut(xs).iter_mut() {
                        if emits(x) {
                            self.emit_message_with(Arc::make_mut(x), meta.clone(), true);
                        }
                    }
                }
                CVal::One(v) => {
                    let any = match &**v {
                        Value::Array(a) => a.iter().any(emits),
                        other => emits(other),
                    };
                    if !any {
                        continue;
                    }
                    let v = Arc::make_mut(v);
                    match v {
                        Value::Array(a) => {
                            for x in a.iter_mut().filter(|x| emits(x)) {
                                self.emit_message_with(x, meta.clone(), true);
                            }
                        }
                        other => self.emit_message_with(other, meta.clone(), true),
                    }
                }
            }
        }
    }
}
