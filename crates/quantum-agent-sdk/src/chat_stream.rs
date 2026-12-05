//! Per-message streams of the v3 `messages` channel: the Rust counterpart of LangChain's
//! `AsyncChatModelStream` / `ChatModelStream` (`langchain_core/language_models/
//! chat_model_stream.py`, langchain-core 1.8), which the SDK's `thread.messages` projection
//! yields one of per `message-start`.
//!
//! A [`ChatModelStream`] accumulates the content-block protocol events of one message
//! (`message-start`, `content-block-start` / `-delta` / `-finish`, `message-finish`, `error`)
//! into typed projections: [`ChatModelStream::text`] and [`ChatModelStream::reasoning`] (text
//! deltas, the full text when awaited), [`ChatModelStream::tool_calls`] (`tool_call_chunk`
//! deltas, the finalized tool calls when awaited) and [`ChatModelStream::output`] (the
//! assembled `AIMessage`, as the message dict `AIMessage.model_dump()` gives: `content`,
//! `additional_kwargs`, `response_metadata`, `type: "ai"`, `name`, `id`, `tool_calls`,
//! `invalid_tool_calls`, `usage_metadata`; the same shape crates/quantum-agent's messages use).
//!
//! Every projection replays from its first delta for each new iterator (several consumers
//! are fine) and is fed by whoever drives the projection that created the stream: as
//! upstream, iterate the `thread.messages` stream to the end (or concurrently) before awaiting
//! a message's text, not inside the loop body.

use std::collections::{BTreeMap, HashSet};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures_core::Stream;
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use crate::errors::{Error, Result};

// ------------------------------------------------------------------------ projection

struct ProjState<D, F> {
    deltas: Vec<D>,
    final_value: Option<F>,
    done: bool,
    error: Option<Error>,
}

struct ProjInner<D, F> {
    st: Mutex<ProjState<D, F>>,
    changed: watch::Sender<u64>,
}

/// A stream of deltas that also resolves to a final value (`AsyncProjection`): each
/// [`Projection::deltas`] iterator starts at the first delta; [`Projection::get`] waits for
/// the final value (or the error).
pub struct Projection<D, F> {
    inner: Arc<ProjInner<D, F>>,
}

impl<D, F> Clone for Projection<D, F> {
    fn clone(&self) -> Self {
        Projection { inner: self.inner.clone() }
    }
}

impl<D: Clone + Send + Sync + 'static, F: Clone + Send + Sync + 'static> Default for Projection<D, F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Clone + Send + Sync + 'static, F: Clone + Send + Sync + 'static> Projection<D, F> {
    pub fn new() -> Self {
        Projection { inner: Arc::new(ProjInner { st: Mutex::new(ProjState { deltas: Vec::new(), final_value: None, done: false, error: None }), changed: watch::channel(0).0 }) }
    }

    fn notify(&self) {
        self.inner.changed.send_modify(|v| *v += 1);
    }

    /// Append a delta (producer side).
    pub fn push(&self, d: D) {
        self.inner.st.lock().unwrap().deltas.push(d);
        self.notify();
    }

    /// Set the final value and finish (producer side).
    pub fn complete(&self, f: F) {
        {
            let mut st = self.inner.st.lock().unwrap();
            st.final_value = Some(f);
            st.done = true;
        }
        self.notify();
    }

    /// Finish with an error (producer side).
    pub fn fail(&self, e: Error) {
        {
            let mut st = self.inner.st.lock().unwrap();
            st.error = Some(e);
            st.done = true;
        }
        self.notify();
    }

    /// Whether the projection finished (with a value or an error).
    pub fn done(&self) -> bool {
        self.inner.st.lock().unwrap().done
    }

    /// The terminal error, if any.
    pub fn error(&self) -> Option<Error> {
        self.inner.st.lock().unwrap().error.clone()
    }

    /// The deltas so far.
    pub fn deltas_so_far(&self) -> Vec<D> {
        self.inner.st.lock().unwrap().deltas.clone()
    }

    /// The final value if set (no waiting).
    pub fn try_get(&self) -> Option<F> {
        self.inner.st.lock().unwrap().final_value.clone()
    }

    /// `await projection`: the final value, or the error.
    pub async fn get(&self) -> Result<F> {
        let mut rx = self.inner.changed.subscribe();
        loop {
            {
                let st = self.inner.st.lock().unwrap();
                if let Some(e) = &st.error {
                    return Err(e.clone());
                }
                if let Some(v) = &st.final_value {
                    return Ok(v.clone());
                }
            }
            if rx.changed().await.is_err() {
                return Err(Error::Runtime("projection dropped".into()));
            }
        }
    }

    /// `async for delta in projection`: every delta from the first; ends when the projection
    /// completes, or with its error.
    pub fn deltas(&self) -> Pin<Box<dyn Stream<Item = Result<D>> + Send>> {
        let inner = self.inner.clone();
        Box::pin(async_stream::stream! {
            let mut rx = inner.changed.subscribe();
            let mut offset = 0usize;
            loop {
                let step = {
                    let st = inner.st.lock().unwrap();
                    if offset < st.deltas.len() {
                        offset += 1;
                        Step::Item(st.deltas[offset - 1].clone())
                    } else if let Some(e) = &st.error {
                        Step::Fail(e.clone())
                    } else if st.done {
                        Step::End
                    } else {
                        Step::Wait
                    }
                };
                match step {
                    Step::Item(d) => yield Ok(d),
                    Step::Fail(e) => {
                        yield Err(e);
                        return;
                    }
                    Step::End => return,
                    Step::Wait => {
                        if rx.changed().await.is_err() {
                            return;
                        }
                    }
                }
            }
        })
    }
}

enum Step<D> {
    Item(D),
    Fail(Error),
    End,
    Wait,
}

/// A text projection (`AsyncTextProjection`): `.text` / `.reasoning`; awaiting gives `""`
/// when the message finished without text.
pub type TextProjection = Projection<String, String>;

// --------------------------------------------------------------------- helpers

fn truthy(v: Option<&Value>) -> bool {
    v.is_some_and(crate::util::truthy)
}

/// `_event_content_block`: start/finish content (`content`, or the pre-delta `content_block`).
fn event_content_block(data: &Value) -> Option<&Map<String, Value>> {
    let c = data.get("content").filter(|v| truthy(Some(v))).or_else(|| data.get("content_block"));
    c.and_then(Value::as_object)
}

/// `_legacy_block_to_delta`.
fn legacy_block_to_delta(block: &Map<String, Value>) -> Value {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => json!({"type": "text-delta", "text": block.get("text").cloned().unwrap_or(json!(""))}),
        Some("reasoning") => json!({"type": "reasoning-delta", "reasoning": block.get("reasoning").cloned().unwrap_or(json!(""))}),
        _ if block.contains_key("data") => {
            let mut d = json!({"type": "data-delta", "data": block.get("data").cloned().unwrap_or(json!(""))});
            if block.get("encoding").and_then(Value::as_str) == Some("base64") {
                d["encoding"] = json!("base64");
            }
            d
        }
        _ => json!({"type": "legacy-block-delta", "fields": Value::Object(block.clone())}),
    }
}

/// `_event_delta`.
fn event_delta(data: &Value) -> Option<Value> {
    if let Some(d) = data.get("delta").filter(|d| d.is_object()) {
        return Some(d.clone());
    }
    data.get("content_block").and_then(Value::as_object).map(legacy_block_to_delta)
}

fn index_of(data: &Value) -> Option<i64> {
    data.get("index").and_then(Value::as_i64)
}

/// `_merge_chunk_into_store`: sticky id/name, concatenated args.
fn merge_chunk(store: &mut BTreeMap<i64, Map<String, Value>>, idx: i64, block: &Map<String, Value>) {
    let e = store.entry(idx).or_default();
    if truthy(block.get("id")) && !e.contains_key("id") {
        e.insert("id".into(), block["id"].clone());
    }
    if truthy(block.get("name")) && !e.contains_key("name") {
        e.insert("name".into(), block["name"].clone());
    }
    let prev = e.get("args").and_then(Value::as_str).unwrap_or("").to_string();
    let add = block.get("args").and_then(Value::as_str).unwrap_or("");
    e.insert("args".into(), json!(format!("{prev}{add}")));
}

/// `_merge_block_delta_into_store`: shallow merge of non-null fields.
fn merge_block_delta(store: &mut BTreeMap<i64, Map<String, Value>>, idx: i64, fields: &Map<String, Value>) {
    let e = store.entry(idx).or_default();
    for (k, v) in fields {
        if !v.is_null() {
            e.insert(k.clone(), v.clone());
        }
    }
}

/// `finalize_tool_call_chunk`.
fn finalize_tool_call_chunk(raw_args: Option<&str>, id: Option<&Value>, name: Option<&Value>, extras: Map<String, Value>, finalized_type: &str) -> Value {
    let raw = raw_args.filter(|r| !r.is_empty()).unwrap_or("{}");
    let id_s = id.and_then(Value::as_str).unwrap_or("");
    let name_s = name.and_then(Value::as_str).unwrap_or("");
    match serde_json::from_str::<Value>(raw) {
        Err(_) => {
            let mut m = Map::new();
            m.insert("type".into(), json!("invalid_tool_call"));
            m.insert("id".into(), id.cloned().unwrap_or(Value::Null));
            m.insert("name".into(), name.cloned().unwrap_or(Value::Null));
            m.insert("args".into(), json!(raw));
            m.insert("error".into(), json!("Failed to parse tool call arguments as JSON"));
            m.extend(extras);
            Value::Object(m)
        }
        Ok(parsed) => {
            let mut m = Map::new();
            m.insert("type".into(), json!(finalized_type));
            m.insert("id".into(), json!(id_s));
            m.insert("name".into(), json!(name_s));
            m.insert("args".into(), parsed);
            m.extend(extras);
            Value::Object(m)
        }
    }
}

/// `_sweep_chunk_store`.
fn sweep(store: &mut BTreeMap<i64, Map<String, Value>>, finalized_type: &str, blocks: &mut BTreeMap<i64, Value>, tool_calls: Option<&mut Vec<Value>>, invalid: &mut Vec<Value>) {
    let mut tool_calls = tool_calls;
    for (idx, chunk) in std::mem::take(store) {
        let extras: Map<String, Value> = chunk.iter().filter(|(k, v)| !["type", "id", "name", "args"].contains(&k.as_str()) && !v.is_null()).map(|(k, v)| (k.clone(), v.clone())).collect();
        let fb = finalize_tool_call_chunk(chunk.get("args").and_then(Value::as_str), chunk.get("id"), chunk.get("name"), extras, finalized_type);
        if fb["type"] == "invalid_tool_call" {
            invalid.push(fb.clone());
        } else if finalized_type == "tool_call"
            && let Some(acc) = tool_calls.as_deref_mut()
        {
            acc.push(fb.clone());
        }
        blocks.insert(idx, fb);
    }
}

// ---------------------------------------------------------------------- the stream

#[derive(Default)]
struct ChatState {
    message_id: Option<String>,
    text_acc: String,
    reasoning_acc: String,
    text_per_block: BTreeMap<i64, String>,
    reasoning_per_block: BTreeMap<i64, String>,
    tool_call_chunks: BTreeMap<i64, Map<String, Value>>,
    quiet_tool_calls: HashSet<i64>,
    tool_calls_acc: Vec<Value>,
    invalid_tool_calls_acc: Vec<Value>,
    server_tool_call_chunks: BTreeMap<i64, Map<String, Value>>,
    blocks: BTreeMap<i64, Value>,
    usage: Option<Value>,
    start_metadata: Option<Value>,
    finish_metadata: Option<Value>,
    additional_kwargs: Option<Value>,
    done: bool,
    error: Option<Error>,
    output_message: Option<Value>,
    events: Vec<Value>,
}

struct ChatInner {
    id: u64,
    namespace: Vec<String>,
    node: Option<String>,
    st: Mutex<ChatState>,
    text: TextProjection,
    reasoning: TextProjection,
    tool_calls: Projection<Value, Vec<Value>>,
    output: Projection<(), Value>,
    events: Projection<Value, Vec<Value>>,
}

/// One AI message streaming on the `messages` channel (`AsyncChatModelStream`).
#[derive(Clone)]
pub struct ChatModelStream {
    inner: Arc<ChatInner>,
}

impl std::fmt::Debug for ChatModelStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatModelStream").field("namespace", &self.inner.namespace).field("node", &self.inner.node).field("message_id", &self.message_id()).finish()
    }
}

impl PartialEq for ChatModelStream {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

static NEXT_STREAM: AtomicU64 = AtomicU64::new(1);

impl ChatModelStream {
    pub fn new(namespace: Vec<String>, node: Option<String>, message_id: Option<String>) -> Self {
        ChatModelStream {
            inner: Arc::new(ChatInner {
                id: NEXT_STREAM.fetch_add(1, Ordering::Relaxed),
                namespace,
                node,
                st: Mutex::new(ChatState { message_id, ..Default::default() }),
                text: Projection::new(),
                reasoning: Projection::new(),
                tool_calls: Projection::new(),
                output: Projection::new(),
                events: Projection::new(),
            }),
        }
    }

    pub(crate) fn key(&self) -> u64 {
        self.inner.id
    }

    /// Graph namespace of the message.
    pub fn namespace(&self) -> &[String] {
        &self.inner.namespace
    }
    /// The node that produced it (`metadata.langgraph_node` of `message-start`).
    pub fn node(&self) -> Option<&str> {
        self.inner.node.as_deref()
    }
    /// The message id (updated by `message-start`).
    pub fn message_id(&self) -> Option<String> {
        self.inner.st.lock().unwrap().message_id.clone()
    }
    /// Whether the message finished (or failed).
    pub fn done(&self) -> bool {
        self.inner.st.lock().unwrap().done
    }
    /// Whether any event arrived.
    pub fn has_events(&self) -> bool {
        !self.inner.st.lock().unwrap().events.is_empty()
    }
    /// The assembled message once finished (no waiting).
    pub fn output_message(&self) -> Option<Value> {
        self.inner.st.lock().unwrap().output_message.clone()
    }
    /// The error the stream failed with, if any.
    pub fn error(&self) -> Option<Error> {
        self.inner.st.lock().unwrap().error.clone()
    }
    /// `.text`: text deltas; [`Projection::get`] gives the full text.
    pub fn text(&self) -> &TextProjection {
        &self.inner.text
    }
    /// `.reasoning`: reasoning deltas / full reasoning text.
    pub fn reasoning(&self) -> &TextProjection {
        &self.inner.reasoning
    }
    /// `.tool_calls`: `tool_call_chunk` deltas; the finalized tool calls when awaited.
    pub fn tool_calls(&self) -> &Projection<Value, Vec<Value>> {
        &self.inner.tool_calls
    }
    /// `.output`: the assembled `AIMessage` dict.
    pub fn output(&self) -> &Projection<(), Value> {
        &self.inner.output
    }
    /// `async for event in stream`: the raw protocol events (`params.data`) of the message.
    pub fn events(&self) -> &Projection<Value, Vec<Value>> {
        &self.inner.events
    }
    /// `await stream`: the assembled message.
    pub async fn message(&self) -> Result<Value> {
        self.inner.output.get().await
    }

    /// `dispatch(event)`: feed one `messages` event's `params.data`.
    pub fn dispatch(&self, data: &Value) {
        {
            let mut st = self.inner.st.lock().unwrap();
            st.events.push(data.clone());
        }
        self.inner.events.push(data.clone());
        match data.get("event").and_then(Value::as_str) {
            Some("message-start") => {
                let mut st = self.inner.st.lock().unwrap();
                st.start_metadata = data.get("metadata").cloned();
                if let Some(id) = data.get("id").filter(|v| truthy(Some(v))) {
                    st.message_id = Some(id.as_str().map_or_else(|| id.to_string(), String::from));
                }
            }
            Some("content-block-start") => self.block_start(data),
            Some("content-block-delta") => self.block_delta(data),
            Some("content-block-finish") => self.block_finish(data),
            Some("message-finish") => self.finish(data),
            Some("error") => {
                let msg = data.get("message").map(|v| v.as_str().map_or_else(|| v.to_string(), String::from)).unwrap_or_else(|| "Unknown error".into());
                self.fail(Error::Runtime(msg));
            }
            _ => {}
        }
    }

    fn push_tool_call_chunk(&self, st: &ChatState, idx: i64, args: &str, provider_index: Option<&Value>) -> Option<Value> {
        if st.quiet_tool_calls.contains(&idx) {
            return None;
        }
        let chunk = st.tool_call_chunks.get(&idx)?;
        let mut item = Map::new();
        item.insert("type".into(), json!("tool_call_chunk"));
        item.insert("id".into(), chunk.get("id").cloned().unwrap_or(Value::Null));
        item.insert("name".into(), chunk.get("name").cloned().unwrap_or(Value::Null));
        item.insert("args".into(), json!(args));
        if let Some(i) = chunk.get("index").or(provider_index).filter(|v| !v.is_null()) {
            item.insert("index".into(), i.clone());
        }
        Some(Value::Object(item))
    }

    fn block_start(&self, data: &Value) {
        let (Some(block), Some(idx)) = (event_content_block(data), index_of(data)) else { return };
        let mut push = None;
        {
            let mut st = self.inner.st.lock().unwrap();
            match block.get("type").and_then(Value::as_str) {
                Some("tool_call_chunk") => {
                    merge_block_delta(&mut st.tool_call_chunks, idx, block);
                    if let Some(a) = block.get("args").and_then(Value::as_str).filter(|a| !a.is_empty()) {
                        push = self.push_tool_call_chunk(&st, idx, a, None);
                    }
                }
                Some("server_tool_call_chunk") => merge_block_delta(&mut st.server_tool_call_chunks, idx, block),
                _ => {}
            }
        }
        if let Some(p) = push {
            self.inner.tool_calls.push(p);
        }
    }

    fn block_delta(&self, data: &Value) {
        let Some(delta) = event_delta(data) else { return };
        let event_idx = index_of(data);
        let dtype = delta.get("type").and_then(Value::as_str).unwrap_or("");
        let mut text_push = None;
        let mut reasoning_push = None;
        let mut tc_push = None;
        {
            let mut st = self.inner.st.lock().unwrap();
            match dtype {
                "text-delta" => {
                    let t = delta.get("text").and_then(Value::as_str).unwrap_or("");
                    if !t.is_empty() {
                        st.text_acc.push_str(t);
                        if let Some(i) = event_idx {
                            st.text_per_block.entry(i).or_default().push_str(t);
                        }
                        text_push = Some(t.to_string());
                    }
                }
                "reasoning-delta" => {
                    let r = delta.get("reasoning").and_then(Value::as_str).unwrap_or("");
                    if !r.is_empty() {
                        st.reasoning_acc.push_str(r);
                        if let Some(i) = event_idx {
                            st.reasoning_per_block.entry(i).or_default().push_str(r);
                        }
                        reasoning_push = Some(r.to_string());
                    }
                }
                "block-delta" => {
                    let Some(fields) = delta.get("fields").and_then(Value::as_object) else { return };
                    match fields.get("type").and_then(Value::as_str).unwrap_or("") {
                        "tool_call_chunk" => {
                            let idx = event_idx.or_else(|| fields.get("index").and_then(Value::as_i64)).unwrap_or(st.tool_call_chunks.len() as i64);
                            let held = st.tool_call_chunks.get(&idx).and_then(|c| c.get("args")).and_then(Value::as_str).unwrap_or("").to_string();
                            merge_block_delta(&mut st.tool_call_chunks, idx, fields);
                            if let Some(args) = fields.get("args").and_then(Value::as_str) {
                                if !args.starts_with(&held) {
                                    st.quiet_tool_calls.insert(idx);
                                } else if args.len() > held.len() {
                                    tc_push = self.push_tool_call_chunk(&st, idx, &args[held.len()..], None);
                                }
                            }
                        }
                        "server_tool_call_chunk" => {
                            let idx = event_idx.unwrap_or(st.server_tool_call_chunks.len() as i64);
                            merge_block_delta(&mut st.server_tool_call_chunks, idx, fields);
                        }
                        _ => {}
                    }
                }
                "tool-call-delta" => {
                    let (Some(i), Some(a)) = (event_idx, delta.get("args").and_then(Value::as_str).filter(|a| !a.is_empty())) else { return };
                    let mut add = Map::new();
                    add.insert("args".into(), json!(a));
                    if st.tool_call_chunks.contains_key(&i) {
                        merge_chunk(&mut st.tool_call_chunks, i, &add);
                        tc_push = self.push_tool_call_chunk(&st, i, a, None);
                    } else if st.server_tool_call_chunks.contains_key(&i) {
                        merge_chunk(&mut st.server_tool_call_chunks, i, &add);
                    }
                }
                "legacy-block-delta" => {
                    let Some(fields) = delta.get("fields").and_then(Value::as_object) else { return };
                    match fields.get("type").and_then(Value::as_str).unwrap_or("") {
                        "tool_call_chunk" => {
                            let idx = event_idx.or_else(|| fields.get("index").and_then(Value::as_i64)).unwrap_or(st.tool_call_chunks.len() as i64);
                            merge_chunk(&mut st.tool_call_chunks, idx, fields);
                            if let Some(a) = fields.get("args").and_then(Value::as_str).filter(|a| !a.is_empty()) {
                                tc_push = self.push_tool_call_chunk(&st, idx, a, fields.get("index"));
                            }
                        }
                        "server_tool_call_chunk" => {
                            let idx = event_idx.unwrap_or(st.server_tool_call_chunks.len() as i64);
                            merge_chunk(&mut st.server_tool_call_chunks, idx, fields);
                        }
                        _ => {}
                    }
                }
                "data-delta" => return,
                _ => {
                    let Some(block) = data.get("content_block").and_then(Value::as_object) else { return };
                    if block.get("type").and_then(Value::as_str) != Some("tool_call_chunk") {
                        return;
                    }
                    let idx = event_idx.or_else(|| block.get("index").and_then(Value::as_i64)).unwrap_or(st.tool_call_chunks.len() as i64);
                    merge_chunk(&mut st.tool_call_chunks, idx, block);
                    if let Some(a) = block.get("args").and_then(Value::as_str).filter(|a| !a.is_empty()) {
                        tc_push = self.push_tool_call_chunk(&st, idx, a, block.get("index"));
                    }
                }
            }
        }
        if let Some(t) = text_push {
            self.inner.text.push(t);
        }
        if let Some(r) = reasoning_push {
            self.inner.reasoning.push(r);
        }
        if let Some(p) = tc_push {
            self.inner.tool_calls.push(p);
        }
    }

    /// `_resolve_block_text` / `_resolve_block_reasoning`: returns the block's text and the
    /// delta to emit, if any.
    fn resolve(acc: &mut String, per_block: &mut BTreeMap<i64, String>, idx: Option<i64>, full: &str) -> (String, Option<String>) {
        let Some(idx) = idx else {
            if !full.is_empty() && full != acc {
                *acc = full.to_string();
            }
            return (acc.clone(), None);
        };
        let existing = per_block.get(&idx).cloned().unwrap_or_default();
        let mut emit = None;
        if !full.is_empty() && full != existing {
            if existing.is_empty() {
                acc.push_str(full);
                emit = Some(full.to_string());
            } else if let Some(tail) = full.strip_prefix(existing.as_str()) {
                acc.push_str(tail);
                emit = Some(tail.to_string());
            }
            per_block.insert(idx, full.to_string());
        }
        (per_block.get(&idx).cloned().unwrap_or_default(), emit)
    }

    fn block_finish(&self, data: &Value) {
        let Some(block) = event_content_block(data) else { return };
        let idx = index_of(data);
        let btype = block.get("type").and_then(Value::as_str).unwrap_or("").to_string();
        let mut text_push = None;
        let mut reasoning_push = None;
        {
            let mut st = self.inner.st.lock().unwrap();
            let st = &mut *st;
            let finalized: Option<Map<String, Value>> = match btype.as_str() {
                "text" => {
                    let full = block.get("text").and_then(Value::as_str).unwrap_or("");
                    let (t, emit) = Self::resolve(&mut st.text_acc, &mut st.text_per_block, idx, full);
                    text_push = emit;
                    let mut m = block.clone();
                    m.insert("type".into(), json!("text"));
                    m.insert("text".into(), json!(t));
                    Some(m)
                }
                "reasoning" => {
                    let full = block.get("reasoning").and_then(Value::as_str).unwrap_or("");
                    let (r, emit) = Self::resolve(&mut st.reasoning_acc, &mut st.reasoning_per_block, idx, full);
                    reasoning_push = emit;
                    let mut m = block.clone();
                    m.insert("type".into(), json!("reasoning"));
                    if !r.is_empty() {
                        m.insert("reasoning".into(), json!(r));
                    }
                    Some(m)
                }
                "tool_call" => {
                    let mut m: Map<String, Value> = block.iter().filter(|(k, _)| k.as_str() != "index").map(|(k, v)| (k.clone(), v.clone())).collect();
                    m.insert("type".into(), json!("tool_call"));
                    m.insert("id".into(), block.get("id").cloned().unwrap_or(json!("")));
                    m.insert("name".into(), block.get("name").cloned().unwrap_or(json!("")));
                    m.insert("args".into(), block.get("args").cloned().unwrap_or(json!({})));
                    st.tool_calls_acc.push(Value::Object(m.clone()));
                    if let Some(i) = idx {
                        st.tool_call_chunks.remove(&i);
                    }
                    Some(m)
                }
                "invalid_tool_call" => {
                    let m: Map<String, Value> = block.iter().filter(|(k, _)| k.as_str() != "index").map(|(k, v)| (k.clone(), v.clone())).collect();
                    st.invalid_tool_calls_acc.push(Value::Object(m.clone()));
                    if let Some(i) = idx {
                        st.tool_call_chunks.remove(&i);
                        st.server_tool_call_chunks.remove(&i);
                    }
                    Some(m)
                }
                "server_tool_call" | "server_tool_result" | "image" | "audio" | "video" | "file" | "non_standard" => {
                    if btype == "server_tool_call"
                        && let Some(i) = idx
                    {
                        st.server_tool_call_chunks.remove(&i);
                    }
                    Some(block.clone())
                }
                _ => None,
            };
            if let (Some(mut f), Some(i)) = (finalized, idx) {
                if btype != "tool_call" && btype != "invalid_tool_call" && !f.contains_key("index") {
                    f.insert("index".into(), json!(i));
                }
                st.blocks.insert(i, Value::Object(f));
            }
        }
        if let Some(t) = text_push {
            self.inner.text.push(t);
        }
        if let Some(r) = reasoning_push {
            self.inner.reasoning.push(r);
        }
    }

    fn finish(&self, data: &Value) {
        let (text_final, reasoning_final, tool_calls, message) = {
            let mut st = self.inner.st.lock().unwrap();
            let st = &mut *st;
            st.done = true;
            st.usage = data.get("usage").cloned();
            st.finish_metadata = data.get("metadata").cloned();
            st.additional_kwargs = data.get("additional_kwargs").cloned();
            sweep(&mut st.tool_call_chunks, "tool_call", &mut st.blocks, Some(&mut st.tool_calls_acc), &mut st.invalid_tool_calls_acc);
            sweep(&mut st.server_tool_call_chunks, "server_tool_call", &mut st.blocks, None, &mut st.invalid_tool_calls_acc);
            let text_final = if st.text_per_block.is_empty() { st.text_acc.clone() } else { st.text_per_block.values().cloned().collect() };
            let reasoning_final = if st.reasoning_per_block.is_empty() { st.reasoning_acc.clone() } else { st.reasoning_per_block.values().cloned().collect() };
            let message = assemble(st);
            st.output_message = Some(message.clone());
            (text_final, reasoning_final, st.tool_calls_acc.clone(), message)
        };
        self.inner.text.complete(text_final);
        self.inner.reasoning.complete(reasoning_final);
        self.inner.tool_calls.complete(tool_calls);
        self.inner.output.complete(message);
        let events = self.inner.st.lock().unwrap().events.clone();
        self.inner.events.complete(events);
    }

    /// `fail(error)`: finish every projection with `error`.
    pub fn fail(&self, error: Error) {
        {
            let mut st = self.inner.st.lock().unwrap();
            st.done = true;
            st.error = Some(error.clone());
        }
        self.inner.text.fail(error.clone());
        self.inner.reasoning.fail(error.clone());
        self.inner.tool_calls.fail(error.clone());
        self.inner.output.fail(error.clone());
        self.inner.events.fail(error);
    }
}

/// `_assemble_message`: the `AIMessage` as its `model_dump()` dict.
fn assemble(st: &ChatState) -> Value {
    let content = if st.blocks.is_empty() { json!(st.text_acc) } else { Value::Array(st.blocks.values().cloned().collect()) };
    let mut rm = Map::new();
    if let Some(Value::Object(sm)) = &st.start_metadata {
        if let Some(p) = sm.get("provider") {
            rm.insert("model_provider".into(), p.clone());
        }
        if let Some(m) = sm.get("model") {
            rm.insert("model_name".into(), m.clone());
        }
    }
    if let Some(Value::Object(fm)) = &st.finish_metadata {
        for (k, v) in fm {
            rm.insert(k.clone(), v.clone());
        }
    }
    rm.insert("output_version".into(), json!("v1"));
    let tool_calls: Vec<Value> = st
        .tool_calls_acc
        .iter()
        .map(|tc| json!({"name": tc.get("name").cloned().unwrap_or(json!("")), "args": tc.get("args").cloned().unwrap_or(json!({})), "id": tc.get("id").cloned().unwrap_or(json!("")), "type": "tool_call"}))
        .collect();
    let or_none = |v: Option<&Value>| v.filter(|x| truthy(Some(x))).cloned().unwrap_or(Value::Null);
    let invalid: Vec<Value> = st
        .invalid_tool_calls_acc
        .iter()
        .map(|itc| json!({"name": or_none(itc.get("name")), "args": or_none(itc.get("args")), "id": or_none(itc.get("id")), "error": itc.get("error").cloned().unwrap_or(Value::Null), "type": "invalid_tool_call"}))
        .collect();
    let additional = match &st.additional_kwargs {
        Some(v) if truthy(Some(v)) => v.clone(),
        _ => json!({}),
    };
    json!({
        "content": content,
        "additional_kwargs": additional,
        "response_metadata": Value::Object(rm),
        "type": "ai",
        "name": null,
        "id": st.message_id,
        "tool_calls": tool_calls,
        "invalid_tool_calls": invalid,
        "usage_metadata": st.usage.clone().unwrap_or(Value::Null),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    #[tokio::test]
    async fn text_reasoning_tool_calls() {
        let s = ChatModelStream::new(vec![], None, Some("m".into()));
        for d in [
            json!({"event": "message-start", "role": "ai", "id": "m1"}),
            json!({"event": "content-block-start", "index": 0, "content": {"type": "reasoning", "reasoning": ""}}),
            json!({"event": "content-block-delta", "index": 0, "delta": {"type": "reasoning-delta", "reasoning": "th"}}),
            json!({"event": "content-block-start", "index": 1, "content": {"type": "text", "text": ""}}),
            json!({"event": "content-block-delta", "index": 1, "delta": {"type": "text-delta", "text": "He"}}),
            json!({"event": "content-block-delta", "index": 1, "delta": {"type": "text-delta", "text": "llo"}}),
            json!({"event": "content-block-start", "index": 2, "content": {"type": "tool_call_chunk", "id": "c", "name": "f", "args": "", "index": 0}}),
            json!({"event": "content-block-delta", "index": 2, "delta": {"type": "tool-call-delta", "args": "{\"a\": "}}),
            json!({"event": "content-block-delta", "index": 2, "delta": {"type": "tool-call-delta", "args": "1}"}}),
            json!({"event": "content-block-finish", "index": 0, "content": {"type": "reasoning", "reasoning": "think", "index": 0}}),
            json!({"event": "content-block-finish", "index": 1, "content": {"type": "text", "text": "Hello"}}),
            json!({"event": "message-finish"}),
        ] {
            s.dispatch(&d);
        }
        let deltas: Vec<String> = s.text().deltas().map(|x| x.unwrap()).collect().await;
        assert_eq!(deltas, ["He", "llo"]);
        assert_eq!(s.reasoning().get().await.unwrap(), "think");
        assert_eq!(s.reasoning().deltas_so_far(), ["th", "ink"]);
        let tcs = s.tool_calls().get().await.unwrap();
        assert_eq!(tcs, vec![json!({"type": "tool_call", "id": "c", "name": "f", "args": {"a": 1}, "index": 0})]);
        let chunks: Vec<Value> = s.tool_calls().deltas().map(|x| x.unwrap()).collect().await;
        assert_eq!(chunks.len(), 2);
        let m = s.message().await.unwrap();
        assert_eq!(m["id"], "m1");
        assert_eq!(m["content"][1], json!({"type": "text", "text": "Hello", "index": 1}));
        assert_eq!(m["tool_calls"], json!([{"name": "f", "args": {"a": 1}, "id": "c", "type": "tool_call"}]));
    }

    #[tokio::test]
    async fn error_fails_projections() {
        let s = ChatModelStream::new(vec![], None, None);
        s.dispatch(&json!({"event": "message-start"}));
        s.dispatch(&json!({"event": "error", "message": "model failed"}));
        assert!(matches!(s.text().get().await, Err(Error::Runtime(m)) if m == "model failed"));
    }
}
