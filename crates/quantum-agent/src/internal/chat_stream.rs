//! Chat-model protocol events (langchain-core 1.8.3: `language_models/_compat_bridge.py`,
//! `language_models/chat_model_stream.py`, `AIMessage(Chunk).content_blocks`).
//!
//! `stream_events(version="v3")` streams chat models as protocol events: `message-start`, then
//! per content block `content-block-start` / `content-block-delta`* / `content-block-finish`,
//! then `message-finish`. A streaming model's chunks are converted by [`ChunkBridge`]
//! (`chunks_to_events`); a finished message is replayed by [`message_to_events`]. A
//! [`ChatModelStream`] accumulates the events of one call into typed projections (text,
//! reasoning, tool calls, usage) and the assembled `AIMessage`.

use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};
use tokio::sync::Notify;

/// `KNOWN_BLOCK_TYPES` (`langchain_core.messages.content`).
const KNOWN_BLOCK_TYPES: [&str; 16] = [
    "text",
    "reasoning",
    "refusal",
    "tool_call",
    "invalid_tool_call",
    "tool_call_chunk",
    "image",
    "audio",
    "file",
    "text-plain",
    "video",
    "server_tool_call",
    "server_tool_call_chunk",
    "server_tool_result",
    "non_standard",
    // (citation / non_standard_annotation are intentionally not block types)
    "",
];

fn known(t: &str) -> bool {
    !t.is_empty() && KNOWN_BLOCK_TYPES.contains(&t)
}

/// Fields stripped from `content-block-start` of self-contained blocks (`_HEAVY_FIELDS`).
const HEAVY_FIELDS: [&str; 5] = ["args", "data", "output", "transcript", "value"];

/// `GATEWAY_METADATA_RESPONSE_KEY`.
const GATEWAY_KEY: &str = "lc_gateway_metadata";

fn s<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k).and_then(Value::as_str)
}

/// Python truthiness of a JSON value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::String(x)) => !x.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
    }
}

fn obj(v: &Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap_or_default()
}

/// An `AIMessageChunk` dict.
pub fn is_chunk(m: &Value) -> bool {
    s(m, "type") == Some("AIMessageChunk")
}

fn list<'a>(m: &'a Value, k: &str) -> &'a [Value] {
    m.get(k).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

/// `BaseMessage.content_blocks` (best-effort pass): strings become text blocks, known block
/// dicts stay, anything else is `non_standard`.
fn base_blocks(content: &Value) -> Vec<Value> {
    let items: Vec<Value> = match content {
        Value::String(x) if !x.is_empty() => vec![content.clone()],
        Value::Array(a) => a.clone(),
        _ => Vec::new(),
    };
    let mut blocks = Vec::new();
    for item in items {
        match &item {
            Value::String(t) => blocks.push(json!({"type": "text", "text": t})),
            Value::Object(o) => {
                let t = o.get("type").and_then(Value::as_str).unwrap_or("");
                if !known(t) || o.contains_key("source_type") {
                    blocks.push(json!({"type": "non_standard", "value": item}));
                } else {
                    blocks.push(item.clone());
                }
            }
            _ => {}
        }
    }
    // later passes unpack `non_standard` blocks whose original type is a known one
    // (`_convert_to_v1_from_chat_completions_input`)
    blocks
        .into_iter()
        .map(|b| {
            if s(&b, "type") == Some("non_standard")
                && let Some(v) = b.get("value")
                && v.is_object()
                && known(s(v, "type").unwrap_or(""))
            {
                return v.clone();
            }
            b
        })
        .collect()
}

fn reasoning_from_kwargs(m: &Value) -> Option<Value> {
    m.get("additional_kwargs").and_then(|k| k.get("reasoning_content")).and_then(Value::as_str).map(|r| json!({"type": "reasoning", "reasoning": r}))
}

fn tool_call_chunk_block(c: &Value) -> Value {
    let mut b = Map::new();
    b.insert("type".into(), json!("tool_call_chunk"));
    b.insert("id".into(), c.get("id").cloned().unwrap_or(Value::Null));
    b.insert("name".into(), c.get("name").cloned().unwrap_or(Value::Null));
    b.insert("args".into(), c.get("args").cloned().unwrap_or(Value::Null));
    if let Some(i) = c.get("index").filter(|i| !i.is_null()) {
        b.insert("index".into(), i.clone());
    }
    Value::Object(b)
}

/// The OpenAI Chat Completions translator (`_convert_to_v1_from_chat_completions[_chunk]`).
fn openai_blocks(m: &Value, chunk: bool) -> Vec<Value> {
    let mut blocks = Vec::new();
    if let Some(t) = m.get("content").and_then(Value::as_str)
        && !t.is_empty()
    {
        blocks.push(json!({"type": "text", "text": t}));
    }
    if !chunk || s(m, "chunk_position") == Some("last") {
        for tc in list(m, "tool_calls") {
            blocks.push(json!({"type": "tool_call", "name": tc["name"], "args": tc.get("args").cloned().unwrap_or(json!({})), "id": tc.get("id").cloned().unwrap_or(Value::Null)}));
        }
    } else {
        for c in list(m, "tool_call_chunks") {
            blocks.push(tool_call_chunk_block(c));
        }
    }
    if let Some(r) = m.get("additional_kwargs").and_then(|k| k.get("refusal")).filter(|r| truthy(Some(r))) {
        blocks.push(json!({"type": "refusal", "refusal": r}));
    }
    blocks
}

/// `AIMessage.content_blocks` / `AIMessageChunk.content_blocks`.
pub fn content_blocks(m: &Value) -> Vec<Value> {
    let rm = m.get("response_metadata").cloned().unwrap_or(json!({}));
    let content = m.get("content").cloned().unwrap_or(Value::Null);
    if s(&rm, "output_version") == Some("v1")
        && let Value::Array(a) = &content
    {
        return a.clone();
    }
    let chunk = is_chunk(m);
    if s(&rm, "model_provider") == Some("openai") && content.is_string() {
        return openai_blocks(m, chunk);
    }
    let mut blocks = base_blocks(&content);
    let calls = list(m, "tool_calls");
    if !calls.is_empty() {
        let in_content: Vec<Value> = match &content {
            Value::Array(a) => a.iter().filter(|b| s(b, "type") == Some("tool_call")).map(|b| b.get("id").cloned().unwrap_or(Value::Null)).collect(),
            _ => Vec::new(),
        };
        for tc in calls {
            let id = tc.get("id").cloned().unwrap_or(Value::Null);
            if truthy(Some(&id)) && !in_content.contains(&id) {
                let mut b = Map::new();
                b.insert("type".into(), json!("tool_call"));
                b.insert("id".into(), id);
                b.insert("name".into(), tc.get("name").cloned().unwrap_or(Value::Null));
                b.insert("args".into(), tc.get("args").cloned().unwrap_or(json!({})));
                for k in ["index", "extras"] {
                    if let Some(v) = tc.get(k) {
                        b.insert(k.into(), v.clone());
                    }
                }
                blocks.push(Value::Object(b));
            }
        }
    }
    if chunk {
        let tcc = list(m, "tool_call_chunks");
        if !tcc.is_empty() && !truthy(Some(&content)) && s(m, "chunk_position") != Some("last") {
            blocks.retain(|b| !matches!(s(b, "type"), Some("tool_call" | "invalid_tool_call")));
            blocks.extend(tcc.iter().map(tool_call_chunk_block));
        }
    }
    if !blocks.iter().any(|b| s(b, "type") == Some("reasoning"))
        && let Some(r) = reasoning_from_kwargs(m)
    {
        blocks.insert(0, r);
    }
    blocks
}

/// A block's identity across chunks (`_iter_protocol_blocks`): its `index`, or
/// `("__lc_no_index__", type, position)`.
#[derive(Clone, Debug, PartialEq)]
enum Key {
    Index(Value),
    NoIndex(Value, usize),
}

fn protocol_blocks(m: &Value) -> Vec<(Key, Map<String, Value>)> {
    let mut out: Vec<(Key, Map<String, Value>)> = Vec::new();
    for (i, b) in content_blocks(m).into_iter().enumerate() {
        let Value::Object(o) = b else { continue };
        let key = match o.get("index").filter(|v| !v.is_null()) {
            Some(idx) => Key::Index(idx.clone()),
            None => Key::NoIndex(o.get("type").cloned().unwrap_or(Value::Null), i),
        };
        out.push((key, o));
    }
    if !is_chunk(m) {
        for itc in list(m, "invalid_tool_calls") {
            let mut b = Map::new();
            b.insert("type".into(), json!("invalid_tool_call"));
            for k in ["id", "name", "args", "error"] {
                if let Some(v) = itc.get(k).filter(|v| !v.is_null()) {
                    b.insert(k.into(), v.clone());
                }
            }
            out.push((Key::Index(json!(out.len())), b));
        }
    }
    out
}

/// `_start_skeleton`.
fn start_skeleton(b: &Map<String, Value>) -> Value {
    let t = b.get("type").and_then(Value::as_str).unwrap_or("text");
    let mut out = Map::new();
    match t {
        "text" => {
            for (k, v) in b {
                if !matches!(k.as_str(), "text" | "index" | "annotations") {
                    out.insert(k.clone(), v.clone());
                }
            }
            out.insert("text".into(), json!(""));
        }
        "reasoning" => {
            for (k, v) in b {
                if !matches!(k.as_str(), "reasoning" | "index") {
                    out.insert(k.clone(), v.clone());
                }
            }
            out.insert("reasoning".into(), json!(""));
        }
        "tool_call_chunk" => {
            out.insert("type".into(), json!("tool_call_chunk"));
            out.insert("id".into(), b.get("id").cloned().unwrap_or(Value::Null));
            out.insert("name".into(), b.get("name").cloned().unwrap_or(Value::Null));
            out.insert("args".into(), json!(""));
            if let Some(i) = b.get("index").filter(|v| !v.is_null()) {
                out.insert("index".into(), i.clone());
            }
        }
        "server_tool_call_chunk" => {
            out.insert("type".into(), json!("server_tool_call_chunk"));
            out.insert("args".into(), json!(""));
            for k in ["id", "name", "index"] {
                if let Some(v) = b.get(k).filter(|v| !v.is_null()) {
                    out.insert(k.into(), v.clone());
                }
            }
        }
        _ => {
            for (k, v) in b {
                if !HEAVY_FIELDS.contains(&k.as_str()) {
                    out.insert(k.clone(), v.clone());
                }
            }
            if matches!(t, "tool_call" | "server_tool_call") {
                out.insert("args".into(), json!({}));
            } else if t == "non_standard" {
                out.insert("value".into(), json!({}));
            }
        }
    }
    Value::Object(out)
}

/// `_to_content_delta`.
fn content_delta(b: &Map<String, Value>) -> Option<Value> {
    let t = b.get("type").and_then(Value::as_str).unwrap_or("");
    match t {
        "text" => truthy(b.get("text")).then(|| json!({"type": "text-delta", "text": b["text"]})),
        "reasoning" => truthy(b.get("reasoning")).then(|| json!({"type": "reasoning-delta", "reasoning": b["reasoning"]})),
        "tool_call_chunk" | "server_tool_call_chunk" => truthy(b.get("args")).then(|| json!({"type": "tool-call-delta", "args": b["args"]})),
        _ if truthy(b.get("data")) => {
            let mut d = json!({"type": "data-delta", "data": b["data"]});
            if b.get("encoding").and_then(Value::as_str) == Some("base64") {
                d["encoding"] = json!("base64");
            }
            Some(d)
        }
        _ => None,
    }
}

fn concat_str(a: Option<&Value>, b: Option<&Value>) -> Value {
    let x = a.and_then(Value::as_str).unwrap_or("");
    let y = b.and_then(Value::as_str).unwrap_or("");
    json!(format!("{x}{y}"))
}

fn merge_extras(state: &mut Map<String, Value>, delta: &Map<String, Value>, skip: &str) {
    for (k, v) in delta {
        if k == "type" || k == skip || v.is_null() {
            continue;
        }
        if k == "extras"
            && let Value::Object(e) = v
        {
            let mut cur = state.get("extras").and_then(Value::as_object).cloned().unwrap_or_default();
            for (ek, ev) in e {
                cur.insert(ek.clone(), ev.clone());
            }
            state.insert("extras".into(), Value::Object(cur));
        } else {
            state.insert(k.clone(), v.clone());
        }
    }
}

/// `_accumulate`.
fn accumulate(state: &mut Map<String, Value>, delta: &Map<String, Value>) {
    let bt = state.get("type").and_then(Value::as_str).unwrap_or("").to_string();
    let dt = delta.get("type").and_then(Value::as_str).unwrap_or("").to_string();
    if bt == "text" && dt == "text" {
        let t = concat_str(state.get("text"), delta.get("text"));
        state.insert("text".into(), t);
        merge_extras(state, delta, "text");
    } else if bt == "reasoning" && dt == "reasoning" {
        let t = concat_str(state.get("reasoning"), delta.get("reasoning"));
        state.insert("reasoning".into(), t);
        merge_extras(state, delta, "reasoning");
    } else if (bt == "tool_call_chunk" || bt == "server_tool_call_chunk") && dt == bt {
        let a = concat_str(state.get("args"), delta.get("args"));
        state.insert("args".into(), a);
        for k in ["id", "name"] {
            if let Some(v) = delta.get(k).filter(|v| !v.is_null()) {
                state.insert(k.into(), v.clone());
            }
        }
    } else if bt == dt && delta.contains_key("data") {
        let d = concat_str(state.get("data"), delta.get("data"));
        state.insert("data".into(), d);
        merge_extras(state, delta, "data");
    } else {
        *state = delta.clone();
    }
}

/// `finalize_tool_call_chunk`.
pub fn finalize_tool_call_chunk(raw_args: Option<&str>, id: Option<&Value>, name: Option<&Value>, extras: &Map<String, Value>, finalized_type: &str) -> Value {
    let raw = match raw_args {
        Some(r) if !r.is_empty() => r,
        _ => "{}",
    };
    let mut out = Map::new();
    match serde_json::from_str::<Value>(raw) {
        Err(_) => {
            out.insert("type".into(), json!("invalid_tool_call"));
            out.insert("id".into(), id.cloned().unwrap_or(Value::Null));
            out.insert("name".into(), name.cloned().unwrap_or(Value::Null));
            out.insert("args".into(), json!(raw));
            out.insert("error".into(), json!("Failed to parse tool call arguments as JSON"));
        }
        Ok(parsed) => {
            let or_empty = |v: Option<&Value>| v.filter(|x| truthy(Some(x))).cloned().unwrap_or(json!(""));
            out.insert("type".into(), json!(finalized_type));
            out.insert("id".into(), or_empty(id));
            out.insert("name".into(), or_empty(name));
            out.insert("args".into(), parsed);
        }
    }
    for (k, v) in extras {
        out.insert(k.clone(), v.clone());
    }
    Value::Object(out)
}

/// `_finalize_block`.
fn finalize_block(b: &Map<String, Value>) -> Value {
    let t = b.get("type").and_then(Value::as_str).unwrap_or("");
    if t == "tool_call_chunk" || t == "server_tool_call_chunk" {
        let client = t == "tool_call_chunk";
        let extras: Map<String, Value> = b
            .iter()
            .filter(|(k, v)| !matches!(k.as_str(), "type" | "id" | "name" | "args") && !(client && k.as_str() == "index") && !v.is_null())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        return finalize_tool_call_chunk(b.get("args").and_then(Value::as_str), b.get("id"), b.get("name"), &extras, if client { "tool_call" } else { "server_tool_call" });
    }
    Value::Object(b.clone())
}

fn message_start(m: &Value, message_id: Option<&str>) -> Value {
    let mut d = Map::new();
    d.insert("event".into(), json!("message-start"));
    d.insert("role".into(), json!("ai"));
    d.insert("id".into(), json!(""));
    let resolved = message_id.map(String::from).or_else(|| s(m, "id").map(String::from));
    if let Some(id) = resolved.filter(|x| !x.is_empty()) {
        d.insert("id".into(), json!(id));
    }
    let rm = m.get("response_metadata").cloned().unwrap_or(json!({}));
    let mut meta = Map::new();
    if let Some(p) = rm.get("model_provider") {
        meta.insert("provider".into(), p.clone());
    }
    if let Some(p) = rm.get("model_name") {
        meta.insert("model".into(), p.clone());
    }
    if !meta.is_empty() {
        d.insert("metadata".into(), Value::Object(meta));
    }
    Value::Object(d)
}

/// The finish fields a provider sets on `response_metadata`.
pub const FINISH_KEYS: [&str; 3] = ["finish_reason", "normalized_finish_reason", "finish_state"];

/// `_finish_fields` (langchain-core 1.8.4 `language_models/_finish_reason.py`): the finish fields
/// set (truthy) on `response_metadata`, with two provider-agnostic corrections of the normalized
/// value — a refusal block makes it `"refusal"`, tool calls turn `"stop"` into `"tool_call"`.
pub fn finish_fields(rm: &Map<String, Value>, has_tool_calls: bool, has_refusal: bool) -> Map<String, Value> {
    let mut fields: Map<String, Value> = FINISH_KEYS
        .iter()
        .filter_map(|k| rm.get(*k).filter(|v| truthy(Some(v))).map(|v| ((*k).to_string(), v.clone())))
        .collect();
    let Some(normalized) = fields.get("normalized_finish_reason").cloned() else {
        return fields;
    };
    if has_refusal {
        fields.insert("normalized_finish_reason".into(), json!("refusal"));
    } else if normalized == "stop" && has_tool_calls {
        fields.insert("normalized_finish_reason".into(), json!("tool_call"));
    }
    fields
}

fn message_finish(
    usage: Option<&Value>,
    rm: &Map<String, Value>,
    ak: Option<&Map<String, Value>>,
    has_tool_calls: bool,
    has_refusal: bool,
) -> Value {
    let mut d = Map::new();
    d.insert("event".into(), json!("message-finish"));
    d.extend(finish_fields(rm, has_tool_calls, has_refusal));
    if let Some(u) = usage.filter(|u| truthy(Some(u))) {
        d.insert("usage".into(), u.clone());
    }
    if !rm.is_empty() {
        d.insert("metadata".into(), Value::Object(rm.clone()));
    }
    if let Some(ak) = ak.filter(|a| !a.is_empty()) {
        d.insert("additional_kwargs".into(), Value::Object(ak.clone()));
    }
    Value::Object(d)
}

/// `_accumulate_usage`.
fn accumulate_usage(current: Option<Value>, delta: &Value) -> Value {
    let mut new = current.and_then(|c| c.as_object().cloned()).unwrap_or_default();
    for k in ["input_tokens", "output_tokens", "total_tokens"] {
        if let Some(d) = delta.get(k) {
            let sum = new.get(k).and_then(Value::as_i64).unwrap_or(0) + d.as_i64().unwrap_or(0);
            new.insert(k.into(), json!(sum));
        }
    }
    for k in ["input_token_details", "output_token_details"] {
        if let Some(Value::Object(d)) = delta.get(k)
            && !d.is_empty()
        {
            let mut cur = new.get(k).and_then(Value::as_object).cloned().unwrap_or_default();
            for (dk, dv) in d {
                cur.insert(dk.clone(), dv.clone());
            }
            new.insert(k.into(), Value::Object(cur));
        }
    }
    Value::Object(new)
}

/// LangChain `merge_dicts` (the parts message kwargs use: strings concatenate, dicts recurse,
/// lists extend, equal values stay, numbers add).
pub fn merge_dicts(left: &mut Map<String, Value>, right: &Map<String, Value>) {
    for (k, rv) in right {
        match left.get_mut(k) {
            None => {
                left.insert(k.clone(), rv.clone());
            }
            Some(lv) if lv.is_null() => *lv = rv.clone(),
            Some(_) if rv.is_null() => {}
            Some(Value::String(l)) => {
                if let Value::String(r) = rv {
                    let same = matches!(k.as_str(), "id" | "output_version" | "model_provider") && l == r;
                    if !(same || (k == "index" && l.starts_with("lc_"))) {
                        l.push_str(r);
                    }
                }
            }
            Some(Value::Object(l)) => {
                if let Value::Object(r) = rv {
                    merge_dicts(l, r);
                }
            }
            Some(Value::Array(l)) => {
                if let Value::Array(r) = rv {
                    l.extend(r.iter().cloned());
                }
            }
            Some(lv) if lv == rv => {}
            Some(Value::Number(l)) => {
                if let (Some(a), Some(b)) = (l.as_i64(), rv.as_i64()) {
                    *l = (a + b).into();
                }
            }
            Some(_) => {}
        }
    }
}

/// `chunks_to_events` as a state machine: feed each `AIMessageChunk`, then [`Self::finish`].
#[derive(Default)]
pub struct ChunkBridge {
    message_id: Option<String>,
    started: bool,
    blocks: Vec<(Key, usize, Map<String, Value>)>,
    next_wire: usize,
    usage: Option<Value>,
    response_metadata: Map<String, Value>,
    additional_kwargs: Map<String, Value>,
}

impl ChunkBridge {
    pub fn new(message_id: Option<String>) -> Self {
        ChunkBridge { message_id, ..Default::default() }
    }

    pub fn started(&self) -> bool {
        self.started
    }

    /// The events one chunk produces.
    pub fn feed(&mut self, chunk: &Value) -> Vec<Value> {
        let mut out = Vec::new();
        if !is_chunk(chunk) {
            return out;
        }
        let mut rm = obj(chunk.get("response_metadata").unwrap_or(&Value::Null));
        rm.remove(GATEWAY_KEY);
        for (k, v) in rm {
            self.response_metadata.insert(k, v);
        }
        if let Some(Value::Object(ak)) = chunk.get("additional_kwargs")
            && !ak.is_empty()
        {
            merge_dicts(&mut self.additional_kwargs, ak);
        }
        if !self.started {
            self.started = true;
            out.push(message_start(chunk, self.message_id.as_deref()));
        }
        for (key, block) in protocol_blocks(chunk) {
            let wire = match self.blocks.iter_mut().find(|(k, _, _)| *k == key) {
                Some((_, w, existing)) => {
                    accumulate(existing, &block);
                    *w
                }
                None => {
                    let w = self.next_wire;
                    self.next_wire += 1;
                    self.blocks.push((key, w, block.clone()));
                    out.push(json!({"event": "content-block-start", "index": w, "content": start_skeleton(&block)}));
                    w
                }
            };
            if let Some(d) = content_delta(&block) {
                out.push(json!({"event": "content-block-delta", "index": wire, "delta": d}));
            }
        }
        if let Some(u) = chunk.get("usage_metadata").filter(|u| truthy(Some(u))) {
            self.usage = Some(accumulate_usage(self.usage.take(), u));
        }
        out
    }

    /// The closing events (nothing if no chunk arrived).
    pub fn finish(&mut self) -> Vec<Value> {
        if !self.started {
            return Vec::new();
        }
        let mut out: Vec<Value> = self.blocks.iter().map(|(_, w, b)| json!({"event": "content-block-finish", "index": w, "content": finalize_block(b)})).collect();
        let has_type = |ts: &[&str]| self.blocks.iter().any(|(_, _, b)| b.get("type").and_then(Value::as_str).is_some_and(|t| ts.contains(&t)));
        let (tool_calls, refusal) = (has_type(&["tool_call", "tool_call_chunk"]), has_type(&["refusal"]));
        out.push(message_finish(self.usage.as_ref(), &self.response_metadata, Some(&self.additional_kwargs), tool_calls, refusal));
        out
    }
}

/// `message_to_events`: a finished message as a synthetic event lifecycle.
pub fn message_to_events(m: &Value, message_id: Option<&str>) -> Vec<Value> {
    let rm = obj(m.get("response_metadata").unwrap_or(&Value::Null));
    let mut out = vec![message_start(m, message_id)];
    for (w, (_, b)) in protocol_blocks(m).into_iter().enumerate() {
        out.push(json!({"event": "content-block-start", "index": w, "content": start_skeleton(&b)}));
        if let Some(d) = content_delta(&b) {
            out.push(json!({"event": "content-block-delta", "index": w, "delta": d}));
        }
        out.push(json!({"event": "content-block-finish", "index": w, "content": finalize_block(&b)}));
    }
    let has_tool_calls = m.get("tool_calls").is_some_and(|t| truthy(Some(t)));
    let has_refusal = content_blocks(m).iter().any(|b| b.get("type").and_then(Value::as_str) == Some("refusal"));
    out.push(message_finish(m.get("usage_metadata"), &rm, None, has_tool_calls, has_refusal));
    out
}

// ------------------------------------------------------------------------------ ChatModelStream

/// One projection: deltas as they arrive and the final value once done.
#[derive(Clone, Debug, Default)]
pub struct Projection {
    pub deltas: Vec<Value>,
    pub final_value: Option<Value>,
}

#[derive(Default)]
struct CmsState {
    namespace: Vec<String>,
    node: Option<String>,
    message_id: Option<String>,
    text_acc: String,
    reasoning_acc: String,
    text_per_block: std::collections::BTreeMap<i64, String>,
    reasoning_per_block: std::collections::BTreeMap<i64, String>,
    tool_call_chunks: std::collections::BTreeMap<i64, Map<String, Value>>,
    quiet: std::collections::HashSet<i64>,
    tool_calls_acc: Vec<Value>,
    invalid_acc: Vec<Value>,
    server_chunks: std::collections::BTreeMap<i64, Map<String, Value>>,
    blocks: std::collections::BTreeMap<i64, Value>,
    usage: Option<Value>,
    start_metadata: Option<Value>,
    finish_metadata: Option<Value>,
    additional_kwargs: Option<Value>,
    /// The event's finish fields (they carry the tool-call and refusal corrections).
    finish_reason_fields: Map<String, Value>,
    done: bool,
    error: Option<String>,
    output: Option<Value>,
    events: Vec<Value>,
    text: Projection,
    reasoning: Projection,
    tool_calls: Projection,
}

/// `ChatModelStream`: the protocol events of one chat-model call, accumulated. Clones share
/// state.
#[derive(Clone, Default)]
pub struct ChatModelStream {
    st: Arc<Mutex<CmsState>>,
    notify: Arc<Notify>,
}

fn idx_of(e: &Value) -> Option<i64> {
    e.get("index").and_then(Value::as_i64)
}

fn merge_non_null(store: &mut std::collections::BTreeMap<i64, Map<String, Value>>, idx: i64, fields: &Map<String, Value>) {
    let e = store.entry(idx).or_default();
    for (k, v) in fields {
        if !v.is_null() {
            e.insert(k.clone(), v.clone());
        }
    }
}

fn merge_chunk(store: &mut std::collections::BTreeMap<i64, Map<String, Value>>, idx: i64, b: &Map<String, Value>) {
    let e = store.entry(idx).or_default();
    if truthy(b.get("id")) && !e.contains_key("id") {
        e.insert("id".into(), b["id"].clone());
    }
    if truthy(b.get("name")) && !e.contains_key("name") {
        e.insert("name".into(), b["name"].clone());
    }
    let a = concat_str(e.get("args"), b.get("args"));
    e.insert("args".into(), a);
}

impl CmsState {
    fn push_tool_call_chunk(&mut self, idx: i64, args: &str, provider_index: Option<&Value>) {
        if self.quiet.contains(&idx) {
            return;
        }
        let chunk = self.tool_call_chunks.get(&idx).cloned().unwrap_or_default();
        let mut item = Map::new();
        item.insert("type".into(), json!("tool_call_chunk"));
        item.insert("id".into(), chunk.get("id").cloned().unwrap_or(Value::Null));
        item.insert("name".into(), chunk.get("name").cloned().unwrap_or(Value::Null));
        item.insert("args".into(), json!(args));
        if let Some(i) = chunk.get("index").or(provider_index).filter(|v| !v.is_null()) {
            item.insert("index".into(), i.clone());
        }
        self.tool_calls.deltas.push(Value::Object(item));
    }

    fn block_start(&mut self, e: &Value) {
        let Some(Value::Object(block)) = e.get("content").filter(|c| truthy(Some(c))).or_else(|| e.get("content_block")) else { return };
        let Some(idx) = idx_of(e) else { return };
        match block.get("type").and_then(Value::as_str) {
            Some("tool_call_chunk") => {
                merge_non_null(&mut self.tool_call_chunks, idx, block);
                if let Some(a) = block.get("args").and_then(Value::as_str).filter(|a| !a.is_empty()) {
                    let a = a.to_string();
                    self.push_tool_call_chunk(idx, &a, None);
                }
            }
            Some("server_tool_call_chunk") => merge_non_null(&mut self.server_chunks, idx, block),
            _ => {}
        }
    }

    fn block_delta(&mut self, e: &Value) {
        let delta = match e.get("delta") {
            Some(Value::Object(d)) => Value::Object(d.clone()),
            _ => match e.get("content_block") {
                Some(Value::Object(b)) => legacy_block_to_delta(b),
                _ => return,
            },
        };
        let idx = idx_of(e);
        match s(&delta, "type").unwrap_or("") {
            "text-delta" => {
                let t = s(&delta, "text").unwrap_or("").to_string();
                if !t.is_empty() {
                    self.text_acc.push_str(&t);
                    if let Some(i) = idx {
                        self.text_per_block.entry(i).or_default().push_str(&t);
                    }
                    self.text.deltas.push(json!(t));
                }
            }
            "reasoning-delta" => {
                let t = s(&delta, "reasoning").unwrap_or("").to_string();
                if !t.is_empty() {
                    self.reasoning_acc.push_str(&t);
                    if let Some(i) = idx {
                        self.reasoning_per_block.entry(i).or_default().push_str(&t);
                    }
                    self.reasoning.deltas.push(json!(t));
                }
            }
            "block-delta" => {
                let Some(Value::Object(fields)) = delta.get("fields") else { return };
                match fields.get("type").and_then(Value::as_str) {
                    Some("tool_call_chunk") => {
                        let i = idx.or_else(|| fields.get("index").and_then(Value::as_i64)).unwrap_or(self.tool_call_chunks.len() as i64);
                        let held = self.tool_call_chunks.get(&i).and_then(|c| c.get("args")).and_then(Value::as_str).unwrap_or("").to_string();
                        merge_non_null(&mut self.tool_call_chunks, i, fields);
                        if let Some(a) = fields.get("args").and_then(Value::as_str) {
                            if !a.starts_with(&held) {
                                self.quiet.insert(i);
                            } else if a.len() > held.len() {
                                let tail = a[held.len()..].to_string();
                                self.push_tool_call_chunk(i, &tail, None);
                            }
                        }
                    }
                    Some("server_tool_call_chunk") => {
                        let i = idx.unwrap_or(self.server_chunks.len() as i64);
                        merge_non_null(&mut self.server_chunks, i, fields);
                    }
                    _ => {}
                }
            }
            "tool-call-delta" => {
                let Some(i) = idx else { return };
                let Some(a) = delta.get("args").and_then(Value::as_str).filter(|a| !a.is_empty()) else { return };
                let a = a.to_string();
                let mut m = Map::new();
                m.insert("args".into(), json!(a));
                if self.tool_call_chunks.contains_key(&i) {
                    merge_chunk(&mut self.tool_call_chunks, i, &m);
                    self.push_tool_call_chunk(i, &a, None);
                } else if self.server_chunks.contains_key(&i) {
                    merge_chunk(&mut self.server_chunks, i, &m);
                }
            }
            "legacy-block-delta" => {
                let Some(Value::Object(fields)) = delta.get("fields") else { return };
                match fields.get("type").and_then(Value::as_str) {
                    Some("tool_call_chunk") => {
                        let i = idx.or_else(|| fields.get("index").and_then(Value::as_i64)).unwrap_or(self.tool_call_chunks.len() as i64);
                        merge_chunk(&mut self.tool_call_chunks, i, fields);
                        if let Some(a) = fields.get("args").and_then(Value::as_str).filter(|a| !a.is_empty()) {
                            let a = a.to_string();
                            self.push_tool_call_chunk(i, &a, fields.get("index"));
                        }
                    }
                    Some("server_tool_call_chunk") => {
                        let i = idx.unwrap_or(self.server_chunks.len() as i64);
                        merge_chunk(&mut self.server_chunks, i, fields);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn resolve_text(&mut self, idx: Option<i64>, full: &str, reasoning: bool) -> String {
        let (acc, per, proj) = if reasoning {
            (&mut self.reasoning_acc, &mut self.reasoning_per_block, &mut self.reasoning)
        } else {
            (&mut self.text_acc, &mut self.text_per_block, &mut self.text)
        };
        let Some(i) = idx else {
            if !full.is_empty() && full != acc.as_str() {
                *acc = full.to_string();
            }
            return acc.clone();
        };
        let existing = per.get(&i).cloned().unwrap_or_default();
        if !full.is_empty() && full != existing {
            if existing.is_empty() {
                acc.push_str(full);
                proj.deltas.push(json!(full));
            } else if let Some(tail) = full.strip_prefix(existing.as_str()) {
                acc.push_str(tail);
                proj.deltas.push(json!(tail));
            }
            per.insert(i, full.to_string());
        }
        per.get(&i).cloned().unwrap_or_default()
    }

    fn block_finish(&mut self, e: &Value) {
        let Some(Value::Object(block)) = e.get("content").filter(|c| truthy(Some(c))).or_else(|| e.get("content_block")).cloned() else { return };
        let bt = block.get("type").and_then(Value::as_str).unwrap_or("").to_string();
        let idx = idx_of(e);
        let finalized: Option<Map<String, Value>> = match bt.as_str() {
            "text" => {
                let full = block.get("text").and_then(Value::as_str).unwrap_or("").to_string();
                let t = self.resolve_text(idx, &full, false);
                let mut f = block.clone();
                f.insert("type".into(), json!("text"));
                f.insert("text".into(), json!(t));
                Some(f)
            }
            "reasoning" => {
                let full = block.get("reasoning").and_then(Value::as_str).unwrap_or("").to_string();
                let r = self.resolve_text(idx, &full, true);
                let mut f = block.clone();
                f.insert("type".into(), json!("reasoning"));
                if !r.is_empty() {
                    f.insert("reasoning".into(), json!(r));
                }
                Some(f)
            }
            "tool_call" => {
                let mut tc: Map<String, Value> = block.iter().filter(|(k, _)| *k != "index").map(|(k, v)| (k.clone(), v.clone())).collect();
                tc.insert("type".into(), json!("tool_call"));
                tc.insert("id".into(), block.get("id").cloned().unwrap_or(json!("")));
                tc.insert("name".into(), block.get("name").cloned().unwrap_or(json!("")));
                tc.insert("args".into(), block.get("args").cloned().unwrap_or(json!({})));
                self.tool_calls_acc.push(Value::Object(tc.clone()));
                if let Some(i) = idx {
                    self.tool_call_chunks.remove(&i);
                }
                Some(tc)
            }
            "invalid_tool_call" => {
                let itc: Map<String, Value> = block.iter().filter(|(k, _)| *k != "index").map(|(k, v)| (k.clone(), v.clone())).collect();
                self.invalid_acc.push(Value::Object(itc.clone()));
                if let Some(i) = idx {
                    self.tool_call_chunks.remove(&i);
                    self.server_chunks.remove(&i);
                }
                Some(itc)
            }
            "server_tool_call" | "server_tool_result" | "image" | "audio" | "video" | "file" | "non_standard" => {
                if bt == "server_tool_call"
                    && let Some(i) = idx
                {
                    self.server_chunks.remove(&i);
                }
                Some(block.clone())
            }
            _ => None,
        };
        if let (Some(mut f), Some(i)) = (finalized, idx) {
            if !matches!(bt.as_str(), "tool_call" | "invalid_tool_call") && !f.contains_key("index") {
                f.insert("index".into(), json!(i));
            }
            self.blocks.insert(i, Value::Object(f));
        }
    }

    fn sweep(&mut self, server: bool) {
        let store = std::mem::take(if server { &mut self.server_chunks } else { &mut self.tool_call_chunks });
        for (idx, chunk) in store {
            let extras: Map<String, Value> = chunk.iter().filter(|(k, v)| !matches!(k.as_str(), "type" | "id" | "name" | "args") && !v.is_null()).map(|(k, v)| (k.clone(), v.clone())).collect();
            let fin = finalize_tool_call_chunk(chunk.get("args").and_then(Value::as_str), chunk.get("id"), chunk.get("name"), &extras, if server { "server_tool_call" } else { "tool_call" });
            if s(&fin, "type") == Some("invalid_tool_call") {
                self.invalid_acc.push(fin.clone());
            } else if !server {
                self.tool_calls_acc.push(fin.clone());
            }
            self.blocks.insert(idx, fin);
        }
    }

    fn finish(&mut self, e: &Value) {
        self.done = true;
        self.usage = e.get("usage").cloned();
        self.finish_metadata = e.get("metadata").cloned();
        self.additional_kwargs = e.get("additional_kwargs").cloned();
        self.finish_reason_fields = FINISH_KEYS
            .iter()
            .filter_map(|k| e.get(*k).filter(|v| !v.is_null()).map(|v| ((*k).to_string(), v.clone())))
            .collect();
        self.sweep(false);
        self.sweep(true);
        let text_final = if self.text_per_block.is_empty() { self.text_acc.clone() } else { self.text_per_block.values().cloned().collect() };
        let reasoning_final = if self.reasoning_per_block.is_empty() { self.reasoning_acc.clone() } else { self.reasoning_per_block.values().cloned().collect() };
        self.text.final_value = Some(json!(text_final));
        self.reasoning.final_value = Some(json!(reasoning_final));
        self.tool_calls.final_value = Some(Value::Array(self.tool_calls_acc.clone()));
        self.output = Some(self.assemble());
    }

    /// `_assemble_message`.
    fn assemble(&self) -> Value {
        let content = if self.blocks.is_empty() { json!(self.text_acc) } else { Value::Array(self.blocks.values().cloned().collect()) };
        let mut rm = Map::new();
        if let Some(sm) = &self.start_metadata {
            if let Some(p) = sm.get("provider") {
                rm.insert("model_provider".into(), p.clone());
            }
            if let Some(m) = sm.get("model") {
                rm.insert("model_name".into(), m.clone());
            }
        }
        if let Some(Value::Object(fm)) = &self.finish_metadata {
            for (k, v) in fm {
                rm.insert(k.clone(), v.clone());
            }
        }
        for (k, v) in &self.finish_reason_fields {
            rm.insert(k.clone(), v.clone());
        }
        rm.insert("output_version".into(), json!("v1"));
        let tool_calls: Vec<Value> = self
            .tool_calls_acc
            .iter()
            .map(|tc| json!({"name": tc.get("name").cloned().unwrap_or(json!("")), "args": tc.get("args").cloned().unwrap_or(json!({})), "id": tc.get("id").cloned().unwrap_or(json!("")), "type": "tool_call"}))
            .collect();
        let nonempty = |v: Option<&Value>| v.filter(|x| truthy(Some(x))).cloned().unwrap_or(Value::Null);
        let invalid: Vec<Value> = self
            .invalid_acc
            .iter()
            .map(|t| json!({"type": "invalid_tool_call", "id": nonempty(t.get("id")), "name": nonempty(t.get("name")), "args": nonempty(t.get("args")), "error": t.get("error").cloned().unwrap_or(Value::Null)}))
            .collect();
        let ak = self.additional_kwargs.as_ref().filter(|a| truthy(Some(a))).cloned().unwrap_or(json!({}));
        json!({
            "content": content,
            "additional_kwargs": ak,
            "response_metadata": rm,
            "type": "ai",
            "name": null,
            "id": self.message_id,
            "tool_calls": tool_calls,
            "invalid_tool_calls": invalid,
            "usage_metadata": self.usage,
        })
    }
}

fn legacy_block_to_delta(b: &Map<String, Value>) -> Value {
    match b.get("type").and_then(Value::as_str) {
        Some("text") => json!({"type": "text-delta", "text": b.get("text").cloned().unwrap_or(json!(""))}),
        Some("reasoning") => json!({"type": "reasoning-delta", "reasoning": b.get("reasoning").cloned().unwrap_or(json!(""))}),
        _ if b.contains_key("data") => {
            let mut d = json!({"type": "data-delta", "data": b.get("data").cloned().unwrap_or(json!(""))});
            if b.get("encoding").and_then(Value::as_str) == Some("base64") {
                d["encoding"] = json!("base64");
            }
            d
        }
        _ => json!({"type": "legacy-block-delta", "fields": b}),
    }
}

impl ChatModelStream {
    pub fn new(namespace: Vec<String>, node: Option<String>, message_id: Option<String>) -> Self {
        let st = CmsState { namespace, node, message_id, ..Default::default() };
        ChatModelStream { st: Arc::new(Mutex::new(st)), notify: Arc::default() }
    }

    /// Feed one protocol event (`dispatch`).
    pub fn dispatch(&self, e: &Value) {
        {
            let mut st = self.st.lock().unwrap();
            st.events.push(e.clone());
            match s(e, "event") {
                Some("message-start") => {
                    st.start_metadata = e.get("metadata").cloned();
                    if let Some(id) = s(e, "id").filter(|x| !x.is_empty()) {
                        st.message_id = Some(id.to_string());
                    }
                }
                Some("content-block-start") => st.block_start(e),
                Some("content-block-delta") => st.block_delta(e),
                Some("content-block-finish") => st.block_finish(e),
                Some("message-finish") => st.finish(e),
                Some("error") => {
                    st.done = true;
                    st.error = Some(s(e, "message").unwrap_or("Unknown error").to_string());
                }
                _ => {}
            }
        }
        self.notify.notify_waiters();
    }

    /// The run failed while this stream was open.
    pub fn fail(&self, err: &str) {
        {
            let mut st = self.st.lock().unwrap();
            st.done = true;
            st.error = Some(err.to_string());
        }
        self.notify.notify_waiters();
    }

    /// The run ended before this call's `message-finish`: done, without a message.
    pub(crate) fn end_unfinished(&self) {
        self.st.lock().unwrap().done = true;
        self.notify.notify_waiters();
    }

    pub fn namespace(&self) -> Vec<String> {
        self.st.lock().unwrap().namespace.clone()
    }
    pub fn node(&self) -> Option<String> {
        self.st.lock().unwrap().node.clone()
    }
    pub fn message_id(&self) -> Option<String> {
        self.st.lock().unwrap().message_id.clone()
    }
    pub fn done(&self) -> bool {
        self.st.lock().unwrap().done
    }
    pub fn error(&self) -> Option<String> {
        self.st.lock().unwrap().error.clone()
    }
    /// Every event so far (`for event in stream`).
    pub fn events(&self) -> Vec<Value> {
        self.st.lock().unwrap().events.clone()
    }
    /// The assembled `AIMessage` once finished (`output_message`).
    pub fn output_message(&self) -> Option<Value> {
        self.st.lock().unwrap().output.clone()
    }
    /// `.text`: deltas and final text.
    pub fn text(&self) -> Projection {
        self.st.lock().unwrap().text.clone()
    }
    /// `.reasoning`.
    pub fn reasoning(&self) -> Projection {
        self.st.lock().unwrap().reasoning.clone()
    }
    /// `.tool_calls`: `tool_call_chunk` deltas and the finalized calls.
    pub fn tool_calls(&self) -> Projection {
        self.st.lock().unwrap().tool_calls.clone()
    }
    /// `.usage`.
    pub fn usage(&self) -> Option<Value> {
        self.st.lock().unwrap().usage.clone()
    }

    /// `.output`: wait for the end; the assembled message, or the stream's error.
    pub async fn output(&self) -> Result<Value, String> {
        loop {
            let n = self.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            {
                let st = self.st.lock().unwrap();
                if let Some(e) = &st.error {
                    return Err(e.clone());
                }
                if let Some(o) = &st.output {
                    return Ok(o.clone());
                }
                if st.done {
                    return Err("stream finished without a message".into());
                }
            }
            n.await;
        }
    }
}

impl std::fmt::Debug for ChatModelStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.st.lock().unwrap();
        f.debug_struct("ChatModelStream").field("node", &st.node).field("message_id", &st.message_id).field("done", &st.done).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_text_and_tool_calls() {
        let mut b = ChunkBridge::new(Some("lc_run--x".into()));
        let mut ev = b.feed(&json!({"type": "AIMessageChunk", "content": "hi", "id": "0"}));
        ev.extend(b.feed(&json!({"type": "AIMessageChunk", "content": "-yo", "id": "0"})));
        ev.extend(b.feed(&json!({"type": "AIMessageChunk", "content": "", "id": "0",
            "tool_call_chunks": [{"name": "add", "args": "{\"a\": 1}", "id": "c1", "index": 0, "type": "tool_call_chunk"}]})));
        ev.extend(b.finish());
        let s = ChatModelStream::new(Vec::new(), Some("n".into()), Some("lc_run--x".into()));
        for e in &ev {
            s.dispatch(e);
        }
        let out = s.output_message().unwrap();
        assert_eq!(out["id"], "lc_run--x");
        assert_eq!(out["content"][0], json!({"type": "text", "text": "hi-yo", "index": 0}));
        assert_eq!(out["tool_calls"][0]["args"], json!({"a": 1}));
        assert_eq!(s.text().final_value, Some(json!("hi-yo")));
    }
}
