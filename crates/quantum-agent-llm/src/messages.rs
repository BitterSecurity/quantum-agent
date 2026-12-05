//! Message dicts in LangChain's shape (`{"type", "content", "id", …}`), as the engine and the
//! checkpoint serializer store them: constructors, accessors and tool-call extraction.

use serde_json::{Map, Value, json};

/// A tool call requested by an AI message (`langchain_core.messages.ToolCall`).
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub args: Value,
    pub id: Option<String>,
}

impl ToolCall {
    pub fn new(name: &str, args: Value, id: &str) -> Self {
        ToolCall { name: name.into(), args, id: Some(id.into()) }
    }

    /// `{"name", "args", "id", "type": "tool_call"}`.
    pub fn to_json(&self) -> Value {
        json!({"name": self.name, "args": self.args, "id": self.id, "type": "tool_call"})
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        Some(ToolCall {
            name: v.get("name")?.as_str()?.to_string(),
            args: v.get("args").cloned().unwrap_or_else(|| json!({})),
            id: v.get("id").and_then(Value::as_str).map(String::from),
        })
    }

    /// The id, or `""` (upstream `call["id"]` is `None` there).
    pub fn id_str(&self) -> &str {
        self.id.as_deref().unwrap_or("")
    }
}

/// A message object: the `BaseMessage` fields every message has (`additional_kwargs`,
/// `response_metadata`), so `messages` streaming treats it as a message, not a plain dict
/// ([`quantum_agent::graph::message::is_message_object`]).
fn msg(typ: &str, content: Value, id: Option<&str>) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("type".into(), json!(typ));
    m.insert("content".into(), content);
    m.insert("additional_kwargs".into(), json!({}));
    m.insert("response_metadata".into(), json!({}));
    if let Some(id) = id {
        m.insert("id".into(), json!(id));
    }
    m
}

/// `RemoveMessage(id=…)`.
pub fn remove(id: &str) -> Value {
    Value::Object(msg("remove", json!(""), Some(id)))
}

/// `HumanMessage(content, id=…)`.
pub fn human(content: &str, id: Option<&str>) -> Value {
    Value::Object(msg("human", json!(content), id))
}

/// `SystemMessage(content)` (no id, as upstream builds the prompt).
pub fn system(content: &str) -> Value {
    Value::Object(msg("system", json!(content), None))
}

/// `AIMessage(content, id=…, tool_calls=[…])`.
pub fn ai(content: impl Into<Value>, id: Option<&str>, tool_calls: &[ToolCall]) -> Value {
    let mut m = msg("ai", content.into(), id);
    if !tool_calls.is_empty() {
        m.insert("tool_calls".into(), Value::Array(tool_calls.iter().map(ToolCall::to_json).collect()));
    }
    Value::Object(m)
}

/// `ToolMessage(content, name=…, tool_call_id=…)` (id given later by `add_messages`).
pub fn tool(content: impl Into<Value>, tool_call_id: &str, name: Option<&str>) -> Value {
    let mut m = msg("tool", content.into(), None);
    m.insert("tool_call_id".into(), json!(tool_call_id));
    if let Some(n) = name {
        m.insert("name".into(), json!(n));
    }
    m.insert("status".into(), json!("success"));
    Value::Object(m)
}

/// The message type, with OpenAI roles mapped (`user` → `human`, `assistant` → `ai`).
pub fn msg_type(m: &Value) -> &str {
    match m.get("type").or_else(|| m.get("role")).and_then(Value::as_str).unwrap_or("") {
        "user" => "human",
        "assistant" => "ai",
        "AIMessageChunk" => "ai",
        t => t,
    }
}

pub fn is_ai(m: &Value) -> bool {
    msg_type(m) == "ai"
}

pub fn is_tool(m: &Value) -> bool {
    msg_type(m) == "tool"
}

/// `message.tool_calls` (empty unless an AI message requests tools).
pub fn tool_calls(m: &Value) -> Vec<ToolCall> {
    if !is_ai(m) {
        return Vec::new();
    }
    m.get("tool_calls").and_then(Value::as_array).into_iter().flatten().filter_map(ToolCall::from_json).collect()
}

/// The last AI message of a list.
pub fn last_ai(messages: &[Value]) -> Option<&Value> {
    messages.iter().rev().find(|m| is_ai(m))
}

/// `message.content` as text (string content, or the text parts of a content list).
pub fn content_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.as_str().map(String::from).or_else(|| p.get("text").and_then(Value::as_str).map(String::from)))
            .collect(),
        _ => String::new(),
    }
}

/// `message.id`.
pub fn msg_id(m: &Value) -> Option<&str> {
    m.get("id").and_then(Value::as_str)
}

/// A message list from a state value (a list, or one message).
pub fn as_list(v: &Value) -> Vec<Value> {
    match v {
        Value::Array(a) => a.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    }
}
