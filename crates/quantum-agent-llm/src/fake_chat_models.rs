//! `langchain_core.language_models.fake_chat_models`: chat models that answer from a script, for
//! tests and examples.

use std::sync::Mutex;

use serde_json::{Value, json};

use crate::chat_model::{ChatModel, ModelRequest};
use crate::messages::{self, ToolCall};
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::{Fail, fail};

/// `GenericFakeChatModel(messages=iter([...]))`: each call answers with the next item. A string
/// is an AI message with that content; an object is an AI message dict (e.g. from
/// [`messages::ai`], tool calls included). A message without an id gets `lc_run--<run id>`,
/// as LangChain names a generated message. When the items run out, a call fails with
/// `RuntimeError: generator raised StopIteration`, as upstream's does inside a graph (called
/// directly, upstream's raises the bare `StopIteration`).
///
/// Streamed (`stream_mode="messages"`), the content goes out as upstream splits it,
/// `re.split(r"(\s)", content)`: every whitespace character is its own chunk and empty strings
/// are kept. Unlike upstream, whose `_stream` drops tool calls, a reply with tool calls ends
/// with one more chunk carrying `tool_calls` and `tool_call_chunks`, so a streamed agent still
/// sees them. Each `additional_kwargs` entry follows as its own chunk, as upstream sends them,
/// so a message assembled from the chunks keeps them. Content chunks end with
/// `chunk_position: "last"` when nothing follows them. A streamed reply with nothing to stream
/// (no content, tool calls or `additional_kwargs`) fails with
/// `ValueError: No generations found in stream.`, as upstream's does.
///
/// Upstream's model has no `bind_tools`; this one accepts any tools (and ignores them), so it can
/// script a graph that binds tools.
///
/// ```
/// use std::sync::Arc;
///
/// use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
/// use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
/// use quantum_agent_llm::messages::{self, ToolCall};
/// use serde_json::json;
///
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let model = GenericFakeChatModel::new([
///     messages::ai("", None, &[ToolCall::new("search", json!({"q": "rust"}), "call_1")]),
///     json!("Rust is a language."),
/// ]);
/// let first = model.invoke(ModelRequest::new(vec![], vec![])).await.unwrap();
/// assert_eq!(messages::tool_calls(&first)[0].name, "search");
/// let second = model.invoke(ModelRequest::new(vec![], vec![])).await.unwrap();
/// assert_eq!(second["content"], "Rust is a language.");
/// assert!(model.invoke(ModelRequest::new(vec![], vec![])).await.is_err());
/// # });
/// ```
pub struct GenericFakeChatModel {
    messages: Mutex<Box<dyn Iterator<Item = Value> + Send>>,
}

impl GenericFakeChatModel {
    pub fn new<I>(messages: I) -> Self
    where
        I: IntoIterator<Item = Value>,
        I::IntoIter: Send + 'static,
    {
        GenericFakeChatModel {
            messages: Mutex::new(Box::new(messages.into_iter())),
        }
    }

    fn reply(&self, req: &ModelRequest) -> Result<Value, Fail> {
        let next = self.messages.lock().unwrap().next();
        let mut message = match next {
            None => return Err(fail("RuntimeError", "generator raised StopIteration")),
            Some(Value::String(text)) => messages::ai(text, None, &[]),
            Some(m @ Value::Object(_)) => m,
            Some(other) => {
                return Err(fail(
                    "ValueError",
                    format!("Expected an AI message or a string, got {other}"),
                ));
            }
        };
        if message.get("id").is_none_or(Value::is_null) {
            message["id"] = json!(format!("lc_run--{}", req.run_id()));
        }
        if req.streaming() {
            let chunks = chunks(&message)?;
            if chunks.is_empty() {
                return Err(fail("ValueError", "No generations found in stream."));
            }
            for chunk in chunks {
                req.emit_chunk(chunk);
            }
        }
        req.emit_final(&mut message);
        Ok(message)
    }
}

impl ChatModel for GenericFakeChatModel {
    fn invoke(&self, req: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let reply = self.reply(&req);
        Box::pin(async move { reply })
    }
}

fn chunks(message: &Value) -> Result<Vec<Value>, Fail> {
    let id = &message["id"];
    let mut out: Vec<Value> = match &message["content"] {
        Value::String(text) if !text.is_empty() => split_on_whitespace(text)
            .into_iter()
            .map(|token| json!({"type": "AIMessageChunk", "content": token, "id": id}))
            .collect(),
        Value::Null | Value::String(_) => Vec::new(),
        Value::Array(blocks) if blocks.is_empty() => Vec::new(),
        _ => return Err(fail("ValueError", "Expected content to be a string.")),
    };
    let calls = messages::tool_calls(message);
    if !calls.is_empty() {
        let call_chunks: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let args = quantum_agent::pycompat::py_json_dumps(&c.args);
                json!({"name": c.name, "args": args, "id": c.id, "index": i, "type": "tool_call_chunk"})
            })
            .collect();
        let tool_calls: Vec<Value> = calls.iter().map(ToolCall::to_json).collect();
        out.push(json!({"type": "AIMessageChunk", "content": "", "id": id,
            "tool_calls": tool_calls, "tool_call_chunks": call_chunks}));
    }
    let kwargs = message["additional_kwargs"]
        .as_object()
        .filter(|m| !m.is_empty());
    match kwargs {
        Some(kwargs) => out.extend(kwargs.iter().map(|(k, v)| {
            json!({"type": "AIMessageChunk", "content": "", "id": id, "additional_kwargs": {k: v}})
        })),
        None => {
            if let Some(last) = out.last_mut() {
                last["chunk_position"] = json!("last");
            }
        }
    }
    Ok(out)
}

/// `re.split(r"(\s)", text)`: the pieces between whitespace characters, each whitespace
/// character kept as its own piece (Python's `\s` is `str.isspace`, which adds `\x1c`-`\x1f`
/// to Unicode `White_Space`).
fn split_on_whitespace(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) {
            let end = i + c.len_utf8();
            out.push(&text[start..i]);
            out.push(&text[i..end]);
            start = end;
        }
    }
    out.push(&text[start..]);
    out
}
