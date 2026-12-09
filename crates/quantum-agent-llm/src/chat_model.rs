//! The chat model interface the agent calls, and a scripted model for tests (upstream's
//! `FakeToolCallingModel`, `libs/prebuilt/tests/model.py`).
//!
//! A provider implements [`ChatModel::invoke`]: messages (LangChain dicts) plus the bound tools
//! in, one AI message out. A streaming provider sends chunks through
//! [`ModelRequest::emit_chunk`] while it runs; they reach `stream_mode="messages"` (v1:
//! `AIMessageChunk`s; under `stream_events` v3: protocol events, and the call's message is the
//! one assembled from them, as `BaseChatModel` does with a v2 handler attached).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{Map, Value, json};

use super::messages::{self, ToolCall};
use quantum_agent::__private::ModelStreaming;
use quantum_agent::chat_stream::{ChatModelStream, ChunkBridge};
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::constants::TAG_NOSTREAM;
use quantum_agent::errors::{Fail, fail};
use quantum_agent::runtime::NodeCtx;
use quantum_agent::stream::filter_to_user_tags;

/// A tool as the model sees it (`bind_tools`): name, description, JSON-schema parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// The v3 protocol-event state of one streamed call (`chunks_to_events` + the call's
/// `ChatModelStream` accumulator).
struct V2Call {
    bridge: ChunkBridge,
    accum: ChatModelStream,
}

/// One model call.
#[derive(Clone)]
pub struct ModelRequest {
    pub messages: Vec<Value>,
    /// Tools bound to the model (empty: plain chat).
    pub tools: Vec<ToolSpec>,
    /// Provider built-in tools (dicts), bound after `tools` (`bind_tools(tools + builtin)`).
    pub builtin_tools: Vec<Value>,
    /// Per-call keyword arguments (`model.bind_tools(tools, **kwargs)` / `model.bind(**kwargs)`
    /// for this call): `tool_choice`, `response_format`, `strict`, `parallel_tool_calls`, and
    /// request parameters. A model that does not support them ignores them.
    pub bind_kwargs: Map<String, Value>,
    streaming: ModelStreaming,
    sink: Option<NodeCtx>,
    /// The conversation this call belongs to (the graph's `thread_id`): a gateway groups
    /// requests and keys its prompt cache by it.
    session: Option<String>,
    /// The call's tags: the node's, then the model's (`CallbackManager.add_tags`).
    tags: Vec<String>,
    node_tags: Vec<String>,
    model_tags: Vec<String>,
    metadata: Arc<Mutex<Value>>,
    streamed: Arc<AtomicBool>,
    /// `emit_final` ran (it runs once per call: the model and its caller may both call it).
    finalized: Arc<AtomicBool>,
    /// The last emitted chunk: (`chunk_position == "last"`, content is a list).
    last_chunk: Arc<Mutex<(bool, bool)>>,
    run_id: Arc<OnceLock<String>>,
    v2: Arc<Mutex<Option<V2Call>>>,
}

impl ModelRequest {
    pub fn new(messages: Vec<Value>, tools: Vec<ToolSpec>) -> Self {
        ModelRequest {
            messages,
            tools,
            builtin_tools: Vec::new(),
            bind_kwargs: Map::new(),
            streaming: ModelStreaming::Off,
            sink: None,
            session: None,
            tags: Vec::new(),
            node_tags: Vec::new(),
            model_tags: Vec::new(),
            metadata: Arc::new(Mutex::new(Value::Null)),
            streamed: Arc::default(),
            finalized: Arc::default(),
            last_chunk: Arc::default(),
            run_id: Arc::default(),
            v2: Arc::default(),
        }
    }

    /// This call's stream (chunks, final message, run id, tags, metadata) without its messages or
    /// tools: what a caller keeps to emit or close the call while the request itself is in use.
    pub fn stream_handle(&self) -> ModelRequest {
        ModelRequest {
            messages: Vec::new(),
            tools: Vec::new(),
            builtin_tools: Vec::new(),
            bind_kwargs: Map::new(),
            streaming: self.streaming,
            sink: self.sink.clone(),
            session: self.session.clone(),
            tags: self.tags.clone(),
            node_tags: self.node_tags.clone(),
            model_tags: self.model_tags.clone(),
            metadata: self.metadata.clone(),
            streamed: self.streamed.clone(),
            finalized: self.finalized.clone(),
            last_chunk: self.last_chunk.clone(),
            run_id: self.run_id.clone(),
            v2: self.v2.clone(),
        }
    }

    /// Provider built-in tools bound with this call.
    pub fn with_builtin_tools(mut self, tools: Vec<Value>) -> Self {
        self.builtin_tools = tools;
        self
    }

    pub fn builtin_tools(&self) -> &[Value] {
        &self.builtin_tools
    }

    /// Per-call keyword arguments bound with the tools (see [`Self::bind_kwargs`]).
    pub fn with_bind_kwargs(mut self, kw: Map<String, Value>) -> Self {
        self.bind_kwargs = kw;
        self
    }

    /// `add_tags`: a tag already present moves to the end.
    fn add_tags(into: &mut Vec<String>, tags: &[String]) {
        into.retain(|t| !tags.contains(t));
        into.extend(tags.iter().cloned());
    }

    fn combine_tags(&mut self) {
        let mut all = Vec::new();
        Self::add_tags(&mut all, &self.node_tags);
        Self::add_tags(&mut all, &self.model_tags);
        self.tags = all;
    }

    /// Stream as this task's handlers decide. When the run streams `messages` from this task,
    /// route streamed chunks there and inherit the node's tags.
    pub fn with_stream(mut self, ctx: &NodeCtx) -> Self {
        self.streaming = ctx.model_streaming();
        let thread = &ctx.info().thread_id;
        if self.session.is_none() && !thread.is_empty() {
            self.session = Some(thread.clone());
        }
        if ctx.messages_enabled() {
            *self.metadata.lock().unwrap() = model_metadata(ctx);
            self.node_tags = ctx.tags().to_vec();
            self.combine_tags();
            self.sink = Some(ctx.clone());
        }
        self
    }

    /// The conversation this call belongs to ([`ModelRequest::session`]).
    pub fn with_session(mut self, session: impl Into<String>) -> Self {
        self.session = Some(session.into()).filter(|s| !s.is_empty());
        self
    }

    /// The conversation this call belongs to: set with [`ModelRequest::with_session`], else the
    /// thread of the graph run that [`ModelRequest::with_stream`] saw.
    pub fn session(&self) -> Option<&str> {
        self.session.as_deref()
    }

    /// The model's own tags (`model.with_config(tags=[…])`).
    pub fn with_tags(mut self, tags: &[String]) -> Self {
        self.model_tags = tags.to_vec();
        self.combine_tags();
        self
    }

    /// The call's tags.
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    /// A streaming handler is attached (`_should_stream`): a streaming provider should emit
    /// chunks, even with `TAG_NOSTREAM` or when the items reach no stream (a subgraph whose
    /// events are not forwarded), as LangChain streams then too.
    pub fn streaming(&self) -> bool {
        self.streaming != ModelStreaming::Off
    }

    /// `TAG_NOSTREAM`: `on_chat_model_start` registers no metadata, so nothing is emitted.
    fn nostream(&self) -> bool {
        self.tags.iter().any(|t| t == TAG_NOSTREAM)
    }

    /// This call's run id (a uuid, shared by clones): LangChain names generated messages and
    /// chunks without a provider id `lc_run--<run id>`.
    pub fn run_id(&self) -> &str {
        self.run_id.get_or_init(|| uuid::Uuid::now_v7().to_string())
    }

    /// Add a model's tracing params (`ls_provider`, `ls_model_name`, … — `_get_ls_params`) to the
    /// metadata of this call's streamed items (shared by clones).
    pub fn extend_metadata(&mut self, extra: &serde_json::Map<String, Value>) {
        if let Some(o) = self.metadata.lock().unwrap().as_object_mut() {
            for (k, v) in extra {
                o.insert(k.clone(), v.clone());
            }
        }
    }

    /// The chat-model run metadata (`on_chat_model_start`): `tags` when there are user tags.
    fn meta(&self) -> Value {
        let mut m = self.metadata.lock().unwrap().clone();
        if let Some(tags) = filter_to_user_tags(&self.tags)
            && let Some(o) = m.as_object_mut()
        {
            o.insert("tags".into(), json!(tags));
        }
        m
    }

    /// Stream one chunk (`on_llm_new_token`; under v3, `chunks_to_events` + `on_stream_event`):
    /// an `AIMessageChunk` dict.
    pub fn emit_chunk(&self, mut chunk: Value) {
        if self.streaming == ModelStreaming::Events {
            let mut g = self.v2.lock().unwrap();
            let call = g.get_or_insert_with(|| {
                let id = format!("lc_run--{}", self.run_id());
                V2Call { bridge: ChunkBridge::new(Some(id.clone())), accum: ChatModelStream::new(Vec::new(), None, Some(id)) }
            });
            let events = call.bridge.feed(&chunk);
            for e in &events {
                call.accum.dispatch(e);
            }
            drop(g);
            if let Some(ctx) = &self.sink
                && !self.nostream()
            {
                let meta = self.v2_meta();
                for e in events {
                    ctx.emit_protocol_event(e, meta.clone());
                }
            }
            return;
        }
        let Some(ctx) = &self.sink else { return };
        self.streamed.store(true, Ordering::SeqCst);
        *self.last_chunk.lock().unwrap() = (chunk.get("chunk_position").and_then(Value::as_str) == Some("last"), chunk.get("content").is_some_and(Value::is_array));
        if self.nostream() {
            return;
        }
        // `if chunk.message.id is None: chunk.message.id = run_id`
        if chunk.get("id").is_none_or(Value::is_null)
            && let Some(o) = chunk.as_object_mut()
        {
            o.insert("id".into(), json!(format!("lc_run--{}", self.run_id())));
        }
        ctx.emit_message_owned(chunk, self.meta(), false);
    }

    fn v2_meta(&self) -> Value {
        let mut m = self.meta();
        if let Some(o) = m.as_object_mut() {
            o.insert("run_id".into(), json!(self.run_id()));
        }
        m
    }

    /// The end of the call (`on_llm_end`). v1: after streamed chunks, the closing empty chunk
    /// (`chunk_position="last"`, id `lc_run--<run id>`, as LangChain's stream adds one), then the
    /// final message unless its chunks already carried its id. v3: the protocol events close
    /// and `message` becomes the message assembled from them (`ChatModelStream.output_message`);
    /// a call that did not stream emits its message whole.
    ///
    /// A [`ChatModel::invoke`] implementation calls this before returning (as LangChain's
    /// `BaseChatModel` fires `on_llm_end` itself), so a node that calls the model directly gets a
    /// finished stream and its returned message is not streamed twice. It runs once per call.
    pub fn emit_final(&self, message: &mut Value) {
        if self.finalized.swap(true, Ordering::SeqCst) {
            return;
        }
        let sink = self.sink.as_ref().filter(|_| !self.nostream());
        if self.streaming == ModelStreaming::Events {
            let call = self.v2.lock().unwrap().take();
            if let Some(mut call) = call {
                let events = call.bridge.finish();
                for e in &events {
                    call.accum.dispatch(e);
                }
                if let Some(ctx) = sink {
                    let meta = self.v2_meta();
                    for e in events {
                        ctx.emit_protocol_event(e, meta.clone());
                    }
                }
                if let Some(out) = call.accum.output_message() {
                    *message = out;
                }
                if let Some(ctx) = sink
                    && let Some(id) = message.get("id").and_then(Value::as_str)
                {
                    ctx.messages_mark_seen(id);
                }
                return;
            }
            if let Some(ctx) = sink {
                ctx.emit_message_with(message, self.meta(), true);
            }
            return;
        }
        let Some(ctx) = sink else { return };
        let meta = self.meta();
        let (ended, list_content) = *self.last_chunk.lock().unwrap();
        // `if yielded and not chunk.message.chunk_position`: close with an empty chunk
        if self.streamed.load(Ordering::SeqCst) && !ended {
            let id = format!("lc_run--{}", self.run_id());
            let last = json!({
                "content": if list_content { json!([]) } else { json!("") }, "additional_kwargs": {}, "response_metadata": {}, "type": "AIMessageChunk", "name": null,
                "id": id, "tool_calls": [], "invalid_tool_calls": [], "usage_metadata": null, "tool_call_chunks": [],
                "chunk_position": "last"
            });
            ctx.emit_message_owned(last, meta.clone(), false);
        }
        ctx.emit_message_with(message, meta, true);
    }
}

/// Chat-model run metadata: the task's, plus `checkpoint_ns` and LangSmith tags.
fn model_metadata(ctx: &NodeCtx) -> Value {
    let mut m = ctx.message_metadata();
    if let Some(o) = m.as_object_mut() {
        o.insert("checkpoint_ns".into(), json!(ctx.info().checkpoint_ns));
        o.insert("ls_integration".into(), json!("langchain_chat_model"));
    }
    m
}

/// What the harness reads off a model besides calling it (`model_name`, `_get_ls_params()`,
/// `profile`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelMeta {
    /// The model name a request carries.
    pub name: Option<String>,
    /// The vendor LangChain tags the model's replies with (`ls_provider`, `model_provider`):
    /// `openai`, `anthropic`, `google_genai`. Behind a gateway it is the vendor behind the alias.
    pub provider: Option<String>,
    /// `model.profile` (`max_input_tokens`, `structured_output`, ...).
    pub profile: Option<Map<String, Value>>,
    /// The model speaks an OpenAI-compatible wire (a `BaseChatOpenAI`).
    pub openai_compatible: bool,
    /// The configured output limit (`max_tokens`).
    pub max_output_tokens: Option<i64>,
}

/// A chat model (`BaseChatModel`).
pub trait ChatModel: Send + Sync {
    /// What the harness reads off the model besides calling it; empty for a model that says
    /// nothing.
    fn meta(&self) -> ModelMeta {
        ModelMeta::default()
    }

    /// Generate one AI message (a dict with `type: "ai"`, `content`, `id`, `tool_calls`).
    fn invoke(&self, req: ModelRequest) -> BoxFut<Result<Value, Fail>>;

    /// `with_structured_output(schema).invoke(messages)`: a value matching `schema`.
    fn invoke_structured(&self, _messages: Vec<Value>, _schema: Value) -> BoxFut<Result<Value, Fail>> {
        Box::pin(async { Err(fail("NotImplementedError", "with_structured_output is not supported by this model")) })
    }

    /// `bind_tools(tools)`: check the model accepts these tools (called once, when the graph is built).
    fn bind_tools(&self, _tools: &[ToolSpec]) -> Result<(), Fail> {
        Ok(())
    }

    /// The model's own tags (`model.with_config(tags=[…])`): its calls carry them (with the
    /// node's), `TAG_NOSTREAM` keeps them off the `messages` stream.
    fn tags(&self) -> Vec<String> {
        Vec::new()
    }

    /// `bind_tools(tools + builtin)`: function tools plus provider built-in tool dicts.
    fn bind_tools_with_builtin(&self, tools: &[ToolSpec], builtin: &[Value]) -> Result<(), Fail> {
        let _ = builtin;
        self.bind_tools(tools)
    }

    /// `with_structured_output(schema, method=…, include_raw=…, strict=…).invoke(messages)`.
    /// The default ignores the options (as upstream's `FakeToolCallingModel` does).
    fn invoke_structured_with(&self, req: ModelRequest, schema: Value, _opts: StructuredOptions) -> BoxFut<Result<Value, Fail>> {
        self.invoke_structured(req.messages, schema)
    }

    /// `model.profile`: what the model supports (`max_input_tokens`, `structured_output`,
    /// `tool_calling`, …); `None` when unknown.
    fn profile(&self) -> Option<Map<String, Value>> {
        None
    }
}

/// A model that replays scripted replies (upstream `FakeToolCallingModel`): call `n` answers
/// with content `"-".join(input contents)`, id `str(n)`, and the tool calls of
/// `script[n % len(script)]` (none if the script is empty). The counter spans all calls.
/// With `stream`, the reply is also streamed: one chunk per input content (`"-"`-prefixed after
/// the first), then one chunk with the tool calls.
pub struct ScriptedChatModel {
    script: Vec<Vec<ToolCall>>,
    structured: Option<Value>,
    stream: bool,
    tags: Vec<String>,
    response_metadata: Map<String, Value>,
    refusal: Option<String>,
    index: Mutex<usize>,
}

impl ScriptedChatModel {
    pub fn new(script: Vec<Vec<ToolCall>>) -> Self {
        ScriptedChatModel {
            script,
            structured: None,
            stream: false,
            tags: Vec::new(),
            response_metadata: Map::new(),
            refusal: None,
            index: Mutex::new(0),
        }
    }

    /// `response_metadata` on every reply, e.g. a provider's finish fields (`finish_reason`,
    /// `normalized_finish_reason`, `finish_state`). A streamed reply carries them on a last chunk.
    pub fn with_response_metadata(mut self, rm: Map<String, Value>) -> Self {
        self.response_metadata = rm;
        self
    }

    /// A non-streamed reply's content becomes `[text block, refusal block]`.
    pub fn with_refusal(mut self, text: impl Into<String>) -> Self {
        self.refusal = Some(text.into());
        self
    }

    /// What `invoke_structured` returns.
    pub fn with_structured(mut self, v: Value) -> Self {
        self.structured = Some(v);
        self
    }

    /// Stream replies as chunks.
    pub fn with_stream(mut self, on: bool) -> Self {
        self.stream = on;
        self
    }

    /// `with_config(tags=[…])`.
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    /// Calls made so far.
    pub fn calls(&self) -> usize {
        *self.index.lock().unwrap()
    }
}

impl ChatModel for ScriptedChatModel {
    fn invoke(&self, req: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        // the test model joins the contents as strings (`"-".join(...)`); its streaming variant
        // joins their text (a v3 reply comes back as a block list)
        if !self.stream
            && let Some((i, m)) = req.messages.iter().enumerate().find(|(_, m)| !m.get("content").is_some_and(Value::is_string))
        {
            let ty = match m.get("content") {
                Some(Value::Array(_)) => "list",
                Some(Value::Object(_)) => "dict",
                Some(Value::Null) | None => "NoneType",
                _ => "int",
            };
            let msg = format!("sequence item {i}: expected str instance, {ty} found");
            return Box::pin(async move { Err(fail("TypeError", msg)) });
        }
        let n = {
            let mut i = self.index.lock().unwrap();
            *i += 1;
            *i - 1
        };
        let parts: Vec<String> = req.messages.iter().map(messages::content_text).collect();
        let calls = if self.script.is_empty() { Vec::new() } else { self.script[n % self.script.len()].clone() };
        let id = n.to_string();
        let text = parts.join("-");
        let content = match (&self.refusal, self.stream) {
            (Some(r), false) => json!([{"type": "text", "text": text}, {"type": "refusal", "refusal": r}]),
            _ => json!(text),
        };
        let mut message = messages::ai(content, Some(&id), &calls);
        if !self.response_metadata.is_empty()
            && let Some(o) = message.as_object_mut()
        {
            o.insert("response_metadata".into(), Value::Object(self.response_metadata.clone()));
        }
        if self.stream && req.streaming() {
            for (i, p) in parts.iter().enumerate() {
                let text = if i == 0 { p.clone() } else { format!("-{p}") };
                req.emit_chunk(json!({"type": "AIMessageChunk", "content": text, "id": id}));
            }
            if !calls.is_empty() {
                let chunks: Vec<Value> = calls
                    .iter()
                    .enumerate()
                    .map(|(i, c)| json!({"name": c.name, "args": quantum_agent::pycompat::py_json_dumps(&c.args), "id": c.id, "index": i, "type": "tool_call_chunk"}))
                    .collect();
                req.emit_chunk(json!({"type": "AIMessageChunk", "content": "", "id": id,
                    "tool_calls": calls.iter().map(ToolCall::to_json).collect::<Vec<_>>(), "tool_call_chunks": chunks}));
            }
            if !self.response_metadata.is_empty() {
                // the provider's finish fields ride on the last chunk
                req.emit_chunk(json!({"type": "AIMessageChunk", "content": "", "id": id, "response_metadata": self.response_metadata}));
            }
        }
        req.emit_final(&mut message);
        Box::pin(async move { Ok(message) })
    }

    fn invoke_structured(&self, _messages: Vec<Value>, _schema: Value) -> BoxFut<Result<Value, Fail>> {
        let v = self.structured.clone();
        Box::pin(async move { v.ok_or_else(|| fail("ValueError", "Structured response is not set")) })
    }

    fn tags(&self) -> Vec<String> {
        self.tags.clone()
    }

    /// The test model names each tool (`t.name`): a dict tool has no `name` attribute.
    fn bind_tools_with_builtin(&self, tools: &[ToolSpec], builtin: &[Value]) -> Result<(), Fail> {
        if !builtin.is_empty() {
            return Err(fail("AttributeError", "'dict' object has no attribute 'name'"));
        }
        self.bind_tools(tools)
    }

    fn bind_tools(&self, tools: &[ToolSpec]) -> Result<(), Fail> {
        if tools.is_empty() {
            return Err(fail("ValueError", "Must provide at least one tool"));
        }
        Ok(())
    }
}

/// A shared chat model.
pub type ChatModelRef = Arc<dyn ChatModel>;

/// `with_structured_output` keyword arguments (see [`ChatModel::invoke_structured_with`]).
#[derive(Clone, Debug, Default)]
pub struct StructuredOptions {
    /// `method=`: `"json_schema"`, `"function_calling"` or `"json_mode"` (`None`: the model's default).
    pub method: Option<String>,
    /// `include_raw=True`: `{"raw", "parsed", "parsing_error"}` instead of the parsed value.
    pub include_raw: bool,
    /// `strict=`.
    pub strict: Option<bool>,
    /// `tools=`: tools bound alongside a `json_schema` response format.
    pub tools: Vec<ToolSpec>,
}
