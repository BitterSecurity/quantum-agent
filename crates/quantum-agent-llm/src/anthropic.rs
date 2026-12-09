//! An Anthropic Messages chat model (`langchain_anthropic.ChatAnthropic`), over `reqwest`
//! (feature `anthropic`): `POST <base>/v1/messages` with streaming, tools, thinking blocks kept
//! verbatim, prompt-cache breakpoints, and usage with cache reads and writes.
//!
//! The same client talks to Anthropic and to a gateway that serves Claude on its Messages
//! endpoint (such as a LiteLLM proxy): the base URL and the authentication header are settings.
//! Messages stay LangChain message dicts at the [`ChatModel`] boundary.
//!
//! The API key is read from a file or an environment variable when the model is built and kept
//! only in memory; it is never logged or put in errors.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures::StreamExt;
use serde_json::{Map, Value, json};

use crate::chat_model::{ChatModel, ModelRequest, StructuredOptions, ToolSpec};
use crate::chunks::push_chunk;
use crate::http::{self, Failure, Sse};
use crate::model::{
    ApiKey, Catalog, CostPolicy, Delivery, KeyError, LlmError, Served, Streaming, Usage,
    UsageTotals, Wire,
};
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::{Fail, fail};

mod format;
mod stream;

pub use format::{
    CACHE_BREAKPOINTS, Wired, cache_points, format_messages, mark_cache_points, tool_choice,
};

const WIRE: Wire = Wire::AnthropicMessages;

/// The API base Anthropic serves.
pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";

/// The `anthropic-version` header value.
pub const API_VERSION: &str = "2023-06-01";

/// Models without adaptive thinking (they take a `budget_tokens` thinking setting, or none).
const NO_ADAPTIVE_THINKING: [&str; 7] = [
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-opus-4-0",
    "claude-sonnet-4-0",
    "claude-3",
];

/// The output limit of a request that does not set `max_tokens`: the model's maximum.
const MAX_TOKENS: u32 = 128_000;
const MAX_TOKENS_OLD: u32 = 64_000;

/// How the key is sent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyHeader {
    /// `x-api-key: <key>` (Anthropic's own).
    #[default]
    XApiKey,
    /// `Authorization: Bearer <key>` (gateways that front several providers with one key).
    Bearer,
}

/// `ChatAnthropic(...)` settings. `None` / empty fields are not sent.
#[derive(Clone, Debug)]
pub struct AnthropicConfig {
    /// API base: `https://api.anthropic.com`, or a gateway's. A trailing `/v1` is dropped, since
    /// the path carries it.
    pub base_url: String,
    /// The model name a request carries.
    pub model: String,
    /// Where the key comes from.
    pub api_key: ApiKey,
    /// How the key is sent.
    pub key_header: KeyHeader,
    /// `anthropic-beta` values, joined with commas.
    pub betas: Vec<String>,
    /// Headers sent with every request; they replace same-named ones (case-insensitive).
    pub default_headers: Vec<(String, String)>,
    /// Fields merged into every request body, after the standard ones.
    pub extra_body: Map<String, Value>,
    /// `max_tokens`; `None`: the model's maximum ([`Self::effective_max_tokens`]).
    pub max_tokens: Option<u32>,
    /// `temperature`.
    pub temperature: Option<f64>,
    /// `top_p`.
    pub top_p: Option<f64>,
    /// `top_k`.
    pub top_k: Option<u32>,
    /// `stop_sequences`.
    pub stop_sequences: Vec<String>,
    /// `thinking`, sent as given (`{"type": "adaptive"}`, `{"type": "enabled", "budget_tokens": n}`, ...).
    pub thinking: Option<Value>,
    /// With no `thinking` set: `none`/`off` disable thinking, any other level turns on adaptive
    /// thinking at that `output_config` effort. Models without adaptive thinking ignore it.
    pub reasoning_effort: Option<String>,
    /// `output_config`, sent as given (merged under the effort of `reasoning_effort`).
    pub output_config: Option<Value>,
    /// The top-level automatic prompt-cache breakpoint, e.g. `{"type": "ephemeral"}`.
    pub cache_control: Option<Value>,
    /// Put explicit breakpoints where the last requests ended ([`cache_points`]). This follows
    /// one conversation: use a model instance per conversation.
    pub cache_breakpoints: bool,
    /// `tool_choice` for calls with tools (`auto`, `any`/`required`, `none`, a tool name, or an object).
    pub tool_choice: Option<Value>,
    /// `false` sends `disable_parallel_tool_use`.
    pub parallel_tool_calls: Option<bool>,
    /// Mark tools `eager_input_streaming`, so long tool inputs stream as they are generated.
    pub eager_input_streaming: bool,
    /// When to use the streaming endpoint.
    pub streaming: Streaming,
    /// Deadline for one model call (all attempts, the full response or stream); `None`: none.
    pub timeout: Option<std::time::Duration>,
    /// Connection timeout.
    pub connect_timeout: std::time::Duration,
    /// Longest silence while reading a response.
    pub read_timeout: std::time::Duration,
    /// Retries after a retryable failure (`anthropic` SDK default 2).
    pub max_retries: usize,
    /// Send the API key under this header name instead of [`Self::key_header`] (a gateway's
    /// own key header, e.g. `x-litellm-api-key`). The key is sent in exactly one header.
    pub credential_header: Option<String>,
    /// Request fields never sent, removed from the body last (parameters the serving side
    /// rejects).
    pub omit_params: Vec<String>,
    /// `model.profile`; `None`: the built-in one ([`ChatAnthropic::profile`]).
    pub profile: Option<Map<String, Value>>,
    /// How the price of a call is read ([`CostPolicy`]).
    pub cost_policy: CostPolicy,
    /// A request header that carries the conversation id of the call
    /// ([`ModelRequest::session`]), e.g. `x-litellm-session-id`.
    pub session_header: Option<String>,
    /// When the service refuses the conversation's reasoning (a 400 naming a signature or a
    /// thinking block), send it once more without any ([`crate::model::strip_reasoning`]).
    pub retry_without_reasoning: bool,
}

impl AnthropicConfig {
    /// A config for `model` at `base_url`.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        AnthropicConfig {
            base_url: base_url.into(),
            model: model.into(),
            api_key: ApiKey::None,
            key_header: KeyHeader::default(),
            betas: Vec::new(),
            default_headers: Vec::new(),
            extra_body: Map::new(),
            max_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: Vec::new(),
            thinking: None,
            reasoning_effort: None,
            output_config: None,
            cache_control: None,
            cache_breakpoints: false,
            tool_choice: None,
            parallel_tool_calls: None,
            eager_input_streaming: false,
            streaming: Streaming::Auto,
            timeout: None,
            connect_timeout: std::time::Duration::from_secs(5),
            read_timeout: std::time::Duration::from_secs(600),
            max_retries: 2,
            credential_header: None,
            omit_params: Vec::new(),
            profile: None,
            cost_policy: CostPolicy::default(),
            session_header: None,
            retry_without_reasoning: false,
        }
    }

    /// `ChatAnthropic(model=model)` from the environment: `ANTHROPIC_API_KEY`, and the base from
    /// `ANTHROPIC_BASE_URL` / `ANTHROPIC_API_URL` (default [`DEFAULT_BASE_URL`]).
    pub fn from_env(model: impl Into<String>) -> Self {
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let base = env("ANTHROPIC_BASE_URL")
            .or_else(|| env("ANTHROPIC_API_URL"))
            .unwrap_or_else(|| DEFAULT_BASE_URL.into());
        AnthropicConfig::new(base, model).api_key_env("ANTHROPIC_API_KEY")
    }

    /// Read the key from a file.
    pub fn api_key_file(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.api_key = ApiKey::File(path.into());
        self
    }

    /// Read the key from an environment variable.
    pub fn api_key_env(mut self, var: impl Into<String>) -> Self {
        self.api_key = ApiKey::Env(var.into());
        self
    }

    /// Send the key as `Authorization: Bearer`.
    pub fn bearer(mut self) -> Self {
        self.key_header = KeyHeader::Bearer;
        self
    }

    /// Add a header sent with every request.
    pub fn header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.default_headers.push((k.into(), v.into()));
        self
    }

    /// Set `max_tokens`.
    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }

    /// Set the streaming policy.
    pub fn streaming(mut self, s: Streaming) -> Self {
        self.streaming = s;
        self
    }

    /// Set the retry count.
    pub fn max_retries(mut self, n: usize) -> Self {
        self.max_retries = n;
        self
    }

    /// Set the per-call deadline.
    pub fn timeout(mut self, t: std::time::Duration) -> Self {
        self.timeout = Some(t);
        self
    }

    /// Set the reasoning effort ([`Self::reasoning_effort`]).
    pub fn reasoning_effort(mut self, e: impl Into<String>) -> Self {
        self.reasoning_effort = Some(e.into());
        self
    }

    /// `ChatAnthropic(**kwargs)`-style settings from a JSON object: `temperature`, `max_tokens`,
    /// `top_p`, `top_k`, `stop` / `stop_sequences`, `thinking`, `reasoning_effort`,
    /// `output_config`, `cache_control`, `tool_choice`, `parallel_tool_calls`, `streaming`,
    /// `max_retries`, `timeout`, `default_headers`, `extra_body`, `profile`.
    pub fn apply_kwargs(mut self, kw: &Map<String, Value>) -> Result<Self, Fail> {
        let some = |v: &Value| Some(v.clone()).filter(|v| !v.is_null());
        for (k, v) in kw {
            match k.as_str() {
                "temperature" => self.temperature = v.as_f64(),
                "max_tokens" | "max_completion_tokens" => {
                    self.max_tokens = v.as_u64().map(|n| n as u32)
                }
                "top_p" => self.top_p = v.as_f64(),
                "top_k" => self.top_k = v.as_u64().map(|n| n as u32),
                "stop" | "stop_sequences" => {
                    self.stop_sequences = v
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|s| s.as_str().map(String::from))
                        .collect()
                }
                "thinking" => self.thinking = some(v),
                "reasoning_effort" => self.reasoning_effort = v.as_str().map(String::from),
                "output_config" => self.output_config = some(v),
                "cache_control" => self.cache_control = some(v),
                "tool_choice" => self.tool_choice = some(v),
                "parallel_tool_calls" => self.parallel_tool_calls = v.as_bool(),
                "streaming" => {
                    self.streaming = if v.as_bool() == Some(true) {
                        Streaming::Always
                    } else {
                        Streaming::Auto
                    }
                }
                "max_retries" => self.max_retries = v.as_u64().unwrap_or(2) as usize,
                "timeout" | "request_timeout" => {
                    self.timeout = v.as_f64().map(std::time::Duration::from_secs_f64)
                }
                "default_headers" => {
                    for (hk, hv) in v.as_object().into_iter().flatten() {
                        self.default_headers
                            .retain(|(n, _)| !n.eq_ignore_ascii_case(hk));
                        self.default_headers.push((
                            hk.clone(),
                            hv.as_str()
                                .map(String::from)
                                .unwrap_or_else(|| hv.to_string()),
                        ));
                    }
                }
                "extra_body" | "model_kwargs" => self
                    .extra_body
                    .extend(v.as_object().cloned().unwrap_or_default()),
                "profile" => self.profile = v.as_object().cloned(),
                other => {
                    return Err(fail(
                        "ValueError",
                        format!("unsupported ChatAnthropic setting {other:?}"),
                    ));
                }
            }
        }
        Ok(self)
    }

    /// The model has no adaptive thinking.
    fn old_model(&self) -> bool {
        let name = crate::model::claude_name(&self.model);
        NO_ADAPTIVE_THINKING.iter().any(|p| name.starts_with(p))
    }

    /// `max_tokens` as sent: the configured one, else the model's maximum.
    pub fn effective_max_tokens(&self) -> u32 {
        self.max_tokens.unwrap_or(if self.old_model() {
            MAX_TOKENS_OLD
        } else {
            MAX_TOKENS
        })
    }

    fn url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        format!(
            "{}{}",
            base.strip_suffix("/v1").unwrap_or(base),
            WIRE.path()
        )
    }
}

/// `ChatAnthropic`. Cheap to clone (shares the HTTP client and counters).
#[derive(Clone)]
pub struct ChatAnthropic {
    inner: Arc<Inner>,
}

struct Inner {
    http: reqwest::Client,
    key: Option<String>,
    cfg: AnthropicConfig,
    usage: Mutex<UsageTotals>,
    /// The message counts of the last requests (for [`AnthropicConfig::cache_breakpoints`]).
    ends: Mutex<Vec<usize>>,
}

/// What one call binds beyond the config (`bind_tools` / `bind` keyword arguments).
#[derive(Clone, Debug, Default)]
struct Bound {
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    stop: Option<Vec<String>>,
    thinking: Option<Value>,
    reasoning_effort: Option<String>,
    output_config: Option<Value>,
    cache_control: Option<Value>,
}

impl Bound {
    fn from_kwargs(kw: &Map<String, Value>) -> Self {
        let strings = |v: &Value| {
            v.as_array().map(|a| {
                a.iter()
                    .filter_map(|s| s.as_str().map(String::from))
                    .collect()
            })
        };
        let mut b = Bound::default();
        for (k, v) in kw.iter().filter(|(_, v)| !v.is_null()) {
            match k.as_str() {
                "tool_choice" => b.tool_choice = Some(v.clone()),
                "parallel_tool_calls" => b.parallel_tool_calls = v.as_bool(),
                "temperature" => b.temperature = v.as_f64(),
                "max_tokens" | "max_completion_tokens" => {
                    b.max_tokens = v.as_u64().map(|n| n as u32)
                }
                "top_p" => b.top_p = v.as_f64(),
                "top_k" => b.top_k = v.as_u64().map(|n| n as u32),
                "stop" | "stop_sequences" => b.stop = strings(v),
                "thinking" => b.thinking = Some(v.clone()),
                "reasoning_effort" => b.reasoning_effort = v.as_str().map(String::from),
                "output_config" => b.output_config = Some(v.clone()),
                "cache_control" => b.cache_control = Some(v.clone()),
                _ => {} // `strict`, `response_format`, ...: not Messages parameters
            }
        }
        b
    }
}

/// A prepared request: the JSON body.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedRequest {
    /// The request body.
    pub body: Value,
    /// The conversation this call belongs to ([`AnthropicConfig::session_header`]).
    pub session: Option<String>,
}

impl ChatAnthropic {
    /// Build the client (reads the API key now).
    pub fn new(cfg: AnthropicConfig) -> Result<Self, Fail> {
        let key = cfg.api_key.read().map_err(|e| match e {
            KeyError::Unreadable { path, kind } => fail(
                "AnthropicError",
                format!("cannot read the API key file {}: {kind}", path.display()),
            ),
            KeyError::EnvMissing(v) => fail(
                "AnthropicError",
                format!("set the {v} environment variable to the API key"),
            ),
        })?;
        let http = http::build_client(&cfg.base_url, cfg.connect_timeout, cfg.read_timeout)
            .map_err(|e| fail("AnthropicError", e.0))?;
        Ok(ChatAnthropic {
            inner: Arc::new(Inner {
                http,
                key,
                cfg,
                usage: Mutex::default(),
                ends: Mutex::default(),
            }),
        })
    }

    /// `ChatAnthropic(model=model)` from the environment ([`AnthropicConfig::from_env`]).
    pub fn from_model(model: &str) -> Result<Self, Fail> {
        Self::new(AnthropicConfig::from_env(model))
    }

    /// The settings.
    pub fn config(&self) -> &AnthropicConfig {
        &self.inner.cfg
    }

    /// Usage so far.
    pub fn usage(&self) -> UsageTotals {
        self.inner.usage.lock().unwrap().clone()
    }

    /// `_get_ls_params`: tracing metadata of streamed chunks.
    pub fn ls_params(&self) -> Map<String, Value> {
        let c = &self.inner.cfg;
        let mut m = Map::new();
        m.insert("ls_provider".into(), json!("anthropic"));
        m.insert("ls_model_name".into(), json!(c.model));
        m.insert("ls_model_type".into(), json!("chat"));
        if let Some(t) = c.temperature {
            m.insert("ls_temperature".into(), json!(t));
        }
        m.insert("ls_max_tokens".into(), json!(c.effective_max_tokens()));
        if !c.stop_sequences.is_empty() {
            m.insert("ls_stop".into(), json!(c.stop_sequences));
        }
        m.insert(
            "lc_versions".into(),
            json!({"quantum-agent": env!("CARGO_PKG_VERSION")}),
        );
        m
    }

    /// `model.profile`: what the model supports.
    pub fn profile(&self) -> Option<Map<String, Value>> {
        let c = &self.inner.cfg;
        if c.profile.is_some() {
            return c.profile.clone();
        }
        let mut p = Map::new();
        if let Some(w) = Catalog::builtin().context_window(&c.model) {
            p.insert("max_input_tokens".into(), json!(w));
        }
        p.insert("max_output_tokens".into(), json!(c.effective_max_tokens()));
        p.insert("tool_calling".into(), json!(true));
        p.insert("image_inputs".into(), json!(true));
        p.insert("pdf_inputs".into(), json!(true));
        p.insert("reasoning_output".into(), json!(true));
        p.insert("structured_output".into(), json!(false));
        Some(p)
    }

    /// The request body of a call with these messages and tools bound (non-streamed).
    pub fn request_body(&self, msgs: &[Value], tools: &[ToolSpec]) -> Result<Value, Fail> {
        Ok(self
            .inner
            .prepare(msgs, tools, &[], &Map::new(), false)?
            .body)
    }

    /// [`Self::request_body`] with built-in tools, per-call keyword arguments and the stream flag.
    pub fn prepare(
        &self,
        msgs: &[Value],
        tools: &[ToolSpec],
        builtin: &[Value],
        kw: &Map<String, Value>,
        stream: bool,
    ) -> Result<PreparedRequest, Fail> {
        self.inner.prepare(msgs, tools, builtin, kw, stream)
    }
}

impl Inner {
    /// The request of a call. `stream` sets the flag.
    fn prepare(
        &self,
        msgs: &[Value],
        tools: &[ToolSpec],
        builtin: &[Value],
        kw: &Map<String, Value>,
        stream: bool,
    ) -> Result<PreparedRequest, Fail> {
        let c = &self.cfg;
        let b = Bound::from_kwargs(kw);
        let mut wired = format_messages(msgs)?;
        let cache = b.cache_control.clone().or_else(|| c.cache_control.clone());
        if c.cache_breakpoints {
            let ends = self.ends.lock().unwrap().clone();
            let points = cache_points(&ends, &wired.messages, usize::from(cache.is_some()));
            mark_cache_points(&mut wired.messages, &points);
        }
        let mut body = Map::new();
        body.insert("model".into(), json!(c.model));
        body.insert(
            "max_tokens".into(),
            json!(b.max_tokens.unwrap_or_else(|| c.effective_max_tokens())),
        );
        if let Some(s) = wired.system {
            body.insert("system".into(), s);
        }
        body.insert("messages".into(), Value::Array(wired.messages));
        let specs: Vec<Value> = tools
            .iter()
            .map(|t| format::tool_json(t, c.eager_input_streaming))
            .chain(builtin.iter().cloned())
            .collect();
        if !specs.is_empty() {
            body.insert("tools".into(), Value::Array(specs));
            let choice = b.tool_choice.as_ref().or(c.tool_choice.as_ref());
            if let Some(tc) = tool_choice(choice, b.parallel_tool_calls.or(c.parallel_tool_calls)) {
                body.insert("tool_choice".into(), tc);
            }
        }
        if let Some(cc) = cache {
            body.insert("cache_control".into(), cc);
        }
        let effort = b
            .reasoning_effort
            .as_deref()
            .or(c.reasoning_effort.as_deref());
        let mut output = b.output_config.clone().or_else(|| c.output_config.clone());
        let thinking = match (b.thinking.clone().or_else(|| c.thinking.clone()), effort) {
            (Some(t), _) => Some(t),
            (None, Some(e)) if !c.old_model() => {
                if matches!(e, "none" | "off") {
                    Some(json!({"type": "disabled"}))
                } else {
                    // Claude has no "none" effort: thinking is turned off instead
                    let o = output.get_or_insert_with(|| json!({}));
                    o["effort"] = json!(e);
                    Some(json!({"type": "adaptive"}))
                }
            }
            _ => None,
        };
        if let Some(t) = thinking {
            body.insert("thinking".into(), t);
        }
        if let Some(o) = output {
            body.insert("output_config".into(), o);
        }
        if let Some(t) = b.temperature.or(c.temperature) {
            body.insert("temperature".into(), json!(t));
        }
        if let Some(t) = b.top_p.or(c.top_p) {
            body.insert("top_p".into(), json!(t));
        }
        if let Some(k) = b.top_k.or(c.top_k) {
            body.insert("top_k".into(), json!(k));
        }
        let stop = b.stop.clone().unwrap_or_else(|| c.stop_sequences.clone());
        if !stop.is_empty() {
            body.insert("stop_sequences".into(), json!(stop));
        }
        if stream || c.streaming == Streaming::Always {
            body.insert("stream".into(), json!(true));
        }
        for (k, v) in &c.extra_body {
            body.insert(k.clone(), v.clone());
        }
        for k in &c.omit_params {
            body.remove(k);
        }
        Ok(PreparedRequest {
            body: Value::Object(body),
            session: None,
        })
    }

    fn headers(&self, streaming: bool, session: Option<&str>) -> Vec<(String, String)> {
        fn set(h: &mut Vec<(String, String)>, k: &str, v: String) {
            match h.iter_mut().find(|(n, _)| n.eq_ignore_ascii_case(k)) {
                Some(e) => e.1 = v,
                None => h.push((k.to_string(), v)),
            }
        }
        let c = &self.cfg;
        let mut h = vec![
            ("content-type".to_string(), "application/json".to_string()),
            (
                "accept".into(),
                if streaming {
                    "text/event-stream"
                } else {
                    "application/json"
                }
                .into(),
            ),
            // some gateways refuse the HTTP library's default agent
            (
                "user-agent".into(),
                format!("quantum-agent/{}", env!("CARGO_PKG_VERSION")),
            ),
            ("anthropic-version".into(), API_VERSION.into()),
        ];
        if let Some(k) = &self.key {
            match (&c.credential_header, c.key_header) {
                (Some(name), _) => h.push((name.clone(), k.clone())),
                (None, KeyHeader::XApiKey) => h.push(("x-api-key".into(), k.clone())),
                (None, KeyHeader::Bearer) => {
                    h.push(("authorization".into(), format!("Bearer {k}")))
                }
            }
        }
        if !c.betas.is_empty() {
            h.push(("anthropic-beta".into(), c.betas.join(",")));
        }
        for (k, v) in &c.default_headers {
            set(&mut h, k, v.clone());
        }
        if let (Some(name), Some(id)) = (&c.session_header, session) {
            set(&mut h, name, id.to_string());
        }
        h
    }

    async fn send(&self, req: &PreparedRequest) -> Result<(reqwest::Response, usize), Fail> {
        let bytes = serde_json::to_vec(&req.body).map_err(|e| fail("TypeError", e.to_string()))?;
        let streaming = req.body.get("stream") == Some(&Value::Bool(true));
        let url = self.cfg.url();
        match http::post_with_retry(&self.http, &url, &bytes, self.cfg.max_retries, |_| {
            self.headers(streaming, req.session.as_deref())
        })
        .await
        {
            Ok(ok) => Ok(ok),
            Err(Failure::Transport { timeout: true }) => Err(LlmError::timeout(WIRE).into()),
            Err(Failure::Transport { timeout: false }) => {
                Err(LlmError::connection(WIRE, None).into())
            }
            Err(Failure::Status(resp)) => Err(http::status_error(WIRE, resp).await.into()),
        }
    }

    fn record(
        &self,
        ok: bool,
        started: Instant,
        first: Option<std::time::Duration>,
        usage: Option<Usage>,
        retries: usize,
    ) {
        self.usage.lock().unwrap().record(
            &self.cfg.model,
            ok,
            started.elapsed(),
            first,
            usage,
            retries,
        );
    }

    fn note_request(&self, messages: usize) {
        if self.cfg.cache_breakpoints {
            let mut e = self.ends.lock().unwrap();
            e.push(messages);
            let keep = e.len().saturating_sub(3);
            e.drain(..keep);
        }
    }

    fn should_stream(&self, req: &ModelRequest) -> bool {
        match self.cfg.streaming {
            Streaming::Auto => req.streaming(),
            Streaming::Always => true,
            Streaming::Never => false,
        }
    }

    /// A non-streamed call: the message.
    async fn generate(&self, req: &PreparedRequest, run: &str) -> Result<Value, Fail> {
        let started = Instant::now();
        let work = async {
            let (resp, retries) = self.send(req).await?;
            let served = http::served(resp.headers());
            let text = resp
                .text()
                .await
                .map_err(|e| LlmError::connection(WIRE, Some(&e.without_url().to_string())))?;
            let raw: Value = serde_json::from_str(&text).map_err(|e| {
                let head: String = text.chars().take(500).collect();
                LlmError::protocol(WIRE, Delivery::PreStream, format!("{e}: {head}"))
            })?;
            // a gateway can report a failure in a 200 body
            if raw.get("error").is_some_and(|e| !e.is_null())
                || raw.get("type") == Some(&json!("error"))
            {
                return Err(LlmError::from_error_object(WIRE, Delivery::In200Body, &raw).into());
            }
            if raw.get("content").is_none() {
                let head: String = raw.to_string().chars().take(500).collect();
                return Err(LlmError::protocol(
                    WIRE,
                    Delivery::PreStream,
                    format!("the API returned an unfinished response: {head}"),
                )
                .into());
            }
            Ok::<_, Fail>((raw, retries, served))
        };
        let res = match self.cfg.timeout {
            Some(t) => tokio::time::timeout(t, work)
                .await
                .unwrap_or_else(|_| Err(LlmError::timeout(WIRE).into())),
            None => work.await,
        };
        let (raw, retries, served) = match res {
            Ok(x) => x,
            Err(e) => {
                self.record(false, started, None, None, 0);
                return Err(e);
            }
        };
        let mut usage = raw.get("usage").map(Usage::from_anthropic);
        if let Some(u) = usage.as_mut() {
            u.served_model = raw.get("model").and_then(Value::as_str).map(String::from);
            u.apply_gateway(served.as_ref(), self.cfg.cost_policy);
        }
        self.record(true, started, None, usage, retries);
        let mut msg = stream::message_from_reply(&raw, run);
        tag_gateway(&mut msg, served.as_ref());
        Ok(msg)
    }

    /// A streamed call: each chunk goes to `emit`; the merged message.
    async fn stream(
        &self,
        req: &PreparedRequest,
        run: &str,
        emit: &mut (dyn FnMut(Value) + Send),
    ) -> Result<Value, Fail> {
        let started = Instant::now();
        let mut first = None;
        let mut retries = 0;
        let mut served: Option<Served> = None;
        let mut state = stream::StreamState::default();
        let work = async {
            let (resp, r) = self.send(req).await?;
            retries = r;
            served = http::served(resp.headers());
            let mut sse = Sse::default();
            let mut body = resp.bytes_stream();
            let mut acc: Option<Value> = None;
            let mut on_event = |data: &str, event: Option<&str>| -> Result<(), Fail> {
                let raw: Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(_) if data.trim().is_empty() => return Ok(()),
                    Err(e) => {
                        return Err(LlmError::stream_event(
                            WIRE,
                            format!("invalid stream event: {e}"),
                            false,
                        )
                        .into());
                    }
                };
                for chunk in state.event(event, &raw, run)? {
                    if first.is_none() {
                        first = Some(started.elapsed());
                    }
                    push_chunk(&mut acc, chunk, emit)?;
                }
                Ok(())
            };
            while let Some(bytes) = body.next().await {
                let bytes = bytes.map_err(|e| {
                    if e.is_timeout() {
                        LlmError::timeout(WIRE)
                    } else {
                        LlmError::connection(WIRE, None)
                    }
                })?;
                for ev in sse.push(&bytes) {
                    on_event(&ev.data, ev.event.as_deref())?;
                }
            }
            for ev in sse.finish() {
                on_event(&ev.data, ev.event.as_deref())?;
            }
            drop(on_event);
            Ok::<_, Fail>(acc)
        };
        let res = match self.cfg.timeout {
            Some(t) => tokio::time::timeout(t, work)
                .await
                .unwrap_or_else(|_| Err(LlmError::timeout(WIRE).into())),
            None => work.await,
        };
        let mut out = res.and_then(|acc| state.finish(acc, run).map_err(Fail::from));
        if let Ok(msg) = out.as_mut() {
            tag_gateway(msg, served.as_ref());
        }
        let usage = out.is_ok().then(|| {
            let mut u = state.usage.clone();
            u.apply_gateway(served.as_ref(), self.cfg.cost_policy);
            u
        });
        self.record(out.is_ok(), started, first, usage, retries);
        out
    }

    /// One model call for `req`: streamed or whole, then `on_llm_end`.
    async fn call(
        &self,
        req: &ModelRequest,
        mut prepared: PreparedRequest,
        stripped: bool,
    ) -> Result<Value, Fail> {
        prepared.session = req.session().map(String::from);
        let run = format!("lc_run--{}", req.run_id());
        let messages = prepared.body["messages"].as_array().map_or(0, Vec::len);
        let mut out = if self.should_stream(req) {
            let mut prepared = prepared;
            prepared.body["stream"] = json!(true);
            let r = req.stream_handle();
            self.stream(&prepared, &run, &mut move |c| r.emit_chunk(c))
                .await?
        } else {
            let mut prepared = prepared;
            if let Some(o) = prepared.body.as_object_mut() {
                o.remove("stream");
            }
            self.generate(&prepared, &run).await?
        };
        self.note_request(messages);
        if stripped
            && let Some(rm) = out
                .get_mut("response_metadata")
                .and_then(Value::as_object_mut)
        {
            rm.insert("reasoning_stripped".into(), json!(true));
        }
        req.emit_final(&mut out);
        Ok(out)
    }

    /// The call of `req` over `msgs` (its messages, or without their reasoning after the
    /// service refused it).
    async fn plain(
        &self,
        req: &ModelRequest,
        msgs: &[Value],
        stripped: bool,
    ) -> Result<Value, Fail> {
        let prepared = self.prepare(
            msgs,
            &req.tools,
            req.builtin_tools(),
            &req.bind_kwargs,
            false,
        )?;
        self.call(req, prepared, stripped).await
    }
}

/// The gateway's headers of the call as `response_metadata["gateway"]`.
fn tag_gateway(msg: &mut Value, served: Option<&Served>) {
    if let (Some(s), Some(rm)) = (
        served,
        msg.get_mut("response_metadata")
            .and_then(Value::as_object_mut),
    ) {
        rm.insert("gateway".into(), s.to_json());
    }
}

impl ChatModel for ChatAnthropic {
    fn invoke(&self, mut req: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let inner = self.inner.clone();
        req.extend_metadata(&self.ls_params());
        Box::pin(async move {
            match inner.plain(&req, &req.messages, false).await {
                Err(e)
                    if inner.cfg.retry_without_reasoning && crate::model::rejects_reasoning(&e) =>
                {
                    match crate::model::strip_reasoning(&req.messages) {
                        Some(without) => inner.plain(&req, &without, true).await,
                        None => Err(e),
                    }
                }
                done => done,
            }
        })
    }

    /// `with_structured_output(schema)`: one forced tool whose input is the answer.
    fn invoke_structured(&self, msgs: Vec<Value>, schema: Value) -> BoxFut<Result<Value, Fail>> {
        self.invoke_structured_with(
            ModelRequest::new(msgs, Vec::new()),
            schema,
            StructuredOptions::default(),
        )
    }

    fn invoke_structured_with(
        &self,
        mut req: ModelRequest,
        schema: Value,
        opts: StructuredOptions,
    ) -> BoxFut<Result<Value, Fail>> {
        let inner = self.inner.clone();
        req.extend_metadata(&self.ls_params());
        Box::pin(async move {
            let name = schema
                .get("title")
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty())
                .unwrap_or("structured_output")
                .to_string();
            let spec = ToolSpec {
                name: name.clone(),
                description: schema
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                parameters: schema,
            };
            let mut tools = vec![spec];
            tools.extend(opts.tools);
            let mut kw = req.bind_kwargs.clone();
            kw.insert("tool_choice".into(), json!({"type": "tool", "name": name}));
            let prepared = inner.prepare(&req.messages, &tools, &[], &kw, false)?;
            let raw = inner.call(&req, prepared, false).await?;
            let parsed = raw["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|c| c["name"] == json!(name))
                .map(|c| c["args"].clone())
                .ok_or_else(|| {
                    fail(
                        "OutputParserException",
                        format!("the model did not call {name}"),
                    )
                });
            if opts.include_raw {
                return Ok(match parsed {
                    Ok(v) => json!({"raw": raw, "parsed": v, "parsing_error": null}),
                    Err(e) => {
                        json!({"raw": raw, "parsed": null, "parsing_error": {"type": e.kind(), "message": e.repr()}})
                    }
                });
            }
            parsed
        })
    }

    fn profile(&self) -> Option<Map<String, Value>> {
        ChatAnthropic::profile(self)
    }

    fn meta(&self) -> crate::chat_model::ModelMeta {
        let c = &self.inner.cfg;
        crate::chat_model::ModelMeta {
            name: Some(c.model.clone()),
            provider: Some("anthropic".into()),
            profile: ChatAnthropic::profile(self),
            openai_compatible: false,
            max_output_tokens: c.max_tokens.map(i64::from),
        }
    }

    fn bind_tools(&self, tools: &[ToolSpec]) -> Result<(), Fail> {
        for t in tools {
            let ok = !t.name.is_empty()
                && t.name.len() <= 64
                && t.name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
            if !ok {
                return Err(fail(
                    "ValueError",
                    format!(
                        "invalid tool name for Anthropic: {:?} (must match ^[a-zA-Z0-9_-]{{1,64}}$)",
                        t.name
                    ),
                ));
            }
        }
        Ok(())
    }
}
