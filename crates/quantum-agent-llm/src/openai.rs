//! An OpenAI-compatible chat model (`langchain_openai.ChatOpenAI` 1.8.x): Chat Completions and
//! the Responses API (`use_responses_api`), over `reqwest` (feature `openai`).
//!
//! The request payload is built the way `ChatOpenAI._get_request_payload` builds it (default
//! params, `model_kwargs`, bound tools / `tool_choice` / `response_format`, `extra_body` merged
//! into the JSON as the `openai` client does), sent with `openai-python`'s retry policy (408,
//! 409, 429, 5xx, timeouts and connection errors; `x-should-retry`; `retry-after(-ms)`;
//! `0.5·2ⁿ` s capped at 8 s with 0–25 % jitter, `x-stainless-retry-count`), and the reply
//! is mapped to LangChain message dicts the way `langchain-openai` maps the SDK's typed models
//! (`model_dump()` field defaults included: `token_usage`, `logprobs`).
//!
//! The API key is read from a file or an environment variable when the model is built and kept
//! only in memory; it is never logged or put in errors.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde_json::{Map, Value, json};

use super::chat_model::{ChatModel, ModelRequest, StructuredOptions, ToolSpec};
use super::messages;
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::{Fail, fail};
use quantum_agent::pycompat::py_repr;

#[path = "openai_pyjson.rs"]
pub mod pyjson;
#[path = "openai_responses.rs"]
pub mod responses;

/// The API base `ChatOpenAI` uses when none is configured.
pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Where the API key comes from.
#[derive(Clone, Debug, Default)]
pub enum ApiKey {
    /// A file holding the key (surrounding whitespace is trimmed).
    File(PathBuf),
    /// An environment variable.
    Env(String),
    /// No key (local servers).
    #[default]
    None,
}

/// How `with_structured_output` asks for the structure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StructuredMethod {
    /// `response_format={"type": "json_schema", …}` (langchain-openai's default).
    #[default]
    JsonSchema,
    /// A single forced tool whose arguments are the answer.
    FunctionCalling,
    /// `response_format={"type": "json_object"}`; the prompt must ask for JSON.
    JsonMode,
}

impl StructuredMethod {
    /// `"json_schema"` / `"function_calling"` / `"json_mode"`.
    pub fn parse(s: &str) -> Result<Self, Fail> {
        match s {
            "json_schema" => Ok(Self::JsonSchema),
            "function_calling" => Ok(Self::FunctionCalling),
            "json_mode" => Ok(Self::JsonMode),
            other => Err(fail("ValueError", format!("Unrecognized method argument. Expected one of 'function_calling' or 'json_mode'. Received: '{other}'"))),
        }
    }
}

/// When to use the streaming endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Streaming {
    /// Stream when the run streams `messages` (LangChain's `_should_stream` with a stream handler).
    #[default]
    Auto,
    Always,
    Never,
}

/// `ChatOpenAI(...)` settings. `None` / empty fields are not sent (`_default_params`).
#[derive(Clone, Debug)]
pub struct OpenAiConfig {
    /// API base, e.g. `https://api.openai.com/v1`.
    pub base_url: String,
    pub model: String,
    pub api_key: ApiKey,
    /// `organization=` (`OpenAI-Organization` header).
    pub organization: Option<String>,
    /// `default_headers=`: sent with every request.
    pub default_headers: Vec<(String, String)>,
    /// Fields merged into every request body (`extra_body=`), after the standard ones.
    pub extra_body: Map<String, Value>,
    /// `model_kwargs=`: extra request parameters, after the standard ones.
    pub model_kwargs: Map<String, Value>,
    pub temperature: Option<f64>,
    /// Sent as `max_completion_tokens` (`max_output_tokens` on the Responses API).
    pub max_tokens: Option<u32>,
    pub top_p: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub seed: Option<i64>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    pub logit_bias: Option<Map<String, Value>>,
    pub stop: Vec<String>,
    /// Choices per call; `invoke` returns the first ([`ChatOpenAi::generate`] all).
    pub n: Option<u32>,
    pub reasoning_effort: Option<String>,
    /// `reasoning=` (Responses API; selects it).
    pub reasoning: Option<Value>,
    pub verbosity: Option<String>,
    pub service_tier: Option<String>,
    pub store: Option<bool>,
    /// `include=` (Responses API; selects it).
    pub include: Option<Vec<String>>,
    /// `truncation=` (Responses API; selects it).
    pub truncation: Option<String>,
    /// `context_management=` (Responses API; selects it).
    pub context_management: Option<Value>,
    /// `bind_tools(tool_choice=…)`: `"auto"`, `"none"`, `"required"`/`"any"`/`true`, a tool name,
    /// a well-known tool type, or a ready `tool_choice` object. Only sent with tools.
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    /// `bind_tools(response_format=…)` / `bind(response_format=…)`: a JSON schema, a
    /// `{"name", "schema"}` dict or a ready `response_format` (`_convert_to_openai_response_format`).
    /// Sent with or without tools; function tools default to `strict=True` with it on Chat
    /// Completions.
    pub response_format: Option<Value>,
    /// `profile=`: the model profile; `None` resolves it from the bundled model data
    /// ([`ChatOpenAi::profile`]).
    pub profile: Option<Map<String, Value>>,
    /// Send the headers of openai-python's `AsyncOpenAI` client (`ainvoke`) instead of the sync
    /// `OpenAI` client's (`invoke`).
    pub async_client: bool,
    /// Provider tools bound as dicts (`{"type": "web_search"}`, …), after the function tools.
    pub builtin_tools: Vec<Value>,
    pub structured_method: StructuredMethod,
    /// `strict=` for structured output and tools (`None`: not sent).
    pub strict: Option<bool>,
    pub streaming: Streaming,
    /// `stream_usage=`: `stream_options={"include_usage": true}` when streaming. `None`: as
    /// `ChatOpenAI` resolves it (on only for the default OpenAI base URL; see [`Self::from_env`]).
    pub stream_usage: Option<bool>,
    /// `use_responses_api=`: `None` decides per request as `ChatOpenAI._use_responses_api`.
    pub use_responses_api: Option<bool>,
    /// `use_previous_response_id=`: send only the messages after the last response.
    pub use_previous_response_id: bool,
    /// `include_response_headers=`: response headers in `response_metadata["headers"]`.
    pub include_response_headers: bool,
    /// Deadline for one model call (all attempts, the full response or stream); `None`: none.
    pub timeout: Option<Duration>,
    pub connect_timeout: Duration,
    /// Longest silence while reading a response.
    pub read_timeout: Duration,
    /// `max_retries=` (openai-python's default 2).
    pub max_retries: usize,
}

impl OpenAiConfig {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        OpenAiConfig {
            base_url: base_url.into(),
            model: model.into(),
            api_key: ApiKey::None,
            organization: None,
            default_headers: Vec::new(),
            extra_body: Map::new(),
            model_kwargs: Map::new(),
            temperature: None,
            max_tokens: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            stop: Vec::new(),
            n: None,
            reasoning_effort: None,
            reasoning: None,
            verbosity: None,
            service_tier: None,
            store: None,
            include: None,
            truncation: None,
            context_management: None,
            tool_choice: None,
            parallel_tool_calls: None,
            response_format: None,
            profile: None,
            async_client: false,
            builtin_tools: Vec::new(),
            structured_method: StructuredMethod::default(),
            strict: None,
            streaming: Streaming::default(),
            stream_usage: None,
            use_responses_api: None,
            use_previous_response_id: false,
            include_response_headers: false,
            timeout: None,
            // openai-python `DEFAULT_TIMEOUT = Timeout(600, connect=5.0)`
            connect_timeout: Duration::from_secs(5),
            read_timeout: Duration::from_secs(600),
            max_retries: 2,
        }
    }

    /// `ChatOpenAI(model=model)` configured from the environment as the `openai` client is:
    /// `OPENAI_API_KEY`, base URL from `OPENAI_API_BASE` / `OPENAI_BASE_URL` (default
    /// [`DEFAULT_BASE_URL`]), organization from `OPENAI_ORG_ID` / `OPENAI_ORGANIZATION`.
    /// `stream_usage` is on only when no base URL was configured (as `validate_environment`).
    pub fn from_env(model: impl Into<String>) -> Self {
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let base = env("OPENAI_API_BASE").or_else(|| env("OPENAI_BASE_URL"));
        let mut c = OpenAiConfig::new(base.clone().unwrap_or_else(|| DEFAULT_BASE_URL.into()), model).api_key_env("OPENAI_API_KEY");
        c.organization = env("OPENAI_ORG_ID").or_else(|| env("OPENAI_ORGANIZATION"));
        c.stream_usage = Some(base.is_none());
        c
    }

    pub fn api_key_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.api_key = ApiKey::File(path.into());
        self
    }

    pub fn api_key_env(mut self, var: impl Into<String>) -> Self {
        self.api_key = ApiKey::Env(var.into());
        self
    }

    /// Merge `extra` (an object) into [`Self::extra_body`].
    pub fn extra_body(mut self, extra: Value) -> Self {
        if let Value::Object(m) = extra {
            self.extra_body.extend(m);
        }
        self
    }

    /// Set one `model_kwargs` entry.
    pub fn model_kwarg(mut self, key: impl Into<String>, v: Value) -> Self {
        self.model_kwargs.insert(key.into(), v);
        self
    }

    pub fn temperature(mut self, t: f64) -> Self {
        self.temperature = Some(t);
        self
    }

    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }

    pub fn n(mut self, n: u32) -> Self {
        self.n = Some(n);
        self
    }

    pub fn logprobs(mut self, on: bool, top: Option<u32>) -> Self {
        self.logprobs = Some(on);
        self.top_logprobs = top;
        self
    }

    pub fn tool_choice(mut self, c: Value) -> Self {
        self.tool_choice = Some(c);
        self
    }

    pub fn structured_method(mut self, m: StructuredMethod) -> Self {
        self.structured_method = m;
        self
    }

    pub fn streaming(mut self, s: Streaming) -> Self {
        self.streaming = s;
        self
    }

    pub fn stream_usage(mut self, on: bool) -> Self {
        self.stream_usage = Some(on);
        self
    }

    pub fn use_responses_api(mut self, on: bool) -> Self {
        self.use_responses_api = Some(on);
        self
    }

    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = Some(t);
        self
    }

    pub fn max_retries(mut self, n: usize) -> Self {
        self.max_retries = n;
        self
    }

    /// Send the `AsyncOpenAI` client's headers (see [`Self::async_client`]).
    pub fn async_client(mut self, on: bool) -> Self {
        self.async_client = on;
        self
    }

    pub fn header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.default_headers.push((k.into(), v.into()));
        self
    }

    /// `ChatOpenAI(**kwargs)`-style settings from a JSON object (the keys of `ChatOpenAI`:
    /// `temperature`, `max_tokens`, `n`, `logprobs`, `top_logprobs`, `seed`, `stop`, `top_p`,
    /// `presence_penalty`, `frequency_penalty`, `logit_bias`, `reasoning_effort`, `reasoning`,
    /// `verbosity`, `service_tier`, `store`, `include`, `truncation`, `context_management`,
    /// `model_kwargs`, `extra_body`, `use_responses_api`, `use_previous_response_id`,
    /// `stream_usage`, `streaming`, `max_retries`, `timeout`, `include_response_headers`, and the
    /// bind-time `tool_choice`, `parallel_tool_calls`, `strict`, `response_format`,
    /// `builtin_tools`), `profile`, `default_headers` and `organization`.
    pub fn apply_kwargs(mut self, kw: &Map<String, Value>) -> Result<Self, Fail> {
        let f = |v: &Value| v.as_f64();
        for (k, v) in kw {
            match k.as_str() {
                "temperature" => self.temperature = f(v),
                "max_tokens" | "max_completion_tokens" => self.max_tokens = v.as_u64().map(|x| x as u32),
                "n" => self.n = v.as_u64().map(|x| x as u32),
                "logprobs" => self.logprobs = v.as_bool(),
                "top_logprobs" => self.top_logprobs = v.as_u64().map(|x| x as u32),
                "seed" => self.seed = v.as_i64(),
                "stop" => self.stop = v.as_array().into_iter().flatten().filter_map(|s| s.as_str().map(String::from)).collect(),
                "top_p" => self.top_p = f(v),
                "presence_penalty" => self.presence_penalty = f(v),
                "frequency_penalty" => self.frequency_penalty = f(v),
                "logit_bias" => self.logit_bias = v.as_object().cloned(),
                "reasoning_effort" => self.reasoning_effort = v.as_str().map(String::from),
                "reasoning" => self.reasoning = Some(v.clone()).filter(|v| !v.is_null()),
                "verbosity" => self.verbosity = v.as_str().map(String::from),
                "service_tier" => self.service_tier = v.as_str().map(String::from),
                "store" => self.store = v.as_bool(),
                "include" => self.include = v.as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()),
                "truncation" => self.truncation = v.as_str().map(String::from),
                "context_management" => self.context_management = Some(v.clone()).filter(|v| !v.is_null()),
                "model_kwargs" => self.model_kwargs.extend(v.as_object().cloned().unwrap_or_default()),
                "extra_body" => self.extra_body.extend(v.as_object().cloned().unwrap_or_default()),
                "use_responses_api" => self.use_responses_api = v.as_bool(),
                "use_previous_response_id" => self.use_previous_response_id = v.as_bool().unwrap_or(false),
                "stream_usage" => self.stream_usage = v.as_bool(),
                "streaming" => self.streaming = if v.as_bool() == Some(true) { Streaming::Always } else { Streaming::Auto },
                "max_retries" => self.max_retries = v.as_u64().unwrap_or(2) as usize,
                "timeout" | "request_timeout" => self.timeout = v.as_f64().map(Duration::from_secs_f64),
                "include_response_headers" => self.include_response_headers = v.as_bool().unwrap_or(false),
                "tool_choice" => self.tool_choice = Some(v.clone()).filter(|v| !v.is_null()),
                "parallel_tool_calls" => self.parallel_tool_calls = v.as_bool(),
                "strict" => self.strict = v.as_bool(),
                "builtin_tools" => self.builtin_tools = v.as_array().cloned().unwrap_or_default(),
                "response_format" => self.response_format = Some(v.clone()).filter(truthy),
                "profile" => self.profile = v.as_object().cloned(),
                "default_headers" => {
                    for (hk, hv) in v.as_object().into_iter().flatten() {
                        self.default_headers.retain(|(n, _)| !n.eq_ignore_ascii_case(hk));
                        self.default_headers.push((hk.clone(), hv.as_str().map(String::from).unwrap_or_else(|| hv.to_string())));
                    }
                }
                "organization" | "openai_organization" => self.organization = v.as_str().map(String::from),
                other => return Err(fail("ValueError", format!("unsupported ChatOpenAI setting {other:?}"))),
            }
        }
        Ok(self)
    }

    fn read_key(&self) -> Result<Option<String>, Fail> {
        match &self.api_key {
            ApiKey::None => Ok(None),
            ApiKey::File(p) => std::fs::read_to_string(p)
                .map(|s| Some(s.trim().to_string()))
                .map_err(|e| fail("OpenAIError", format!("cannot read the API key file {}: {}", p.display(), e.kind()))),
            ApiKey::Env(v) => std::env::var(v).ok().filter(|k| !k.is_empty()).map(Some).ok_or_else(|| {
                fail(
                    "OpenAIError",
                    format!("The api_key client option must be set either by passing api_key to the client or by setting the {v} environment variable"),
                )
            }),
        }
    }
}

/// Usage summed over the calls of one model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsageTotals {
    pub calls: usize,
    pub failed_calls: usize,
    /// HTTP attempts beyond the first (retries).
    pub retries: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// `usage.cost` when the provider reports one (OpenRouter-style gateways), in its currency.
    pub cost: f64,
    /// Wall time of each successful call.
    pub latencies: Vec<Duration>,
    /// Time to the first streamed chunk of each streamed call.
    pub first_chunk: Vec<Duration>,
}

/// `with_structured_output(schema, method=…, include_raw=…, strict=…, tools=…)` options.
#[derive(Clone, Debug, Default)]
pub struct StructuredOutput {
    /// `None`: the config's [`OpenAiConfig::structured_method`].
    pub method: Option<StructuredMethod>,
    /// Return `{"raw", "parsed", "parsing_error"}` (parse failures caught).
    pub include_raw: bool,
    /// `None`: the config's [`OpenAiConfig::strict`].
    pub strict: Option<bool>,
    /// Tools bound alongside a `json_schema` response format.
    pub tools: Vec<ToolSpec>,
}

/// `Completions.create`'s request body (openai-python 3.57) lists its parameters in this
/// order; `maybe_transform` keeps the dict literal's order and drops the ones not given.
const CREATE_BODY_ORDER: [&str; 37] = [
    "model",
    "stream",
    "service_tier",
    "messages",
    "audio",
    "frequency_penalty",
    "function_call",
    "functions",
    "logit_bias",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "metadata",
    "modalities",
    "moderation",
    "n",
    "parallel_tool_calls",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "reasoning_effort",
    "response_format",
    "safety_identifier",
    "seed",
    "stop",
    "store",
    "stream_options",
    "temperature",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
    "user",
    "verbosity",
    "web_search_options",
];

/// The payload as `chat.completions.create(**payload)` sends it: its parameters in
/// [`CREATE_BODY_ORDER`], then any other keys in their order (`extra_body` is merged after).
fn create_body_order(mut payload: Map<String, Value>) -> Map<String, Value> {
    let mut body = Map::new();
    for k in CREATE_BODY_ORDER {
        if let Some(v) = payload.shift_remove(k) {
            body.insert(k.into(), v);
        }
    }
    body.extend(payload);
    body
}

/// What one request binds (`bind_tools` / `bind` / `with_structured_output` keyword
/// arguments), merged over the default parameters as `{**_default_params, **kwargs}`:
/// `tools`, the other keyword arguments, `parallel_tool_calls`, `tool_choice`,
/// `response_format` (the order `bind_tools` builds them in).
#[derive(Clone, Debug, Default)]
struct Bound {
    tools: Vec<Value>,
    /// Send `tools` even when empty (`bind_tools([], response_format=…)`).
    send_tools: bool,
    /// Other per-call keyword arguments (request parameters).
    extra: Map<String, Value>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<Value>,
    /// `stream_usage=` bound per call (`_should_stream_usage`).
    stream_usage: Option<bool>,
}

impl Bound {
    fn into_map(self, m: &mut Map<String, Value>) {
        if !self.tools.is_empty() || self.send_tools {
            m.insert("tools".into(), Value::Array(self.tools));
        }
        for (k, v) in self.extra {
            m.insert(k, v);
        }
        if let Some(p) = self.parallel_tool_calls {
            m.insert("parallel_tool_calls".into(), json!(p));
        }
        if let Some(c) = self.tool_choice {
            m.insert("tool_choice".into(), c);
        }
        if let Some(r) = self.response_format {
            m.insert("response_format".into(), r);
        }
    }
}

/// `ChatOpenAI`. Cheap to clone (shares the HTTP client and counters).
#[derive(Clone)]
pub struct ChatOpenAi {
    inner: Arc<Inner>,
}

struct Inner {
    http: reqwest::Client,
    key: Option<String>,
    cfg: OpenAiConfig,
    /// Shared with the models [`ChatOpenAi::bind`] derives.
    usage: Arc<Mutex<UsageTotals>>,
}

/// A prepared request: the endpoint path and the JSON body.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedRequest {
    /// `"/chat/completions"` or `"/responses"`.
    pub path: &'static str,
    pub body: Value,
}

impl ChatOpenAi {
    /// Build the client (reads the API key now; a missing environment key fails here, as the
    /// `openai` client's constructor does).
    pub fn new(cfg: OpenAiConfig) -> Result<Self, Fail> {
        if cfg.n.is_some_and(|n| n < 1) {
            return Err(fail("ValueError", "n must be at least 1."));
        }
        if cfg.n.is_some_and(|n| n > 1) && cfg.streaming == Streaming::Always {
            return Err(fail("ValueError", "n must be 1 when streaming."));
        }
        let key = cfg.read_key()?;
        let http = reqwest::Client::builder()
            .connect_timeout(cfg.connect_timeout)
            .read_timeout(cfg.read_timeout)
            .tls_backend_preconfigured(tls_config()?)
            .build()
            .map_err(|e| fail("OpenAIError", format!("cannot build the HTTP client: {e}")))?;
        Ok(ChatOpenAi { inner: Arc::new(Inner { http, key, cfg, usage: Arc::default() }) })
    }

    /// `ChatOpenAI(model=model)` from the environment ([`OpenAiConfig::from_env`]); the
    /// `init_chat_model("openai:<model>")` provider.
    pub fn from_model(model: &str) -> Result<Self, Fail> {
        Self::new(OpenAiConfig::from_env(model))
    }

    pub fn config(&self) -> &OpenAiConfig {
        &self.inner.cfg
    }

    /// `model.bind(**kwargs)` with `ChatOpenAI` settings: the same client (HTTP connection pool,
    /// usage counters) with `kw` applied to its config ([`OpenAiConfig::apply_kwargs`]). For
    /// per-call keyword arguments of one request see [`ModelRequest::with_bind_kwargs`].
    pub fn bind(&self, kw: &Map<String, Value>) -> Result<Self, Fail> {
        let i = &self.inner;
        let cfg = i.cfg.clone().apply_kwargs(kw)?;
        Ok(ChatOpenAi { inner: Arc::new(Inner { http: i.http.clone(), key: i.key.clone(), cfg, usage: i.usage.clone() }) })
    }

    /// `ChatOpenAI.profile`: the configured [`OpenAiConfig::profile`], else the bundled model
    /// data for the model name (`_get_default_model_profile`; langchain-openai's `_PROFILES`,
    /// models.dev data with its `profile_augmentations.toml`), with `mid_conversation_tools`
    /// cleared unless requests go to the Responses API (`_resolve_model_profile`). `None` for
    /// an unknown model.
    pub fn profile(&self) -> Option<Map<String, Value>> {
        let c = &self.inner.cfg;
        if c.profile.is_some() {
            return c.profile.clone();
        }
        let mut p = model_profile(&c.model)?;
        if p.get("mid_conversation_tools").is_some_and(truthy) && !self.inner.use_responses(&Map::new()) {
            p.insert("mid_conversation_tools".into(), json!(false));
        }
        Some(p)
    }

    /// Usage so far.
    pub fn usage(&self) -> UsageTotals {
        self.inner.usage.lock().unwrap().clone()
    }

    /// `_get_ls_params` (+ `lc_versions`): tracing metadata of streamed chunks.
    pub fn ls_params(&self) -> Map<String, Value> {
        let c = &self.inner.cfg;
        let mut m = Map::new();
        m.insert("ls_provider".into(), json!("openai"));
        m.insert("ls_model_name".into(), json!(c.model));
        m.insert("ls_model_type".into(), json!("chat"));
        if let Some(t) = c.temperature {
            m.insert("ls_temperature".into(), json!(t));
        }
        if let Some(t) = c.max_tokens {
            m.insert("ls_max_tokens".into(), json!(t));
        }
        if !c.stop.is_empty() {
            m.insert("ls_stop".into(), json!(c.stop));
        }
        m.insert("lc_versions".into(), json!({"quantum-agent": env!("CARGO_PKG_VERSION")}));
        m
    }

    /// The request `invoke` sends for `messages` with `tools` bound (non-streamed).
    pub fn request_body(&self, msgs: &[Value], tools: &[ToolSpec]) -> Value {
        self.prepare(msgs, tools, false).map(|r| r.body).unwrap_or(Value::Null)
    }

    /// The endpoint and body for a call (`stream`: the streaming request).
    pub fn prepare(&self, msgs: &[Value], tools: &[ToolSpec], stream: bool) -> Result<PreparedRequest, Fail> {
        let b = self.inner.bind_tools(tools)?;
        self.inner.prepare(msgs, b, stream)
    }

    /// [`Self::prepare`] with per-call keyword arguments (`bind_tools(tools, **kw)`; see
    /// [`ModelRequest::with_bind_kwargs`]).
    pub fn prepare_with(&self, msgs: &[Value], tools: &[ToolSpec], kw: &Map<String, Value>, stream: bool) -> Result<PreparedRequest, Fail> {
        let b = self.inner.bind_call(tools, &[], kw)?;
        self.inner.prepare(msgs, b, stream)
    }

    /// The headers of the first attempt of `req` (without `Authorization`).
    pub fn request_headers(&self, req: &PreparedRequest) -> Vec<(String, String)> {
        let mut h = self.inner.request_headers(req, 0);
        h.retain(|(k, _)| !k.eq_ignore_ascii_case("authorization"));
        h
    }

    /// The prepared request of `with_structured_output(schema, …).invoke(messages)`.
    pub fn prepare_structured(&self, msgs: &[Value], schema: &Value, opts: &StructuredOutput) -> Result<PreparedRequest, Fail> {
        let (b, _) = self.inner.bind_structured(schema, opts)?;
        self.inner.prepare(msgs, b, false)
    }

    /// `generate([messages])`: every choice (`n`), each an `AIMessage` dict.
    pub async fn generate(&self, msgs: &[Value], tools: &[ToolSpec]) -> Result<Vec<Value>, Fail> {
        let run = format!("lc_run--{}", uuid::Uuid::new_v4());
        let b = self.inner.bind_tools(tools)?;
        self.inner.generate(msgs, b, &run, false).await
    }

    /// `stream(messages)`: the chunks as LangChain yields them (provider chunks, then the
    /// closing `chunk_position="last"` chunk) and the merged message.
    pub async fn stream_chunks(&self, msgs: &[Value], tools: &[ToolSpec]) -> Result<(Vec<Value>, Value), Fail> {
        self.stream_chunks_with(msgs, tools, &Map::new()).await
    }

    /// [`Self::stream_chunks`] with per-call keyword arguments (`bind_tools(tools, **kw)`).
    pub async fn stream_chunks_with(&self, msgs: &[Value], tools: &[ToolSpec], kw: &Map<String, Value>) -> Result<(Vec<Value>, Value), Fail> {
        let run = format!("lc_run--{}", uuid::Uuid::new_v4());
        let b = self.inner.bind_call(tools, &[], kw)?;
        let mut chunks = Vec::new();
        let msg = self.inner.stream(msgs, b, &run, &mut |c| chunks.push(c.clone())).await?;
        if let Some(last) = chunks.last()
            && last["chunk_position"] != "last"
        {
            let empty = if last["content"].is_string() { json!("") } else { json!([]) };
            chunks.push(closing_chunk(&run, empty));
        }
        Ok((chunks, msg))
    }

    /// `with_structured_output(schema, …).invoke(messages)`: the parsed value, or with
    /// `include_raw` `{"raw": AIMessage, "parsed": value|null, "parsing_error": {"type", "message"}|null}`.
    pub async fn invoke_structured_opts(&self, msgs: Vec<Value>, schema: &Value, opts: &StructuredOutput) -> Result<Value, Fail> {
        self.inner.structured(msgs, schema, opts).await
    }
}

/// `beta.chat.completions.stream` as LangChain consumes it: per raw chunk a `chunk` event
/// (its choices only: the event has no top-level `usage`/`model`), then the typed events
/// (`content.delta` skipped; refusal/tool/logprobs deltas and the `*.done` events as empty
/// chunks), and at the end a chunk from the final completion.
#[derive(Default)]
struct BetaStream {
    snapshot: Option<Value>,
    content_done: bool,
    refusal_done: bool,
    lp_content_done: bool,
    lp_refusal_done: bool,
    done_tools: std::collections::HashSet<i64>,
    current_tool: Option<i64>,
}

fn concat_into(slot: &mut Value, add: &Value) {
    match (slot.as_str(), add.as_str()) {
        (Some(a), Some(b)) => *slot = json!(format!("{a}{b}")),
        (None, Some(_)) if slot.is_null() => *slot = add.clone(),
        _ => {}
    }
}

impl BetaStream {
    /// `_accumulate_chunk`: the completion snapshot.
    fn accumulate(&mut self, raw: &Value) {
        let snap = self.snapshot.get_or_insert_with(|| {
            let mut s = raw.clone();
            if let Some(o) = s.as_object_mut() {
                o.insert("choices".into(), json!([]));
                o.entry("system_fingerprint").or_insert(Value::Null);
                o.insert("object".into(), json!("chat.completion"));
            }
            s
        });
        if raw.get("usage").is_some_and(truthy) {
            snap["usage"] = raw["usage"].clone();
        }
        if let Some(fp) = raw.get("system_fingerprint").filter(|v| !v.is_null()) {
            snap["system_fingerprint"] = fp.clone();
        }
        for ch in raw.get("choices").and_then(Value::as_array).into_iter().flatten() {
            let idx = ch.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let choices = snap["choices"].as_array_mut().expect("choices");
            while choices.len() <= idx {
                choices.push(json!({"index": choices.len(), "finish_reason": null, "logprobs": null, "message": {"content": null, "refusal": null}}));
            }
            let c = &mut choices[idx];
            if let Some(fr) = ch.get("finish_reason").filter(|f| !f.is_null()) {
                c["finish_reason"] = fr.clone();
            }
            if let Some(lp) = ch.get("logprobs").filter(|l| l.is_object()) {
                if c["logprobs"].is_null() {
                    c["logprobs"] = json!({"content": null, "refusal": null});
                }
                for k in ["content", "refusal"] {
                    if let Some(Value::Array(items)) = lp.get(k) {
                        if c["logprobs"][k].is_null() {
                            c["logprobs"][k] = json!([]);
                        }
                        c["logprobs"][k].as_array_mut().expect("list").extend(items.iter().cloned());
                    }
                }
            }
            let d = ch.get("delta").cloned().unwrap_or(Value::Null);
            let m = &mut c["message"];
            for k in ["content", "refusal"] {
                if let Some(v) = d.get(k).filter(|v| !v.is_null()) {
                    concat_into(&mut m[k], v);
                }
            }
            // `_accumulate_delta` concatenates every string field, `role` included (a provider that
            // repeats `"role": "assistant"` on each delta ends with a non-assistant role)
            if let Some(r) = d.get("role").filter(|v| !v.is_null()) {
                concat_into(&mut m["role"], r);
            }
            for tc in d.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let i = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if m.get("tool_calls").is_none_or(Value::is_null) {
                    m["tool_calls"] = json!([]);
                }
                let list = m["tool_calls"].as_array_mut().expect("tool calls");
                while list.len() <= i {
                    list.push(json!({"id": null, "type": "function", "function": {"name": null, "arguments": null}}));
                }
                let slot = &mut list[i];
                if let Some(id) = tc.get("id").filter(|v| !v.is_null()) {
                    slot["id"] = id.clone();
                }
                if let Some(f) = tc.get("function") {
                    for k in ["name", "arguments"] {
                        if let Some(v) = f.get(k).filter(|v| !v.is_null()) {
                            concat_into(&mut slot["function"][k], v);
                        }
                    }
                }
            }
        }
    }

    /// The number of `content_done_events` that fire now.
    fn content_done_events(&mut self, snap: &Value) -> usize {
        let mut n = 0;
        if snap.pointer("/message/content").is_some_and(truthy) && !self.content_done {
            self.content_done = true;
            n += 1;
        }
        if snap.pointer("/message/refusal").is_some_and(|r| !r.is_null()) && !self.refusal_done {
            self.refusal_done = true;
            n += 1;
        }
        if snap.pointer("/logprobs/content").is_some_and(|r| !r.is_null()) && !self.lp_content_done {
            self.lp_content_done = true;
            n += 1;
        }
        if snap.pointer("/logprobs/refusal").is_some_and(|r| !r.is_null()) && !self.lp_refusal_done {
            self.lp_refusal_done = true;
            n += 1;
        }
        n
    }

    fn tool_done(&mut self, idx: i64) -> usize {
        usize::from(self.done_tools.insert(idx))
    }

    /// The LangChain chunks one raw chunk yields.
    fn chunks(&mut self, raw: &Value, run: &str, base: &mut Option<Map<String, Value>>) -> Vec<Value> {
        self.accumulate(raw);
        let snap = self.snapshot.clone().unwrap_or(Value::Null);
        let mut out = Vec::new();
        let mut take = |w: &Value, base: &mut Option<Map<String, Value>>| {
            if let Some(c) = chunk_from_stream(w, run, base.as_ref()) {
                *base = None;
                out.push(c);
            }
        };
        let choices = raw.get("choices").cloned().unwrap_or(json!([]));
        take(&json!({"choices": choices}), base);
        let mut events = 0;
        for ch in choices.as_array().into_iter().flatten() {
            let idx = ch.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let cs = snap["choices"].get(idx).cloned().unwrap_or(Value::Null);
            let d = ch.get("delta").cloned().unwrap_or(Value::Null);
            // (`content.delta` is skipped)
            if d.get("refusal").is_some_and(|v| !v.is_null()) && cs.pointer("/message/refusal").is_some_and(|v| !v.is_null()) {
                events += 1;
            }
            let tcs: Vec<Value> = d.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
            events += tcs.len();
            if let Some(lp) = ch.get("logprobs").filter(|l| l.is_object())
                && cs.get("logprobs").is_some_and(|l| !l.is_null())
            {
                if lp.get("content").is_some_and(truthy) && cs.pointer("/logprobs/content").is_some_and(truthy) {
                    events += 1;
                }
                if lp.get("refusal").is_some_and(truthy) && cs.pointer("/logprobs/refusal").is_some_and(truthy) {
                    events += 1;
                }
            }
            if cs.get("finish_reason").is_some_and(truthy) {
                events += self.content_done_events(&cs);
                if let Some(cur) = self.current_tool {
                    events += self.tool_done(cur);
                }
            }
            for tc in &tcs {
                let i = tc.get("index").and_then(Value::as_i64).unwrap_or(0);
                if self.current_tool != Some(i) {
                    events += self.content_done_events(&cs);
                    if let Some(cur) = self.current_tool {
                        events += self.tool_done(cur);
                    }
                }
                self.current_tool = Some(i);
            }
        }
        for _ in 0..events {
            take(&json!({}), base);
        }
        out
    }

    /// `_get_generation_chunk_from_completion(stream.get_final_completion())`.
    fn final_chunk(&self, run: &str, model: &str) -> Result<Option<Value>, Fail> {
        let Some(snap) = &self.snapshot else { return Ok(None) };
        let msgs = chat_result(snap, run, Map::new(), true)?;
        let Some(m) = msgs.into_iter().next() else { return Ok(None) };
        let mut c = empty_chunk(run);
        let mut ak = m["additional_kwargs"].as_object().cloned().unwrap_or_default();
        ak.shift_remove("tool_calls");
        c["additional_kwargs"] = Value::Object(ak);
        // usage only on an `AIMessage` (a snapshot without a role converts to a `ChatMessage`)
        let assistant = snap.pointer("/choices/0/message/role").and_then(Value::as_str) == Some("assistant");
        c["usage_metadata"] = if assistant { m.get("usage_metadata").cloned().unwrap_or(Value::Null) } else { Value::Null };
        // `llm_output` as the chunk's generation info
        let rm = m["response_metadata"].as_object().cloned().unwrap_or_default();
        let mut out = Map::new();
        out.insert("token_usage".into(), rm.get("token_usage").cloned().unwrap_or(Value::Null));
        out.insert("model_provider".into(), json!("openai"));
        out.insert("model_name".into(), snap.get("model").cloned().unwrap_or(json!(model)));
        out.insert("system_fingerprint".into(), snap.get("system_fingerprint").cloned().unwrap_or(json!("")));
        if let Some(id) = snap.get("id") {
            out.insert("id".into(), id.clone());
        }
        if let Some(t) = snap.get("service_tier").filter(|t| truthy(t)) {
            out.insert("service_tier".into(), t.clone());
        }
        c["response_metadata"] = Value::Object(out);
        Ok(Some(c))
    }
}

fn closing_chunk(id: &str, content: Value) -> Value {
    json!({
        "content": content, "additional_kwargs": {}, "response_metadata": {}, "type": "AIMessageChunk", "name": null,
        "id": id, "tool_calls": [], "invalid_tool_calls": [], "usage_metadata": null, "tool_call_chunks": [],
        "chunk_position": "last"
    })
}

/// Python truthiness of a JSON value.
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `json.dumps(v, separators=(",", ":"))`.
pub(crate) fn compact_json(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

/// Tool types `convert_to_openai_tool` returns unchanged.
const WELL_KNOWN_TOOLS: [&str; 12] =
    ["function", "file_search", "computer", "computer_use_preview", "code_interpreter", "mcp", "image_generation", "web_search_preview", "web_search", "tool_search", "apply_patch", "namespace"];

/// `_recursive_set_additional_properties_false`.
fn strictify(s: &mut Value) {
    let Some(o) = s.as_object_mut() else { return };
    if let Some(Value::Object(p)) = o.get("properties")
        && !p.is_empty()
    {
        let req: Vec<Value> = p.keys().map(|k| json!(k)).collect();
        o.insert("required".into(), Value::Array(req));
    }
    if o.contains_key("required") || o.get("properties").is_some_and(|p| !truthy(p)) || o.contains_key("additionalProperties") {
        o.insert("additionalProperties".into(), json!(false));
    }
    for k in ["anyOf", "allOf"] {
        if let Some(Value::Array(a)) = o.get_mut(k) {
            a.iter_mut().for_each(strictify);
        }
    }
    if let Some(Value::Object(p)) = o.get_mut("properties") {
        p.values_mut().for_each(strictify);
    }
    if let Some(i) = o.get_mut("items") {
        strictify(i);
    }
    for k in ["$defs", "definitions"] {
        if let Some(Value::Object(d)) = o.get_mut(k) {
            d.values_mut().for_each(strictify);
        }
    }
}

/// `convert_to_openai_function` for dict inputs (Anthropic tool, OpenAI function, JSON schema
/// with a `title`).
pub fn convert_to_openai_function(f: &Value, strict: Option<bool>) -> Result<Value, Fail> {
    let o = f.as_object().cloned().unwrap_or_default();
    let mut out = Map::new();
    if o.contains_key("name") && o.contains_key("input_schema") {
        out.insert("name".into(), o["name"].clone());
        out.insert("parameters".into(), o["input_schema"].clone());
        if let Some(d) = o.get("description") {
            out.insert("description".into(), d.clone());
        }
    } else if let Some(ts) = o.get("toolSpec") {
        out.insert("name".into(), ts["name"].clone());
        out.insert("parameters".into(), ts["inputSchema"]["json"].clone());
        if let Some(d) = ts.get("description") {
            out.insert("description".into(), d.clone());
        }
    } else if o.contains_key("name") {
        for (k, v) in &o {
            if matches!(k.as_str(), "name" | "description" | "parameters" | "strict") {
                out.insert(k.clone(), v.clone());
            }
        }
    } else if o.contains_key("title") {
        let mut rest = o.clone();
        out.insert("name".into(), rest.shift_remove("title").unwrap_or(Value::Null));
        if let Some(d) = rest.shift_remove("description") {
            out.insert("description".into(), d);
        }
        if !rest.is_empty() && rest.contains_key("properties") {
            out.insert("parameters".into(), Value::Object(rest));
        }
    } else if o.contains_key("type") || o.contains_key("properties") {
        return Err(fail(
            "ValueError",
            format!("Unsupported function\n\n{}\n\nTo use a JSON schema as a function, it must have a top-level 'title' key to be used as the function name.", py_repr(f)),
        ));
    } else {
        return Err(fail(
            "ValueError",
            format!("Unsupported function\n\n{}\n\nFunctions must be passed in as Dict, pydantic.BaseModel, or Callable. If they're a dict they must either be in OpenAI function format or valid JSON schema with top-level 'title' key.", py_repr(f)),
        ));
    }
    if let Some(s) = strict {
        if let Some(prev) = out.get("strict")
            && prev != &json!(s)
        {
            return Err(fail(
                "ValueError",
                format!("Tool/function already has a 'strict' key with value {} which is different from the explicit `strict` arg received strict={}.", py_repr(prev), if s { "True" } else { "False" }),
            ));
        }
        out.insert("strict".into(), json!(s));
        if s && let Some(p) = out.get_mut("parameters") {
            strictify(p);
        }
    }
    Ok(Value::Object(out))
}

/// `convert_to_openai_tool` for dict inputs.
pub fn convert_to_openai_tool(t: &Value, strict: Option<bool>) -> Result<Value, Fail> {
    if let Some(ty) = t.get("type").and_then(Value::as_str)
        && (WELL_KNOWN_TOOLS.contains(&ty) || ty.starts_with("web_search_preview"))
    {
        return Ok(t.clone());
    }
    Ok(json!({"type": "function", "function": convert_to_openai_function(t, strict)?}))
}

/// `_convert_to_openai_response_format(schema, strict=…)`.
pub fn convert_to_openai_response_format(schema: &Value, strict: Option<bool>) -> Result<Value, Fail> {
    let rf = if schema.get("json_schema").is_some() && schema.get("type").and_then(Value::as_str) == Some("json_schema") {
        schema.clone()
    } else if schema.get("name").is_some() && schema.get("schema").is_some() {
        json!({"type": "json_schema", "json_schema": schema})
    } else {
        let st = strict.or_else(|| schema.get("strict").and_then(Value::as_bool)).unwrap_or(false);
        let mut f = convert_to_openai_function(schema, Some(st))?;
        let o = f.as_object_mut().expect("object");
        let params = o.shift_remove("parameters").ok_or_else(|| fail("KeyError", "'parameters'"))?;
        o.insert("schema".into(), params);
        json!({"type": "json_schema", "json_schema": f})
    };
    if let Some(s) = strict
        && rf["json_schema"].get("strict") != Some(&json!(s))
        && schema.get("json_schema").and_then(|j| j.get("strict")).is_some()
    {
        return Err(fail(
            "ValueError",
            format!(
                "Output schema already has 'strict' value set to {} but 'strict' also passed in to with_structured_output as {}. Please make sure that 'strict' is only specified in one place.",
                py_repr(&schema["json_schema"]["strict"]),
                if s { "True" } else { "False" }
            ),
        ));
    }
    Ok(rf)
}

/// A bound tool as an OpenAI tool (`convert_to_openai_tool` of a tool whose args schema is
/// `parameters`: the schema's `title`/`description` dropped).
pub fn to_openai_tool(t: &ToolSpec, strict: Option<bool>) -> Value {
    let mut params = t.parameters.clone();
    if let Some(o) = params.as_object_mut() {
        o.shift_remove("title");
        o.shift_remove("description");
        o.entry("type").or_insert(json!("object"));
        o.entry("properties").or_insert(json!({}));
    }
    let mut f = Map::new();
    f.insert("name".into(), json!(t.name));
    f.insert("description".into(), json!(t.description));
    f.insert("parameters".into(), params);
    if let Some(s) = strict {
        f.insert("strict".into(), json!(s));
        if s && let Some(p) = f.get_mut("parameters") {
            strictify(p);
        }
    }
    json!({"type": "function", "function": f})
}

/// openai-python's `validate_input_tools` (`chat.completions.parse`): only strict function tools.
fn validate_input_tools(body: &Value) -> Result<(), Fail> {
    for t in body.get("tools").and_then(Value::as_array).into_iter().flatten() {
        let ty = t.get("type").and_then(Value::as_str).unwrap_or("");
        if ty != "function" {
            return Err(fail("ValueError", format!("Currently only `function` tool types support auto-parsing; Received `{ty}`")));
        }
        if t.pointer("/function/strict") != Some(&Value::Bool(true)) {
            let name = t.pointer("/function/name").and_then(Value::as_str).unwrap_or("");
            return Err(fail("ValueError", format!("`{name}` is not strict. Only `strict` function tools can be auto-parsed")));
        }
    }
    Ok(())
}

/// `bind_tools(tool_choice=…)` to the API value.
fn tool_choice_json(c: &Value, tool_names: &[String]) -> Option<Value> {
    if !truthy(c) {
        return None;
    }
    Some(match c {
        Value::String(s) if tool_names.iter().any(|n| n == s) => json!({"type": "function", "function": {"name": s}}),
        Value::String(s) if WELL_KNOWN_TOOLS.contains(&s.as_str()) => json!({"type": s}),
        Value::String(s) if s == "any" => json!("required"),
        Value::Bool(true) => json!("required"),
        other => other.clone(),
    })
}

impl Inner {
    fn bind_tools(&self, tools: &[ToolSpec]) -> Result<Bound, Fail> {
        self.bind_tools_with(tools, &[])
    }

    /// `bind_tools(tools + builtin)`: function tools, then the config's and the request's
    /// provider (dict) tools.
    fn bind_tools_with(&self, tools: &[ToolSpec], builtin: &[Value]) -> Result<Bound, Fail> {
        self.bind_call(tools, builtin, &Map::new())
    }

    /// `bind_tools(tools, tool_choice=…, strict=…, parallel_tool_calls=…, response_format=…,
    /// **kwargs)` for one call: the request's per-call keyword arguments `kw` (see
    /// [`ModelRequest::with_bind_kwargs`]) over the config's bind-time settings. Keys other than
    /// those four (and `stream_usage`) are request parameters, sent as given. Without tools or a
    /// `response_format`, the tool settings are not sent (`bind(**kwargs)`).
    fn bind_call(&self, tools: &[ToolSpec], builtin: &[Value], kw: &Map<String, Value>) -> Result<Bound, Fail> {
        let mut extra = Map::new();
        let mut stream_usage = None;
        for (k, v) in kw {
            match k.as_str() {
                "tool_choice" | "strict" | "parallel_tool_calls" | "response_format" => {}
                "stream_usage" => stream_usage = v.as_bool(),
                _ => {
                    extra.insert(k.clone(), v.clone());
                }
            }
        }
        let response_format = match kw.get("response_format") {
            Some(r) => Some(r).filter(|r| truthy(r)),
            None => self.cfg.response_format.as_ref(),
        };
        let mut strict = match kw.get("strict") {
            Some(v) => v.as_bool(),
            None => self.cfg.strict,
        };
        // Chat Completions requires every function tool to be strict with a `response_format`
        if response_format.is_some() && strict != Some(false) && self.cfg.use_responses_api != Some(true) {
            strict = Some(true);
        }
        let mut out: Vec<Value> = tools.iter().map(|t| to_openai_tool(t, strict)).collect();
        for b in self.cfg.builtin_tools.iter().chain(builtin) {
            out.push(convert_to_openai_tool(b, strict)?);
        }
        if out.is_empty() && response_format.is_none() {
            return Ok(Bound { extra, stream_usage, ..Default::default() });
        }
        let names: Vec<String> = out
            .iter()
            .filter_map(|t| t.pointer("/function/name").or_else(|| t.get("name")).and_then(Value::as_str).map(String::from))
            .collect();
        let tool_choice = match kw.get("tool_choice") {
            Some(c) => c.clone(),
            None => self.cfg.tool_choice.clone().unwrap_or(Value::Null),
        };
        if truthy(&tool_choice) && !matches!(tool_choice, Value::String(_) | Value::Bool(_) | Value::Object(_)) {
            return Err(fail(
                "ValueError",
                format!("Unrecognized tool_choice type. Expected str, bool or dict. Received: {}", py_repr(&tool_choice)),
            ));
        }
        let response_format = match response_format {
            Some(r) => {
                // `create_agent`'s `{"type": "json_schema", "json_schema": {"schema": …}}`
                let inner = r.get("json_schema").filter(|j| r.get("type").and_then(Value::as_str) == Some("json_schema") && j.get("schema").is_some());
                Some(match inner {
                    Some(j) => convert_to_openai_response_format(&j["schema"], j.get("strict").and_then(Value::as_bool))?,
                    None => convert_to_openai_response_format(r, strict)?,
                })
            }
            None => None,
        };
        Ok(Bound {
            send_tools: true,
            extra,
            tool_choice: tool_choice_json(&tool_choice, &names),
            parallel_tool_calls: match kw.get("parallel_tool_calls") {
                Some(v) => v.as_bool(),
                None => self.cfg.parallel_tool_calls,
            },
            tools: out,
            response_format,
            stream_usage,
        })
    }

    /// `with_structured_output`: what it binds, and the method.
    fn bind_structured(&self, schema: &Value, opts: &StructuredOutput) -> Result<(Bound, StructuredMethod), Fail> {
        let mut method = opts.method.unwrap_or(self.cfg.structured_method);
        let strict = opts.strict.or(self.cfg.strict);
        if strict.is_some() && method == StructuredMethod::JsonMode {
            return Err(fail("ValueError", "Argument `strict` is not supported with `method`='json_mode'"));
        }
        let m = &self.cfg.model;
        if method == StructuredMethod::JsonSchema && (m.starts_with("gpt-3") || m.starts_with("gpt-4-") || m == "gpt-4") {
            method = StructuredMethod::FunctionCalling;
        }
        Ok((
            match method {
                StructuredMethod::FunctionCalling => {
                    let tool = convert_to_openai_tool(schema, strict)?;
                    let name = tool.pointer("/function/name").cloned().unwrap_or(Value::Null);
                    Bound { tools: vec![tool], tool_choice: Some(json!({"type": "function", "function": {"name": name}})), parallel_tool_calls: Some(false), ..Default::default() }
                }
                StructuredMethod::JsonMode => Bound { response_format: Some(json!({"type": "json_object"})), ..Default::default() },
                StructuredMethod::JsonSchema => Bound {
                    response_format: Some(convert_to_openai_response_format(schema, strict)?),
                    tools: opts.tools.iter().map(|t| to_openai_tool(t, strict)).collect(),
                    ..Default::default()
                },
            },
            method,
        ))
    }

    /// `_default_params` (+ `ChatOpenAI`'s `max_completion_tokens` rename).
    fn default_params(&self, stream: bool) -> Map<String, Value> {
        let c = &self.cfg;
        let mut m = Map::new();
        m.insert("model".into(), json!(c.model));
        m.insert("stream".into(), json!(stream || c.streaming == Streaming::Always));
        let mut put = |k: &str, v: Option<Value>| {
            if let Some(v) = v {
                m.insert(k.into(), v);
            }
        };
        put("presence_penalty", c.presence_penalty.map(|x| json!(x)));
        put("frequency_penalty", c.frequency_penalty.map(|x| json!(x)));
        put("seed", c.seed.map(|x| json!(x)));
        put("top_p", c.top_p.map(|x| json!(x)));
        put("logprobs", c.logprobs.map(|x| json!(x)));
        put("top_logprobs", c.top_logprobs.map(|x| json!(x)));
        put("logit_bias", c.logit_bias.clone().map(Value::Object));
        put("stop", (!c.stop.is_empty()).then(|| json!(c.stop)));
        put("n", c.n.map(|x| json!(x)));
        put("temperature", c.temperature.map(|x| json!(x)));
        put("reasoning_effort", c.reasoning_effort.clone().map(Value::String));
        put("reasoning", c.reasoning.clone());
        put("verbosity", c.verbosity.clone().map(Value::String));
        put("context_management", c.context_management.clone());
        put("include", c.include.clone().map(|v| json!(v)));
        put("service_tier", c.service_tier.clone().map(Value::String));
        put("truncation", c.truncation.clone().map(Value::String));
        put("store", c.store.map(|x| json!(x)));
        put("max_completion_tokens", c.max_tokens.map(|x| json!(x)));
        for (k, v) in &c.model_kwargs {
            m.insert(k.clone(), v.clone());
        }
        m
    }

    /// `ChatOpenAI._use_responses_api(payload)`.
    fn use_responses(&self, payload: &Map<String, Value>) -> bool {
        let c = &self.cfg;
        if let Some(b) = c.use_responses_api {
            return b;
        }
        if c.context_management.is_some()
            || c.include.is_some()
            || c.reasoning.is_some()
            || c.truncation.is_some()
            || c.use_previous_response_id
            || responses::model_prefers_responses(&c.model)
            || (c.model.to_lowercase().starts_with("gpt-6") && payload.get("tools").is_some_and(truthy))
        {
            return true;
        }
        responses::payload_needs_responses(payload)
    }

    fn stream_usage(&self) -> bool {
        self.cfg
            .stream_usage
            .or_else(|| self.cfg.model_kwargs.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool))
            .unwrap_or(false)
    }

    /// `_get_request_payload` (+ the `openai` client's `extra_body` merge).
    fn prepare(&self, msgs: &[Value], bound: Bound, stream: bool) -> Result<PreparedRequest, Fail> {
        let mut p = self.default_params(stream);
        let stream_usage = bound.stream_usage;
        bound.into_map(&mut p);
        let responses = self.use_responses(&p);
        if stream && !responses && stream_usage.unwrap_or_else(|| self.stream_usage()) {
            p.insert("stream_options".into(), json!({"include_usage": true}));
        }
        let mut body = if responses {
            if self.cfg.use_previous_response_id {
                let (last, prev) = responses::last_messages(msgs);
                match prev {
                    Some(id) => {
                        p.insert("previous_response_id".into(), json!(id));
                        responses::construct_payload(&last, p)?
                    }
                    None => responses::construct_payload(msgs, p)?,
                }
            } else {
                responses::construct_payload(msgs, p)?
            }
        } else {
            if p.contains_key("response_format") {
                // `chat.completions.parse(...)`: `stream` is popped, the client sends `false`
                p.insert("stream".into(), json!(false));
            }
            let mut out = Vec::with_capacity(msgs.len());
            for m in msgs {
                out.push(Value::Object(convert_message_to_dict(m, false)?));
            }
            if self.cfg.model.len() > 1 && self.cfg.model.starts_with('o') && self.cfg.model.as_bytes()[1].is_ascii_digit() {
                for m in &mut out {
                    if m["role"] == "system" {
                        m["role"] = json!("developer");
                    }
                }
            }
            p.insert("messages".into(), Value::Array(out));
            if p.contains_key("response_format") {
                p
            } else {
                create_body_order(p)
            }
        };
        for (k, v) in &self.cfg.extra_body {
            body.insert(k.clone(), v.clone());
        }
        Ok(PreparedRequest { path: if responses { "/responses" } else { "/chat/completions" }, body: Value::Object(body) })
    }

    fn record(&self, ok: bool, started: Instant, first: Option<Duration>, usage: Option<&Value>, retries: usize) {
        let mut u = self.usage.lock().unwrap();
        u.calls += 1;
        u.retries += retries;
        if !ok {
            u.failed_calls += 1;
            return;
        }
        u.latencies.push(started.elapsed());
        if let Some(f) = first {
            u.first_chunk.push(f);
        }
        if let Some(us) = usage {
            u.input_tokens += us.get("prompt_tokens").or_else(|| us.get("input_tokens")).and_then(Value::as_u64).unwrap_or(0);
            u.output_tokens += us.get("completion_tokens").or_else(|| us.get("output_tokens")).and_then(Value::as_u64).unwrap_or(0);
            u.cost += us.get("cost").and_then(Value::as_f64).unwrap_or(0.0);
        }
    }

    /// The headers openai-python sends with one attempt: the client's (`Accept`, `Content-Type`,
    /// `User-Agent`, the platform `X-Stainless-*`, `X-Stainless-Async`, `Authorization`, `OpenAI-Organization`,
    /// then `default_headers`, which replace same-named ones), then the request's: the helper
    /// method of `chat.completions.parse` / `.stream` (a `response_format` on Chat Completions),
    /// `X-Stainless-Raw-Response` (langchain-openai reads raw responses for every non-streamed
    /// call, and for streamed ones with `include_response_headers` unless a `response_format`
    /// streams through `beta.chat.completions.stream`), `X-Stainless-Retry-Count` and
    /// `X-Stainless-Read-Timeout` (a configured timeout).
    fn request_headers(&self, req: &PreparedRequest, attempt: usize) -> Vec<(String, String)> {
        fn set(h: &mut Vec<(String, String)>, k: &str, v: String) {
            match h.iter_mut().find(|(n, _)| n.eq_ignore_ascii_case(k)) {
                Some(e) => e.1 = v,
                None => h.push((k.to_string(), v)),
            }
        }
        let mut h: Vec<(String, String)> = vec![("accept".into(), "application/json".into()), ("content-type".into(), "application/json".into())];
        h.extend(client_headers(self.cfg.async_client).into_iter().map(|(k, v)| (k.to_string(), v)));
        if let Some(k) = &self.key {
            h.push(("authorization".into(), format!("Bearer {k}")));
        }
        if let Some(o) = &self.cfg.organization {
            set(&mut h, "OpenAI-Organization", o.clone());
        }
        for (k, v) in &self.cfg.default_headers {
            set(&mut h, k, v.clone());
        }
        let stream = req.body.get("stream") == Some(&Value::Bool(true));
        let parse = req.path != "/responses" && req.body.get("response_format").is_some();
        if parse {
            let helper = if stream { "chat.completions.stream" } else { "chat.completions.parse" };
            set(&mut h, "x-stainless-helper-method", helper.into());
        }
        if !stream || (self.cfg.include_response_headers && !parse) {
            set(&mut h, "x-stainless-raw-response", "true".into());
        }
        set(&mut h, "x-stainless-retry-count", attempt.to_string());
        if let Some(t) = self.cfg.timeout {
            set(&mut h, "x-stainless-read-timeout", py_repr(&json!(t.as_secs_f64())));
        }
        h
    }

    /// POST with openai-python's retry policy: the successful response and the retries taken.
    async fn send(&self, req: &PreparedRequest) -> Result<(reqwest::Response, usize), Fail> {
        let url = format!("{}{}", self.cfg.base_url.trim_end_matches('/'), req.path);
        let bytes = serde_json::to_vec(&req.body).map_err(|e| fail("TypeError", e.to_string()))?;
        let max = self.cfg.max_retries;
        let mut attempt = 0;
        loop {
            let remaining = max - attempt;
            let mut rb = self.http.post(&url);
            for (k, v) in self.request_headers(req, attempt) {
                rb = rb.header(k, v);
            }
            match rb.body(bytes.clone()).send().await {
                Err(e) => {
                    if remaining > 0 {
                        tokio::time::sleep(retry_delay(attempt, None)).await;
                        attempt += 1;
                        continue;
                    }
                    return Err(if e.is_timeout() {
                        fail("OpenAITimeoutError", "Request timed out.")
                    } else {
                        fail("OpenAIConnectionError", "Connection error.")
                    });
                }
                Ok(resp) if !resp.status().is_success() => {
                    if remaining > 0 && should_retry(&resp) {
                        let d = retry_delay(attempt, Some(resp.headers()));
                        drop(resp);
                        tokio::time::sleep(d).await;
                        attempt += 1;
                        continue;
                    }
                    return Err(status_error(resp).await);
                }
                Ok(resp) => return Ok((resp, attempt)),
            }
        }
    }

    fn headers_meta(&self, resp: &reqwest::Response) -> Map<String, Value> {
        let mut m = Map::new();
        if self.cfg.include_response_headers {
            let h: Map<String, Value> = resp.headers().iter().map(|(k, v)| (k.as_str().to_string(), json!(v.to_str().unwrap_or("")))).collect();
            m.insert("headers".into(), Value::Object(h));
        }
        m
    }

    /// Non-streamed call: every generation (`_generate` + `_generate_with_cache` metadata).
    async fn generate(&self, msgs: &[Value], bound: Bound, run: &str, structured: bool) -> Result<Vec<Value>, Fail> {
        let req = self.prepare(msgs, bound, false)?;
        if req.path != "/responses" && req.body.get("response_format").is_some() {
            validate_input_tools(&req.body)?;
        }
        let started = Instant::now();
        let work = async {
            let (resp, retries) = self.send(&req).await?;
            let meta = self.headers_meta(&resp);
            let text = resp.text().await.map_err(|e| fail("OpenAIConnectionError", format!("Connection error: {}", e.without_url())))?;
            let raw: Value = serde_json::from_str(&text).map_err(|e| fail("APIResponseValidationError", format!("{e}: {}", text.chars().take(500).collect::<String>())))?;
            Ok::<_, Fail>((raw, meta, retries))
        };
        let res = match self.cfg.timeout {
            Some(t) => tokio::time::timeout(t, work).await.unwrap_or_else(|_| Err(fail("OpenAITimeoutError", "Request timed out."))),
            None => work.await,
        };
        let (raw, meta, retries) = match res {
            Ok(x) => x,
            Err(e) => {
                self.record(false, started, None, None, 0);
                return Err(e);
            }
        };
        let out = if req.path == "/responses" {
            responses::result_message(&raw, structured, &meta).map(|m| vec![m])
        } else {
            chat_result(&raw, run, meta, req.body.get("response_format").is_some())
        };
        self.record(out.is_ok(), started, None, raw.get("usage"), retries);
        out
    }

    /// Streamed call: each chunk (with LangChain's metadata merge and run id) goes to `emit`;
    /// returns the merged message.
    async fn stream(&self, msgs: &[Value], bound: Bound, run: &str, emit: &mut (dyn FnMut(Value) + Send)) -> Result<Value, Fail> {
        let mut req = self.prepare(msgs, bound, true)?;
        // `beta.chat.completions.stream(**payload)` sends `stream: true` itself
        if req.path != "/responses" && req.body.get("response_format").is_some()
            && let Some(o) = req.body.as_object_mut()
        {
            o.insert("stream".into(), json!(true));
        }
        let started = Instant::now();
        let mut first = None;
        let mut usage = None;
        let mut retries = 0;
        let is_responses = req.path == "/responses";
        // a `response_format` streams through `beta.chat.completions.stream` (typed events)
        let mut beta = (!is_responses && req.body.get("response_format").is_some()).then(BetaStream::default);
        let work = async {
            let (resp, r) = self.send(&req).await?;
            retries = r;
            let mut base = Some(self.headers_meta(&resp)).filter(|m| !m.is_empty());
            let mut sse = Sse::default();
            let mut body = resp.bytes_stream();
            let mut acc: Option<Value> = None;
            let mut state = responses::StreamState::new();
            let mut on_event = |data: &str, event: Option<&str>| -> Result<bool, Fail> {
                if data.starts_with("[DONE]") {
                    return Ok(false);
                }
                if !is_responses
                    && beta.is_none()
                    && event != Some("error")
                    && let Some(chunk) = text_delta_chunk(data, run, base.as_ref())
                {
                    if first.is_none() {
                        first = Some(started.elapsed());
                    }
                    base = None;
                    push_chunk(&mut acc, chunk, emit)?;
                    return Ok(true);
                }
                let raw: Value = serde_json::from_str(data).map_err(|e| fail("APIError", format!("invalid stream event: {e}")))?;
                if event == Some("error") || (!is_responses && raw.get("error").is_some_and(truthy)) {
                    let e = raw.get("error").unwrap_or(&raw);
                    let msg = e.get("message").and_then(Value::as_str).unwrap_or("An error occurred during streaming").to_string();
                    let code = e.get("code").and_then(Value::as_str);
                    let ty = e.get("type").and_then(Value::as_str);
                    let server = code == Some("server_error") || ty == Some("server_error");
                    if !is_responses || event == Some("error") && raw.get("type").is_none() {
                        return Err(fail(if server { "OpenAIStreamServerError" } else { "APIError" }, msg));
                    }
                }
                if first.is_none() {
                    first = Some(started.elapsed());
                }
                if let Some(b) = beta.as_mut() {
                    if let Some(u) = raw.get("usage").filter(|u| u.is_object()) {
                        usage = Some(u.clone());
                    }
                    for mut chunk in b.chunks(&raw, run, &mut base) {
                        if chunk["id"].is_null() {
                            chunk["id"] = json!(run);
                        }
                        push_chunk(&mut acc, chunk, emit)?;
                    }
                    return Ok(true);
                }
                let chunk = if is_responses {
                    if let Some(u) = raw.pointer("/response/usage").filter(|u| u.is_object()) {
                        usage = Some(u.clone());
                    }
                    state.convert(&raw, false, base.take().unwrap_or_default())?
                } else {
                    if let Some(u) = raw.get("usage").filter(|u| u.is_object()) {
                        usage = Some(u.clone());
                    }
                    let c = chunk_from_stream(&raw, run, base.as_ref());
                    if c.is_some() {
                        base = None;
                    }
                    c
                };
                let Some(mut chunk) = chunk else { return Ok(true) };
                if chunk["id"].is_null() {
                    chunk["id"] = json!(run);
                }
                push_chunk(&mut acc, chunk, emit)?;
                Ok(true)
            };
            'outer: while let Some(bytes) = body.next().await {
                let bytes = bytes.map_err(|e| if e.is_timeout() { fail("OpenAITimeoutError", "Request timed out.") } else { fail("OpenAIConnectionError", "Connection error.") })?;
                for ev in sse.push(&bytes) {
                    if !on_event(&ev.data, ev.event.as_deref())? {
                        break 'outer;
                    }
                }
            }
            for ev in sse.finish() {
                if !on_event(&ev.data, ev.event.as_deref())? {
                    break;
                }
            }
            drop(on_event);
            // `get_final_completion()` → `_get_generation_chunk_from_completion`
            if let Some(b) = beta.as_ref()
                && let Some(chunk) = b.final_chunk(run, &self.cfg.model)?
            {
                push_chunk(&mut acc, chunk, emit)?;
            }
            let empty = if is_responses { json!([]) } else { json!("") };
            Ok::<_, Fail>(chunk_to_message(acc.unwrap_or_else(|| {
                let mut c = closing_chunk(run, empty);
                c["chunk_position"] = Value::Null;
                c
            })))
        };
        let res = match self.cfg.timeout {
            Some(t) => tokio::time::timeout(t, work).await.unwrap_or_else(|_| Err(fail("OpenAITimeoutError", "Request timed out."))),
            None => work.await,
        };
        self.record(res.is_ok(), started, first, usage.as_ref(), retries);
        res
    }

    fn should_stream(&self, req: &ModelRequest) -> bool {
        match self.cfg.streaming {
            Streaming::Auto => req.streaming(),
            Streaming::Always => true,
            Streaming::Never => false,
        }
    }

    async fn structured(&self, msgs: Vec<Value>, schema: &Value, opts: &StructuredOutput) -> Result<Value, Fail> {
        self.structured_req(ModelRequest::new(msgs, Vec::new()), schema, opts).await
    }

    /// `with_structured_output(...)` as a chat-model run of `req`: streamed (and its chunks on
    /// the `messages` stream) when the caller streams, as LangChain's `_should_stream` decides.
    async fn structured_req(&self, req: ModelRequest, schema: &Value, opts: &StructuredOutput) -> Result<Value, Fail> {
        let (bound, method) = self.bind_structured(schema, opts)?;
        let tool_name = bound.tools.first().and_then(|t| t.pointer("/function/name")).and_then(Value::as_str).map(String::from);
        let run = format!("lc_run--{}", req.run_id());
        let mut raw = if self.should_stream(&req) {
            let r = req.stream_handle();
            self.stream(&req.messages, bound, &run, &mut move |c| r.emit_chunk(c)).await?
        } else {
            self.generate(&req.messages, bound, &run, true).await?.into_iter().next().unwrap_or(Value::Null)
        };
        req.emit_final(&mut raw);
        let parsed = parse_structured(&raw, method, tool_name.as_deref());
        if opts.include_raw {
            return Ok(match parsed {
                Ok(v) => json!({"raw": raw, "parsed": v, "parsing_error": null}),
                Err(e) => json!({"raw": raw, "parsing_error": {"type": e.kind(), "message": fail_message(&e)}, "parsed": null}),
            });
        }
        parsed
    }
}

fn fail_message(e: &Fail) -> String {
    match e {
        Fail::Py(_, m) => m.clone(),
        other => other.repr(),
    }
}

/// The parser chain of `with_structured_output`: refusal check, then the method's parser.
fn parse_structured(msg: &Value, method: StructuredMethod, tool_name: Option<&str>) -> Result<Value, Fail> {
    // `_raise_on_refusal`
    if let Some(r) = msg.pointer("/additional_kwargs/refusal").filter(|r| truthy(r)) {
        return Err(fail("OpenAIRefusalError", r.as_str().map(String::from).unwrap_or_else(|| py_repr(r))));
    }
    if let Some(Value::Array(blocks)) = msg.get("content")
        && let Some(b) = blocks.iter().find(|b| b.get("type").and_then(Value::as_str) == Some("refusal"))
    {
        return Err(fail("OpenAIRefusalError", b.get("refusal").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("Model refused to produce the requested output").to_string()));
    }
    let fr = msg.pointer("/response_metadata/finish_reason").and_then(Value::as_str);
    let ir = msg.pointer("/response_metadata/incomplete_details/reason").and_then(Value::as_str);
    if fr == Some("content_filter") || ir == Some("content_filter") {
        return Err(fail("OpenAIRefusalError", "Model output was stopped by a content filter"));
    }
    match method {
        StructuredMethod::FunctionCalling => {
            let name = tool_name.unwrap_or("");
            Ok(messages::tool_calls(msg).into_iter().find(|c| c.name == name).map(|c| c.args).unwrap_or(Value::Null))
        }
        _ => {
            let text = message_text(msg);
            let t = text.trim();
            match pyjson::parse_json_markdown(t) {
                Ok(v) => Ok(v.unwrap_or(Value::Null)),
                Err(_) => Err(fail(
                    "OutputParserException",
                    format!("Invalid json output: {t}\nFor troubleshooting, visit: https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE "),
                )),
            }
        }
    }
}

/// `BaseMessage.text`: string content, or the text of its text blocks.
pub fn message_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(bs)) => bs
            .iter()
            .filter_map(|b| match b {
                Value::String(s) => Some(s.clone()),
                Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => o.get("text").and_then(Value::as_str).map(String::from),
                _ => None,
            })
            .collect(),
        _ => String::new(),
    }
}

impl ChatModel for ChatOpenAi {
    fn invoke(&self, mut req: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let inner = self.inner.clone();
        req.extend_metadata(&self.ls_params());
        Box::pin(async move {
            let bound = inner.bind_call(&req.tools, req.builtin_tools(), &req.bind_kwargs)?;
            let run = format!("lc_run--{}", req.run_id());
            let mut out = if inner.should_stream(&req) {
                let r = req.stream_handle();
                inner.stream(&req.messages, bound, &run, &mut move |c| r.emit_chunk(c)).await?
            } else {
                inner.generate(&req.messages, bound, &run, false).await?.into_iter().next().unwrap_or(Value::Null)
            };
            // `on_llm_end`: close the streamed message (or emit the unstreamed one whole)
            req.emit_final(&mut out);
            Ok(out)
        })
    }

    fn invoke_structured(&self, msgs: Vec<Value>, schema: Value) -> BoxFut<Result<Value, Fail>> {
        let inner = self.inner.clone();
        Box::pin(async move { inner.structured(msgs, &schema, &StructuredOutput::default()).await })
    }

    fn invoke_structured_with(&self, mut req: ModelRequest, schema: Value, opts: StructuredOptions) -> BoxFut<Result<Value, Fail>> {
        let inner = self.inner.clone();
        req.extend_metadata(&self.ls_params());
        Box::pin(async move {
            let o = StructuredOutput {
                method: opts.method.as_deref().map(StructuredMethod::parse).transpose()?,
                include_raw: opts.include_raw,
                strict: opts.strict,
                tools: opts.tools,
            };
            inner.structured_req(req, &schema, &o).await
        })
    }

    fn profile(&self) -> Option<Map<String, Value>> {
        ChatOpenAi::profile(self)
    }

    fn bind_tools(&self, tools: &[ToolSpec]) -> Result<(), Fail> {
        for t in tools {
            let ok = !t.name.is_empty() && t.name.len() <= 64 && t.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
            if !ok {
                return Err(fail("ValueError", format!("invalid tool name for OpenAI: {:?} (must match ^[a-zA-Z0-9_-]{{1,64}}$)", t.name)));
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------ HTTP: retries and errors

/// `_parse_retry_after_header` (seconds; dates are not parsed).
fn retry_after(h: &reqwest::header::HeaderMap) -> Option<f64> {
    for (name, div) in [("retry-after-ms", 1000.0), ("retry-after", 1.0)] {
        if let Some(v) = h.get(name).and_then(|v| v.to_str().ok())
            && let Ok(d) = v.trim().parse::<f64>()
        {
            return Some(if d.is_infinite() && !matches!(v.trim().to_lowercase().as_str(), "inf" | "+inf" | "infinity" | "+infinity") { 121.0 } else { d / div });
        }
    }
    None
}

/// `_should_retry`.
fn should_retry(resp: &reqwest::Response) -> bool {
    if let Some(ra) = retry_after(resp.headers())
        && ra.is_finite()
        && ra > 120.0
    {
        return false;
    }
    match resp.headers().get("x-should-retry").and_then(|v| v.to_str().ok()) {
        Some("true") => return true,
        Some("false") => return false,
        _ => {}
    }
    let s = resp.status().as_u16();
    matches!(s, 408 | 409 | 429) || s >= 500
}

/// `_calculate_retry_timeout`.
fn retry_delay(retries_taken: usize, h: Option<&reqwest::header::HeaderMap>) -> Duration {
    if let Some(ra) = h.and_then(retry_after)
        && ra.is_finite()
        && ra > 0.0
        && ra <= 120.0
    {
        return Duration::from_secs_f64(ra);
    }
    let sleep = (0.5 * 2f64.powi(retries_taken.min(1000) as i32)).min(8.0);
    let rand = (uuid::Uuid::new_v4().as_u128() >> 64) as f64 / u64::MAX as f64;
    Duration::from_secs_f64((sleep * (1.0 - 0.25 * rand)).max(0.0))
}

/// `_make_status_error_from_response` + langchain-openai's error classes.
async fn status_error(resp: reqwest::Response) -> Fail {
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    let t = text.trim();
    // the body's `error.message` only (the body itself stays on the exception)
    let mut msg = format!("Error code: {status}");
    if let Ok(body) = serde_json::from_str::<Value>(t) {
        let e = body.get("error").filter(|_| body.is_object()).unwrap_or(&body);
        if let Some(m) = e.get("message").and_then(Value::as_str).filter(|m| !m.is_empty()) {
            msg.push_str(" - ");
            msg.push_str(m);
        }
    }
    let kind = match status {
        400 if ["context_length_exceeded", "Input tokens exceed the configured limit", "prompt is too long", "ContextWindowExceededError"].iter().any(|s| msg.contains(s)) => {
            "OpenAIContextOverflowError"
        }
        400 => "OpenAIInvalidRequestError",
        _ if msg.contains("exceeds the context window") => "OpenAIAPIContextOverflowError",
        401 => "OpenAIAuthenticationError",
        403 => "OpenAIPermissionDeniedError",
        404 => "OpenAIModelNotFoundError",
        409 => "ConflictError",
        422 => "UnprocessableEntityError",
        429 => "OpenAIRateLimitError",
        s if s >= 500 => "OpenAIAPIError",
        _ => "APIStatusError",
    };
    fail(kind, msg)
}

/// A server-sent event.
struct SseEvent {
    event: Option<String>,
    data: String,
}

/// Incremental SSE decoder (the `openai` client's `SSEDecoder`).
#[derive(Default)]
struct Sse {
    buf: String,
    event: Option<String>,
    data: Option<String>,
}

impl Sse {
    fn line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            if self.data.is_some() || self.event.is_some() {
                out.push(SseEvent { event: self.event.take(), data: self.data.take().unwrap_or_default() });
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = Some(value.to_string()),
            "data" => match &mut self.data {
                Some(d) => {
                    d.push('\n');
                    d.push_str(value);
                }
                None => self.data = Some(value.to_string()),
            },
            _ => {}
        }
    }

    fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        let mut buf = std::mem::take(&mut self.buf);
        buf.push_str(&String::from_utf8_lossy(bytes));
        let mut out = Vec::new();
        let mut start = 0;
        while let Some(p) = buf[start..].find('\n') {
            let line = &buf[start..start + p];
            self.line(line.strip_suffix('\r').unwrap_or(line), &mut out);
            start += p + 1;
        }
        buf.drain(..start);
        self.buf = buf;
        out
    }

    fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        if !rest.is_empty() {
            self.line(rest.trim_end_matches('\r'), &mut out);
        }
        self.line("", &mut out);
        out
    }
}

// ------------------------------------------------------------------------------ request mapping

/// `convert_to_openai_image_block` / `convert_to_openai_data_block` for standard data blocks.
fn data_block(b: &Value, responses: bool) -> Result<Value, Fail> {
    let ty = b.get("type").and_then(Value::as_str).unwrap_or("");
    let v0 = b.get("source_type").is_some();
    let base64 = if v0 { b.get("data").filter(|_| b["source_type"] == "base64") } else { b.get("base64") };
    let mime = b.get("mime_type").and_then(Value::as_str).unwrap_or("");
    match ty {
        "image" => {
            let url = if let Some(u) = b.get("url").and_then(Value::as_str) {
                u.to_string()
            } else if let Some(d) = base64.and_then(Value::as_str) {
                format!("data:{mime};base64,{d}")
            } else if let Some(id) = b.get("file_id").or_else(|| b.get("id").filter(|_| v0)) {
                return Ok(if responses { json!({"type": "input_image", "file_id": id}) } else { json!({"type": "file", "file": {"file_id": id}}) });
            } else {
                return Err(fail("ValueError", "Keys base64, url, or file_id required for image blocks."));
            };
            let detail = b.get("detail").or_else(|| b.pointer("/extras/detail")).filter(|d| truthy(d));
            Ok(if responses {
                let mut o = json!({"type": "input_image", "image_url": url});
                if let Some(d) = detail {
                    o["detail"] = d.clone();
                }
                o
            } else {
                let mut iu = json!({"url": url});
                if let Some(d) = detail {
                    iu["detail"] = d.clone();
                }
                json!({"type": "image_url", "image_url": iu})
            })
        }
        "file" => {
            let block = if let Some(d) = base64.and_then(Value::as_str) {
                let name = b.get("filename").or_else(|| b.pointer("/extras/filename")).or_else(|| b.pointer("/metadata/filename")).cloned().unwrap_or(json!("LC_AUTOGENERATED"));
                json!({"type": "file", "file": {"file_data": format!("data:{mime};base64,{d}"), "filename": name}})
            } else if let Some(id) = b.get("file_id").or_else(|| b.get("id").filter(|_| v0)) {
                json!({"type": "file", "file": {"file_id": id}})
            } else if let Some(u) = b.get("url") {
                if !responses {
                    return Err(fail("ValueError", "OpenAI Chat Completions does not support file URLs."));
                }
                return Ok(json!({"type": "input_file", "file_url": u}));
            } else {
                return Err(fail("ValueError", "Keys base64, url, or file_id required for file blocks."));
            };
            Ok(if responses {
                let mut o = Map::new();
                o.insert("type".into(), json!("input_file"));
                o.extend(block["file"].as_object().cloned().unwrap_or_default());
                Value::Object(o)
            } else {
                block
            })
        }
        "audio" => match base64.and_then(Value::as_str) {
            Some(d) => Ok(json!({"type": "input_audio", "input_audio": {"data": d, "format": mime.rsplit('/').next().unwrap_or("")}})),
            None => Err(fail("ValueError", "Key base64 is required for audio blocks.")),
        },
        other => Err(fail("ValueError", format!("Block of type {other} is not supported."))),
    }
}

/// `is_data_content_block`.
fn is_data_block(b: &Map<String, Value>) -> bool {
    let ty = b.get("type").and_then(Value::as_str).unwrap_or("");
    if !matches!(ty, "image" | "video" | "audio" | "text-plain" | "file" | "text") {
        return false;
    }
    if ["url", "base64", "file_id", "text"].iter().any(|k| b.contains_key(*k)) {
        return !(ty == "text" && !b.contains_key("source_type"));
    }
    match b.get("source_type").and_then(Value::as_str) {
        Some("url") => b.contains_key("url"),
        Some("base64") => b.contains_key("data"),
        Some("id") => b.contains_key("id"),
        Some("text") => b.contains_key("url"),
        _ => false,
    }
}

/// `_format_message_content`.
fn format_content(c: &Value, responses: bool, role: &str) -> Result<Value, Fail> {
    let Value::Array(parts) = c else { return Ok(c.clone()) };
    if parts.is_empty() {
        return Ok(c.clone());
    }
    let is_ai = role.starts_with("ai");
    let mut out = Vec::new();
    for p in parts {
        let Value::Object(o) = p else {
            out.push(p.clone());
            continue;
        };
        let ty = o.get("type").and_then(Value::as_str);
        if matches!(ty, Some("tool_use" | "thinking" | "reasoning_content")) || (!responses && matches!(ty, Some("function_call" | "code_interpreter_call"))) {
            continue;
        }
        let with_bp = |mut f: Value| {
            if let Some(bp) = o.get("prompt_cache_breakpoint").or_else(|| o.get("extras").and_then(|e| e.get("prompt_cache_breakpoint"))) {
                f["prompt_cache_breakpoint"] = bp.clone();
            }
            f
        };
        if is_data_block(o) && !(responses && is_ai) {
            out.push(with_bp(data_block(p, responses)?));
        } else if ty == Some("text") && o.contains_key("text") && o.get("extras").and_then(|e| e.get("prompt_cache_breakpoint")).is_some() {
            out.push(with_bp(json!({"type": "text", "text": o["text"]})));
        } else if ty == Some("image") && o.get("source").is_some_and(Value::is_object) {
            let s = &o["source"];
            match s.get("type").and_then(Value::as_str) {
                Some("base64") if s.get("media_type").is_some_and(truthy) && s.get("data").is_some_and(truthy) => out.push(json!({
                    "type": "image_url", "image_url": {"url": format!("data:{};base64,{}", s["media_type"].as_str().unwrap_or(""), s["data"].as_str().unwrap_or(""))}
                })),
                Some("url") if s.get("url").is_some_and(truthy) => out.push(json!({"type": "image_url", "image_url": {"url": s["url"]}})),
                _ => {}
            }
        } else {
            out.push(p.clone());
        }
    }
    Ok(Value::Array(out))
}

/// `_sanitize_chat_completions_content`.
fn sanitize_tool_content(c: Value) -> Value {
    match c {
        Value::Array(bs) => Value::Array(
            bs.into_iter()
                .map(|b| {
                    if b.get("type").and_then(Value::as_str) == Some("text") && b.get("text").is_some() {
                        let mut n = json!({"type": "text", "text": b["text"]});
                        if let Some(bp) = b.get("prompt_cache_breakpoint") {
                            n["prompt_cache_breakpoint"] = bp.clone();
                        }
                        n
                    } else {
                        b
                    }
                })
                .collect(),
        ),
        other => other,
    }
}

/// `_lc_tool_call_to_openai_tool_call` / `_lc_invalid_tool_call_to_openai_tool_call`.
fn openai_tool_call(tc: &Value, invalid: bool) -> Value {
    let args = if invalid {
        tc.get("args").cloned().unwrap_or(Value::Null)
    } else {
        json!(quantum_agent::pycompat::py_json_dumps(tc.get("args").unwrap_or(&json!({}))))
    };
    json!({"type": "function", "id": tc.get("id"), "function": {"name": tc.get("name"), "arguments": args}})
}

/// `_convert_message_to_dict(message, api=…)` for a LangChain message dict.
pub fn convert_message_to_dict(m: &Value, responses: bool) -> Result<Map<String, Value>, Fail> {
    let ty = messages::msg_type(m);
    let content = m.get("content").cloned().unwrap_or(json!(""));
    let mut d = Map::new();
    d.insert("content".into(), format_content(&content, responses, ty)?);
    let ak = m.get("additional_kwargs").and_then(Value::as_object);
    if let Some(n) = m.get("name").filter(|n| !n.is_null()).or_else(|| ak.and_then(|a| a.get("name")).filter(|n| !n.is_null())) {
        d.insert("name".into(), n.clone());
    }
    match ty {
        "chat" => {
            d.insert("role".into(), m.get("role").cloned().unwrap_or(Value::Null));
        }
        "human" => {
            d.insert("role".into(), json!("user"));
        }
        "ai" => {
            d.insert("role".into(), json!("assistant"));
            let tcs = m.get("tool_calls").and_then(Value::as_array).filter(|a| !a.is_empty());
            let itcs = m.get("invalid_tool_calls").and_then(Value::as_array).filter(|a| !a.is_empty());
            if tcs.is_some() || itcs.is_some() {
                let calls: Vec<Value> = tcs.into_iter().flatten().map(|c| openai_tool_call(c, false)).chain(itcs.into_iter().flatten().map(|c| openai_tool_call(c, true))).collect();
                d.insert("tool_calls".into(), Value::Array(calls));
            } else if let Some(Value::Array(raw)) = ak.and_then(|a| a.get("tool_calls")) {
                let calls = raw
                    .iter()
                    .map(|c| Value::Object(c.as_object().into_iter().flatten().filter(|(k, _)| matches!(k.as_str(), "id" | "type" | "function")).map(|(k, v)| (k.clone(), v.clone())).collect()))
                    .collect();
                d.insert("tool_calls".into(), Value::Array(calls));
            } else if let Some(fc) = ak.and_then(|a| a.get("function_call")) {
                d.insert("function_call".into(), fc.clone());
            }
            if (d.contains_key("function_call") || d.contains_key("tool_calls")) && !truthy(&d["content"]) {
                d.insert("content".into(), Value::Null);
            }
            let mut audio = None;
            if !responses && let Value::Array(bs) = &content {
                for b in bs {
                    if b.get("type").and_then(Value::as_str) == Some("audio")
                        && let Some(id) = b.get("id").filter(|i| truthy(i))
                    {
                        audio = Some(json!({"id": id}));
                    }
                }
            }
            if audio.is_none()
                && let Some(a) = ak.and_then(|a| a.get("audio"))
            {
                audio = Some(match a.get("id") {
                    Some(id) => json!({"id": id}),
                    None => a.clone(),
                });
            }
            if let Some(a) = audio.filter(truthy) {
                d.insert("audio".into(), a);
            }
        }
        "system" => {
            d.insert("role".into(), ak.and_then(|a| a.get("__openai_role__")).cloned().unwrap_or(json!("system")));
        }
        "function" => {
            d.insert("role".into(), json!("function"));
        }
        "tool" => {
            let c = sanitize_tool_content(d.shift_remove("content").unwrap_or(json!("")));
            let mut t = Map::new();
            t.insert("content".into(), c);
            t.insert("role".into(), json!("tool"));
            t.insert("tool_call_id".into(), m.get("tool_call_id").cloned().unwrap_or(Value::Null));
            return Ok(t);
        }
        other => return Err(fail("TypeError", format!("Got unknown type {other}"))),
    }
    Ok(d)
}

/// LangChain message dicts to Chat Completions messages (`_convert_message_to_dict`).
pub fn to_openai_messages(msgs: &[Value]) -> Vec<Value> {
    msgs.iter().filter_map(|m| convert_message_to_dict(m, false).ok().map(Value::Object)).collect()
}

// ------------------------------------------------------------------------------ response mapping

fn typed(v: Option<&Value>, fields: &[&str], nested: &[(&str, &[&str])]) -> Value {
    let Some(Value::Object(o)) = v else { return v.cloned().unwrap_or(Value::Null) };
    let mut m = Map::new();
    for f in fields {
        let x = o.get(*f).cloned().unwrap_or(Value::Null);
        let x = match nested.iter().find(|(n, _)| n == f) {
            Some((_, nf)) if x.is_object() => typed(Some(&x), nf, &[]),
            _ => x,
        };
        m.insert((*f).into(), x);
    }
    for (k, x) in o {
        if !m.contains_key(k) {
            m.insert(k.clone(), x.clone());
        }
    }
    Value::Object(m)
}

/// `str()` of a pydantic model given as its dump: `k=repr(v)` pairs, nested models (named in
/// `models`) as `Name(k=v, …)`.
pub fn pydantic_str(v: &Value, models: &[(&str, &str)]) -> String {
    let Some(o) = v.as_object() else { return py_repr(v) };
    o.iter()
        .map(|(k, x)| {
            let r = match (models.iter().find(|(n, _)| n == k), x) {
                (Some((_, name)), Value::Object(inner)) => {
                    format!("{name}({})", inner.iter().map(|(a, b)| format!("{a}={}", py_repr(b))).collect::<Vec<_>>().join(", "))
                }
                _ => py_repr(x),
            };
            format!("{k}={r}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `CompletionUsage.model_dump()`: the SDK's fields (unset ones `None`) and the extras.
pub fn typed_usage(u: &Value) -> Value {
    typed(
        Some(u),
        &["completion_tokens", "prompt_tokens", "total_tokens", "completion_tokens_details", "prompt_tokens_details"],
        &[
            ("completion_tokens_details", &["accepted_prediction_tokens", "audio_tokens", "reasoning_tokens", "rejected_prediction_tokens", "text_tokens"]),
            ("prompt_tokens_details", &["audio_tokens", "cache_write_tokens", "cached_tokens", "image_tokens", "text_tokens"]),
        ],
    )
}

/// `ChoiceLogprobs.model_dump()`.
pub fn typed_logprobs(l: &Value) -> Value {
    if !l.is_object() {
        return l.clone();
    }
    let tok = |t: &Value| {
        let mut x = typed(Some(t), &["token", "bytes", "logprob", "top_logprobs"], &[]);
        if let Some(Value::Array(tops)) = x.get("top_logprobs").cloned() {
            x["top_logprobs"] = Value::Array(tops.iter().map(|tp| typed(Some(tp), &["token", "bytes", "logprob"], &[])).collect());
        }
        x
    };
    let mut x = typed(Some(l), &["content", "refusal"], &[]);
    for k in ["content", "refusal"] {
        if let Some(Value::Array(a)) = x.get(k).cloned() {
            x[k] = Value::Array(a.iter().map(tok).collect());
        }
    }
    x
}

/// `_create_usage_metadata`.
pub fn usage_metadata(u: &Value, service_tier: Option<&str>) -> Value {
    let int = |v: Option<&Value>| v.and_then(Value::as_i64);
    let input = int(u.get("prompt_tokens")).unwrap_or(0);
    let output = int(u.get("completion_tokens")).unwrap_or(0);
    let total = int(u.get("total_tokens")).unwrap_or(input + output);
    let tier = service_tier.filter(|t| matches!(*t, "priority" | "flex"));
    let pre = tier.map(|t| format!("{t}_")).unwrap_or_default();
    let ptd = u.get("prompt_tokens_details").filter(|v| v.is_object());
    let ctd = u.get("completion_tokens_details").filter(|v| v.is_object());
    let mut inp = Map::new();
    let mut out = Map::new();
    let put = |m: &mut Map<String, Value>, k: String, v: Option<i64>| {
        if let Some(v) = v {
            m.insert(k, json!(v));
        }
    };
    let cache_read = ptd.and_then(|d| int(d.get("cached_tokens")));
    let reasoning = ctd.and_then(|d| int(d.get("reasoning_tokens")));
    put(&mut inp, "audio".into(), ptd.and_then(|d| int(d.get("audio_tokens"))));
    put(&mut inp, format!("{pre}cache_read"), cache_read);
    put(&mut inp, format!("{pre}cache_creation"), ptd.and_then(|d| int(d.get("cache_write_tokens"))));
    put(&mut out, "audio".into(), ctd.and_then(|d| int(d.get("audio_tokens"))));
    put(&mut out, format!("{pre}reasoning"), reasoning);
    if let Some(t) = tier {
        put(&mut inp, t.to_string(), Some(input - cache_read.unwrap_or(0)));
        put(&mut out, t.to_string(), Some(output - reasoning.unwrap_or(0)));
    }
    json!({"input_tokens": input, "output_tokens": output, "total_tokens": total, "input_token_details": inp, "output_token_details": out})
}

/// `parse_tool_call` over raw OpenAI tool calls: `(tool_calls, invalid_tool_calls)`.
fn parse_tool_calls(raw: Option<&Value>) -> (Vec<Value>, Vec<Value>) {
    let mut ok = Vec::new();
    let mut bad = Vec::new();
    for rc in raw.and_then(Value::as_array).into_iter().flatten() {
        let Some(f) = rc.get("function") else { continue };
        let name = f.get("name").cloned().unwrap_or(Value::Null);
        let args = f.get("arguments").cloned().unwrap_or(Value::Null);
        let parsed = match &args {
            Value::Null => Ok(json!({})),
            Value::String(s) if s.is_empty() => Ok(json!({})),
            Value::String(s) => pyjson::loads(s, false).map_err(|e| e.text),
            other => Ok(other.clone()),
        };
        match parsed {
            Ok(a) => {
                let a = if truthy(&a) { a } else { json!({}) };
                ok.push(json!({"name": if truthy(&name) { name } else { json!("") }, "args": a, "id": rc.get("id"), "type": "tool_call"}));
            }
            Err(e) => bad.push(json!({
                "name": name, "args": args, "id": rc.get("id"),
                "error": format!(
                    "Function {} arguments:\n\n{}\n\nare not valid JSON. Received JSONDecodeError {e}\nFor troubleshooting, visit: https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE ",
                    name.as_str().unwrap_or("None"), args.as_str().unwrap_or("")
                ),
                "type": "invalid_tool_call"
            })),
        }
    }
    (ok, bad)
}

/// `_convert_dict_to_message` for an assistant message.
fn ai_from_dict(m: &Value) -> Value {
    let content = match m.get("content") {
        None | Some(Value::Null) => json!(""),
        Some(Value::String(s)) if s.is_empty() => json!(""),
        Some(c) => c.clone(),
    };
    let mut ak = Map::new();
    if let Some(fc) = m.get("function_call").filter(|f| truthy(f)) {
        ak.insert("function_call".into(), typed(Some(fc), &["arguments", "name"], &[]));
    }
    let (tool_calls, invalid) = parse_tool_calls(m.get("tool_calls").filter(|t| truthy(t)));
    if let Some(a) = m.get("audio").filter(|a| truthy(a)) {
        ak.insert("audio".into(), typed(Some(a), &["id", "data", "expires_at", "transcript"], &[]));
    }
    if let Some(r) = m.get("refusal").filter(|r| truthy(r)) {
        ak.insert("refusal".into(), r.clone());
    }
    json!({
        "content": content, "additional_kwargs": ak, "response_metadata": {}, "type": "ai",
        "name": m.get("name").cloned().unwrap_or(Value::Null), "id": m.get("id").cloned().unwrap_or(Value::Null),
        "tool_calls": tool_calls, "invalid_tool_calls": invalid, "usage_metadata": null,
    })
}

/// A Chat Completions response to its generations (`_create_chat_result` + the core's
/// `_generate_with_cache` ids and metadata). `parsed`: the call went through
/// `chat.completions.parse` (structured output), whose message carries `parsed`.
pub fn chat_result(r: &Value, run: &str, meta: Map<String, Value>, parsed: bool) -> Result<Vec<Value>, Fail> {
    if let Some(e) = r.get("error").filter(|e| truthy(e)) {
        return Err(fail("ValueError", py_repr(e)));
    }
    let choices = match r.get("choices") {
        None => {
            let keys: Vec<String> = r.as_object().into_iter().flatten().map(|(k, _)| quantum_agent::pycompat::py_str_repr(k)).collect();
            return Err(fail("KeyError", format!("\"Response missing 'choices' key: dict_keys([{}])\"", keys.join(", "))));
        }
        Some(Value::Null) => {
            let keys: Vec<String> = r.as_object().into_iter().flatten().map(|(k, _)| quantum_agent::pycompat::py_str_repr(k)).collect();
            return Err(fail(
                "TypeError",
                format!("Received response with null value for 'choices'. This can happen when using OpenAI-compatible APIs (e.g., vLLM) that return a response in an unexpected format. Full response keys: [{}]", keys.join(", ")),
            ));
        }
        Some(c) => c.as_array().cloned().unwrap_or_default(),
    };
    let token_usage = r.get("usage").filter(|u| !u.is_null()).map(typed_usage);
    if parsed {
        // `chat.completions.parse` rejects these before LangChain sees the message
        for ch in &choices {
            match ch.get("finish_reason").and_then(Value::as_str) {
                Some("length") => {
                    let mut m = "Could not parse response content as the length limit was reached".to_string();
                    if let Some(u) = token_usage.as_ref().filter(|u| u.is_object()) {
                        m.push_str(" - ");
                        m.push_str(&pydantic_str(u, &[("completion_tokens_details", "CompletionTokensDetails"), ("prompt_tokens_details", "PromptTokensDetails")]));
                    }
                    return Err(fail("LengthFinishReasonError", m));
                }
                Some("content_filter") => return Err(fail("ContentFilterFinishReasonError", "Could not parse response content as the request was rejected by the content filter")),
                _ => {}
            }
        }
    }
    let tier = r.get("service_tier").and_then(Value::as_str).filter(|t| !t.is_empty());
    let mut infos = Vec::with_capacity(choices.len());
    let mut msgs = Vec::with_capacity(choices.len());
    for ch in &choices {
        let mut gen_info = meta.clone();
        let mut msg = ai_from_dict(ch.get("message").unwrap_or(&Value::Null));
        if let Some(u) = token_usage.as_ref().filter(|u| truthy(u)) {
            msg["usage_metadata"] = usage_metadata(u, tier);
        }
        let fr = ch.get("finish_reason").filter(|f| !f.is_null()).cloned().or_else(|| gen_info.get("finish_reason").cloned()).unwrap_or(Value::Null);
        gen_info.insert("finish_reason".into(), fr);
        // `Choice.logprobs` is a typed field: always present in the dump
        gen_info.insert("logprobs".into(), typed_logprobs(ch.get("logprobs").unwrap_or(&Value::Null)));
        infos.push(gen_info);
        msgs.push(msg);
    }
    if let Some(first) = msgs.first_mut() {
        let m0 = choices[0].get("message").unwrap_or(&Value::Null);
        if parsed {
            first["additional_kwargs"]["parsed"] = Value::Null;
        }
        first["additional_kwargs"]["refusal"] = m0.get("refusal").cloned().unwrap_or(Value::Null);
    }
    let single = msgs.len() == 1;
    for (i, msg) in msgs.iter_mut().enumerate() {
        let mut rm = Map::new();
        if single {
            rm.insert("token_usage".into(), token_usage.clone().unwrap_or(Value::Null));
            rm.insert("model_provider".into(), json!("openai"));
            rm.insert("model_name".into(), r.get("model").cloned().unwrap_or(Value::Null));
            rm.insert("system_fingerprint".into(), r.get("system_fingerprint").cloned().unwrap_or(Value::Null));
            if let Some(id) = r.get("id") {
                rm.insert("id".into(), id.clone());
            }
            if let Some(t) = r.get("service_tier").filter(|t| truthy(t)) {
                rm.insert("service_tier".into(), t.clone());
            }
        }
        for (k, v) in &infos[i] {
            rm.insert(k.clone(), v.clone());
        }
        if let Some(Value::Object(own)) = msg.get("response_metadata") {
            for (k, v) in own.clone() {
                rm.insert(k, v);
            }
        }
        msg["response_metadata"] = Value::Object(rm);
        if msg["id"].is_null() {
            msg["id"] = json!(format!("{run}-{i}"));
        }
    }
    Ok(msgs)
}

/// A Chat Completions response to its first `AIMessage` dict, with id `id`.
pub fn message_from_response(r: &Value, id: &str) -> Value {
    match chat_result(r, "", Map::new(), false) {
        Ok(mut ms) if !ms.is_empty() => {
            let mut m = ms.swap_remove(0);
            m["id"] = json!(id);
            m
        }
        _ => Value::Null,
    }
}

static EMPTY_CHUNK: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    json!({
        "content": "", "additional_kwargs": {}, "response_metadata": {}, "type": "AIMessageChunk", "name": null,
        "id": null, "tool_calls": [], "invalid_tool_calls": [], "usage_metadata": null, "tool_call_chunks": [], "chunk_position": null
    })
});

fn empty_chunk(id: &str) -> Value {
    let mut c = EMPTY_CHUNK.clone();
    *slot(&mut c, "id") = Value::String(id.to_string());
    c
}

/// `&mut v[key]` without allocating `key` when the object has it (`IndexMut` builds a `String`
/// for every lookup). A missing key or a non-object takes `IndexMut` itself: inserted at the
/// end, Null made an object, any other value a panic.
fn slot<'a>(v: &'a mut Value, key: &str) -> &'a mut Value {
    if v.as_object().is_some_and(|o| o.contains_key(key)) {
        return v.as_object_mut().and_then(|o| o.get_mut(key)).expect("checked");
    }
    &mut v[key]
}

/// The chunk reaches `emit` before a merge error is returned, so the stream still shows the
/// chunk that failed to merge.
fn push_chunk(acc: &mut Option<Value>, chunk: Value, emit: &mut (dyn FnMut(Value) + Send)) -> Result<(), Fail> {
    let merged = match acc.take() {
        None => Ok(chunk.clone()),
        Some(a) => add_chunks(a, &chunk),
    };
    emit(chunk);
    *acc = Some(merged?);
    Ok(())
}

/// A stream event to an `AIMessageChunk` dict (`_convert_chunk_to_generation_chunk` and the
/// core's metadata merge), or `None` for events without a delta.
pub fn chunk_from_stream(raw: &Value, id: &str, base: Option<&Map<String, Value>>) -> Option<Value> {
    let usage = raw.get("usage").filter(|u| truthy(u)).map(|u| usage_metadata(u, raw.get("service_tier").and_then(Value::as_str)));
    let choices = raw.get("choices").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    let mut c = empty_chunk(id);
    if choices.is_empty() {
        c["usage_metadata"] = usage.unwrap_or(Value::Null);
        c["response_metadata"] = Value::Object(base.cloned().unwrap_or_default());
        return Some(c);
    }
    let choice = &choices[0];
    let delta = choice.get("delta").filter(|d| !d.is_null())?;
    if let Some(s) = delta.get("content").filter(|s| truthy(s)) {
        c["content"] = s.clone();
    }
    if let Some(fc) = delta.get("function_call").filter(|f| truthy(f)) {
        let mut fc = fc.clone();
        if fc.get("name").is_some_and(Value::is_null) {
            fc["name"] = json!("");
        }
        c["additional_kwargs"]["function_call"] = fc;
    }
    let raw_tcs = delta.get("tool_calls").and_then(Value::as_array).filter(|a| !a.is_empty());
    let tcc: Vec<Value> = match raw_tcs {
        Some(ts) if ts.iter().all(|t| t.get("function").is_some() && t.get("index").is_some()) => ts
            .iter()
            .map(|t| {
                let f = &t["function"];
                json!({"name": f.get("name"), "args": f.get("arguments"), "id": t.get("id"), "index": t.get("index"), "type": "tool_call_chunk"})
            })
            .collect(),
        _ => vec![],
    };
    c["tool_call_chunks"] = Value::Array(tcc);
    let mut rm = base.cloned().unwrap_or_default();
    if let Some(fr) = choice.get("finish_reason").filter(|f| truthy(f)) {
        rm.insert("finish_reason".into(), fr.clone());
        for (k, out) in [("model", "model_name"), ("system_fingerprint", "system_fingerprint"), ("service_tier", "service_tier")] {
            if let Some(v) = raw.get(k).filter(|v| truthy(v)) {
                rm.insert(out.into(), v.clone());
            }
        }
    }
    if let Some(lp) = choice.get("logprobs").filter(|l| truthy(l)) {
        rm.insert("logprobs".into(), typed_logprobs(lp));
    }
    if let Some(u) = usage {
        c["usage_metadata"] = u;
    }
    // message metadata first (`model_provider`), then generation info
    let mut meta = Map::new();
    meta.insert("model_provider".into(), json!("openai"));
    for (k, v) in rm {
        meta.insert(k, v);
    }
    c["response_metadata"] = Value::Object(meta);
    init_chunk_tool_calls(&mut c);
    Some(c)
}

/// The stream events of a text answer, typed: every field a Chat Completions chunk event may
/// carry, no others (`deny_unknown_fields`), each as the type the `Value` path would accept.
mod text_event {
    use std::borrow::Cow;
    use std::marker::PhantomData;

    use serde::de::{IgnoredAny, MapAccess, Visitor, value::MapAccessDeserializer};
    use serde::{Deserialize, Deserializer};

    /// `T` from a JSON object only. A derived struct also accepts an array (fields by position),
    /// which the `Value` path's `get` treats as absent.
    pub(super) struct Obj<T>(pub T);

    impl<'de, T: Deserialize<'de>> Deserialize<'de> for Obj<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V<T>(PhantomData<T>);
            impl<'de, T: Deserialize<'de>> Visitor<'de> for V<T> {
                type Value = Obj<T>;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a JSON object")
                }
                fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Obj<T>, A::Error> {
                    T::deserialize(MapAccessDeserializer::new(map)).map(Obj)
                }
            }
            d.deserialize_map(V(PhantomData))
        }
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct Event<'a> {
        #[serde(rename = "id", borrow)]
        _id: Option<Cow<'a, str>>,
        #[serde(rename = "object", borrow)]
        _object: Option<Cow<'a, str>>,
        #[serde(rename = "created")]
        _created: Option<serde_json::Number>,
        #[serde(rename = "model", borrow)]
        _model: Option<Cow<'a, str>>,
        #[serde(rename = "system_fingerprint", borrow)]
        _system_fingerprint: Option<Cow<'a, str>>,
        #[serde(rename = "service_tier", borrow)]
        _service_tier: Option<Cow<'a, str>>,
        pub usage: Option<IgnoredAny>,
        pub error: Option<IgnoredAny>,
        #[serde(borrow)]
        pub choices: [Obj<Choice<'a>>; 1],
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct Choice<'a> {
        #[serde(rename = "index")]
        _index: Option<serde_json::Number>,
        #[serde(borrow)]
        pub delta: Obj<Delta<'a>>,
        pub finish_reason: Option<IgnoredAny>,
        pub logprobs: Option<IgnoredAny>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct Delta<'a> {
        #[serde(rename = "role", borrow)]
        _role: Option<Cow<'a, str>>,
        #[serde(borrow)]
        pub content: Option<Cow<'a, str>>,
        #[serde(rename = "refusal", borrow)]
        _refusal: Option<Cow<'a, str>>,
    }
}

/// [`chunk_from_stream`] for a stream event that only carries text (one choice, no finish
/// reason, logprobs, usage or error), parsed without building the event as a `Value`; `None`
/// for any other event, which takes the `Value` path.
fn text_delta_chunk(data: &str, id: &str, base: Option<&Map<String, Value>>) -> Option<Value> {
    let text_event::Obj(ev) = serde_json::from_str::<text_event::Obj<text_event::Event>>(data).ok()?;
    let [text_event::Obj(choice)] = ev.choices;
    if ev.usage.is_some() || ev.error.is_some() || choice.finish_reason.is_some() || choice.logprobs.is_some() {
        return None;
    }
    let mut c = empty_chunk(id);
    if let Some(s) = choice.delta.0.content.filter(|s| !s.is_empty()) {
        *slot(&mut c, "content") = Value::String(s.into_owned());
    }
    let mut meta = Map::new();
    meta.insert("model_provider".into(), json!("openai"));
    for (k, v) in base.into_iter().flatten() {
        meta.insert(k.clone(), v.clone());
    }
    *slot(&mut c, "response_metadata") = Value::Object(meta);
    Some(c)
}

/// `AIMessageChunk.init_tool_calls`: `tool_calls`/`invalid_tool_calls` from `tool_call_chunks`.
pub(crate) fn init_chunk_tool_calls(c: &mut Value) {
    let mut ok = Vec::new();
    let mut bad = Vec::new();
    for t in c["tool_call_chunks"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let args = t.get("args").and_then(Value::as_str).unwrap_or("");
        let parsed = if args.is_empty() { Some(json!({})) } else { parse_partial_json(args) };
        match parsed {
            Some(a) if a.is_object() => ok.push(json!({
                "name": t.get("name").and_then(Value::as_str).unwrap_or(""), "args": a, "id": t.get("id"), "type": "tool_call"
            })),
            _ => bad.push(json!({"name": t.get("name"), "args": t.get("args"), "id": t.get("id"), "error": null, "type": "invalid_tool_call"})),
        }
    }
    *slot(c, "tool_calls") = Value::Array(ok);
    *slot(c, "invalid_tool_calls") = Value::Array(bad);
}

/// `parse_partial_json` (its `None` and decode errors both as `None`).
pub fn parse_partial_json(s: &str) -> Option<Value> {
    pyjson::parse_partial_json(s).ok().flatten()
}

// ------------------------------------------------------------------------------ chunk addition

/// `merge_dicts`.
fn merge_dicts(left: &mut Map<String, Value>, right: &Map<String, Value>) -> Result<(), Fail> {
    for (k, rv) in right {
        let Some(lv) = left.get_mut(k) else {
            left.insert(k.clone(), rv.clone());
            continue;
        };
        if lv.is_null() {
            *lv = rv.clone();
            continue;
        }
        if rv.is_null() {
            continue;
        }
        match (lv, rv) {
            (Value::String(l), Value::String(r)) => {
                let keep = (k == "index" && l.starts_with("lc_")) || (matches!(k.as_str(), "id" | "output_version" | "model_provider") && l == r);
                if !keep {
                    l.push_str(r);
                }
            }
            (Value::Object(l), Value::Object(r)) => merge_dicts(l, r)?,
            (Value::Array(l), Value::Array(r)) => merge_lists(l, r)?,
            (l, r) if *l == *r => {}
            (Value::Number(l), Value::Number(r)) if l.is_i64() && r.is_i64() => {
                *l = if matches!(k.as_str(), "index" | "created" | "timestamp") {
                    r.clone()
                } else {
                    (l.as_i64().unwrap_or(0) + r.as_i64().unwrap_or(0)).into()
                };
            }
            _ => return Err(fail("TypeError", format!("Additional kwargs key {k} already exists in left dict and value has unsupported type."))),
        }
    }
    Ok(())
}

/// `merge_lists`: elements with an integer `index` merge into the element with that index.
fn merge_lists(left: &mut Vec<Value>, right: &[Value]) -> Result<(), Fail> {
    for e in right {
        let idx = e.get("index").filter(|i| i.is_i64() || i.as_str().is_some_and(|s| s.starts_with("lc_")));
        let Some(idx) = idx else {
            left.push(e.clone());
            continue;
        };
        let blank = |v: Option<&Value>| v.is_none_or(|v| v.is_null() || v.as_str() == Some(""));
        let pos = left.iter().position(|l| l.get("index") == Some(idx) && (blank(l.get("id")) || blank(e.get("id")) || l.get("id") == e.get("id")));
        match pos {
            Some(p) => {
                let mut ne = e.as_object().cloned().unwrap_or_default();
                ne.shift_remove("type");
                if let Some(l) = left[p].as_object_mut() {
                    merge_dicts(l, &ne)?;
                }
            }
            None => left.push(e.clone()),
        }
    }
    Ok(())
}

/// `add_usage`: integer fields summed recursively.
fn add_usage(l: &Value, r: &Value) -> Value {
    match (l, r) {
        (Value::Null, x) | (x, Value::Null) => x.clone(),
        (Value::Object(a), Value::Object(b)) => {
            let mut m = a.clone();
            for (k, v) in b {
                let s = m.get(k).map(|x| add_usage(x, v)).unwrap_or_else(|| v.clone());
                m.insert(k.clone(), s);
            }
            Value::Object(m)
        }
        (Value::Number(a), Value::Number(b)) => json!(a.as_i64().unwrap_or(0) + b.as_i64().unwrap_or(0)),
        (_, b) => b.clone(),
    }
}

/// The merged chunk's id (`add_ai_message_chunks`): the first provider id, else the first
/// `lc_run-` id, else the first id. True when that is `b`'s.
fn id_from_b(a: &Value, b: &Value) -> bool {
    let provider = |v: &Value| v.as_str().is_some_and(|s| !s.is_empty() && !s.starts_with("lc_"));
    let run = |v: &Value| v.as_str().is_some_and(|s| s.starts_with("lc_run-"));
    if provider(a) {
        false
    } else if provider(b) {
        true
    } else if run(a) {
        false
    } else if run(b) {
        true
    } else {
        !a.as_str().is_some_and(|s| !s.is_empty())
    }
}

/// `merge_content`: strings concatenate, lists merge by `index`.
fn merge_content(l: Value, r: &Value) -> Result<Value, Fail> {
    Ok(match (l, r) {
        (Value::String(mut l), Value::String(r)) => {
            l.push_str(r);
            Value::String(l)
        }
        (Value::Array(mut l), Value::Array(r)) => {
            merge_lists(&mut l, r)?;
            Value::Array(l)
        }
        (Value::String(l), Value::Array(r)) => {
            let mut v = if l.is_empty() { vec![] } else { vec![json!(l)] };
            v.extend(r.iter().cloned());
            Value::Array(v)
        }
        (Value::Array(mut l), Value::String(r)) => {
            if !r.is_empty() {
                l.push(json!(r));
            }
            Value::Array(l)
        }
        (l, _) => l,
    })
}

/// `AIMessageChunk + AIMessageChunk` (`add_ai_message_chunks`).
pub fn add_chunks(mut a: Value, b: &Value) -> Result<Value, Fail> {
    let content = slot(&mut a, "content").take();
    *slot(&mut a, "content") = merge_content(content, &b["content"])?;
    for key in ["additional_kwargs", "response_metadata"] {
        let mut l = match slot(&mut a, key).take() {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        if let Some(r) = b[key].as_object() {
            merge_dicts(&mut l, r)?;
        }
        *slot(&mut a, key) = Value::Object(l);
    }
    let mut tcc = match slot(&mut a, "tool_call_chunks").take() {
        Value::Array(v) => v,
        _ => Vec::new(),
    };
    merge_lists(&mut tcc, b["tool_call_chunks"].as_array().map(Vec::as_slice).unwrap_or(&[]))?;
    for t in &mut tcc {
        if let Some(o) = t.as_object_mut() {
            o.insert("type".into(), json!("tool_call_chunk"));
        }
    }
    *slot(&mut a, "tool_call_chunks") = Value::Array(tcc);
    let usage = slot(&mut a, "usage_metadata").take();
    *slot(&mut a, "usage_metadata") = match (usage, &b["usage_metadata"]) {
        (l, Value::Null) => l,
        (l, r) => add_usage(&l, r),
    };
    if id_from_b(&a["id"], &b["id"]) {
        *slot(&mut a, "id") = b["id"].clone();
    }
    if b["chunk_position"] == "last" {
        *slot(&mut a, "chunk_position") = json!("last");
    }
    init_chunk_tool_calls(&mut a);
    Ok(a)
}

/// `message_chunk_to_message`: the merged chunk as an `AIMessage` dict.
pub fn chunk_to_message(mut c: Value) -> Value {
    if let Some(o) = c.as_object_mut() {
        o.shift_remove("tool_call_chunks");
        o.shift_remove("chunk_position");
        o.insert("type".into(), json!("ai"));
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_tool() -> ToolSpec {
        ToolSpec { name: "add".into(), description: "Add.".into(), parameters: json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}) }
    }

    #[test]
    fn chat_body_keys_in_create_order() {
        let cfg = OpenAiConfig::new("http://127.0.0.1:9/v1", "m")
            .temperature(0.0)
            .extra_body(json!({"chat_template_kwargs": {"enable_thinking": false}}));
        let m = ChatOpenAi::new(cfg).unwrap();
        let msgs = [json!({"type": "human", "content": "hi"})];
        let body = m.prepare(&msgs, &[add_tool()], true).unwrap().body;
        let body = body.as_object().unwrap();
        let keys: Vec<&str> = body.keys().map(String::as_str).collect();
        let want = ["model", "stream", "messages", "temperature", "tools"];
        assert_eq!(keys[..5], want);
        assert_eq!(keys[5..], ["chat_template_kwargs"]);
    }

    #[test]
    fn per_call_bind_kwargs() {
        let m = ChatOpenAi::new(OpenAiConfig::new("http://127.0.0.1:9/v1", "m").temperature(0.0)).unwrap();
        let msgs = [json!({"type": "human", "content": "hi"})];
        let schema = json!({"title": "S", "type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]});
        let kw: Map<String, Value> = serde_json::from_value(json!({"response_format": schema, "temperature": 0.5, "tool_choice": "add"})).unwrap();
        let r = m.prepare_with(&msgs, &[add_tool()], &kw, false).unwrap();
        let b = r.body.as_object().unwrap();
        // tools strict by default with a response_format; kwargs after tools; temperature in place
        assert_eq!(b["tools"][0]["function"]["strict"], json!(true));
        assert_eq!(b["tool_choice"], json!({"type": "function", "function": {"name": "add"}}));
        assert_eq!(b["response_format"]["json_schema"]["name"], json!("S"));
        assert_eq!(b["temperature"], json!(0.5));
        let keys: Vec<&str> = b.keys().map(String::as_str).collect();
        assert!(keys.iter().position(|k| *k == "temperature") < keys.iter().position(|k| *k == "tools"));
        // a response_format without tools sends `tools: []`; plain settings send no tool keys
        let kw: Map<String, Value> = serde_json::from_value(json!({"response_format": schema})).unwrap();
        assert_eq!(m.prepare_with(&msgs, &[], &kw, false).unwrap().body["tools"], json!([]));
        let kw: Map<String, Value> = serde_json::from_value(json!({"top_p": 0.5, "tool_choice": "any"})).unwrap();
        let b = m.prepare_with(&msgs, &[], &kw, false).unwrap().body;
        assert_eq!(b["top_p"], json!(0.5));
        assert!(b.get("tools").is_none() && b.get("tool_choice").is_none());
        // `bind` keeps the client (shared usage counters)
        let bound = m.bind(&serde_json::from_value(json!({"response_format": schema})).unwrap()).unwrap();
        assert!(bound.config().response_format.is_some());
        assert!(Arc::ptr_eq(&bound.inner.usage, &m.inner.usage));
    }

    #[test]
    fn client_headers_follow_openai_python() {
        let cfg = OpenAiConfig::new("http://127.0.0.1:9/v1", "m").header("User-Agent", "X/1").timeout(Duration::from_secs(30));
        let m = ChatOpenAi::new(cfg).unwrap();
        let msgs = [json!({"type": "human", "content": "hi"})];
        let h = |r: &PreparedRequest| m.request_headers(r).into_iter().collect::<std::collections::HashMap<_, _>>();
        let plain = h(&m.prepare(&msgs, &[], false).unwrap());
        assert_eq!(plain["user-agent"], "X/1");
        assert_eq!(plain["x-stainless-async"], "false");
        assert_eq!(plain["x-stainless-raw-response"], "true");
        assert_eq!(plain["x-stainless-read-timeout"], "30.0");
        assert!(!plain.contains_key("User-Agent"));
        let stream = h(&m.prepare(&msgs, &[], true).unwrap());
        assert!(!stream.contains_key("x-stainless-raw-response"));
        let kw: Map<String, Value> = serde_json::from_value(json!({"response_format": {"title": "S", "type": "object", "properties": {}}})).unwrap();
        let parse = h(&m.prepare_with(&msgs, &[], &kw, false).unwrap());
        assert_eq!(parse["x-stainless-helper-method"], "chat.completions.parse");
        let a = client_headers(true);
        assert_eq!(a[0].1, format!("AsyncOpenAI/Python {OPENAI_PYTHON_VERSION}"));
    }

    #[test]
    fn model_profiles() {
        let p = |cfg: OpenAiConfig| ChatOpenAi::new(cfg).unwrap().profile();
        let base = |m: &str| OpenAiConfig::new("http://127.0.0.1:9/v1", m);
        assert!(p(base("gpt-4o")).unwrap()["max_input_tokens"].as_i64().unwrap() > 0);
        assert_eq!(p(base("no-such-model")), None);
        // codex models select the Responses API by name; on Chat Completions the claim is dropped
        assert_eq!(p(base("gpt-5.1-codex")).unwrap()["mid_conversation_tools"], json!(true));
        assert_eq!(p(base("gpt-5.1-codex").use_responses_api(false)).unwrap()["mid_conversation_tools"], json!(false));
    }

    #[test]
    fn messages_map_to_openai() {
        let msgs = vec![
            json!({"type": "system", "content": "sys"}),
            json!({"type": "human", "content": "hi", "id": "h"}),
            json!({"type": "ai", "content": "", "name": "agent", "tool_calls": [{"name": "add", "args": {"a": 1}, "id": "c1", "type": "tool_call"}]}),
            json!({"type": "tool", "content": "3", "tool_call_id": "c1", "name": "add"}),
        ];
        let o = to_openai_messages(&msgs);
        assert_eq!(o[0], json!({"content": "sys", "role": "system"}));
        assert_eq!(o[1], json!({"content": "hi", "role": "user"}));
        assert_eq!(o[2]["content"], Value::Null);
        assert_eq!(o[2]["name"], "agent");
        assert_eq!(o[2]["tool_calls"][0], json!({"type": "function", "id": "c1", "function": {"name": "add", "arguments": "{\"a\": 1}"}}));
        assert_eq!(o[3], json!({"content": "3", "role": "tool", "tool_call_id": "c1"}));
    }

    #[test]
    fn response_maps_to_ai_message() {
        let r = json!({"id": "gen-1", "object": "chat.completion", "model": "m", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "add", "arguments": "{\"a\": 1, \"b\": 2}"}},
                {"id": "c2", "type": "function", "function": {"name": "add", "arguments": "{bad"}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "prompt_tokens_details": {"cached_tokens": 2}}});
        let m = message_from_response(&r, "lc_run--x-0");
        assert_eq!(m["content"], "");
        assert_eq!(m["tool_calls"], json!([{"name": "add", "args": {"a": 1, "b": 2}, "id": "c1", "type": "tool_call"}]));
        assert_eq!(m["invalid_tool_calls"][0]["args"], "{bad");
        assert!(m["invalid_tool_calls"][0]["error"].as_str().unwrap().contains("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"));
        assert_eq!(m["usage_metadata"], json!({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
            "input_token_details": {"cache_read": 2}, "output_token_details": {}}));
        assert_eq!(m["response_metadata"]["finish_reason"], "tool_calls");
        assert_eq!(m["response_metadata"]["token_usage"]["completion_tokens_details"], Value::Null);
        assert_eq!(m["response_metadata"]["logprobs"], Value::Null);
    }

    #[test]
    fn priority_tier_usage() {
        let u = json!({"prompt_tokens": 18, "completion_tokens": 23, "total_tokens": 41,
            "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0},
            "completion_tokens_details": {"audio_tokens": 0, "reasoning_tokens": 13}});
        assert_eq!(usage_metadata(&u, Some("priority")), json!({"input_tokens": 18, "output_tokens": 23, "total_tokens": 41,
            "input_token_details": {"audio": 0, "priority_cache_read": 0, "priority_cache_creation": 0, "priority": 18},
            "output_token_details": {"audio": 0, "priority_reasoning": 13, "priority": 10}}));
    }

    #[test]
    fn stream_chunks_merge() {
        let ev = |d: Value, fr: Value| json!({"model": "m", "choices": [{"index": 0, "delta": d, "finish_reason": fr}]});
        let evs = [
            ev(json!({"role": "assistant", "content": "", "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "add", "arguments": ""}}]}), Value::Null),
            ev(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\":1,"}}]}), Value::Null),
            ev(json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"b\":2}"}}]}), Value::Null),
            ev(json!({}), json!("tool_calls")),
            json!({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}}),
        ];
        let chunks: Vec<Value> = evs.iter().filter_map(|e| chunk_from_stream(e, "lc_run--r", None)).collect();
        assert_eq!(chunks[1]["tool_calls"][0]["args"], json!({"a": 1}));
        let mut acc = chunks[0].clone();
        for c in &chunks[1..] {
            acc = add_chunks(acc, c).unwrap();
        }
        let m = chunk_to_message(acc);
        assert_eq!(m["type"], "ai");
        assert_eq!(m["id"], "lc_run--r");
        assert_eq!(m["tool_calls"], json!([{"name": "add", "args": {"a": 1, "b": 2}, "id": "c1", "type": "tool_call"}]));
        assert_eq!(m["usage_metadata"]["total_tokens"], 7);
        assert_eq!(m["response_metadata"]["finish_reason"], "tool_calls");
    }

    #[test]
    fn partial_json() {
        assert_eq!(parse_partial_json("{\"a\": \"x"), Some(json!({"a": "x"})));
        assert_eq!(parse_partial_json("{\"a\": [1, 2"), Some(json!({"a": [1, 2]})));
        assert_eq!(parse_partial_json("{\"a\":"), Some(json!({})));
        assert_eq!(parse_partial_json("}"), None);
    }

    #[test]
    fn response_format_and_strict() {
        let s = json!({"title": "City", "description": "d", "type": "object", "properties": {"c": {"type": "string"}}});
        let rf = convert_to_openai_response_format(&s, None).unwrap();
        assert_eq!(rf, json!({"type": "json_schema", "json_schema": {"name": "City", "description": "d", "strict": false, "schema": {"type": "object", "properties": {"c": {"type": "string"}}}}}));
        let rf = convert_to_openai_response_format(&s, Some(true)).unwrap();
        assert_eq!(rf["json_schema"]["schema"]["required"], json!(["c"]));
        assert_eq!(rf["json_schema"]["schema"]["additionalProperties"], json!(false));
    }

    #[test]
    fn sse_decoding() {
        let mut s = Sse::default();
        let mut evs = s.push(b"event: response.created\ndata: {\"a\"");
        evs.extend(s.push(b":1}\n\ndata: [DONE]\n\n"));
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].event.as_deref(), Some("response.created"));
        assert_eq!(evs[0].data, "{\"a\":1}");
        assert_eq!(evs[1].data, "[DONE]");
        let mut s = Sse::default();
        let mut evs = s.push(b"data: a\r\ndata:\r\n: note\ndata: b\n\ndata");
        evs.extend(s.push(b": c\n"));
        evs.extend(s.finish());
        let data: Vec<&str> = evs.iter().map(|e| e.data.as_str()).collect();
        assert_eq!(data, ["a\n\nb", "c"]);
    }

    #[test]
    fn text_events_take_the_typed_path() {
        let base: Map<String, Value> = serde_json::from_value(json!({"headers": {"x-request-id": "r1"}})).unwrap();
        let typed = [
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}],"usage":null}"#,
            r#"{"choices":[{"delta":{"content":"a\nb é \"q\"","refusal":null},"logprobs":null}],"system_fingerprint":"fp","service_tier":"default"}"#,
            r#"{"choices":[{"index":0,"delta":{"content":""}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":null}}],"error":null}"#,
        ];
        let json = |v: Option<Value>| v.map(|v| serde_json::to_string(&v).unwrap());
        for d in typed {
            for b in [None, Some(&base)] {
                let raw: Value = serde_json::from_str(d).unwrap();
                let fast = text_delta_chunk(d, "lc_run--r", b);
                assert!(fast.is_some(), "{d}");
                assert_eq!(json(fast), json(chunk_from_stream(&raw, "lc_run--r", b)), "{d}");
            }
        }
        let untyped = [
            r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"x"}}],"usage":{"prompt_tokens":1}}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":""}}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"function_call":{"name":"f"}}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"a"}},{"index":1,"delta":{"content":"b"}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"a"},"logprobs":{"content":[]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"a"}}],"x_extra":1}"#,
            r#"{"choices":[{"index":0,"delta":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":5}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"a"}}],"error":{"message":"m"}}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"a","content":"b"}}]}"#,
            r#"{"choices":[{"index":0,"delta":[null,"hi",null]}]}"#,
            r#"{"choices":[[0,{"content":"hi"},null,null]]}"#,
            r#"[null,null,null,null,null,null,null,null,[{"delta":{"content":"hi"}}]]"#,
            "[DONE]",
        ];
        for d in untyped {
            assert_eq!(json(text_delta_chunk(d, "lc_run--r", None)), None, "{d}");
        }
    }

    fn serve_sse(body: &'static str) -> String {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut req = Vec::new();
            let mut buf = [0u8; 4096];
            while let Ok(n) = s.read(&mut buf) {
                req.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&req);
                if let Some(end) = text.find("\r\n\r\n") {
                    let len = text[..end].lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                    if req.len() >= end + 4 + len {
                        break;
                    }
                }
                if n == 0 {
                    break;
                }
            }
            let head = format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(body.as_bytes()).unwrap();
        });
        url
    }

    #[tokio::test]
    async fn streamed_text_merges_and_error_events_fail() {
        let model = |url: String| ChatOpenAi::new(OpenAiConfig::new(&url, "m").streaming(Streaming::Always).max_retries(0)).unwrap();
        let req = || ModelRequest::new(vec![json!({"type": "human", "content": "hi"})], Vec::new());
        let text = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n\
                    data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n\
                    data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                    data: [DONE]\n\n";
        let m = model(serve_sse(text)).invoke(req()).await.unwrap();
        assert_eq!((m["type"].as_str(), m["content"].as_str()), (Some("ai"), Some("Hello")));
        assert_eq!(m["response_metadata"]["finish_reason"], "stop");
        assert_eq!(m["response_metadata"]["model_name"], "m");
        let error = "event: error\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n";
        let e = model(serve_sse(error)).invoke(req()).await.unwrap_err();
        assert_eq!(e.kind(), "APIError");
    }
}

/// The openai-python version whose client headers requests carry (the pinned reference,
/// `openai` 3.57.0) and the Python runtime it reports.
pub const OPENAI_PYTHON_VERSION: &str = "3.57.0";
const PYTHON_RUNTIME_VERSION: &str = "3.12.3";

/// openai-python's client headers: `User-Agent: OpenAI/Python <version>` (`AsyncOpenAI/…`
/// for the async client langchain-openai's `ainvoke` uses), the `platform_headers()`
/// `X-Stainless-*` set and `X-Stainless-Async` (`false` / `async:asyncio`).
pub fn client_headers(async_client: bool) -> Vec<(&'static str, String)> {
    let os = match std::env::consts::OS {
        "linux" => "Linux",
        "macos" => "MacOS",
        "windows" => "Windows",
        "freebsd" => "FreeBSD",
        "openbsd" => "OpenBSD",
        "android" => "Android",
        "ios" => "iOS",
        other => other,
    };
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x64",
        "x86" => "x32",
        "aarch64" => "arm64",
        "arm" => "arm",
        other => other,
    };
    vec![
        ("user-agent", format!("{}/Python {OPENAI_PYTHON_VERSION}", if async_client { "AsyncOpenAI" } else { "OpenAI" })),
        ("x-stainless-lang", "python".into()),
        ("x-stainless-package-version", OPENAI_PYTHON_VERSION.into()),
        ("x-stainless-os", os.into()),
        ("x-stainless-arch", arch.into()),
        ("x-stainless-runtime", "CPython".into()),
        ("x-stainless-runtime-version", PYTHON_RUNTIME_VERSION.into()),
        ("x-stainless-async", if async_client { "async:asyncio" } else { "false" }.into()),
    ]
}


/// The client's TLS configuration: what reqwest builds for rustls (the platform verifier over
/// the system roots, TLS 1.2/1.3, SNI, no client auth; ALPN `http/1.1`, as httpx without
/// HTTP/2), on the `ring` provider instead of reqwest's default `aws-lc-rs`. aws-lc seeds its
/// DRBG from CPU-jitter entropy on first use, ~50 ms of CPU in the first handshake of each
/// process; ring takes its randomness from the OS, as OpenSSL does under openai-python.
fn tls_config() -> Result<rustls::ClientConfig, Fail> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let verifier = rustls_platform_verifier::Verifier::new(provider.clone()).map_err(|e| fail("OpenAIError", format!("cannot load the TLS roots: {e}")))?;
    let mut tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| fail("OpenAIError", format!("TLS configuration: {e}")))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(verifier))
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(tls)
}

/// langchain-openai's bundled model profiles (`langchain_openai/data/_profiles.py`,
/// `_PROFILES`, as dumped to JSON by `facade/dump_openai_profiles.py`).
static OPENAI_PROFILES: std::sync::LazyLock<Map<String, Value>> =
    std::sync::LazyLock::new(|| serde_json::from_str(include_str!("data/openai_profiles.json")).expect("bundled model profiles"));

/// `_get_default_model_profile(model_name)`: a copy of the bundled profile (`None`: unknown or
/// empty).
pub fn model_profile(model: &str) -> Option<Map<String, Value>> {
    OPENAI_PROFILES.get(model).and_then(Value::as_object).filter(|p| !p.is_empty()).cloned()
}
