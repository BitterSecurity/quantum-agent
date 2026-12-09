//! A failed model call, classified the same way whichever wire or gateway it came through.
//!
//! [`LlmError`] keeps what a caller can act on (class, status, `retry-after`, the provider's
//! code and body, where in the exchange it failed). `From<LlmError> for Fail` gives it the
//! error kinds the harness already matches (`OpenAIRateLimitError`, a `…ContextOverflowError`
//! suffix for [`ErrorClass::ContextOverflow`], and so on).

use std::time::Duration;

use serde_json::Value;

use super::wire::Wire;
use quantum_agent::errors::Fail;

/// What kind of failure it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorClass {
    /// The key or token was refused (401).
    Auth,
    /// The key may not use this model or endpoint (403).
    PermissionDenied,
    /// The service does not know the model (404, `model_not_found`).
    ModelNotFound,
    /// The request is malformed or refused as given (400).
    InvalidRequest,
    /// The input does not fit the model's context window.
    ContextOverflow,
    /// Too many requests (429).
    RateLimit,
    /// No credit or quota left (402, `insufficient_quota`).
    QuotaExhausted,
    /// A conflict with the service's state (409).
    Conflict,
    /// The service understood but could not process the request (422).
    Unprocessable,
    /// The service failed (5xx, `server_error`, `overloaded_error`).
    Server,
    /// The service did not answer in time.
    Timeout,
    /// No connection to the service.
    Connection,
    /// The reply is not the shape the wire promises.
    Protocol,
    /// The stream ended before the reply was complete.
    Interrupted,
    /// Anything else, including statuses with no class of their own.
    Other,
}

/// Where in the exchange the failure showed up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivery {
    /// As an HTTP error status, before any reply body.
    PreStream,
    /// As an error object inside an HTTP 200 body (gateways and compatible APIs do this).
    In200Body,
    /// After streaming had begun.
    MidStream,
}

/// A failed model call.
#[derive(Clone, Debug, PartialEq)]
pub struct LlmError {
    /// The wire the call spoke; it names the error kinds.
    pub wire: Wire,
    /// What kind of failure.
    pub class: ErrorClass,
    /// The HTTP status, when the failure had one.
    pub http_status: Option<u16>,
    /// The service's own message (no status prefix).
    pub message: String,
    /// How long the service asked the caller to wait.
    pub retry_after: Option<Duration>,
    /// The service's `x-should-retry` verdict, when it sent one; it decides over the class.
    pub should_retry: Option<bool>,
    /// The provider's error `code` or `type`.
    pub provider_code: Option<String>,
    /// The response body, cut at 16 KiB.
    pub raw_body: Option<String>,
    /// Where in the exchange it failed.
    pub delivered: Delivery,
}

/// Phrases a service uses to say the input does not fit.
const OVERFLOW: [&str; 5] = [
    "context_length_exceeded",
    "Input tokens exceed the configured limit",
    "prompt is too long",
    "ContextWindowExceededError",
    "exceeds the context window",
];

const RAW_BODY_LIMIT: usize = 16 * 1024;

/// The message inside an error body: `{"error": {"message"}}` (OpenAI, Anthropic, most
/// gateways), `{"error": "text"}`, `{"message"}`, `{"detail": "text"}` or FastAPI's
/// `{"detail": [{"loc": [...], "msg": "..."}]}` (a gateway's request validation), or the first
/// of a list of those (Google).
pub fn error_message(body: &Value) -> Option<String> {
    let text = |v: &Value| {
        v.as_str()
            .filter(|s| !s.trim().is_empty())
            .map(String::from)
    };
    let body = match body {
        Value::Array(a) => a.first()?,
        other => other,
    };
    let e = body.get("error").filter(|e| !e.is_null()).unwrap_or(body);
    text(e)
        .or_else(|| e.get("message").and_then(text))
        .or_else(|| body.get("message").and_then(text))
        .or_else(|| body.get("detail").and_then(text))
        .or_else(|| body.get("detail").and_then(validation_detail))
}

/// FastAPI's `detail` list: `body.messages: Field required` for each entry.
fn validation_detail(d: &Value) -> Option<String> {
    let parts: Vec<String> = d
        .as_array()?
        .iter()
        .filter_map(|item| {
            let msg = item
                .get("msg")
                .and_then(Value::as_str)
                .or_else(|| item.as_str())?;
            let loc: Vec<String> = item
                .get("loc")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|p| p.as_str().map_or_else(|| p.to_string(), String::from))
                .collect();
            Some(if loc.is_empty() {
                msg.to_string()
            } else {
                format!("{}: {msg}", loc.join("."))
            })
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// The text of a reply that is not a JSON error object: an HTML page by its title, any other
/// text with tags and runs of whitespace removed, cut short (FreeHand `agent.error_detail`).
fn plain_text(body: &str) -> Option<String> {
    let lower = body.to_ascii_lowercase();
    if let Some(open) = lower.find("<title>")
        && let Some(close) = lower[open..].find("</title>")
    {
        let title = body[open + 7..open + close].trim();
        if !title.is_empty() {
            return Some(title.chars().take(200).collect());
        }
    }
    let mut out = String::new();
    let mut in_tag = false;
    for c in body.chars() {
        match c {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    let collapsed = out.split_whitespace().collect::<Vec<_>>().join(" ");
    (!collapsed.is_empty()).then(|| collapsed.chars().take(400).collect())
}

/// A gateway (LiteLLM) puts the provider's error inside its own message, as JSON
/// (`litellm.APIError: ... {"error": {"message": "You have exceeded your monthly quota"}} ...`)
/// or as text (`litellm.InternalServerError: InternalServerError: OpenAIException - <provider
/// message>\n\nLiteLLM: model group 'x' failed with the error above.`; the format is
/// `litellm/exceptions.py` and `litellm/router.py`, observed on v1.113.0). The provider's
/// message is the one that says what is wrong; the text around it stays when there is none
/// (FreeHand `agent._innermost`).
pub fn innermost(message: &str) -> String {
    if let Some(start) = message.find('{')
        && let Some(Ok(inner)) = serde_json::Deserializer::from_str(&message[start..])
            .into_iter::<Value>()
            .next()
        && matches!(inner, Value::Object(_) | Value::Array(_))
        && let Some(deeper) = error_message(&inner)
        && !deeper.starts_with('{')
    {
        return innermost(&deeper);
    }
    if message.starts_with("litellm.")
        && let Some(i) = message.find("Exception - ")
    {
        let provider = message[i + "Exception - ".len()..]
            .lines()
            .next()
            .unwrap_or("")
            .trim();
        if !provider.is_empty() {
            return provider.chars().take(400).collect();
        }
    }
    message
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(400)
        .collect()
}

/// A message that may hold the provider's own: JSON inside it, or LiteLLM's exception wrapper.
fn is_wrapped(m: &str) -> bool {
    m.contains('{') || m.starts_with("litellm.")
}

/// What a failed reply says: the message of a JSON error body with a nested provider message
/// unwrapped, else the text of the body; `(shown, outer)`, where `outer` is the message before
/// unwrapping (the nested wrappers carry exception names such as `ContextWindowExceededError`).
fn detail(body: &str, parsed: Option<&Value>) -> (String, String) {
    let found = parsed.and_then(error_message);
    match found {
        Some(m) if is_wrapped(&m) => (innermost(&m), m),
        Some(m) => (m.clone(), m),
        None if parsed.is_some() => (String::new(), String::new()),
        None => {
            let t = plain_text(body).unwrap_or_default();
            (t.clone(), t)
        }
    }
}

fn error_code(body: &Value) -> Option<String> {
    let body = match body {
        Value::Array(a) => a.first()?,
        other => other,
    };
    let e = body.get("error").filter(|e| e.is_object()).unwrap_or(body);
    ["code", "type"].iter().find_map(|k| match e.get(*k) {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    })
}

/// A LiteLLM budget refusal: HTTP 422 with `type: budget_exceeded` (`litellm/proxy/_types.py`
/// `ProxyErrorTypes.budget_exceeded`) or `Budget has been exceeded!` (`litellm/exceptions.py`
/// `BudgetExceededError`, status `litellm.budget_exceeded_status_code` = 422).
fn is_unknown_model(message: &str) -> bool {
    message.contains("Invalid model name passed in model=")
}

fn is_budget(code: Option<&str>, message: &str) -> bool {
    code == Some("budget_exceeded") || message.contains("Budget has been exceeded")
}

fn class_of_status(status: u16, code: Option<&str>, message: &str) -> ErrorClass {
    let said = OVERFLOW[..4].iter().any(|s| message.contains(s))
        || code == Some("context_length_exceeded");
    if (status == 400 && said) || message.contains(OVERFLOW[4]) {
        return ErrorClass::ContextOverflow;
    }
    if is_budget(code, message) {
        return ErrorClass::QuotaExhausted;
    }
    // LiteLLM answers a name it does not serve with 400, not 404
    if status == 400 && is_unknown_model(message) {
        return ErrorClass::ModelNotFound;
    }
    match status {
        400 => ErrorClass::InvalidRequest,
        401 => ErrorClass::Auth,
        402 => ErrorClass::QuotaExhausted,
        403 => ErrorClass::PermissionDenied,
        404 => ErrorClass::ModelNotFound,
        409 => ErrorClass::Conflict,
        422 => ErrorClass::Unprocessable,
        429 => ErrorClass::RateLimit,
        s if s >= 500 => ErrorClass::Server,
        _ => ErrorClass::Other,
    }
}

fn class_of_code(code: Option<&str>, message: &str) -> ErrorClass {
    if OVERFLOW.iter().any(|s| message.contains(s)) {
        return ErrorClass::ContextOverflow;
    }
    if is_budget(code, message) {
        return ErrorClass::QuotaExhausted;
    }
    match code.unwrap_or("") {
        "context_length_exceeded" => ErrorClass::ContextOverflow,
        "rate_limit_exceeded" | "rate_limit_error" => ErrorClass::RateLimit,
        "authentication_error" | "invalid_api_key" => ErrorClass::Auth,
        "permission_error" | "permission_denied" => ErrorClass::PermissionDenied,
        "not_found_error" | "model_not_found" => ErrorClass::ModelNotFound,
        "invalid_request_error" => ErrorClass::InvalidRequest,
        "insufficient_quota" | "quota_exceeded" => ErrorClass::QuotaExhausted,
        "server_error"
        | "api_error"
        | "overloaded_error"
        | "service_unavailable"
        | "server_is_overloaded"
        | "service_unavailable_error" => ErrorClass::Server,
        // LiteLLM's `ProxyException.code` is the HTTP status as a string ("500", "429")
        n => match n.parse::<u16>() {
            Ok(status) => class_of_status(status, None, message),
            Err(_) => ErrorClass::Other,
        },
    }
}

/// The text of a failure says an attached image was refused (FreeHand `agent.image_input_error`):
/// some gateways report image validation as an HTTP 200 stream with an unknown error code, so
/// it is read from the words, not the class.
pub fn is_image_input_error(text: &str) -> bool {
    let t = text.to_lowercase();
    t.contains("input_image image_url normalization error")
        || t.contains("invalid_image")
        || t.contains("invalid image")
        || (t.contains("image data")
            && ["invalid", "valid image", "decode"]
                .iter()
                .any(|w| t.contains(w)))
}

impl LlmError {
    /// The failure says an attached image was refused ([`is_image_input_error`]); the caller
    /// that owns the conversation decides to drop its images and go on.
    pub fn rejects_image(&self) -> bool {
        is_image_input_error(&self.message)
            || self.raw_body.as_deref().is_some_and(is_image_input_error)
            || self
                .provider_code
                .as_deref()
                .is_some_and(is_image_input_error)
    }

    /// A failed HTTP status: `body` is the response text, `retry_after` the service's request.
    pub fn from_status(wire: Wire, status: u16, retry_after: Option<Duration>, body: &str) -> Self {
        let body = body.trim();
        let parsed = serde_json::from_str::<Value>(body).ok();
        let (message, outer) = detail(body, parsed.as_ref());
        let code = parsed.as_ref().and_then(error_code);
        LlmError {
            wire,
            class: class_of_status(status, code.as_deref(), &outer),
            should_retry: None,
            http_status: Some(status),
            provider_code: code,
            raw_body: (!body.is_empty()).then(|| body.chars().take(RAW_BODY_LIMIT).collect()),
            message,
            retry_after,
            delivered: Delivery::PreStream,
        }
    }

    /// An error object that arrived in a 200 body or in a stream (`err` is the object, or the
    /// whole body holding `error`). The class comes from its `code`/`type` and message.
    pub fn from_error_object(wire: Wire, delivered: Delivery, err: &Value) -> Self {
        let outer = error_message(err).unwrap_or_else(|| err.to_string());
        let message = if is_wrapped(&outer) {
            innermost(&outer)
        } else {
            outer.clone()
        };
        let code = error_code(err);
        LlmError {
            wire,
            class: class_of_code(code.as_deref(), &outer),
            should_retry: None,
            http_status: None,
            raw_body: Some(err.to_string().chars().take(RAW_BODY_LIMIT).collect()),
            provider_code: code,
            message,
            retry_after: None,
            delivered,
        }
    }

    fn bare(
        wire: Wire,
        class: ErrorClass,
        delivered: Delivery,
        message: impl Into<String>,
    ) -> Self {
        LlmError {
            wire,
            class,
            should_retry: None,
            http_status: None,
            message: message.into(),
            retry_after: None,
            provider_code: None,
            raw_body: None,
            delivered,
        }
    }

    /// Record the `x-should-retry` header of the reply.
    pub fn with_should_retry(mut self, v: Option<bool>) -> Self {
        self.should_retry = v;
        self
    }

    /// The service did not answer in time.
    pub fn timeout(wire: Wire) -> Self {
        Self::bare(
            wire,
            ErrorClass::Timeout,
            Delivery::PreStream,
            "Request timed out.",
        )
    }

    /// No connection (`detail` is added after the standard text).
    pub fn connection(wire: Wire, detail: Option<&str>) -> Self {
        let message = match detail {
            Some(d) => format!("Connection error: {d}"),
            None => "Connection error.".into(),
        };
        Self::bare(wire, ErrorClass::Connection, Delivery::PreStream, message)
    }

    /// The reply does not have the promised shape.
    pub fn protocol(wire: Wire, delivered: Delivery, message: impl Into<String>) -> Self {
        Self::bare(wire, ErrorClass::Protocol, delivered, message)
    }

    /// The stream broke off after it began.
    pub fn interrupted(wire: Wire, message: impl Into<String>) -> Self {
        Self::bare(wire, ErrorClass::Interrupted, Delivery::MidStream, message)
    }

    /// A stream error event: `server` marks a service-side failure.
    pub fn stream_event(wire: Wire, message: impl Into<String>, server: bool) -> Self {
        let class = if server {
            ErrorClass::Server
        } else {
            ErrorClass::Other
        };
        Self::bare(wire, class, Delivery::MidStream, message)
    }

    /// Worth trying again: a rate limit, a server failure, a timeout, a lost connection, a cut
    /// stream, a conflict or a status 408.
    pub fn retryable(&self) -> bool {
        if let Some(v) = self.should_retry {
            return v;
        }
        matches!(
            self.class,
            ErrorClass::RateLimit
                | ErrorClass::Server
                | ErrorClass::Timeout
                | ErrorClass::Connection
                | ErrorClass::Interrupted
                | ErrorClass::Conflict
        ) || self.http_status == Some(408)
    }

    /// The error kind the harness matches on.
    pub fn kind(&self) -> &'static str {
        use ErrorClass::*;
        let anthropic = self.wire == Wire::AnthropicMessages;
        let pick =
            |openai: &'static str, claude: &'static str| if anthropic { claude } else { openai };
        let mid_stream = self.delivered == Delivery::MidStream;
        match self.class {
            Auth => pick("OpenAIAuthenticationError", "AnthropicAuthenticationError"),
            PermissionDenied => pick(
                "OpenAIPermissionDeniedError",
                "AnthropicPermissionDeniedError",
            ),
            ModelNotFound => pick("OpenAIModelNotFoundError", "AnthropicModelNotFoundError"),
            InvalidRequest => pick("OpenAIInvalidRequestError", "AnthropicInvalidRequestError"),
            ContextOverflow if self.http_status.is_none_or(|s| s == 400) => pick(
                "OpenAIContextOverflowError",
                "AnthropicContextOverflowError",
            ),
            ContextOverflow => pick(
                "OpenAIAPIContextOverflowError",
                "AnthropicAPIContextOverflowError",
            ),
            RateLimit => pick("OpenAIRateLimitError", "AnthropicRateLimitError"),
            QuotaExhausted => pick("OpenAIQuotaExhaustedError", "AnthropicQuotaExhaustedError"),
            Conflict => "ConflictError",
            Unprocessable => "UnprocessableEntityError",
            Server if mid_stream => pick("OpenAIStreamServerError", "AnthropicStreamServerError"),
            Server => pick("OpenAIAPIError", "AnthropicAPIError"),
            Timeout => pick("OpenAITimeoutError", "AnthropicTimeoutError"),
            Connection => pick("OpenAIConnectionError", "AnthropicConnectionError"),
            Protocol => "APIResponseValidationError",
            Interrupted => "APIError",
            Other if self.http_status.is_some() => "APIStatusError",
            Other => "APIError",
        }
    }

    /// The message of the `Fail`: `Error code: <status> - <message>` for a failed status (the
    /// form `openai-python` uses and the harness parses), the message alone otherwise.
    pub fn fail_message(&self) -> String {
        match (self.http_status, self.delivered) {
            (Some(s), Delivery::PreStream) if self.message.is_empty() => format!("Error code: {s}"),
            (Some(s), Delivery::PreStream) => format!("Error code: {s} - {}", self.message),
            _ => self.message.clone(),
        }
    }
}

impl std::fmt::Display for LlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind(), self.fail_message())
    }
}

impl std::error::Error for LlmError {}

impl From<LlmError> for Fail {
    fn from(e: LlmError) -> Fail {
        Fail::Py(e.kind(), e.fail_message())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn status(code: u16, body: &str) -> LlmError {
        LlmError::from_status(Wire::ChatCompletions, code, None, body)
    }

    fn kind_and_message(e: LlmError) -> (&'static str, String) {
        match Fail::from(e) {
            Fail::Py(k, m) => (k, m),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn statuses_keep_the_kinds_the_openai_wire_always_had() {
        let cases = [
            (
                400,
                r#"{"error":{"message":"bad","code":"x"}}"#,
                "OpenAIInvalidRequestError",
            ),
            (
                400,
                r#"{"error":{"message":"too long","code":"context_length_exceeded"}}"#,
                "OpenAIContextOverflowError",
            ),
            (
                400,
                r#"{"error":{"message":"prompt is too long: 300000 tokens"}}"#,
                "OpenAIContextOverflowError",
            ),
            (
                413,
                r#"{"error":{"message":"the input exceeds the context window of this model"}}"#,
                "OpenAIAPIContextOverflowError",
            ),
            (401, "{}", "OpenAIAuthenticationError"),
            (402, "{}", "OpenAIQuotaExhaustedError"),
            (403, "{}", "OpenAIPermissionDeniedError"),
            (404, "{}", "OpenAIModelNotFoundError"),
            (409, "{}", "ConflictError"),
            (422, "{}", "UnprocessableEntityError"),
            (429, "{}", "OpenAIRateLimitError"),
            (500, "{}", "OpenAIAPIError"),
            (503, "<html>", "OpenAIAPIError"),
            (418, "{}", "APIStatusError"),
        ];
        for (code, body, kind) in cases {
            assert_eq!(status(code, body).kind(), kind, "{code} {body}");
        }
    }

    #[test]
    fn the_message_keeps_the_error_code_prefix_the_harness_parses() {
        let (k, m) = kind_and_message(status(
            400,
            r#"{"error":{"message":"maximum context length is 8192 tokens"}}"#,
        ));
        assert_eq!(
            (k, m.as_str()),
            (
                "OpenAIInvalidRequestError",
                "Error code: 400 - maximum context length is 8192 tokens"
            )
        );
        assert_eq!(kind_and_message(status(502, "")).1, "Error code: 502");
        assert_eq!(
            kind_and_message(status(404, r#"{"detail":"Not Found"}"#)).1,
            "Error code: 404 - Not Found"
        );
    }

    #[test]
    fn anthropic_errors_end_in_the_suffixes_the_harness_matches() {
        let e = LlmError::from_status(
            Wire::AnthropicMessages,
            400,
            None,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 1 > 0"}}"#,
        );
        assert_eq!(e.kind(), "AnthropicContextOverflowError");
        assert_eq!(e.provider_code.as_deref(), Some("invalid_request_error"));
        assert_eq!(
            LlmError::from_status(Wire::AnthropicMessages, 529, None, "{}").kind(),
            "AnthropicAPIError"
        );
        assert_eq!(
            LlmError::from_status(Wire::AnthropicMessages, 401, None, "{}").kind(),
            "AnthropicAuthenticationError"
        );
    }

    #[test]
    fn retry_after_and_raw_body_are_kept() {
        let e = LlmError::from_status(
            Wire::ChatCompletions,
            429,
            Some(Duration::from_secs(7)),
            r#"{"error":{"message":"slow","type":"rate_limit_error"}}"#,
        );
        assert_eq!(
            (e.retry_after, e.provider_code.as_deref(), e.retryable()),
            (Some(Duration::from_secs(7)), Some("rate_limit_error"), true)
        );
        assert!(e.raw_body.as_deref().unwrap().contains("slow"));
        assert!(!status(401, "{}").retryable());
    }

    #[test]
    fn an_error_object_in_a_200_body_is_classified_by_its_code() {
        let e = LlmError::from_error_object(
            Wire::ChatCompletions,
            Delivery::In200Body,
            &json!({"error": {"message": "quota gone", "code": "insufficient_quota"}}),
        );
        assert_eq!(
            (e.class, e.delivered, e.http_status),
            (ErrorClass::QuotaExhausted, Delivery::In200Body, None)
        );
        assert_eq!(kind_and_message(e).1, "quota gone");
        let e = LlmError::from_error_object(
            Wire::AnthropicMessages,
            Delivery::MidStream,
            &json!({"type": "overloaded_error", "message": "Overloaded"}),
        );
        assert_eq!(
            (e.class, e.kind()),
            (ErrorClass::Server, "AnthropicStreamServerError")
        );
    }

    #[test]
    fn transport_and_stream_failures_keep_their_old_kinds() {
        assert_eq!(
            LlmError::timeout(Wire::Responses).kind(),
            "OpenAITimeoutError"
        );
        assert_eq!(
            kind_and_message(LlmError::connection(Wire::Responses, None)),
            ("OpenAIConnectionError", "Connection error.".into())
        );
        assert_eq!(
            LlmError::stream_event(Wire::ChatCompletions, "x", true).kind(),
            "OpenAIStreamServerError"
        );
        assert_eq!(
            LlmError::stream_event(Wire::ChatCompletions, "x", false).kind(),
            "APIError"
        );
        assert_eq!(
            LlmError::protocol(Wire::ChatCompletions, Delivery::PreStream, "bad").kind(),
            "APIResponseValidationError"
        );
    }

    #[test]
    fn gateway_error_shapes_all_give_a_message_and_a_code() {
        // OpenAI: code is a string; LiteLLM puts the status there
        let e = status(
            429,
            r#"{"error":{"message":"slow","type":"throttling_error","param":null,"code":"429"}}"#,
        );
        assert_eq!(
            (e.message.as_str(), e.provider_code.as_deref()),
            ("slow", Some("429"))
        );
        // FastAPI request validation: a list under `detail`
        let e = status(
            422,
            r#"{"detail":[{"loc":["body","messages"],"msg":"Field required","type":"missing"}]}"#,
        );
        assert_eq!(e.message, "body.messages: Field required");
        assert_eq!(e.kind(), "UnprocessableEntityError");
        // plain text and an HTML page
        assert_eq!(
            status(502, "upstream  connect\nerror").message,
            "upstream connect error"
        );
        assert_eq!(
            status(
                503,
                "<html><head><title>503 Service Unavailable</title></head><body>x</body></html>"
            )
            .message,
            "503 Service Unavailable"
        );
        assert_eq!(status(500, "<p>boom <b>now</b></p>").message, "boom now");
        // a list of error objects (Google's shape)
        assert_eq!(
            status(400, r#"[{"error":{"message":"first"}}]"#).message,
            "first"
        );
    }

    #[test]
    fn a_nested_provider_message_is_unwrapped_but_the_wrapper_still_classifies() {
        let inner = r#"{\"error\": {\"message\": \"You have exceeded your monthly quota\"}}"#;
        let body = format!(
            r#"{{"error":{{"message":"litellm.APIError: APIError: OpenAIException - {inner} Received Model Group=gw","type":null,"param":null,"code":"500"}}}}"#
        );
        let e = status(500, &body);
        assert_eq!(e.message, "You have exceeded your monthly quota");
        assert_eq!(
            e.fail_message(),
            "Error code: 500 - You have exceeded your monthly quota"
        );
        // the wrapper's exception name still says it is a context overflow
        let body = r#"{"error":{"message":"litellm.ContextWindowExceededError: litellm.BadRequestError: {\"error\": {\"message\": \"too many tokens\"}}","code":"400"}}"#;
        let e = status(400, body);
        assert_eq!(
            (e.class, e.message.as_str()),
            (ErrorClass::ContextOverflow, "too many tokens")
        );
        // text with no JSON inside stays as it is
        assert_eq!(
            innermost("litellm.Timeout:   took too long"),
            "litellm.Timeout: took too long"
        );
    }

    #[test]
    fn a_wrapped_plain_text_message_is_unwrapped_on_every_path() {
        let text = "litellm.RateLimitError: RateLimitError: OpenAIException - Rate limit reached for fake\n\nLiteLLM: model group 'rl' failed with the error above. No fallback was attempted.";
        let e = status(
            429,
            &json!({"error": {"message": text, "type": "throttling_error", "code": "429"}})
                .to_string(),
        );
        assert_eq!(
            e.fail_message(),
            "Error code: 429 - Rate limit reached for fake"
        );
        let mid = LlmError::from_error_object(
            Wire::ChatCompletions,
            Delivery::MidStream,
            &json!({"error": {"message": "litellm.APIConnectionError: APIConnectionError: OpenAIException - upstream melted", "code": "500"}}),
        );
        assert_eq!(
            (mid.message.as_str(), mid.kind()),
            ("upstream melted", "OpenAIStreamServerError")
        );
    }

    #[test]
    fn a_budget_refusal_is_terminal_and_overload_and_server_errors_are_retryable() {
        let budget = status(
            422,
            r#"{"error":{"message":"Budget has been exceeded! Current cost: 5.1, Max budget: 5.0","type":"budget_exceeded","param":null,"code":"422"}}"#,
        );
        assert_eq!(
            (budget.class, budget.kind(), budget.retryable()),
            (
                ErrorClass::QuotaExhausted,
                "OpenAIQuotaExhaustedError",
                false
            )
        );
        assert!(!status(422, r#"{"detail":[{"msg":"x"}]}"#).retryable());
        for (code, retry) in [
            (400, false),
            (401, false),
            (403, false),
            (404, false),
            (408, true),
            (429, true),
            (500, true),
            (502, true),
        ] {
            assert_eq!(status(code, "{}").retryable(), retry, "{code}");
        }
        let overloaded = status(
            503,
            r#"{"error":{"message":"overloaded","type":"service_unavailable_error","param":null,"code":"server_is_overloaded"}}"#,
        );
        assert_eq!(
            (overloaded.class, overloaded.retryable()),
            (ErrorClass::Server, true)
        );
        // the service's own verdict decides over the class
        assert!(!status(429, "{}").with_should_retry(Some(false)).retryable());
        assert!(status(400, "{}").with_should_retry(Some(true)).retryable());
    }

    #[test]
    fn a_refused_image_is_recognised_by_its_words_wherever_it_arrives() {
        let e = LlmError::from_error_object(
            Wire::Responses,
            Delivery::In200Body,
            &json!({"error": {"message": "input_image image_url normalization error: bad", "code": "unknown"}}),
        );
        assert!(e.rejects_image());
        for t in [
            "invalid_image_format",
            "Invalid image",
            "the image data could not be decoded",
        ] {
            assert!(is_image_input_error(t), "{t}");
        }
        assert!(!is_image_input_error("bad temperature") && !is_image_input_error("image data ok"));
        assert!(!status(400, r#"{"error":{"message":"bad"}}"#).rejects_image());
    }

    #[test]
    fn a_stream_error_with_a_litellm_status_code_is_classified_by_it() {
        let mid = |code: &str| {
            LlmError::from_error_object(
                Wire::ChatCompletions,
                Delivery::MidStream,
                &json!({"error": {"message": "litellm.MidStreamFallbackError: x", "type": null, "param": null, "code": code}}),
            )
        };
        assert_eq!(
            (mid("500").class, mid("500").kind()),
            (ErrorClass::Server, "OpenAIStreamServerError")
        );
        assert_eq!(mid("429").class, ErrorClass::RateLimit);
        assert_eq!(mid("401").class, ErrorClass::Auth);
        assert_eq!(mid("not-a-number").class, ErrorClass::Other);
    }
}
