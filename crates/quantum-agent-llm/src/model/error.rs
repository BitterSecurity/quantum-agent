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
/// gateways), `{"error": "text"}`, `{"message"}` or `{"detail": "text"}`.
pub fn error_message(body: &Value) -> Option<String> {
    let text = |v: &Value| v.as_str().filter(|s| !s.is_empty()).map(String::from);
    let e = body.get("error").filter(|e| !e.is_null()).unwrap_or(body);
    text(e)
        .or_else(|| e.get("message").and_then(text))
        .or_else(|| body.get("message").and_then(text))
        .or_else(|| body.get("detail").and_then(text))
}

fn error_code(body: &Value) -> Option<String> {
    let e = body.get("error").filter(|e| e.is_object()).unwrap_or(body);
    ["code", "type"].iter().find_map(|k| match e.get(*k) {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    })
}

fn class_of_status(status: u16, code: Option<&str>, message: &str) -> ErrorClass {
    let said = OVERFLOW[..4].iter().any(|s| message.contains(s))
        || code == Some("context_length_exceeded");
    if (status == 400 && said) || message.contains(OVERFLOW[4]) {
        return ErrorClass::ContextOverflow;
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
    match code.unwrap_or("") {
        "context_length_exceeded" => ErrorClass::ContextOverflow,
        "rate_limit_exceeded" | "rate_limit_error" => ErrorClass::RateLimit,
        "authentication_error" | "invalid_api_key" => ErrorClass::Auth,
        "permission_error" | "permission_denied" => ErrorClass::PermissionDenied,
        "not_found_error" | "model_not_found" => ErrorClass::ModelNotFound,
        "invalid_request_error" => ErrorClass::InvalidRequest,
        "insufficient_quota" | "quota_exceeded" => ErrorClass::QuotaExhausted,
        "server_error" | "api_error" | "overloaded_error" | "service_unavailable" => {
            ErrorClass::Server
        }
        _ => ErrorClass::Other,
    }
}

impl LlmError {
    /// A failed HTTP status: `body` is the response text, `retry_after` the service's request.
    pub fn from_status(wire: Wire, status: u16, retry_after: Option<Duration>, body: &str) -> Self {
        let body = body.trim();
        let parsed = serde_json::from_str::<Value>(body).ok();
        let message = parsed.as_ref().and_then(error_message).unwrap_or_default();
        let code = parsed.as_ref().and_then(error_code);
        LlmError {
            wire,
            class: class_of_status(status, code.as_deref(), &message),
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
        let message = error_message(err).unwrap_or_else(|| err.to_string());
        let code = error_code(err);
        LlmError {
            wire,
            class: class_of_code(code.as_deref(), &message),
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
            http_status: None,
            message: message.into(),
            retry_after: None,
            provider_code: None,
            raw_body: None,
            delivered,
        }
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
            QuotaExhausted => "APIStatusError",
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
            (402, "{}", "APIStatusError"),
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
}
