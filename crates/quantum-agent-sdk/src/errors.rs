//! Errors (`langgraph_sdk/errors.py`): HTTP status errors mapped to typed kinds, plus the
//! transport, decoding and argument errors the Python client raises as other exception types.

use serde_json::Value;

/// Which upstream exception class an HTTP status error maps to (`_map_status_error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ApiErrorKind {
    /// 400 `BadRequestError`.
    BadRequest,
    /// 401 `AuthenticationError`.
    Authentication,
    /// 403 `PermissionDeniedError`.
    PermissionDenied,
    /// 404 `NotFoundError`.
    NotFound,
    /// 409 `ConflictError`.
    Conflict,
    /// 422 `UnprocessableEntityError`.
    UnprocessableEntity,
    /// 429 `RateLimitError`.
    RateLimit,
    /// >= 500 `InternalServerError`.
    InternalServer,
    /// Any other >= 400 status: `APIStatusError`.
    Status,
    /// A plain `httpx.HTTPStatusError` (not mapped): what `request_reconnect` raises
    /// (`runs.wait`, `runs.join`, `runs.cancel(wait=True)`).
    Http,
}

impl ApiErrorKind {
    /// The typed kind for a status (`_map_status_error`).
    pub fn from_status(status: u16) -> Self {
        match status {
            400 => ApiErrorKind::BadRequest,
            401 => ApiErrorKind::Authentication,
            403 => ApiErrorKind::PermissionDenied,
            404 => ApiErrorKind::NotFound,
            409 => ApiErrorKind::Conflict,
            422 => ApiErrorKind::UnprocessableEntity,
            429 => ApiErrorKind::RateLimit,
            s if s >= 500 => ApiErrorKind::InternalServer,
            _ => ApiErrorKind::Status,
        }
    }

    /// The upstream exception class name.
    pub fn python_name(self) -> &'static str {
        match self {
            ApiErrorKind::BadRequest => "BadRequestError",
            ApiErrorKind::Authentication => "AuthenticationError",
            ApiErrorKind::PermissionDenied => "PermissionDeniedError",
            ApiErrorKind::NotFound => "NotFoundError",
            ApiErrorKind::Conflict => "ConflictError",
            ApiErrorKind::UnprocessableEntity => "UnprocessableEntityError",
            ApiErrorKind::RateLimit => "RateLimitError",
            ApiErrorKind::InternalServer => "InternalServerError",
            ApiErrorKind::Status => "APIStatusError",
            ApiErrorKind::Http => "HTTPStatusError",
        }
    }
}

/// An HTTP error response (`APIStatusError` and subclasses, or `httpx.HTTPStatusError`).
#[derive(Clone, Debug)]
pub struct ApiError {
    pub kind: ApiErrorKind,
    pub status: u16,
    /// `message`: from the body's `message`/`detail`/`error` (or `error.message`), else
    /// `"{status} {reason}"`.
    pub message: String,
    /// The decoded body: JSON, else text, else `None`.
    pub body: Option<Value>,
    pub code: Option<String>,
    pub param: Option<String>,
    pub r#type: Option<String>,
    /// `x-request-id` response header.
    pub request_id: Option<String>,
    pub method: String,
    pub url: String,
}

impl ApiError {
    /// Build from a status and decoded body (`_map_status_error`).
    pub fn new(kind: ApiErrorKind, status: u16, reason: &str, body: Option<Value>) -> Self {
        let message = extract_error_message(body.as_ref(), &format!("{status} {reason}"));
        let field = |k: &str| match &body {
            Some(Value::Object(m)) => m.get(k).and_then(Value::as_str).map(String::from),
            _ => None,
        };
        ApiError {
            kind,
            status,
            code: field("code"),
            param: field("param"),
            r#type: field("type"),
            message,
            body,
            request_id: None,
            method: String::new(),
            url: String::new(),
        }
    }
}

/// `_extract_error_message`.
pub fn extract_error_message(body: Option<&Value>, fallback: &str) -> String {
    if let Some(Value::Object(b)) = body {
        for key in ["message", "detail", "error"] {
            if let Some(Value::String(s)) = b.get(key)
                && !s.is_empty()
            {
                return s.clone();
            }
        }
        if let Some(Value::Object(e)) = b.get("error") {
            for key in ["message", "detail"] {
                if let Some(Value::String(s)) = e.get(key)
                    && !s.is_empty()
                {
                    return s.clone();
                }
            }
        }
    }
    fallback.to_string()
}

/// What failed at the transport level (`httpx.TransportError` subclasses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportKind {
    Connect,
    Timeout,
    /// The response body was cut off or malformed (`RemoteProtocolError`, `ReadError`).
    Read,
    /// Anything else, including the SDK's own `TransportError(...)` (wrong SSE content type,
    /// exhausted SSE reconnects, a run still running when its stream closed).
    Other,
}

/// Every error the client returns.
#[derive(Clone, Debug)]
pub enum Error {
    /// An HTTP status >= 400.
    Api(Box<ApiError>),
    /// A connection, timeout or body read failure.
    Transport { kind: TransportKind, message: String },
    /// A body that is not valid JSON (`orjson.JSONDecodeError`).
    Decode(String),
    /// An invalid argument (`ValueError`): reserved header, `.` in a store namespace label,
    /// cross-origin reconnect `Location`, ...
    Value(String),
    /// `runs.wait(raise_error=True)` on a run that ended in an error: `"{error}: {message}"`.
    Run(String),
    /// A thread-stream (v3) failure upstream raises as `RuntimeError`: a protocol error
    /// envelope, a failed run seen by `thread.output`, a bad `run.respond`.
    Runtime(String),
    /// The v3 WebSocket transport failed: a refused upgrade (`status`, websockets
    /// `InvalidStatus`) or a connection closed with an error (`close_code`, websockets
    /// `ConnectionClosedError`; `None` = closed without a close frame, 1006).
    WebSocket { status: Option<u16>, close_code: Option<u16>, message: String },
    /// A second handler registered where only one is allowed (`DuplicateHandlerError`).
    DuplicateHandler(String),
}

impl Error {
    /// The HTTP status, for [`Error::Api`].
    pub fn status(&self) -> Option<u16> {
        match self {
            Error::Api(e) => Some(e.status),
            Error::WebSocket { status, .. } => *status,
            _ => None,
        }
    }

    /// The HTTP status a refused stream carries (`is_non_retryable_stream_error`): the
    /// response status, the refused WebSocket upgrade's, or a WebSocket close code minus 4000.
    pub fn stream_status(&self) -> Option<i64> {
        match self {
            Error::WebSocket { close_code: Some(c), .. } => Some(*c as i64 - 4000),
            other => other.status().map(i64::from),
        }
    }

    /// The API error, if this is one.
    pub fn api(&self) -> Option<&ApiError> {
        match self {
            Error::Api(e) => Some(e),
            _ => None,
        }
    }

    /// The upstream exception class this error corresponds to.
    pub fn python_name(&self) -> &'static str {
        match self {
            Error::Api(e) => e.kind.python_name(),
            Error::Transport { kind: TransportKind::Connect, .. } => "ConnectError",
            Error::Transport { kind: TransportKind::Timeout, .. } => "TimeoutException",
            Error::Transport { kind: TransportKind::Read, .. } => "RemoteProtocolError",
            Error::Transport { kind: TransportKind::Other, .. } => "TransportError",
            Error::Decode(_) => "JSONDecodeError",
            Error::Value(_) => "ValueError",
            Error::Run(_) => "Exception",
            Error::Runtime(_) => "RuntimeError",
            Error::WebSocket { status: Some(_), .. } => "InvalidStatus",
            Error::WebSocket { .. } => "ConnectionClosedError",
            Error::DuplicateHandler(_) => "DuplicateHandlerError",
        }
    }

    pub(crate) fn transport(message: impl Into<String>) -> Self {
        Error::Transport { kind: TransportKind::Other, message: message.into() }
    }

    /// Retried by SSE reconnects (`TransportError`, `RateLimitError`, `InternalServerError`).
    pub(crate) fn is_reconnectable(&self) -> bool {
        match self {
            Error::Transport { .. } => true,
            Error::Api(e) => matches!(e.kind, ApiErrorKind::RateLimit | ApiErrorKind::InternalServer),
            _ => false,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Api(e) => write!(f, "{} ({} {} {}): {}", e.kind.python_name(), e.status, e.method, e.url, e.message),
            Error::Transport { message, .. } => write!(f, "{}: {message}", self.python_name()),
            Error::Decode(m) => write!(f, "JSONDecodeError: {m}"),
            Error::Value(m) => write!(f, "ValueError: {m}"),
            Error::Run(m) => f.write_str(m),
            Error::Runtime(m) => write!(f, "RuntimeError: {m}"),
            Error::WebSocket { message, .. } => write!(f, "{}: {message}", self.python_name()),
            Error::DuplicateHandler(m) => write!(f, "DuplicateHandlerError: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<reqwest::Error> for Error {
    fn from(e: reqwest::Error) -> Self {
        let kind = if e.is_timeout() {
            TransportKind::Timeout
        } else if e.is_connect() {
            TransportKind::Connect
        } else if e.is_body() || e.is_decode() || e.is_request() {
            TransportKind::Read
        } else {
            TransportKind::Other
        };
        let mut message = e.to_string();
        let mut src = std::error::Error::source(&e);
        while let Some(s) = src {
            message.push_str(": ");
            message.push_str(&s.to_string());
            src = s.source();
        }
        Error::Transport { kind, message }
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
