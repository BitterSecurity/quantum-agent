//! HTTP layer (`_async/http.py`, `_shared/utilities.py`): JSON requests with typed status
//! errors, `request_reconnect` (follow `Location` when a response body is cut off), and SSE
//! streams that reconnect with `Last-Event-ID`.

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use futures_core::Stream;
use futures_util::StreamExt;
use reqwest::Method;
use serde_json::Value;

use crate::errors::{ApiError, ApiErrorKind, Error, Result};
use crate::sse::{BytesLineDecoder, SseDecoder, StreamPart};

/// Request headers, in order. Later entries replace earlier ones with the same name.
pub type Headers = Vec<(String, String)>;
/// Query parameters (`QueryParamTypes`), in order. Values encode like httpx: `true`/`false`,
/// `null` as an empty value, lists as repeated keys.
pub type Params = Vec<(String, Value)>;

/// The response a hook sees (`on_response=`).
#[derive(Clone, Debug)]
pub struct ResponseInfo {
    pub status: u16,
    pub headers: reqwest::header::HeaderMap,
    pub url: String,
}

/// `on_response=` hook.
pub type OnResponse = Arc<dyn Fn(&ResponseInfo) + Send + Sync>;

/// A stream of SSE parts.
pub type SseStream = Pin<Box<dyn Stream<Item = Result<StreamPart>> + Send>>;

/// Connection-attempt backoff of httpx's `AsyncHTTPTransport(retries=…)`
/// (httpcore `exponential_backoff(0.5)`: 0, 0.5, 1, 2, 4 …).
fn connect_backoff(attempt: u32) -> Duration {
    if attempt == 0 { Duration::ZERO } else { Duration::from_secs_f64(0.5 * 2f64.powi(attempt as i32 - 1)) }
}

/// `_reconnect_delay`: exponential backoff capped at `cap`, plus up to 25% jitter.
pub fn reconnect_delay(attempt: u32, base: f64, cap: f64) -> Duration {
    let delay = cap.min(base * 2f64.powi(attempt as i32));
    Duration::from_secs_f64(delay + rand_unit() * delay * 0.25)
}

fn rand_unit() -> f64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static S: AtomicU64 = AtomicU64::new(0);
    let mut x = S.load(Ordering::Relaxed);
    if x == 0 {
        x = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64) | 1;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    S.store(x, Ordering::Relaxed);
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// `_quote_path_param`: percent-encode a path segment (nothing is safe but `A-Za-z0-9_.-~`);
/// an all-dot value is encoded as `%2E`s so it cannot act as `.`/`..`.
pub fn quote_path_param(value: &str) -> String {
    let q = quote(value, false);
    if !q.is_empty() && q.chars().all(|c| c == '.') { "%2E".repeat(q.len()) } else { q }
}

/// `urllib.parse.quote(safe="")` (`plus=false`) / `quote_plus(safe="")` (`plus=true`).
fn quote(s: &str, plus: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => out.push(b as char),
            b' ' if plus => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// httpx `primitive_value_to_str`.
fn param_str(v: &Value) -> String {
    match v {
        Value::Bool(true) => "true".into(),
        Value::Bool(false) => "false".into(),
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() && f.fract() == 0.0 && f.abs() < 1e16 => format!("{f:.1}"),
            _ => n.to_string(),
        },
        other => other.to_string(),
    }
}

/// Encode query parameters as httpx does (`urlencode` with `quote_plus`).
pub fn encode_params(params: &Params) -> String {
    let mut parts = Vec::new();
    for (k, v) in params {
        let vals: Vec<&Value> = match v {
            Value::Array(a) => a.iter().collect(),
            other => vec![other],
        };
        for x in vals {
            parts.push(format!("{}={}", quote(k, true), quote(&param_str(x), true)));
        }
    }
    parts.join("&")
}

/// `dict.update`: `extra` replaces keys of `base` (in place) or appends.
pub(crate) fn merge_params(mut base: Params, extra: Option<&Params>) -> Params {
    if let Some(extra) = extra {
        for (k, v) in extra {
            match base.iter_mut().find(|(bk, _)| bk == k) {
                Some(slot) => slot.1 = v.clone(),
                None => base.push((k.clone(), v.clone())),
            }
        }
    }
    base
}

/// Header `update` with case-insensitive names (httpx `Headers` semantics).
pub(crate) fn merge_headers(base: &mut Headers, extra: &Headers) {
    for (k, v) in extra {
        match base.iter_mut().find(|(bk, _)| bk.eq_ignore_ascii_case(k)) {
            Some(slot) => slot.1 = v.clone(),
            None => base.push((k.clone(), v.clone())),
        }
    }
}

fn default_port(scheme: &str) -> u16 {
    if scheme == "https" { 443 } else { 80 }
}

/// `_validate_reconnect_location`: a reconnect `Location` must be relative or same-origin
/// (scheme, host, port), else the client's credentials would go to another server.
pub fn validate_reconnect_location(base_url: &str, location: &str) -> Result<()> {
    let base = reqwest::Url::parse(base_url).map_err(|e| Error::Value(e.to_string()))?;
    let base_origin = (base.scheme().to_string(), base.host_str().unwrap_or("").to_lowercase(), base.port().unwrap_or(default_port(base.scheme())));
    let loc_origin = if let Some(rest) = location.strip_prefix("//") {
        let host = rest.split(['/', '?', '#']).next().unwrap_or("");
        let (h, p) = match host.rsplit_once(':') {
            Some((h, p)) if p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty() => (h, p.parse().unwrap_or(80)),
            _ => (host, 80),
        };
        (String::new(), h.to_lowercase(), p)
    } else {
        match reqwest::Url::parse(location) {
            Ok(u) => (u.scheme().to_string(), u.host_str().unwrap_or("").to_lowercase(), u.port().unwrap_or(default_port(u.scheme()))),
            Err(_) => return Ok(()),
        }
    };
    if base_origin != loc_origin {
        return Err(Error::Value(format!(
            "Refusing to follow cross-origin reconnect Location: '{location}' (origin ('{}', '{}', {})) does not match base URL origin ('{}', '{}', {})",
            loc_origin.0, loc_origin.1, loc_origin.2, base_origin.0, base_origin.1, base_origin.2
        )));
    }
    Ok(())
}

/// `_run_url_from_stream_location`: `…/threads/T/runs/R/stream` → `…/threads/T/runs/R`
/// (query dropped), else `None`.
pub fn run_url_from_stream_location(location: &str) -> Option<String> {
    let (origin, rest) = match location.find("://") {
        Some(i) => {
            let after = &location[i + 3..];
            let end = after.find(['/', '?', '#']).unwrap_or(after.len());
            (&location[..i + 3 + end], &after[end..])
        }
        None => match location.strip_prefix("//") {
            Some(after) => {
                let end = after.find(['/', '?', '#']).unwrap_or(after.len());
                (&location[..2 + end], &after[end..])
            }
            None => ("", location),
        },
    };
    let path = rest.split(['?', '#']).next().unwrap_or("");
    let prefix = path.strip_suffix("/stream")?;
    let segs: Vec<&str> = prefix.rsplitn(5, '/').collect();
    match segs.as_slice() {
        [run, "runs", thread, "threads", _rest] if !run.is_empty() && !thread.is_empty() => Some(format!("{origin}{prefix}")),
        _ => None,
    }
}

/// `_run_check_headers`.
fn run_check_headers(reconnect: &Headers) -> Headers {
    let mut h: Headers = reconnect
        .iter()
        .filter(|(k, _)| !k.eq_ignore_ascii_case("accept") && !k.eq_ignore_ascii_case("last-event-id"))
        .cloned()
        .collect();
    h.push(("Accept".into(), "application/json".into()));
    h
}

/// `_get_run_metadata_from_response`: `(/threads/T)?/runs/R` in `Content-Location`.
pub fn run_metadata_from_content_location(loc: &str) -> Option<crate::schema::RunCreateMetadata> {
    let i = loc.rfind("/runs/")?;
    let run_id = &loc[i + 6..];
    if run_id.is_empty() {
        return None;
    }
    let head = &loc[..i];
    let thread_id = head.find("/threads/").map(|j| head[j + 9..].to_string()).filter(|t| !t.is_empty());
    Some(crate::schema::RunCreateMetadata { run_id: run_id.to_string(), thread_id })
}

fn info(r: &reqwest::Response) -> ResponseInfo {
    ResponseInfo { status: r.status().as_u16(), headers: r.headers().clone(), url: r.url().to_string() }
}

/// `_adecode_json`: empty body → `Null`.
fn decode_json(body: &[u8]) -> Result<Value> {
    if body.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(body).map_err(|e| Error::Decode(e.to_string()))
}

/// The error body as JSON, else text, else `None` (`_adecode_error_body`).
fn error_body(bytes: Option<bytes::Bytes>) -> Option<Value> {
    let data = bytes?;
    if data.is_empty() {
        return None;
    }
    serde_json::from_slice(&data).ok().or_else(|| String::from_utf8(data.to_vec()).ok().map(Value::String))
}

/// `_araise_for_status_typed` (`typed=true`) or `response.raise_for_status()` (`typed=false`).
async fn raise_for_status(r: reqwest::Response, typed: bool) -> Result<reqwest::Response> {
    let status = r.status();
    if status.as_u16() < 400 {
        return Ok(r);
    }
    let url = r.url().to_string();
    let request_id = r.headers().get("x-request-id").and_then(|v| v.to_str().ok()).map(String::from);
    let body = error_body(r.bytes().await.ok());
    let reason = status.canonical_reason().unwrap_or("HTTP Error");
    let mut e = if typed {
        ApiError::new(ApiErrorKind::from_status(status.as_u16()), status.as_u16(), reason, body)
    } else {
        let class = if status.is_client_error() { "Client error" } else { "Server error" };
        let mut e = ApiError::new(ApiErrorKind::Http, status.as_u16(), reason, body);
        e.message = format!("{class} '{} {reason}' for url '{url}'", status.as_u16());
        e
    };
    e.request_id = request_id;
    e.url = url;
    Err(Error::Api(Box::new(e)))
}

/// The in-process transport's handler (`get_client(url=None)`): a request in, a response out,
/// with no network in between (upstream: httpx `ASGITransport` over `langgraph_api.server.app`).
pub type LoopbackService = Arc<
    dyn Fn(http::Request<bytes::Bytes>) -> Pin<Box<dyn std::future::Future<Output = std::result::Result<http::Response<reqwest::Body>, String>> + Send>>
        + Send
        + Sync,
>;

static LOOPBACK: std::sync::RwLock<Option<LoopbackService>> = std::sync::RwLock::new(None);

/// `configure_loopback_transports(app)`: install the in-process handler that clients created
/// with `url=None` send to. Clients created before this call use it too (looked up per request,
/// like upstream's deferred transports).
pub fn configure_loopback_transport(service: LoopbackService) {
    *LOOPBACK.write().unwrap() = Some(service);
}

/// A path segment made only of `%2E`s (what [`quote_path_param`] makes of `.`/`..` ids).
fn has_dot_segment(url: &str) -> bool {
    let path = url.split_once("://").map_or(url, |(_, r)| r.find('/').map_or("", |i| &r[i..]));
    let path = path.split(['?', '#']).next().unwrap_or("");
    path.split('/').any(|seg| !seg.is_empty() && seg.len() % 3 == 0 && seg.as_bytes().chunks(3).all(|c| c.eq_ignore_ascii_case(b"%2E")))
}

/// httpx's default connection limit (`Limits(max_connections=100)`): at most this many
/// requests of one client are in flight; the next waits for a slot up to the pool timeout.
pub const MAX_CONNECTIONS: usize = 100;

/// The connection pool's slots (`httpx` `max_connections` + `pool` timeout).
#[derive(Debug)]
pub(crate) struct Pool {
    slots: Arc<tokio::sync::Semaphore>,
    timeout: Option<Duration>,
}

/// A held pool slot; released on drop (when the response has been read or dropped).
pub(crate) type PoolSlot = Option<tokio::sync::OwnedSemaphorePermit>;

/// Async HTTP client for the LangGraph API (`HttpClient`).
#[derive(Clone)]
pub struct HttpClient {
    client: reqwest::Client,
    /// Base URL, ending with `/`.
    base_url: String,
    /// Connection attempts after the first one fails to connect.
    retries: u32,
    /// The client's default headers (also sent on the raw and in-process paths).
    default_headers: Headers,
    /// Send through the in-process transport ([`configure_loopback_transport`]).
    loopback: bool,
    /// The client's cookie jar (httpx keeps one per client): also read for the WebSocket
    /// handshake of the v3 thread stream.
    jar: Option<Arc<reqwest::cookie::Jar>>,
    /// In-flight request limit and pool timeout; `None` = unlimited.
    pool: Option<Arc<Pool>>,
    /// Set by [`HttpClient::close`] (shared by clones).
    closed: Arc<std::sync::atomic::AtomicBool>,
}

impl HttpClient {
    /// Wrap a configured `reqwest` client (its default headers and timeouts apply).
    pub fn new(client: reqwest::Client, base_url: &str) -> Self {
        let mut base_url = base_url.to_string();
        if !base_url.ends_with('/') {
            base_url.push('/');
        }
        HttpClient { client, base_url, retries: 5, default_headers: Vec::new(), loopback: false, jar: None, pool: None, closed: Default::default() }
    }

    /// `aclose()` / `close()`: later requests fail as httpx's do on a closed client.
    pub fn close(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether [`Self::close`] was called.
    pub fn is_closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The cookie jar the `reqwest` client was built with (`cookie_provider`), so other
    /// transports (the v3 WebSocket handshake) send the same cookies.
    pub fn with_cookie_jar(mut self, jar: Arc<reqwest::cookie::Jar>) -> Self {
        self.jar = Some(jar);
        self
    }

    /// Limit in-flight requests to `max` (httpx `max_connections`); a request waits for a slot
    /// at most `timeout` (httpx `pool` timeout, `None` = forever), then fails with a
    /// [`crate::TransportKind::Timeout`] error (`PoolTimeout`).
    pub fn with_pool_limit(mut self, max: usize, timeout: Option<Duration>) -> Self {
        self.pool = Some(Arc::new(Pool { slots: Arc::new(tokio::sync::Semaphore::new(max)), timeout }));
        self
    }

    /// Take a pool slot (no-op without a limit).
    pub(crate) async fn slot(&self) -> Result<PoolSlot> {
        let Some(pool) = &self.pool else { return Ok(None) };
        let acquire = pool.slots.clone().acquire_owned();
        let permit = match pool.timeout {
            Some(t) => tokio::time::timeout(t, acquire).await.map_err(|_| Error::Transport { kind: crate::errors::TransportKind::Timeout, message: "PoolTimeout: no connection slot became free within the pool timeout".into() })?,
            None => acquire.await,
        };
        Ok(permit.ok())
    }

    /// The `Cookie` header the client's jar has for `url` (`_cookie_header`).
    pub(crate) fn cookie_header(&self, url: &str) -> Option<String> {
        use reqwest::cookie::CookieStore;
        let jar = self.jar.as_ref()?;
        let u = reqwest::Url::parse(url).ok()?;
        jar.cookies(&u).and_then(|v| v.to_str().ok().map(String::from))
    }

    /// The client's default headers (user agent, api key, custom headers).
    pub fn default_headers(&self) -> &Headers {
        &self.default_headers
    }

    /// The headers every request carries (user agent, api key, custom headers); used by the
    /// transports that bypass `reqwest`.
    pub fn with_default_headers(mut self, headers: Headers) -> Self {
        self.default_headers = headers;
        self
    }

    /// Route every request to the in-process handler ([`configure_loopback_transport`]).
    pub fn in_process(mut self) -> Self {
        self.loopback = true;
        self
    }

    fn raw_request(&self, method: &Method, url: &str, headers: &Headers, body: Option<&Vec<u8>>, origin_form: bool) -> Result<http::Request<bytes::Bytes>> {
        let target = if origin_form {
            let rest = url.split_once("://").map_or(url, |(_, r)| r);
            rest.find('/').map_or("/", |i| &rest[i..]).to_string()
        } else {
            url.to_string()
        };
        let mut all = self.default_headers.clone();
        merge_headers(&mut all, headers);
        let mut b = http::Request::builder().method(method.as_str()).uri(target);
        if origin_form {
            let host = url.split_once("://").map_or("", |(_, r)| r.split('/').next().unwrap_or(""));
            b = b.header("host", host);
        }
        for (k, v) in &all {
            b = b.header(k.as_str(), v.as_str());
        }
        if !all.iter().any(|(k, _)| k.eq_ignore_ascii_case("accept")) {
            b = b.header("accept", "*/*");
        }
        let data = bytes::Bytes::from(body.cloned().unwrap_or_default());
        if body.is_some() {
            b = b.header("content-length", data.len().to_string());
        }
        b.body(data).map_err(|e| Error::Value(e.to_string()))
    }

    /// One HTTP/1.1 exchange without URL normalization: `reqwest` parses every URL as a WHATWG
    /// URL, which turns a `%2E%2E` segment into `..` and collapses it. Plain `http` only.
    async fn send_raw(&self, req: http::Request<bytes::Bytes>, url: &str) -> Result<reqwest::Response> {
        let (scheme, rest) = url.split_once("://").unwrap_or(("http", url));
        if scheme != "http" {
            return Err(Error::Value(format!("a '.'/'..' path segment is only supported over http, not {scheme}")));
        }
        let host = rest.split('/').next().unwrap_or("");
        let addr = if host.contains(':') { host.to_string() } else { format!("{host}:80") };
        let tcp = tokio::net::TcpStream::connect(&addr).await.map_err(|e| Error::Transport { kind: crate::errors::TransportKind::Connect, message: e.to_string() })?;
        let (mut sender, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tcp))
            .await
            .map_err(|e| Error::transport(e.to_string()))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = req.map(http_body_util::Full::new);
        let resp = sender.send_request(req).await.map_err(|e| Error::Transport { kind: crate::errors::TransportKind::Read, message: e.to_string() })?;
        let (parts, body) = resp.into_parts();
        let body = reqwest::Body::wrap_stream(http_body_util::BodyDataStream::new(body));
        Ok(reqwest::Response::from(http::Response::from_parts(parts, body)))
    }

    async fn send_loopback(&self, req: http::Request<bytes::Bytes>) -> Result<reqwest::Response> {
        let svc = LOOPBACK.read().unwrap().clone().ok_or_else(|| Error::transport("in-process transport is not configured (configure_loopback_transport)"))?;
        let resp = svc(req).await.map_err(Error::transport)?;
        Ok(reqwest::Response::from(resp))
    }

    /// Set how many times a failed connection is retried (default 5).
    pub fn with_retries(mut self, retries: u32) -> Self {
        self.retries = retries;
        self
    }

    /// The base URL (with a trailing `/`).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The underlying `reqwest` client.
    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    /// httpx `_merge_url`: a relative path is appended to the base URL's path.
    fn merge_url(&self, path: &str) -> String {
        if reqwest::Url::parse(path).is_ok() {
            return path.to_string();
        }
        format!("{}{}", self.base_url, path.trim_start_matches('/'))
    }

    /// Send one request, retrying failed connections.
    async fn send(&self, method: Method, path: &str, params: &Params, headers: &Headers, body: Option<Vec<u8>>) -> Result<reqwest::Response> {
        if self.is_closed() {
            return Err(Error::Runtime("Cannot send a request, as the client has been closed.".into()));
        }
        let mut url = self.merge_url(path);
        if !params.is_empty() {
            url.push(if url.contains('?') { '&' } else { '?' });
            url.push_str(&encode_params(params));
        }
        if self.loopback {
            let req = self.raw_request(&method, &url, headers, body.as_ref(), false)?;
            return self.send_loopback(req).await;
        }
        if has_dot_segment(&url) {
            let req = self.raw_request(&method, &url, headers, body.as_ref(), true)?;
            return self.send_raw(req, &url).await;
        }
        let mut attempt = 0;
        loop {
            let mut rb = self.client.request(method.clone(), &url);
            for (k, v) in headers {
                rb = rb.header(k.as_str(), v.as_str());
            }
            if let Some(b) = &body {
                rb = rb.body(b.clone());
            }
            match rb.send().await {
                Ok(r) => return Ok(r),
                Err(e) if e.is_connect() && attempt < self.retries => {
                    tokio::time::sleep(connect_backoff(attempt)).await;
                    attempt += 1;
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    async fn json_request(
        &self,
        method: Method,
        path: &str,
        json: Option<&Value>,
        params: &Params,
        headers: Option<&Headers>,
        on_response: Option<&OnResponse>,
    ) -> Result<Value> {
        let mut h: Headers = Vec::new();
        let body = match json {
            Some(v) => {
                h.push(("Content-Type".into(), "application/json".into()));
                Some(serde_json::to_vec(v).map_err(|e| Error::Value(e.to_string()))?)
            }
            None => Some(Vec::new()),
        };
        if let Some(extra) = headers {
            merge_headers(&mut h, extra);
        }
        let _slot = self.slot().await?;
        let r = self.send(method.clone(), path, params, &h, body).await?;
        if let Some(cb) = on_response {
            cb(&info(&r));
        }
        let r = raise_for_status(r, true).await.map_err(|e| with_method(e, &method))?;
        decode_json(&r.bytes().await?)
    }

    /// `POST` JSON and return the status and raw body; status errors are untyped
    /// (`response.raise_for_status()`), as the v3 protocol transport raises them.
    pub async fn post_raw(&self, path: &str, json: &Value, headers: &Headers) -> Result<(u16, bytes::Bytes)> {
        let body = serde_json::to_vec(json).map_err(|e| Error::Value(e.to_string()))?;
        let _slot = self.slot().await?;
        let r = self.send(Method::POST, path, &Vec::new(), headers, Some(body)).await?;
        let r = raise_for_status(r, false).await.map_err(|e| with_method(e, &Method::POST))?;
        let status = r.status().as_u16();
        Ok((status, r.bytes().await?))
    }

    /// `GET`, JSON response.
    pub async fn get(&self, path: &str, params: &Params, headers: Option<&Headers>, on_response: Option<&OnResponse>) -> Result<Value> {
        let _slot = self.slot().await?;
        let r = self.send(Method::GET, path, params, headers.unwrap_or(&Vec::new()), None).await?;
        if let Some(cb) = on_response {
            cb(&info(&r));
        }
        let r = raise_for_status(r, true).await.map_err(|e| with_method(e, &Method::GET))?;
        decode_json(&r.bytes().await?)
    }

    /// `POST` a JSON body (`None`: an empty body), JSON response.
    pub async fn post(&self, path: &str, json: Option<&Value>, params: &Params, headers: Option<&Headers>, on_response: Option<&OnResponse>) -> Result<Value> {
        self.json_request(Method::POST, path, json, params, headers, on_response).await
    }

    /// `PUT` a JSON body, JSON response.
    pub async fn put(&self, path: &str, json: &Value, params: &Params, headers: Option<&Headers>, on_response: Option<&OnResponse>) -> Result<Value> {
        self.json_request(Method::PUT, path, Some(json), params, headers, on_response).await
    }

    /// `PATCH` a JSON body, JSON response.
    pub async fn patch(&self, path: &str, json: &Value, params: &Params, headers: Option<&Headers>, on_response: Option<&OnResponse>) -> Result<Value> {
        self.json_request(Method::PATCH, path, Some(json), params, headers, on_response).await
    }

    /// `DELETE`, with an optional JSON body; the response body is ignored.
    pub async fn delete(&self, path: &str, json: Option<&Value>, params: &Params, headers: Option<&Headers>, on_response: Option<&OnResponse>) -> Result<()> {
        let mut h: Headers = Vec::new();
        let body = match json {
            Some(v) => {
                h.push(("Content-Type".into(), "application/json".into()));
                Some(serde_json::to_vec(v).map_err(|e| Error::Value(e.to_string()))?)
            }
            None => None,
        };
        if let Some(extra) = headers {
            merge_headers(&mut h, extra);
        }
        let _slot = self.slot().await?;
        let r = self.send(Method::DELETE, path, params, &h, body).await?;
        if let Some(cb) = on_response {
            cb(&info(&r));
        }
        raise_for_status(r, true).await.map_err(|e| with_method(e, &Method::DELETE))?;
        Ok(())
    }

    /// `request_reconnect`: send a request; if the response has a `Location` and its body is
    /// cut off, `GET` the location (up to `reconnect_limit` times, with backoff), retrying only
    /// transport errors, 429 and 5xx. Status errors here are untyped ([`ApiErrorKind::Http`]).
    #[allow(clippy::too_many_arguments)]
    pub async fn request_reconnect(
        &self,
        path: &str,
        method: Method,
        json: Option<&Value>,
        params: &Params,
        headers: Option<&Headers>,
        on_response: Option<&OnResponse>,
        reconnect_limit: u32,
    ) -> Result<Value> {
        let mut h: Headers = Vec::new();
        let body = match json {
            Some(v) => {
                h.push(("Content-Type".into(), "application/json".into()));
                Some(serde_json::to_vec(v).map_err(|e| Error::Value(e.to_string()))?)
            }
            None => None,
        };
        if let Some(extra) = headers {
            merge_headers(&mut h, extra);
        }
        let slot = self.slot().await?;
        let r = self.send(method.clone(), path, params, &h, body).await?;
        if let Some(cb) = on_response {
            cb(&info(&r));
        }
        let r = raise_for_status(r, false).await.map_err(|e| with_method(e, &method))?;
        let loc = r.headers().get("location").and_then(|v| v.to_str().ok()).map(String::from);
        let Some(loc) = loc.filter(|l| reconnect_limit > 0 && !l.is_empty()) else {
            return decode_json(&r.bytes().await?);
        };
        validate_reconnect_location(&self.base_url, &loc)?;
        let read = r.bytes().await;
        drop(slot);
        match read {
            Ok(b) => decode_json(&b),
            Err(_) => {
                for attempt in 0..reconnect_limit {
                    tokio::time::sleep(reconnect_delay(attempt, 1.0, 5.0)).await;
                    let last = attempt == reconnect_limit - 1;
                    match Box::pin(self.request_reconnect(&loc, Method::GET, None, &Vec::new(), headers, None, 0)).await {
                        Ok(v) => return Ok(v),
                        Err(Error::Api(e)) => {
                            if last || (e.status != 429 && e.status < 500) {
                                return Err(Error::Api(e));
                            }
                        }
                        Err(e @ Error::Transport { .. }) => {
                            if last {
                                return Err(e);
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
                Ok(Value::Null)
            }
        }
    }

    /// `_acheck_run`: after a run's stream closed without `end`/`error`, ask the run; a
    /// pending/running run (or a failed check that looks like a restart) means "reconnect".
    async fn check_run(&self, stream_location: &str, headers: &Headers) -> Option<Error> {
        let run_url = run_url_from_stream_location(stream_location)?;
        let _slot = match self.slot().await {
            Ok(s) => s,
            Err(e) => return Some(e),
        };
        let r = match self.send(Method::GET, &run_url, &Vec::new(), &run_check_headers(headers), None).await {
            Ok(r) => r,
            Err(e) => return Some(e),
        };
        let st = r.status().as_u16();
        if st == 429 || st >= 500 {
            return raise_for_status(r, true).await.err();
        }
        if !r.status().is_success() {
            return None;
        }
        let body = match r.bytes().await {
            Ok(b) => b,
            Err(e) => return Some(e.into()),
        };
        let status = decode_json(&body).ok()?.get("status")?.as_str()?.to_string();
        if status == "pending" || status == "running" {
            return Some(Error::transport("Stream closed while the run was still pending or running"));
        }
        None
    }

    /// `stream`: an SSE request; reconnects (`GET Location`, `Last-Event-ID`) after drops once
    /// the server sent a `Location`, up to 5 attempts in a row without progress.
    pub fn stream(&self, path: &str, method: Method, json: Option<Value>, params: Params, headers: Option<Headers>, on_response: Option<OnResponse>) -> SseStream {
        let this = self.clone();
        let path = path.to_string();
        Box::pin(async_stream::stream! {
            let mut request_headers: Headers = Vec::new();
            let content = match &json {
                Some(v) => match serde_json::to_vec(v) {
                    Ok(b) => {
                        request_headers.push(("Content-Type".into(), "application/json".into()));
                        Some(b)
                    }
                    Err(e) => {
                        yield Err(Error::Value(e.to_string()));
                        return;
                    }
                },
                None => None,
            };
            request_headers.push(("Accept".into(), "text/event-stream".into()));
            request_headers.push(("Cache-Control".into(), "no-store".into()));
            if let Some(h) = &headers {
                merge_headers(&mut request_headers, h);
            }
            let reconnect_headers: Headers = request_headers
                .iter()
                .filter(|(k, _)| !k.eq_ignore_ascii_case("content-length") && !k.eq_ignore_ascii_case("content-type"))
                .cloned()
                .collect();
            let mut last_event_id: Option<String> = None;
            let mut reconnect_path: Option<String> = None;
            let mut reconnect_attempts: u32 = 0;
            let max_reconnect_attempts: u32 = 5;
            let mut run_ended = false;
            loop {
                let mut current = if reconnect_path.is_none() { request_headers.clone() } else { reconnect_headers.clone() };
                if last_event_id.is_some() {
                    current.retain(|(k, _)| !k.eq_ignore_ascii_case("last-event-id"));
                }
                if let Some(id) = last_event_id.as_ref().filter(|i| !i.is_empty()) {
                    current.push(("Last-Event-ID".into(), id.clone()));
                }
                let (m, body, p) = if reconnect_path.is_none() {
                    (method.clone(), content.clone(), params.clone())
                } else {
                    (Method::GET, None, Vec::new())
                };
                let target = reconnect_path.clone().unwrap_or_else(|| path.clone());
                let mut reconnect_cause: Option<Error> = None;
                let slot = match this.slot().await {
                    Ok(s) => s,
                    Err(e) => {
                        yield Err(e);
                        return;
                    }
                };
                match this.send(m.clone(), &target, &p, &current, body).await {
                    Err(e) => {
                        if reconnect_path.is_none() {
                            yield Err(e);
                            return;
                        }
                        reconnect_cause = Some(e);
                    }
                    Ok(res) => {
                        if reconnect_path.is_none() && let Some(cb) = &on_response {
                            cb(&info(&res));
                        }
                        match raise_for_status(res, true).await.map_err(|e| with_method(e, &m)) {
                            Err(e) => {
                                if reconnect_path.is_none() || !e.is_reconnectable() {
                                    yield Err(e);
                                    return;
                                }
                                reconnect_cause = Some(e);
                            }
                            Ok(res) => {
                                let ct = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
                                let ct = ct.split(';').next().unwrap_or("").to_string();
                                if !ct.contains("text/event-stream") {
                                    let e = Error::transport(format!("Expected response header Content-Type to contain 'text/event-stream', got '{ct}'"));
                                    if reconnect_path.is_none() {
                                        yield Err(e);
                                        return;
                                    }
                                    reconnect_cause = Some(e);
                                } else {
                                    if let Some(loc) = res.headers().get("location").and_then(|v| v.to_str().ok()).filter(|l| !l.is_empty()) {
                                        if let Err(e) = validate_reconnect_location(&this.base_url, loc) {
                                            yield Err(e);
                                            return;
                                        }
                                        reconnect_path = Some(loc.to_string());
                                    }
                                    let mut decoder = SseDecoder::new(last_event_id.clone());
                                    let mut lines = BytesLineDecoder::new();
                                    let mut bytes = res.bytes_stream();
                                    let mut read_err: Option<Error> = None;
                                    loop {
                                        let (batch, done) = match bytes.next().await {
                                            Some(Ok(chunk)) => (lines.decode(&chunk), false),
                                            Some(Err(e)) => {
                                                read_err = Some(e.into());
                                                break;
                                            }
                                            None => (lines.flush(), true),
                                        };
                                        for line in batch {
                                            match decoder.decode(&line) {
                                                Ok(Some(sse)) => {
                                                    if let Some(id) = decoder.last_event_id() {
                                                        last_event_id = Some(id.to_string());
                                                    }
                                                    if !sse.event.is_empty() || decoder.has_data() {
                                                        reconnect_attempts = 0;
                                                        run_ended |= sse.event == "end" || sse.event == "error";
                                                        yield Ok(sse);
                                                    }
                                                }
                                                Ok(None) => {}
                                                Err(e) => {
                                                    yield Err(e);
                                                    return;
                                                }
                                            }
                                        }
                                        if done {
                                            break;
                                        }
                                    }
                                    match read_err {
                                        Some(e) => {
                                            if reconnect_path.is_none() {
                                                yield Err(e);
                                                return;
                                            }
                                            reconnect_cause = Some(e);
                                        }
                                        None => match decoder.decode(b"") {
                                            Ok(Some(sse)) => {
                                                if let Some(id) = decoder.last_event_id() {
                                                    last_event_id = Some(id.to_string());
                                                }
                                                if !sse.event.is_empty() || decoder.has_data() {
                                                    run_ended |= sse.event == "end" || sse.event == "error";
                                                    yield Ok(sse);
                                                }
                                            }
                                            Ok(None) => {}
                                            Err(e) => {
                                                yield Err(e);
                                                return;
                                            }
                                        },
                                    }
                                }
                            }
                        }
                    }
                }
                drop(slot);
                if reconnect_cause.is_none() && !run_ended && let Some(loc) = &reconnect_path {
                    reconnect_cause = this.check_run(loc, &reconnect_headers).await;
                }
                if let Some(cause) = reconnect_cause {
                    reconnect_attempts += 1;
                    if reconnect_attempts > max_reconnect_attempts {
                        yield Err(Error::transport(format!("Exceeded maximum SSE reconnection attempts (last: {cause})")));
                        return;
                    }
                    tokio::time::sleep(reconnect_delay(reconnect_attempts - 1, 1.0, 5.0)).await;
                    continue;
                }
                break;
            }
        })
    }
}

fn with_method(e: Error, m: &Method) -> Error {
    match e {
        Error::Api(mut a) => {
            a.method = m.to_string();
            Error::Api(a)
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dot_segments() {
        assert!(has_dot_segment("http://h:1/threads/%2E%2E"));
        assert!(has_dot_segment("http://h/threads/%2E/state?x=1"));
        assert!(!has_dot_segment("http://h/threads/a.v1"));
        assert!(!has_dot_segment("http://h/threads/%2E%2Ex"));
    }

    #[test]
    fn path_quoting() {
        assert_eq!(quote_path_param("abc-1_2.3~"), "abc-1_2.3~");
        assert_eq!(quote_path_param("a/b c"), "a%2Fb%20c");
        assert_eq!(quote_path_param(".."), "%2E%2E");
        assert_eq!(quote_path_param("a.v1"), "a.v1");
        assert_eq!(quote_path_param("é"), "%C3%A9");
    }

    #[test]
    fn params_like_httpx() {
        let p: Params = vec![
            ("a".into(), json!(true)),
            ("b".into(), Value::Null),
            ("c".into(), json!(["x y", "z&"])),
            ("d".into(), json!(1)),
            ("e".into(), json!(1.0)),
        ];
        assert_eq!(encode_params(&p), "a=true&b=&c=x+y&c=z%26&d=1&e=1.0");
    }

    #[test]
    fn merge_params_updates() {
        let base: Params = vec![("a".into(), json!(1)), ("b".into(), json!(2))];
        let out = merge_params(base, Some(&vec![("b".into(), json!(3)), ("c".into(), json!(4))]));
        assert_eq!(out, vec![("a".into(), json!(1)), ("b".into(), json!(3)), ("c".into(), json!(4))]);
    }

    #[test]
    fn reconnect_location_origin() {
        let base = "http://127.0.0.1:2024/";
        assert!(validate_reconnect_location(base, "/threads/t/runs/r/stream").is_ok());
        assert!(validate_reconnect_location(base, "http://127.0.0.1:2024/x").is_ok());
        assert!(validate_reconnect_location(base, "http://evil.example/x").is_err());
        assert!(validate_reconnect_location(base, "https://127.0.0.1:2024/x").is_err());
        assert!(validate_reconnect_location(base, "//evil/x").is_err());
        assert!(validate_reconnect_location("http://h/", "http://H:80/x").is_ok());
    }

    #[test]
    fn run_url() {
        assert_eq!(run_url_from_stream_location("/threads/t/runs/r/stream?x=1").as_deref(), Some("/threads/t/runs/r"));
        assert_eq!(run_url_from_stream_location("http://h:1/api/threads/t/runs/r/stream").as_deref(), Some("http://h:1/api/threads/t/runs/r"));
        assert_eq!(run_url_from_stream_location("/runs/r/stream"), None);
        assert_eq!(run_url_from_stream_location("/threads/t/runs/r"), None);
    }

    #[test]
    fn content_location() {
        let m = run_metadata_from_content_location("/threads/t1/runs/r1").unwrap();
        assert_eq!((m.run_id.as_str(), m.thread_id.as_deref()), ("r1", Some("t1")));
        let m = run_metadata_from_content_location("/runs/r2").unwrap();
        assert_eq!(m.thread_id, None);
    }

    #[test]
    fn delays() {
        let d = reconnect_delay(0, 1.0, 5.0).as_secs_f64();
        assert!((1.0..=1.25).contains(&d));
        let d = reconnect_delay(10, 1.0, 5.0).as_secs_f64();
        assert!((5.0..=6.25).contains(&d));
        assert_eq!(connect_backoff(1), Duration::from_millis(500));
    }
}
