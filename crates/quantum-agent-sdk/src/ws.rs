//! The v3 thread stream's WebSocket event transport (`stream/transport/ws.py`
//! `ProtocolWebSocketTransport.open_event_stream`): one connection per filtered event stream
//! to `ws(s)://…/threads/{id}/stream/events`. The first frame is the subscription, wrapped in a
//! `subscription.subscribe` command (`{"id": 1, …}`), as the server treats every inbound frame
//! as a protocol command; every inbound frame that is a JSON object is an event (the
//! subscribe's own response too: it has no `method`, so the fan-out ignores it). Commands still
//! go over HTTP (`POST /threads/{id}/commands`), as upstream.
//!
//! Ends cleanly on a close with code 1000/1001; any other close (or a dropped connection) is an
//! error carrying the code, which makes the thread stream reconnect unless the code is
//! 4000 + a non-retryable 4xx. A frame that is not a JSON object is skipped and reported as
//! the stream's error when it ends (`_decode_frame`). Keepalive: a ping every 20 s, failing the
//! stream when its pong is 20 s late (websockets `ping_interval` / `ping_timeout`).

use std::time::Duration;

use futures_core::Stream;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::time::Instant;
use tokio_tungstenite::tungstenite::{self, Message, client::IntoClientRequest};

use crate::errors::{Error, Result, TransportKind};
use crate::http::Headers;

const PING_INTERVAL: Duration = Duration::from_secs(20);
const PING_TIMEOUT: Duration = Duration::from_secs(20);

/// `build_websocket_url`: the base URL's scheme as `ws`/`wss`, its path plus `path`, no query.
pub fn websocket_url(base_url: &str, path: &str) -> Result<String> {
    let mut u = reqwest::Url::parse(base_url).map_err(|e| Error::Value(e.to_string()))?;
    let scheme = if u.scheme() == "https" { "wss" } else { "ws" };
    let base_path = u.path().trim_end_matches('/').to_string();
    let p = if path.starts_with('/') { path.to_string() } else { format!("/{path}") };
    u.set_query(None);
    u.set_fragment(None);
    u.set_path(&format!("{base_path}{p}"));
    let rest = u.as_str().split_once("://").map_or("", |(_, r)| r).to_string();
    Ok(format!("{scheme}://{rest}"))
}

fn handshake_error(e: tungstenite::Error) -> Error {
    match e {
        tungstenite::Error::Http(r) => {
            let status = r.status().as_u16();
            Error::WebSocket { status: Some(status), close_code: None, message: format!("server rejected WebSocket connection: HTTP {status}") }
        }
        tungstenite::Error::Io(io) => Error::Transport { kind: TransportKind::Connect, message: io.to_string() },
        other => Error::transport(other.to_string()),
    }
}

fn closed(code: Option<u16>, reason: &str) -> Error {
    let message = match code {
        Some(c) => format!("received {c} ({reason})"),
        None => "no close frame received or sent".into(),
    };
    Error::WebSocket { status: None, close_code: code, message }
}

enum Step {
    Frame(Option<std::result::Result<Message, tungstenite::Error>>),
    Ping,
}

/// One filtered event stream over a WebSocket: `headers` go on the upgrade request.
pub(crate) fn event_stream(url: String, headers: Headers, body: Value) -> impl Stream<Item = Result<Value>> + Send + 'static {
    async_stream::stream! {
        let mut req = match url.as_str().into_client_request() {
            Ok(r) => r,
            Err(e) => {
                yield Err(Error::Value(e.to_string()));
                return;
            }
        };
        for (k, v) in &headers {
            if let (Ok(name), Ok(value)) = (http::HeaderName::from_bytes(k.as_bytes()), http::HeaderValue::from_str(v)) {
                req.headers_mut().insert(name, value);
            }
        }
        let mut ws = match tokio_tungstenite::connect_async(req).await {
            Ok((ws, _)) => ws,
            Err(e) => {
                yield Err(handshake_error(e));
                return;
            }
        };
        let subscribe = json!({"id": 1, "method": "subscription.subscribe", "params": body});
        if let Err(e) = ws.send(Message::text(subscribe.to_string())).await {
            yield Err(Error::transport(e.to_string()));
            return;
        }
        let mut ping = tokio::time::interval_at(Instant::now() + PING_INTERVAL, PING_INTERVAL);
        let mut pong_due: Option<Instant> = None;
        let mut frame_error: Option<Error> = None;
        loop {
            let step = tokio::select! {
                m = ws.next() => Step::Frame(m),
                _ = ping.tick() => Step::Ping,
            };
            let raw: Vec<u8> = match step {
                Step::Ping => {
                    if pong_due.is_some_and(|d| Instant::now() >= d) {
                        yield Err(closed(Some(1011), "keepalive ping timeout"));
                        return;
                    }
                    if pong_due.is_none() {
                        if ws.send(Message::Ping(Default::default())).await.is_err() {
                            yield Err(closed(None, ""));
                            return;
                        }
                        pong_due = Some(Instant::now() + PING_TIMEOUT);
                    }
                    continue;
                }
                Step::Frame(None) => {
                    yield Err(closed(None, ""));
                    return;
                }
                Step::Frame(Some(Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed))) => break,
                Step::Frame(Some(Err(e))) => {
                    yield Err(Error::WebSocket { status: None, close_code: None, message: e.to_string() });
                    return;
                }
                Step::Frame(Some(Ok(m))) => match m {
                    Message::Text(t) => t.as_bytes().to_vec(),
                    Message::Binary(b) => b.to_vec(),
                    Message::Pong(_) => {
                        pong_due = None;
                        continue;
                    }
                    Message::Close(frame) => {
                        let code = frame.as_ref().map(|f| u16::from(f.code));
                        if matches!(code, None | Some(1000 | 1001)) {
                            break;
                        }
                        let reason = frame.as_ref().map(|f| f.reason.to_string()).unwrap_or_default();
                        yield Err(closed(code, &reason));
                        return;
                    }
                    _ => continue,
                },
            };
            match serde_json::from_slice::<Value>(&raw) {
                Ok(v @ Value::Object(_)) => yield Ok(v),
                Ok(other) => {
                    let kind = match other {
                        Value::Array(_) => "list",
                        Value::String(_) => "str",
                        Value::Number(_) => "int",
                        Value::Bool(_) => "bool",
                        _ => "NoneType",
                    };
                    frame_error.get_or_insert(Error::Runtime(format!("WS frame is not a JSON object: {kind}")));
                }
                Err(e) => {
                    frame_error.get_or_insert(Error::Runtime(format!("WS frame is not valid JSON: {e}")));
                }
            }
        }
        if let Some(e) = frame_error {
            yield Err(e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        assert_eq!(websocket_url("http://h:1/", "/threads/t/stream/events").unwrap(), "ws://h:1/threads/t/stream/events");
        assert_eq!(websocket_url("https://h/api/?x=1", "threads/t").unwrap(), "wss://h/api/threads/t");
    }
}
