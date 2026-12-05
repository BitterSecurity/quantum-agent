//! Reconnect behaviour against a tiny in-process HTTP server: `request_reconnect` after a
//! cut-off body, SSE reconnects with `Last-Event-ID`, typed status errors.

use std::sync::{Arc, Mutex};

use futures_util::StreamExt;
use quantum_agent_sdk::runs::RunOptions;
use quantum_agent_sdk::{ApiErrorKind, ApiKey, Error, get_client};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

type Log = Arc<Mutex<Vec<(String, String, Option<String>)>>>;

/// Serve one scripted response per request (by `METHOD path`), logging the requests.
async fn serve(routes: fn(&str, &str, Option<&str>) -> Vec<u8>) -> (String, Log) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let log: Log = Arc::default();
    let log2 = log.clone();
    tokio::spawn(async move {
        loop {
            let (mut s, _) = l.accept().await.unwrap();
            let log = log2.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let end = loop {
                    let n = s.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..end]).to_string();
                let mut lines = head.split("\r\n");
                let first: Vec<&str> = lines.next().unwrap().split(' ').collect();
                let mut last_id = None;
                let mut len = 0usize;
                for l in lines {
                    if let Some((k, v)) = l.split_once(':') {
                        if k.eq_ignore_ascii_case("last-event-id") {
                            last_id = Some(v.trim().to_string());
                        }
                        if k.eq_ignore_ascii_case("content-length") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = buf[end + 4..].to_vec();
                while body.len() < len {
                    let n = s.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    body.extend_from_slice(&tmp[..n]);
                }
                let path = first[1].split('?').next().unwrap().to_string();
                log.lock().unwrap().push((first[0].to_string(), path.clone(), last_id.clone()));
                let resp = routes(first[0], &path, last_id.as_deref());
                let _ = s.write_all(&resp).await;
                let _ = s.shutdown().await;
            });
        }
    });
    (url, log)
}

fn resp(status: &str, headers: &str, body: &str) -> Vec<u8> {
    format!("HTTP/1.1 {status}\r\nconnection: close\r\n{headers}content-length: {}\r\n\r\n{body}", body.len()).into_bytes()
}

fn events(from: u32) -> String {
    let all = [("metadata", "{\"run_id\":\"r\"}", 1), ("values", "{\"n\":1}", 2), ("values", "{\"n\":2}", 3), ("end", "", 4)];
    all.iter()
        .filter(|(_, _, i)| *i > from)
        .map(|(e, d, i)| if d.is_empty() { format!("event: {e}\nid: {i}\n\n") } else { format!("event: {e}\ndata: {d}\nid: {i}\n\n") })
        .collect()
}

fn routes(method: &str, path: &str, last: Option<&str>) -> Vec<u8> {
    match (method, path) {
        // body promised 50 bytes, 6 sent: the client must GET the Location
        ("POST", "/threads/t/runs/wait") => b"HTTP/1.1 200 OK\r\nconnection: close\r\nlocation: /threads/t/runs/r/join\r\ncontent-length: 50\r\n\r\n{\"a\": ".to_vec(),
        ("GET", "/threads/t/runs/r/join") => resp("200 OK", "", "{\"a\": 1}"),
        // SSE cut after two events (chunked, no terminator), then resumed from Last-Event-ID
        ("POST", "/threads/t/runs/stream") => {
            let body = events(0).split("\n\n").take(2).map(|e| format!("{e}\n\n")).collect::<String>();
            format!(
                "HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-type: text/event-stream\r\nlocation: /threads/t/runs/r/stream\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n",
                body.len()
            )
            .into_bytes()
        }
        ("GET", "/threads/t/runs/r/stream") => {
            let from: u32 = last.and_then(|l| l.parse().ok()).unwrap_or(0);
            let body = events(from);
            format!("HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{body}", body.len()).into_bytes()
        }
        ("GET", "/assistants/missing") => resp("404 Not Found", "x-request-id: q1\r\n", "{\"detail\": \"nope\"}"),
        ("GET", "/assistants/boom") => resp("500 Internal Server Error", "", "{\"error\": {\"message\": \"inner\"}}"),
        _ => resp("200 OK", "", "null"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn wait_reconnects_to_location() {
    let (url, log) = serve(routes).await;
    let c = get_client(Some(&url), ApiKey::None, None, None).unwrap();
    let v = c.runs.wait(Some("t"), "a", RunOptions::default()).await.unwrap();
    assert_eq!(v, json!({"a": 1}));
    let paths: Vec<String> = log.lock().unwrap().iter().map(|(m, p, _)| format!("{m} {p}")).collect();
    assert_eq!(paths, ["POST /threads/t/runs/wait", "GET /threads/t/runs/r/join"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn stream_resumes_with_last_event_id() {
    let (url, log) = serve(routes).await;
    let c = get_client(Some(&url), ApiKey::None, None, None).unwrap();
    let parts: Vec<_> = c.runs.stream(Some("t"), "a", RunOptions::default()).collect().await;
    let got: Vec<(String, Value, Option<String>)> = parts.into_iter().map(|p| p.unwrap()).map(|p| (p.event, p.data, p.id)).collect();
    assert_eq!(
        got,
        vec![
            ("metadata".into(), json!({"run_id": "r"}), Some("1".into())),
            ("values".into(), json!({"n": 1}), Some("2".into())),
            ("values".into(), json!({"n": 2}), Some("3".into())),
            ("end".into(), Value::Null, Some("4".into())),
        ]
    );
    let reqs = log.lock().unwrap().clone();
    assert_eq!(reqs[1], ("GET".into(), "/threads/t/runs/r/stream".into(), Some("2".into())));
}

#[tokio::test(flavor = "multi_thread")]
async fn typed_errors() {
    let (url, _) = serve(routes).await;
    let c = get_client(Some(&url), ApiKey::None, None, None).unwrap();
    match c.assistants.get("missing", Default::default()).await {
        Err(Error::Api(e)) => {
            assert_eq!((e.kind, e.status, e.message.as_str(), e.request_id.as_deref()), (ApiErrorKind::NotFound, 404, "nope", Some("q1")));
        }
        other => panic!("{other:?}"),
    }
    match c.assistants.get("boom", Default::default()).await {
        Err(Error::Api(e)) => assert_eq!((e.kind, e.message.as_str()), (ApiErrorKind::InternalServer, "inner")),
        other => panic!("{other:?}"),
    }
}

#[test]
fn blocking_client_reconnects_and_maps_errors() {
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
    let (url, _log) = rt.block_on(serve(routes));
    let c = quantum_agent_sdk::blocking::get_sync_client(Some(&url), ApiKey::None, None, None).unwrap();
    assert_eq!(c.runs.wait(Some("t"), "a", RunOptions::default()).unwrap(), json!({"a": 1}));
    let events: Vec<String> = c.runs.stream(Some("t"), "a", RunOptions::default()).map(|p| p.unwrap().event).collect();
    assert_eq!(events, ["metadata", "values", "values", "end"]);
    match c.assistants.get("missing", Default::default()) {
        Err(Error::Api(e)) => assert_eq!(e.kind, ApiErrorKind::NotFound),
        other => panic!("{other:?}"),
    }
}
