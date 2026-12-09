//! A scripted HTTP server on `127.0.0.1:0` for the wire tests: each connection takes the next
//! scripted [`Reply`], and every request it received is kept for assertions. No real model API.
#![allow(dead_code)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

/// One request as the server read it.
#[derive(Clone, Debug)]
pub struct Seen {
    pub method: String,
    pub path: String,
    /// Header names lower-cased.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Seen {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap_or(serde_json::Value::Null)
    }
}

/// What the server answers: a status line, headers, then the body pieces written one by one
/// (the connection closes after the last, which ends a stream).
#[derive(Clone, Debug)]
pub struct Reply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<Vec<u8>>,
}

impl Reply {
    pub fn json(status: u16, body: &str) -> Self {
        Reply {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: vec![body.as_bytes().to_vec()],
        }
    }

    pub fn sse(pieces: &[&str]) -> Self {
        Reply {
            status: 200,
            headers: vec![("content-type".into(), "text/event-stream".into())],
            body: pieces.iter().map(|p| p.as_bytes().to_vec()).collect(),
        }
    }

    pub fn header(mut self, k: &str, v: &str) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }
}

/// The running server.
pub struct FakeServer {
    /// `http://127.0.0.1:<port>`.
    pub base: String,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl FakeServer {
    /// Answers the n-th request with `script[n]` (the last reply repeats).
    pub fn start(script: Vec<Reply>) -> Self {
        Self::start_with(move |n, _| script[n.min(script.len() - 1)].clone())
    }

    /// Answers each request with `f(index, request)`.
    pub fn start_with(f: impl Fn(usize, &Seen) -> Reply + Send + 'static) -> Self {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let seen: Arc<Mutex<Vec<Seen>>> = Arc::default();
        let log = seen.clone();
        std::thread::spawn(move || {
            let mut n = 0;
            for conn in l.incoming() {
                let Ok(mut s) = conn else { break };
                let Some(req) = read_request(&mut s) else {
                    continue;
                };
                let reply = f(n, &req);
                n += 1;
                log.lock().unwrap().push(req);
                let mut head = format!("HTTP/1.1 {} X\r\nconnection: close\r\n", reply.status);
                for (k, v) in &reply.headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str("\r\n");
                let _ = s.write_all(head.as_bytes());
                for piece in &reply.body {
                    if s.write_all(piece).is_err() || s.flush().is_err() {
                        break;
                    }
                }
            }
        });
        FakeServer { base, seen }
    }

    pub fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

fn read_request(s: &mut std::net::TcpStream) -> Option<Seen> {
    let mut req = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = s.read(&mut buf).ok()?;
        if n == 0 {
            return None;
        }
        req.extend_from_slice(&buf[..n]);
        let text = String::from_utf8_lossy(&req).into_owned();
        if let Some(end) = text.find("\r\n\r\n") {
            let mut lines = text[..end].lines();
            let first = lines.next()?;
            let mut it = first.split(' ');
            let (method, path) = (it.next()?.to_string(), it.next()?.to_string());
            let headers: Vec<(String, String)> = lines
                .filter_map(|l| {
                    l.split_once(':')
                        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
                })
                .collect();
            let len = headers
                .iter()
                .find(|(k, _)| k == "content-length")
                .and_then(|(_, v)| v.parse::<usize>().ok())
                .unwrap_or(0);
            if req.len() >= end + 4 + len {
                return Some(Seen {
                    method,
                    path,
                    headers,
                    body: req[end + 4..end + 4 + len].to_vec(),
                });
            }
        }
    }
}
