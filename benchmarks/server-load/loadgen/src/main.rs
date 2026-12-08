//! Load side of the server load benchmark (METHOD.md).
//!
//! ```text
//! loadgen mock-llm --port 2690 --profile realistic [--profiles profiles.json] [--seed 0]
//!     OpenAI-compatible chat completions (JSON and SSE) with scripted W1 answers. The `[w1]`
//!     marker in the system prompt and the number of assistant turns since the last user message
//!     pick the answer. Each call waits a lognormal time to first token, fixed by
//!     (seed, session, call kind, assistant turn); text answers are padded to `text_tokens` and
//!     streamed one token per chunk at `tokens_per_s`.
//!     GET /stats: calls per kind. GET /sessions?prefix=P: calls, model time and first answer
//!     token per session. POST /sessions/reset?prefix=P.
//! loadgen open --url U --schedule FILE --mock-url M --warmup S --window S --timeout S
//!     --expect-calls w1=3 [--stream-mode a,b] [--hdr-out FILE]
//!     Open loop: replays an arrival schedule from a dedicated dispatcher thread. Latency counts
//!     from the scheduled instant. Framework overhead subtracts the mock's per-session model time.
//!     Prints one JSON object.
//! ```

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{RawQuery, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::StreamExt;
use hdrhistogram::Histogram;
use serde_json::{Value, json};

const USAGE: &str = "usage: loadgen mock-llm --port P --profile NAME [--profiles FILE] [--seed N] | loadgen open --url U --schedule FILE --mock-url M --warmup S --window S --timeout S --expect-calls w1=3";

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, d: T) -> T {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn die(msg: &str) -> ! {
    eprintln!("loadgen: {msg}");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("runtime");
    match args.first().map(String::as_str) {
        Some("mock-llm") => {
            let name = flag(&args, "--profile").unwrap_or_else(|| die("mock-llm needs --profile"));
            let path = flag(&args, "--profiles").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../profiles.json").into());
            let profile = Profile::load(&path, &name).unwrap_or_else(|e| die(&e));
            rt.block_on(mock(num(&args, "--port", 2690u16), profile, num(&args, "--seed", 0u64)))
        }
        Some("open") => println!("{}", rt.block_on(open(&args))),
        _ => die(USAGE),
    }
}

// ------------------------------------------------------------------ mock model

struct Mock {
    stats: Mutex<BTreeMap<String, u64>>,
    profile: Profile,
    seed: u64,
    sessions: Mutex<HashMap<String, SessionRec>>,
}

/// A model latency profile from profiles.json.
struct Profile {
    name: String,
    ttft_median_ms: f64,
    ttft_sigma: f64,
    /// 0 = tokens are not paced
    tokens_per_s: f64,
    text_tokens: usize,
}

impl Profile {
    fn load(path: &str, name: &str) -> Result<Profile, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let all: Value = serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
        let p = all.get(name).ok_or_else(|| format!("{path}: no profile {name:?}"))?;
        let f = |k: &str| p.get(k).and_then(Value::as_f64).ok_or_else(|| format!("{path}: profile {name:?} lacks number {k:?}"));
        Ok(Profile { name: name.into(), ttft_median_ms: f("ttft_median_ms")?, ttft_sigma: f("ttft_sigma")?, tokens_per_s: f("tokens_per_s")?, text_tokens: f("text_tokens")? as usize })
    }
}

/// What the mock saw of one session (the `[sid=…]` of its requests).
#[derive(Default)]
struct SessionRec {
    calls: u64,
    /// sum over calls of request receipt → last chunk handed to the connection
    model_ms: f64,
    /// the first token of the top-level text answer
    first_token_unix_us: Option<u64>,
    /// the TTFT drawn per call, keyed `kind:k`
    ttft_ms: BTreeMap<String, f64>,
}

impl Mock {
    fn note(&self, sid: &Option<String>, f: impl FnOnce(&mut SessionRec)) {
        if let Some(sid) = sid {
            f(self.sessions.lock().unwrap().entry(sid.clone()).or_default());
        }
    }
}

fn unix_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0)
}

/// FNV-1a 64 over the parts, each followed by a 0xff separator.
fn fnv1a(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for &b in p.iter().chain(&[0xffu8]) {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn splitmix64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A standard normal draw fixed by (seed, sid, kind, k): FNV-1a of
/// (seed as u64 LE, sid, kind, k as u64 LE) seeds splitmix64; two outputs feed Box–Muller (cos).
fn std_normal(seed: u64, sid: &str, kind: &str, k: usize) -> f64 {
    let mut s = fnv1a(&[&seed.to_le_bytes(), sid.as_bytes(), kind.as_bytes(), &(k as u64).to_le_bytes()]);
    let (a, b) = (splitmix64(&mut s), splitmix64(&mut s));
    let u1 = ((a >> 11) as f64 + 1.0) / (1u64 << 53) as f64; // (0, 1]
    let u2 = (b >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// The answer split into `n` tokens (words, a leading space on all but the first), padded with
/// filler words: the first token is the answer prefix ("W1") and the text still contains "W1 done".
fn tokens(text: &str, n: usize) -> Vec<String> {
    let mut words: Vec<&str> = text.split(' ').collect();
    while words.len() < n {
        words.push("lorem");
    }
    words.iter().enumerate().map(|(i, w)| if i == 0 { w.to_string() } else { format!(" {w}") }).collect()
}

fn text_of(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect(),
        _ => String::new(),
    }
}

/// One scripted answer: the call kind, the assistant turn index k since the last user message,
/// the session id from `[sid=…]` in that message, tool calls or text.
struct Turn {
    kind: &'static str,
    k: usize,
    sid: Option<String>,
    calls: Vec<Value>,
    text: String,
}

/// The scripted W1 answer for a request: `lookup`, then `calculate`, then the final text.
fn policy(body: &Value, tag: &str) -> Turn {
    let empty = Vec::new();
    let msgs = body.get("messages").and_then(Value::as_array).unwrap_or(&empty);
    let system: String = msgs.iter().filter(|m| m.get("role").and_then(Value::as_str) == Some("system")).map(text_of).collect();
    let last_user = msgs.iter().rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    let human = last_user.map(|i| text_of(&msgs[i])).unwrap_or_default();
    let k = last_user.map(|i| msgs[i + 1..].iter().filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant")).count()).unwrap_or(0);
    let sid = human.split("[sid=").nth(1).and_then(|s| s.split(']').next()).map(str::to_string);
    let call = |name: &str, args: Value| vec![json!({"id": format!("call_{tag}_0"), "type": "function", "function": {"name": name, "arguments": args.to_string()}})];
    if !system.contains("[w1]") {
        return Turn { kind: "unknown", k, sid, calls: vec![], text: "unknown workload".into() };
    }
    let (calls, text) = match k {
        0 => (call("lookup", json!({"topic": "billing"})), ""),
        1 => (call("calculate", json!({"expression": "12*7"})), ""),
        _ => (vec![], "W1 done: invoices go out on the first business day; 12*7 = 84."),
    };
    Turn { kind: "w1", k, sid, calls, text: text.into() }
}

/// SSE chunks of a streamed answer: one per deadline, recorded as they are handed to the
/// connection (a stream item is yielded when hyper polls it).
struct Paced {
    m: Arc<Mock>,
    sid: Option<String>,
    /// the first item is the top-level text answer's first token
    top_text: bool,
    recv: Instant,
    first_at: Instant,
    dt: Duration,
    items: Vec<String>,
    i: usize,
}

/// TTFT = median × exp(sigma × z). A text answer is `text_tokens` tokens, token i at receipt +
/// TTFT + i / tokens_per_s (absolute deadlines, no drift), so its model time is
/// TTFT + (text_tokens − 1) / tokens_per_s. A tool-call answer is one chunk at receipt + TTFT.
/// Non-streaming requests answer at the last token's deadline.
async fn completions(State(m): State<Arc<Mock>>, raw: Bytes) -> Response {
    let recv = Instant::now();
    let Ok(body) = serde_json::from_slice::<Value>(&raw) else {
        return (StatusCode::BAD_REQUEST, "bad json").into_response();
    };
    let mut h = DefaultHasher::new();
    raw.hash(&mut h);
    let tag = format!("{:016x}", h.finish());
    let t = policy(&body, &tag);
    let p = &m.profile;
    let ttft_ms = if p.ttft_median_ms > 0.0 { p.ttft_median_ms * (p.ttft_sigma * std_normal(m.seed, t.sid.as_deref().unwrap_or(""), t.kind, t.k)).exp() } else { 0.0 };
    *m.stats.lock().unwrap().entry(t.kind.to_string()).or_default() += 1;
    m.note(&t.sid, |r| {
        r.calls += 1;
        r.ttft_ms.insert(format!("{}:{}", t.kind, t.k), ttft_ms);
    });
    let first_at = recv + Duration::from_secs_f64(ttft_ms / 1000.0);
    let dt = if p.tokens_per_s > 0.0 { Duration::from_secs_f64(1.0 / p.tokens_per_s) } else { Duration::ZERO };
    let toks = if t.calls.is_empty() { tokens(&t.text, p.text_tokens) } else { vec![] };
    let top_text = t.calls.is_empty() && t.kind == "w1";
    let model = body.get("model").cloned().unwrap_or(json!("scripted"));
    let finish = if t.calls.is_empty() { "stop" } else { "tool_calls" };
    let completion_tokens = if t.calls.is_empty() { toks.len() } else { 20 };
    let usage = json!({"prompt_tokens": raw.len() / 4, "completion_tokens": completion_tokens, "total_tokens": raw.len() / 4 + completion_tokens});
    let id = format!("chatcmpl-{tag}");
    if body.get("stream").and_then(Value::as_bool) != Some(true) {
        let last_at = if toks.is_empty() { first_at } else { first_at + dt * (toks.len() as u32 - 1) };
        tokio::time::sleep_until(last_at.into()).await;
        let mut msg = json!({"role": "assistant", "content": toks.concat()});
        if !t.calls.is_empty() {
            msg["tool_calls"] = json!(t.calls);
        }
        let resp = json!({"id": id, "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage});
        let now_us = unix_us();
        m.note(&t.sid, |r| {
            r.model_ms += recv.elapsed().as_secs_f64() * 1000.0;
            if top_text {
                r.first_token_unix_us.get_or_insert(now_us);
            }
        });
        return ([(header::CONTENT_TYPE, "application/json")], resp.to_string()).into_response();
    }
    let chunk = |choices: Value, usage: Value| format!("data: {}\n\n", json!({"id": id, "object": "chat.completion.chunk", "created": 0, "model": model, "choices": choices, "usage": usage}));
    let delta = |delta: Value| chunk(json!([{"index": 0, "delta": delta, "finish_reason": null}]), Value::Null);
    let mut items: Vec<String> = if t.calls.is_empty() {
        toks.iter().enumerate().map(|(i, tok)| delta(if i == 0 { json!({"role": "assistant", "content": tok}) } else { json!({"content": tok}) })).collect()
    } else {
        let indexed: Vec<Value> = t.calls.iter().enumerate().map(|(i, c)| {
            let mut c = c.clone();
            c["index"] = json!(i);
            c
        }).collect();
        vec![delta(json!({"role": "assistant", "content": "", "tool_calls": indexed}))]
    };
    // the finish chunk, usage and [DONE] go out with the last token
    let last = items.last_mut().expect("at least one chunk");
    *last += &chunk(json!([{"index": 0, "delta": {}, "finish_reason": finish}]), Value::Null);
    if body.pointer("/stream_options/include_usage").and_then(Value::as_bool) == Some(true) {
        *last += &chunk(json!([]), usage);
    }
    *last += "data: [DONE]\n\n";
    let paced = Paced { m: m.clone(), sid: t.sid, top_text, recv, first_at, dt, items, i: 0 };
    let stream = futures_util::stream::unfold(paced, |mut s| async move {
        if s.i >= s.items.len() {
            return None;
        }
        tokio::time::sleep_until((s.first_at + s.dt * s.i as u32).into()).await;
        let item = std::mem::take(&mut s.items[s.i]);
        let (first, last) = (s.i == 0, s.i + 1 == s.items.len());
        if (first && s.top_text) || last {
            let now_us = unix_us();
            let (recv, top_text) = (s.recv, s.top_text);
            s.m.note(&s.sid, |r| {
                if first && top_text {
                    r.first_token_unix_us.get_or_insert(now_us);
                }
                if last {
                    r.model_ms += recv.elapsed().as_secs_f64() * 1000.0;
                }
            });
        }
        s.i += 1;
        Some((Ok::<Bytes, Infallible>(Bytes::from(item)), s))
    });
    ([(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(stream)).into_response()
}

/// `prefix` from a raw query string (`prefix=P`, percent-decoded).
fn prefix_param(q: Option<String>) -> String {
    let q = q.unwrap_or_default();
    let v = q.split('&').find_map(|kv| kv.strip_prefix("prefix=")).unwrap_or("");
    let b = v.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                match u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16) {
                    Ok(x) => out.push(x),
                    Err(_) => out.extend_from_slice(&b[i..i + 3]),
                }
                i += 3;
                continue;
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

async fn sessions_get(State(m): State<Arc<Mock>>, RawQuery(q): RawQuery) -> axum::Json<Value> {
    let prefix = prefix_param(q);
    let s = m.sessions.lock().unwrap();
    let out: serde_json::Map<String, Value> = s
        .iter()
        .filter(|(k, _)| k.starts_with(&prefix))
        .map(|(k, r)| (k.clone(), json!({"calls": r.calls, "model_ms": r.model_ms, "first_token_unix_us": r.first_token_unix_us, "ttft_ms": r.ttft_ms})))
        .collect();
    axum::Json(Value::Object(out))
}

async fn sessions_reset(State(m): State<Arc<Mock>>, RawQuery(q): RawQuery) -> axum::Json<Value> {
    let prefix = prefix_param(q);
    let mut s = m.sessions.lock().unwrap();
    let before = s.len();
    s.retain(|k, _| !k.starts_with(&prefix));
    axum::Json(json!({"removed": before - s.len()}))
}

/// The mock serves both servers' model clients and must not be a ceiling for either: a listen
/// backlog of MOCK_BACKLOG (the kernel caps it at net.core.somaxconn) instead of tokio's 128, and
/// TCP_NODELAY on every accepted connection.
const MOCK_BACKLOG: u32 = 65535;

async fn mock(port: u16, profile: Profile, seed: u64) {
    let mode = format!("profile {} (ttft median {} ms sigma {}, {} tok/s, {} text tokens) seed {seed}", profile.name, profile.ttft_median_ms, profile.ttft_sigma, profile.tokens_per_s, profile.text_tokens);
    let m = Arc::new(Mock { stats: Mutex::new(BTreeMap::new()), profile, seed, sessions: Mutex::new(HashMap::new()) });
    let app = Router::new()
        .route("/health", get(|| async { "{\"ok\":true}" }))
        .route("/stats", get(|State(m): State<Arc<Mock>>| async move { axum::Json(json!(*m.stats.lock().unwrap())) }))
        .route("/sessions", get(sessions_get))
        .route("/sessions/reset", post(sessions_reset))
        .route("/{*path}", post(completions))
        .with_state(m);
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().expect("mock address");
    let sock = tokio::net::TcpSocket::new_v4().expect("socket");
    sock.set_reuseaddr(true).expect("reuseaddr");
    sock.bind(addr).expect("bind");
    let l = sock.listen(MOCK_BACKLOG).expect("listen");
    eprintln!("mock-llm listening on {addr} {mode} backlog {MOCK_BACKLOG}");
    use axum::serve::ListenerExt;
    let l = l.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    axum::serve(l, app).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
    .expect("serve");
}

// ------------------------------------------------------------------ open-loop load generator

fn cpu_s() -> f64 {
    // utime + stime of this process (/proc/self/stat fields 14, 15)
    let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let f: Vec<&str> = s.rsplit_once(')').map(|(_, r)| r.split_whitespace().collect()).unwrap_or_default();
    let t = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    (t(11) + t(12)) / 100.0
}

struct Arrival {
    off_s: f64,
    w: String,
    sid: String,
}

/// What the client saw of one runs/stream request.
#[derive(Default)]
struct StreamSeen {
    events: u64,
    content_events: u64,
    /// client receive time (unix µs) of the first content token of the answer
    first_unix_us: Option<u64>,
    /// gaps between the answer's later content events
    itl_us: Vec<u64>,
}

struct Outcome {
    measured: bool,
    sid: String,
    w: String,
    send_lag_us: u64,
    /// Err: the failure (`timeout` when the drain ended first)
    res: Result<StreamSeen, String>,
    latency_us: u64,
    done: Instant,
}

/// `# {header}` then `offset<TAB>workload<TAB>sid` lines.
fn read_schedule(path: &str) -> Result<(Value, Vec<Arrival>), String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut header = None;
    let mut arrivals = Vec::new();
    for (n, line) in raw.lines().enumerate() {
        if let Some(c) = line.strip_prefix('#') {
            if header.is_none() {
                let c = c.trim();
                header = Some(serde_json::from_str(c).unwrap_or_else(|_| json!(c)));
            }
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let [off, w, sid] = f[..] else { return Err(format!("{path}:{}: expected 3 tab-separated columns", n + 1)) };
        let off_s = off.trim().parse::<f64>().map_err(|e| format!("{path}:{}: {e}", n + 1))?;
        arrivals.push(Arrival { off_s, w: w.trim().into(), sid: sid.trim().into() });
    }
    arrivals.sort_by(|a, b| a.off_s.total_cmp(&b.off_s));
    Ok((header.unwrap_or(Value::Null), arrivals))
}

/// One session, as the official JS SDK's `useStream` sends it for a chat UI reading `messages`:
/// POST /threads, then runs/stream. Ok when 2xx, no `event: error` and the answer seen.
async fn run_session(c: &reqwest::Client, url: &str, stream_mode: &[String], w: &str, sid: &str) -> Result<StreamSeen, String> {
    let r = c.post(format!("{url}/threads")).json(&json!({"metadata": {"bench": sid}})).send().await.map_err(|e| format!("threads: {e}"))?;
    if !r.status().is_success() {
        return Err(format!("threads: HTTP {}", r.status()));
    }
    let t: Value = r.json().await.map_err(|e| format!("threads body: {e}"))?;
    let tid = t["thread_id"].as_str().ok_or("no thread_id")?.to_string();
    let input = json!({"messages": [{"role": "user", "content": format!("Please help with request [sid={sid}].")}]});
    let prefix = w.to_uppercase(); // the answer's first token: "W1"
    let want = format!("{prefix} done");
    let r = c
        .post(format!("{url}/threads/{tid}/runs/stream"))
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&json!({"assistant_id": w, "input": input, "stream_mode": stream_mode, "on_disconnect": "cancel", "stream_resumable": false}))
        .send()
        .await
        .map_err(|e| format!("runs/stream: {e}"))?;
    let status = r.status();
    if !status.is_success() {
        let text = r.text().await.unwrap_or_default();
        return Err(format!("runs/stream HTTP {status}: {}", text.chars().take(200).collect::<String>()));
    }
    let mut seen = StreamSeen::default();
    let (mut answer_id, mut answer, mut last): (Option<String>, String, Option<Instant>) = (None, String::new(), None);
    let (mut found, mut error) = (false, None::<String>);
    let mut buf: Vec<u8> = Vec::new();
    let mut body = r.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|e| format!("runs/stream body: {e}"))?;
        buf.extend(chunk.iter().filter(|&&b| b != b'\r'));
        while let Some(end) = buf.windows(2).position(|x| x == b"\n\n") {
            let block: Vec<u8> = buf.drain(..end + 2).collect();
            let block = String::from_utf8_lossy(&block);
            let (mut event, mut data) = ("", String::new());
            for line in block.split('\n') {
                if let Some(v) = line.strip_prefix("event:") {
                    event = v.trim();
                } else if let Some(v) = line.strip_prefix("data:") {
                    if !data.is_empty() {
                        data.push('\n');
                    }
                    data.push_str(v.strip_prefix(' ').unwrap_or(v));
                }
            }
            if event.is_empty() && data.is_empty() {
                continue; // a comment or heartbeat
            }
            seen.events += 1;
            if event == "error" {
                error.get_or_insert_with(|| data.chars().take(200).collect());
            }
            if data.contains(&want) {
                found = true;
            }
            if !event.starts_with("messages") {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(&data) else { continue };
            let msg = if v.is_array() { &v[0] } else { &v };
            let text = text_of(msg);
            if text.is_empty() {
                continue;
            }
            seen.content_events += 1;
            let now = Instant::now();
            let id = msg.get("id").and_then(Value::as_str);
            match last {
                None if text.starts_with(&prefix) => {
                    seen.first_unix_us = Some(unix_us());
                    answer_id = id.map(str::to_string);
                    answer.push_str(&text);
                    last = Some(now);
                }
                Some(prev) if answer_id.is_none() || answer_id.as_deref() == id => {
                    seen.itl_us.push((now - prev).as_micros() as u64);
                    answer.push_str(&text);
                    last = Some(now);
                }
                _ => {}
            }
        }
    }
    if let Some(e) = error {
        return Err(format!("event: error {e}"));
    }
    if !(found || answer.contains(&want)) {
        return Err(format!("runs/stream: no {want:?} in {} events", seen.events));
    }
    Ok(seen)
}

fn hist() -> Histogram<u64> {
    // 1 µs .. 1 h, 3 significant digits
    Histogram::new_with_bounds(1, 3_600_000_000, 3).expect("histogram")
}

/// A µs histogram as ms percentiles.
fn hsum(h: &Histogram<u64>) -> Value {
    if h.is_empty() {
        return json!({"n": 0, "p50": null, "p90": null, "p99": null, "p999": null, "max": null, "mean": null});
    }
    let ms = |v: u64| v as f64 / 1000.0;
    json!({"n": h.len(), "p50": ms(h.value_at_quantile(0.5)), "p90": ms(h.value_at_quantile(0.9)), "p99": ms(h.value_at_quantile(0.99)),
        "p999": ms(h.value_at_quantile(0.999)), "max": ms(h.max()), "mean": h.mean() / 1000.0})
}

/// How long before its instant an arrival is handed to the runtime (the task spins the rest),
/// so waking a parked runtime worker is not in the send lag.
const HANDOFF: Duration = Duration::from_micros(500);

async fn open(args: &[String]) -> Value {
    let url = flag(args, "--url").unwrap_or_else(|| die("open needs --url")).trim_end_matches('/').to_string();
    let schedule = flag(args, "--schedule").unwrap_or_else(|| die("open needs --schedule FILE"));
    let (header, arrivals) = read_schedule(&schedule).unwrap_or_else(|e| die(&e));
    let mock_url = flag(args, "--mock-url").unwrap_or_else(|| die("open needs --mock-url")).trim_end_matches('/').to_string();
    let warm_s = num(args, "--warmup", 0.0f64);
    let window_s = num(args, "--window", 60.0f64);
    let timeout_s = num(args, "--timeout", 600.0f64);
    let expect: HashMap<String, u64> = flag(args, "--expect-calls")
        .unwrap_or_default()
        .split(',')
        .filter_map(|kv| kv.split_once('=').and_then(|(k, v)| Some((k.trim().to_string(), v.trim().parse().ok()?))))
        .collect();
    let stream_mode: Vec<String> = flag(args, "--stream-mode").unwrap_or("messages-tuple,values".into()).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let hdr_out = flag(args, "--hdr-out");
    let c = reqwest::Client::builder().pool_max_idle_per_host(usize::MAX).tcp_nodelay(true).build().expect("client");

    let n_arrivals = arrivals.len();
    let in_measured = move |off: f64| off >= warm_s && off < warm_s + window_s;
    let arrivals_window = arrivals.iter().filter(|a| in_measured(a.off_s)).count();
    let last_off = arrivals.last().map(|a| a.off_s).unwrap_or(0.0);
    let cpu0 = cpu_s();
    let t0 = Instant::now();
    let t0_unix = SystemTime::now();
    let t_warm = t0 + Duration::from_secs_f64(warm_s);
    let t_end = t_warm + Duration::from_secs_f64(window_s);
    let deadline = t0 + Duration::from_secs_f64(last_off.max(warm_s + window_s) + timeout_s);
    // the harness samples server CPU and database counters at these markers; awaited before the
    // output so the window is a fixed interval even when every session ends early
    let marks = tokio::spawn(async move {
        tokio::time::sleep_until(t_warm.into()).await;
        eprintln!("BENCHMARK warm");
        tokio::time::sleep_until(t_end.into()).await;
        eprintln!("BENCHMARK end");
    });

    // the dispatcher: a dedicated OS thread hands each session to the runtime HANDOFF before its
    // instant (sleep, then spin) and the task spins to the instant itself; no concurrency cap
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<tokio::task::JoinHandle<Outcome>>();
    let rt = tokio::runtime::Handle::current();
    let dispatched = Arc::new(AtomicU64::new(0));
    let stream_mode = Arc::new(stream_mode);
    let url = Arc::new(url);
    let dispatcher = {
        let (dispatched, c, stream_mode, url) = (dispatched.clone(), c.clone(), stream_mode.clone(), url.clone());
        std::thread::Builder::new()
            .name("dispatch".into())
            .spawn(move || {
                for a in arrivals {
                    let sched = t0 + Duration::from_secs_f64(a.off_s.max(0.0));
                    let hand = sched.checked_sub(HANDOFF).unwrap_or(sched);
                    let early = Duration::from_micros(200);
                    let now = Instant::now();
                    if hand > now + early {
                        std::thread::sleep(hand - now - early);
                    }
                    while Instant::now() < hand {
                        std::hint::spin_loop();
                    }
                    let measured = in_measured(a.off_s);
                    let (c, stream_mode, url) = (c.clone(), stream_mode.clone(), url.clone());
                    let jh = rt.spawn(async move {
                        while Instant::now() < sched {
                            std::hint::spin_loop();
                        }
                        let start = Instant::now();
                        let send_lag_us = start.saturating_duration_since(sched).as_micros() as u64;
                        let res = match tokio::time::timeout_at(deadline.into(), run_session(&c, &url, &stream_mode, &a.w, &a.sid)).await {
                            Ok(r) => r,
                            Err(_) => Err("timeout".into()),
                        };
                        let done = Instant::now();
                        Outcome { measured, sid: a.sid, w: a.w, send_lag_us, res, latency_us: done.saturating_duration_since(sched).as_micros() as u64, done }
                    });
                    dispatched.fetch_add(1, Ordering::Relaxed);
                    if tx.send(jh).is_err() {
                        break;
                    }
                }
            })
            .expect("dispatcher thread")
    };
    let mut handles = Vec::with_capacity(n_arrivals);
    while let Some(jh) = rx.recv().await {
        handles.push(jh);
    }
    let _ = dispatcher.join();
    let _ = marks.await;
    let mut outcomes = Vec::with_capacity(handles.len());
    for jh in handles {
        if let Ok(o) = jh.await {
            outcomes.push(o);
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let cpu = cpu_s() - cpu0;
    let dispatched = dispatched.load(Ordering::Relaxed) as usize;
    let dropped = n_arrivals - dispatched;

    // the mock's view of the measured sessions
    let sid_prefix = header.get("sid_prefix").and_then(Value::as_str).unwrap_or("").to_string();
    let mut mock_err = None;
    let sessions: Value = match c.get(format!("{mock_url}/sessions")).query(&[("prefix", &sid_prefix)]).send().await {
        Ok(r) => r.json().await.unwrap_or_else(|e| {
            mock_err = Some(format!("mock /sessions body: {e}"));
            json!({})
        }),
        Err(e) => {
            mock_err = Some(format!("mock /sessions: {e}"));
            json!({})
        }
    };

    let (mut run_h, mut over_h, mut model_h, mut ttft_h, mut itl_h, mut lag_h) = (hist(), hist(), hist(), hist(), hist(), hist());
    let (mut runs, mut errors, mut ok_measured) = (0usize, Vec::new(), 0usize);
    let (mut events, mut content_events) = (0u64, 0u64);
    let (mut checked, mut mismatched, mut missing, mut eq_sample) = (0usize, 0usize, 0usize, Vec::new());
    let in_window = |t: Instant| t >= t_warm && t <= t_end;
    // OK completions per second of the window (the harness's steadiness check)
    let mut per_s = vec![0u64; (window_s.ceil() as usize).max(1)];
    for o in &outcomes {
        lag_h.saturating_record(o.send_lag_us);
        if o.res.is_ok() && in_window(o.done) {
            runs += 1;
            let i = (o.done.saturating_duration_since(t_warm).as_secs_f64() as usize).min(per_s.len() - 1);
            per_s[i] += 1;
        }
        if !o.measured {
            continue;
        }
        let seen = match &o.res {
            Ok(s) => s,
            Err(e) => {
                errors.push(format!("{}: {e}", o.sid));
                continue;
            }
        };
        ok_measured += 1;
        run_h.saturating_record(o.latency_us);
        events += seen.events;
        content_events += seen.content_events;
        for &g in &seen.itl_us {
            itl_h.saturating_record(g);
        }
        let Some(s) = sessions.get(&o.sid) else {
            missing += 1;
            if eq_sample.len() < 5 {
                eq_sample.push(format!("{}: not seen by the mock", o.sid));
            }
            continue;
        };
        let model_us = (s["model_ms"].as_f64().unwrap_or(0.0) * 1000.0) as u64;
        model_h.saturating_record(model_us);
        over_h.saturating_record(o.latency_us.saturating_sub(model_us));
        if let (Some(client), Some(sent)) = (seen.first_unix_us, s["first_token_unix_us"].as_u64()) {
            ttft_h.saturating_record(client.saturating_sub(sent));
        }
        if let Some(&want) = expect.get(&o.w) {
            checked += 1;
            let calls = s["calls"].as_u64().unwrap_or(0);
            if calls != want {
                mismatched += 1;
                if eq_sample.len() < 5 {
                    eq_sample.push(format!("{}: {calls} model calls, expected {want}", o.sid));
                }
            }
        }
    }
    let n_err = errors.len();
    let error_sample: Vec<String> = mock_err.into_iter().chain(errors.iter().take(3).cloned()).collect();
    let runs_per_s = runs as f64 / window_s;
    let offered = arrivals_window as f64 / window_s;
    let lag_p99_ms = if lag_h.is_empty() { 0.0 } else { lag_h.value_at_quantile(0.99) as f64 / 1000.0 };
    let per_run = |x: u64| if ok_measured > 0 { Some(x as f64 / ok_measured as f64) } else { None };

    let hdr_file = hdr_out.and_then(|path| {
        use hdrhistogram::serialization::V2DeflateSerializer;
        use hdrhistogram::serialization::interval_log::{IntervalLogWriterBuilder, Tag};
        let mut buf = Vec::new();
        let mut ser = V2DeflateSerializer::new();
        let written = (|| -> Result<(), String> {
            let mut w = IntervalLogWriterBuilder::new()
                .add_comment("loadgen open: values in microseconds, one interval = the measured window")
                .with_start_time(t0_unix)
                .with_base_time(t0_unix)
                .begin_log_with(&mut buf, &mut ser)
                .map_err(|e| e.to_string())?;
            for (tag, h) in [("run_us", &run_h), ("overhead_us", &over_h), ("ttft_added_us", &ttft_h), ("itl_us", &itl_h), ("send_lag_us", &lag_h)] {
                w.write_histogram(h, Duration::from_secs_f64(warm_s), Duration::from_secs_f64(window_s), Tag::new(tag)).map_err(|e| format!("{e:?}"))?;
            }
            Ok(())
        })();
        match written.and_then(|()| std::fs::write(&path, &buf).map_err(|e| e.to_string())) {
            Ok(()) => Some(path),
            Err(e) => {
                eprintln!("loadgen open: --hdr-out {path}: {e}");
                None
            }
        }
    });

    json!({
        "mode": "open", "stream_mode": *stream_mode, "header": header,
        "warmup_s": warm_s, "window_s": window_s, "elapsed_s": elapsed,
        "arrivals": n_arrivals, "arrivals_window": arrivals_window, "dispatched": dispatched, "dropped": dropped,
        "runs": runs, "errors": n_err,
        "error_rate": if arrivals_window > 0 { n_err as f64 / arrivals_window as f64 } else { 0.0 },
        "error_sample": error_sample,
        "offered_runs_per_s": offered, "runs_per_s": runs_per_s, "completions_per_s": per_s,
        "achieved_ratio": if offered > 0.0 { Some(runs_per_s / offered) } else { None },
        "run_ms": hsum(&run_h), "overhead_ms": hsum(&over_h), "model_ms": hsum(&model_h),
        "ttft_added_ms": hsum(&ttft_h), "itl_ms": hsum(&itl_h), "send_lag_ms": hsum(&lag_h),
        "stream_events_per_run": per_run(events), "content_events_per_run": per_run(content_events),
        "equivalence": {"checked": checked, "mismatched": mismatched, "missing": missing, "sample": eq_sample},
        "self_check": {"send_lag_p99_ms": lag_p99_ms, "dropped": dropped, "ok": lag_p99_ms <= 1.0 && dropped == 0},
        "hdr_file": hdr_file,
        "loadgen_cpu_s": cpu,
    })
}
