//! Thread and run ids in any spelling `uuid::Uuid::parse_str` accepts (simple hex, upper or
//! mixed case, braced, `urn:uuid:`) address the thread stored under the canonical id, on the
//! HTTP thread routes, the run stream join, and the thread WebSocket. Responses name records
//! by their stored id; `Content-Location` and `Location` keep the spelling the request used.
//! In memory, and on the production stack (`LG_PG_URI` + `LG_REDIS_URI`; skipped without
//! them).
mod common;

use std::net::SocketAddr;
use std::time::Duration;

use axum::Router;
use common::*;
use http_body_util::BodyExt;
use serde_json::{Value, json};

type Spell = fn(&str) -> String;

/// The id as a request path spells it, and as the server decodes it.
const SPELLINGS: [(&str, Spell, Spell); 5] = [
    ("hex", |t| t.replace('-', ""), |t| t.replace('-', "")),
    ("upper", str::to_uppercase, str::to_uppercase),
    ("mixed", mixed_case, mixed_case),
    ("braced", |t| format!("%7B{t}%7D"), |t| format!("{{{t}}}")),
    (
        "urn",
        |t| format!("urn:uuid:{t}"),
        |t| format!("urn:uuid:{t}"),
    ),
];

fn mixed_case(id: &str) -> String {
    id.char_indices()
        .map(|(i, c)| {
            if i % 2 == 1 {
                c.to_ascii_uppercase()
            } else {
                c
            }
        })
        .collect()
}

fn chain(count: i64) -> Value {
    json!({"assistant_id": "chain", "input": {"count": count}})
}

async fn answer(r: &Router, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let res = send(r, method, path, body).await;
    let status = res.status().as_u16();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn new_thread(r: &Router) -> String {
    json_call(r, "POST", "/threads", Some(json!({}))).await["thread_id"]
        .as_str()
        .unwrap()
        .to_string()
}

async fn run_count(r: &Router, thread: &str) -> usize {
    json_call(r, "GET", &format!("/threads/{thread}/runs?limit=100"), None)
        .await
        .as_array()
        .unwrap()
        .len()
}

fn header(res: &axum::response::Response, name: &str) -> Option<String> {
    res.headers()
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(String::from)
}

async fn thread_routes_in_any_spelling(r: Router) {
    let mut wrong = Vec::new();
    for (name, path_form, decoded) in SPELLINGS {
        let t = new_thread(&r).await;
        json_call(
            &r,
            "POST",
            &format!("/threads/{t}/runs/wait"),
            Some(chain(0)),
        )
        .await;
        let state = json_call(&r, "GET", &format!("/threads/{t}/state"), None).await;
        let cid = state["checkpoint"]["checkpoint_id"]
            .as_str()
            .unwrap()
            .to_string();
        let p = path_form(&t);
        let thread_id_of = |got: &Value| {
            [
                "/thread_id",
                "/0/thread_id",
                "/checkpoint/thread_id",
                "/0/checkpoint/thread_id",
            ]
            .iter()
            .find_map(|at| got.pointer(at))
            .cloned()
        };
        for (method, path, body) in [
            ("GET", format!("/threads/{p}"), None),
            (
                "PATCH",
                format!("/threads/{p}"),
                Some(json!({"metadata": {"k": name}})),
            ),
            ("GET", format!("/threads/{p}/state"), None),
            ("GET", format!("/threads/{p}/state/{cid}"), None),
            (
                "POST",
                format!("/threads/{p}/state/checkpoint"),
                Some(json!({"checkpoint": {"checkpoint_id": cid}})),
            ),
            (
                "POST",
                format!("/threads/{p}/state"),
                Some(json!({"values": {"count": 5}})),
            ),
            ("GET", format!("/threads/{p}/history?limit=1"), None),
            (
                "POST",
                format!("/threads/{p}/history"),
                Some(json!({"limit": 1})),
            ),
            ("GET", format!("/threads/{p}/runs?limit=1"), None),
            (
                "POST",
                format!("/threads/{p}/runs/crons"),
                Some(json!({"assistant_id": "chain", "schedule": "0 0 1 1 *"})),
            ),
        ] {
            let got = answer(&r, method, &path, body).await;
            if got.0 != 200 || thread_id_of(&got.1) != Some(json!(t)) {
                wrong.push(format!("{method} {path}: {got:?}, want 200 naming {t}"));
            }
        }
        let read = json_call(&r, "GET", &format!("/threads/{t}"), None).await;
        if read["metadata"]["k"] != name {
            wrong.push(format!("PATCH {name} did not reach {t}: {read}"));
        }
        let unknown_interrupt = uuid::Uuid::new_v4().simple().to_string();
        let respond = json!({"id": 1, "method": "input.respond", "params": {"interrupt_id": unknown_interrupt, "response": "yes"}});
        let cmd = json_call(&r, "POST", &format!("/threads/{p}/commands"), Some(respond)).await;
        if cmd["error"] != "no_such_interrupt" {
            wrong.push(format!(
                "input.respond {name} did not check {t}'s interrupts: {cmd}"
            ));
        }
        let storage = answer(&r, "GET", &format!("/threads/{p}/storage"), None).await;
        if storage.0 != 200 || storage.1["thread_id"] != decoded(&t) {
            wrong.push(format!("storage {name}: {storage:?}"));
        }
        let copied = answer(&r, "POST", &format!("/threads/{p}/copy"), None).await;
        let copy_id = copied.1["thread_id"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let copy_state = answer(&r, "GET", &format!("/threads/{copy_id}/state"), None).await;
        if copied.0 != 200 || copy_id == t || copy_state.1["values"]["count"] != 5 {
            wrong.push(format!("copy {name}: {copied:?} then {copy_state:?}"));
        }

        for (end, location) in [
            ("", None),
            ("/wait", Some("/join")),
            ("/stream", Some("/stream")),
        ] {
            let res = send(
                &r,
                "POST",
                &format!("/threads/{p}/runs{end}"),
                Some(chain(0)),
            )
            .await;
            let at = header(&res, "content-location").unwrap_or_default();
            let ok = res.status() == 200
                && at.starts_with(&format!("/threads/{}/runs/", decoded(&t)))
                && header(&res, "location") == location.map(|l| format!("{at}{l}"));
            if !ok {
                wrong.push(format!(
                    "POST runs{end} {name}: {} {:?} {:?}",
                    res.status(),
                    header(&res, "content-location"),
                    header(&res, "location")
                ));
            }
            frames_to_end(res.into_body()).await;
        }

        let slow = json!({"assistant_id": "slow", "input": {"count": 0}});
        json_call(&r, "POST", &format!("/threads/{t}/runs"), Some(slow)).await;
        let res = send(&r, "GET", &format!("/threads/{p}/stream"), None).await;
        let joined = frames_within(res.into_body(), 4, Duration::from_secs(10)).await;
        if !joined
            .iter()
            .any(|f| f.event == "values" && f.data == json!({"count": 1}))
        {
            wrong.push(format!("thread stream {name}: {joined:?}"));
        }
        let replayed = replay_over_sse(&r, &p).await;
        let canonical = replay_over_sse(&r, &t).await;
        if replayed != canonical {
            wrong.push(format!(
                "stream events {name}: {replayed:?}, the canonical id's {canonical:?}"
            ));
        }

        let before = run_count(&r, &t).await;
        let cmd = json_call(
            &r,
            "POST",
            &format!("/threads/{p}/commands"),
            Some(json!({"id": 1, "method": "run.start", "params": chain(0)})),
        )
        .await;
        if cmd["type"] != "success" || run_count(&r, &t).await != before + 1 {
            wrong.push(format!(
                "run.start {name} did not start a run on {t}: {cmd}"
            ));
        }

        let u = uuid::Uuid::new_v4().to_string();
        let body =
            json!({"assistant_id": "chain", "input": {"count": 0}, "if_not_exists": "create"});
        let made = answer(
            &r,
            "POST",
            &format!("/threads/{}/runs/wait", path_form(&u)),
            Some(body),
        )
        .await;
        let found = answer(&r, "GET", &format!("/threads/{u}"), None).await;
        if made.0 != 200 || found.0 != 200 {
            wrong.push(format!(
                "runs/wait creating {name}: {made:?} then {found:?}"
            ));
        }
        let v = uuid::Uuid::new_v4().to_string();
        let created = json_call(
            &r,
            "POST",
            "/threads",
            Some(json!({"thread_id": decoded(&v)})),
        )
        .await;
        if created["thread_id"] != v.as_str() {
            wrong.push(format!("POST /threads {name}: {created}, want {v}"));
        }

        let deleted = send(&r, "DELETE", &format!("/threads/{p}"), None)
            .await
            .status()
            .as_u16();
        let gone = answer(&r, "GET", &format!("/threads/{t}"), None).await.0;
        if (deleted, gone) != (204, 404) {
            wrong.push(format!("DELETE {name}: {deleted}, then GET {gone}"));
        }
    }
    let start = json!({"id": 1, "method": "run.start", "params": chain(0)});
    let cmd = json_call(&r, "POST", "/threads/not-a-uuid/commands", Some(start)).await;
    if cmd["type"] != "error" {
        wrong.push(format!("run.start on not-a-uuid: {cmd}"));
    }
    let all = json_call(&r, "POST", "/threads/search", Some(json!({"limit": 1000}))).await;
    let odd: Vec<&str> = all
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["thread_id"].as_str())
        .filter(|id| uuid::Uuid::parse_str(id).map(|u| u.to_string()).as_deref() != Ok(*id))
        .collect();
    if !odd.is_empty() {
        wrong.push(format!("threads stored under a non-canonical id: {odd:?}"));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[tokio::test]
async fn thread_routes_in_any_spelling_in_memory() {
    thread_routes_in_any_spelling(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thread_routes_in_any_spelling_on_the_production_stack() {
    let Some(r) = production_stack().await else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    thread_routes_in_any_spelling(r).await;
}

async fn run_stream_join_in_any_spelling(r: Router) {
    let t = new_thread(&r).await;
    let mut wrong = Vec::new();
    for (name, path_form, decoded) in SPELLINGS {
        let slow = json!({"assistant_id": "slow", "input": {"count": 0}});
        let created = json_call(&r, "POST", &format!("/threads/{t}/runs"), Some(slow)).await;
        let run = created["run_id"].as_str().unwrap();
        let path = format!(
            "/threads/{}/runs/{}/stream?stream_mode=values",
            path_form(&t),
            path_form(run)
        );
        let res = send(&r, "GET", &path, None).await;
        let at = format!("/threads/{}/runs/{}", decoded(&t), decoded(run));
        let headers = (header(&res, "content-location"), header(&res, "location"));
        let want = (
            Some(at.clone()),
            Some(format!("{at}/stream?stream_mode=values")),
        );
        if headers != want {
            wrong.push(format!("{name} headers: {headers:?}, want {want:?}"));
        }
        let frames = frames_to_end(res.into_body()).await;
        let events: Vec<_> = frames.iter().map(|f| (f.event.as_str(), &f.data)).collect();
        if events.last() != Some(&("values", &json!({"count": 1})))
            || events.iter().any(|(e, _)| *e == "error")
        {
            wrong.push(format!("{name} join of a running run: {events:?}"));
        }

        let unknown = uuid::Uuid::new_v4().to_string();
        let path = format!(
            "/threads/{}/runs/{}/stream",
            path_form(&t),
            path_form(&unknown)
        );
        let frames = frames_to_end(send(&r, "GET", &path, None).await.into_body()).await;
        let message = format!(
            "404: Run with ID '{unknown}' not found. Please verify the ID is correct and the run hasn't been deleted or expired."
        );
        let want = json!({"error": "HTTPException", "message": message});
        if frames.len() != 1 || frames[0].event != "error" || frames[0].data != want {
            wrong.push(format!("{name} unknown run: {frames:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_stream_join_in_any_spelling_in_memory() {
    run_stream_join_in_any_spelling(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_stream_join_in_any_spelling_on_the_production_stack() {
    let Some(r) = production_stack().await else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    run_stream_join_in_any_spelling(r).await;
}

/// A minimal WebSocket client: the test sends masked text frames and reads unmasked ones.
struct Ws(tokio::net::TcpStream);

enum WsFrame {
    Text(Value),
    Close(u16),
    Ended,
}

impl Ws {
    async fn open(addr: SocketAddr, id: &str) -> Ws {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "GET /threads/{id}/stream/events HTTP/1.1\r\nHost: test\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        s.write_all(req.as_bytes()).await.unwrap();
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            head.push(s.read_u8().await.unwrap());
        }
        let head = String::from_utf8_lossy(&head);
        assert!(head.starts_with("HTTP/1.1 101"), "{id}: {head}");
        Ws(s)
    }

    async fn send(&mut self, id: i64, method: &str, params: Value) {
        use tokio::io::AsyncWriteExt;
        let payload = json!({"id": id, "method": method, "params": params})
            .to_string()
            .into_bytes();
        let mask = [1u8, 2, 3, 4];
        let mut frame = vec![0x81, 0x80 | 126];
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        frame.extend_from_slice(&mask);
        frame.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        self.0.write_all(&frame).await.unwrap();
    }

    async fn next(&mut self, within: Duration) -> WsFrame {
        use tokio::io::AsyncReadExt;
        let s = &mut self.0;
        let frame = async {
            let op = s.read_u8().await? & 0x0f;
            let len = match s.read_u8().await? & 0x7f {
                126 => s.read_u16().await? as usize,
                127 => s.read_u64().await? as usize,
                n => n as usize,
            };
            let mut body = vec![0u8; len];
            s.read_exact(&mut body).await?;
            Ok::<_, std::io::Error>((op, body))
        };
        match tokio::time::timeout(within, frame).await {
            Ok(Ok((0x1, body))) => {
                serde_json::from_slice(&body).map_or(WsFrame::Ended, WsFrame::Text)
            }
            Ok(Ok((0x8, body))) if body.len() >= 2 => {
                WsFrame::Close(u16::from_be_bytes([body[0], body[1]]))
            }
            _ => WsFrame::Ended,
        }
    }

    /// Text frames up to the root run's `completed` lifecycle event.
    async fn until_completed(&mut self) -> Result<Vec<Value>, String> {
        let mut frames = Vec::new();
        loop {
            match self.next(Duration::from_secs(10)).await {
                WsFrame::Text(f) => {
                    let done = f["method"] == "lifecycle"
                        && f["params"]["namespace"] == json!([])
                        && f["params"]["data"]["event"] == "completed";
                    frames.push(f);
                    if done {
                        return Ok(frames);
                    }
                }
                WsFrame::Close(code) => return Err(format!("closed with {code} after {frames:?}")),
                WsFrame::Ended => return Err(format!("ended after {frames:?}")),
            }
        }
    }
}

async fn serve(r: &Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = r.clone();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

/// The lifecycle events a new SSE subscriber to the thread gets within 3 s, without the
/// per-subscriber sequence numbers, ids, and timestamps.
async fn replay_over_sse(r: &Router, id: &str) -> Vec<Value> {
    let body = Some(json!({"channels": ["lifecycle"]}));
    let res = send(r, "POST", &format!("/threads/{id}/stream/events"), body).await;
    let frames = frames_within(res.into_body(), 100, Duration::from_secs(3)).await;
    frames
        .iter()
        .map(|f| {
            json!([
                f.event,
                f.data["params"]["namespace"],
                f.data["params"]["data"]
            ])
        })
        .collect()
}

/// The lifecycle events a new WebSocket subscriber to the thread gets, until 3 s pass
/// without one.
async fn replay_over_websocket(addr: SocketAddr, id: &str) -> Vec<Value> {
    let mut ws = Ws::open(addr, id).await;
    ws.send(
        1,
        "subscription.subscribe",
        json!({"channels": ["lifecycle"]}),
    )
    .await;
    let mut events = Vec::new();
    while let WsFrame::Text(f) = ws.next(Duration::from_secs(3)).await {
        if f["type"] == "event" {
            events.push(json!([
                f["method"],
                f["params"]["namespace"],
                f["params"]["data"]
            ]));
        }
    }
    events
}

async fn websocket_in_any_spelling(r: Router) {
    let addr = serve(&r).await;
    let mut wrong = Vec::new();
    for (name, path_form, _) in SPELLINGS {
        // an existing thread: the run lands on it and its events reach the socket
        let t = new_thread(&r).await;
        let mut ws = Ws::open(addr, &path_form(&t)).await;
        ws.send(
            1,
            "subscription.subscribe",
            json!({"channels": ["lifecycle", "values"]}),
        )
        .await;
        ws.send(2, "run.start", chain(0)).await;
        match ws.until_completed().await {
            Ok(frames) => {
                let values = frames.iter().rfind(|f| f["method"] == "values");
                if values.is_none_or(|f| f["params"]["data"] != json!({"count": 2})) {
                    wrong.push(format!("{name}: no final values on the socket: {frames:?}"));
                }
            }
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
        let state = json_call(&r, "GET", &format!("/threads/{t}/state"), None).await;
        if run_count(&r, &t).await != 1 || state["values"] != json!({"count": 2}) {
            wrong.push(format!("{name}: the run did not land on {t}: {state}"));
        }
        // a later socket replays what the canonical id replays
        let replayed = replay_over_websocket(addr, &path_form(&t)).await;
        let canonical = replay_over_websocket(addr, &t).await;
        if replayed != canonical {
            wrong.push(format!(
                "{name} replay: {replayed:?}, the canonical id's {canonical:?}"
            ));
        }

        // a thread that does not exist yet takes run.start, which creates it under the
        // canonical id before it answers
        let u = uuid::Uuid::new_v4().to_string();
        let mut ws = Ws::open(addr, &path_form(&u)).await;
        ws.send(1, "run.start", chain(0)).await;
        match ws.next(Duration::from_secs(10)).await {
            WsFrame::Text(f) if f["type"] == "success" => {}
            WsFrame::Text(f) => wrong.push(format!("{name} run.start on a new thread: {f}")),
            WsFrame::Close(code) => wrong.push(format!("{name} new thread: closed with {code}")),
            WsFrame::Ended => wrong.push(format!("{name} new thread: no answer to run.start")),
        }
        let made = answer(&r, "GET", &format!("/threads/{u}"), None).await;
        if made.0 != 200 || made.1["thread_id"] != u.as_str() {
            wrong.push(format!("{name}: run.start did not create {u}: {made:?}"));
        }
    }
    let mut ws = Ws::open(addr, "not-a-uuid").await;
    match ws.next(Duration::from_secs(10)).await {
        WsFrame::Close(4422) => {}
        WsFrame::Close(code) => wrong.push(format!("not-a-uuid closed with {code}, want 4422")),
        WsFrame::Text(f) => wrong.push(format!("not-a-uuid sent {f}, want a 4422 close")),
        WsFrame::Ended => wrong.push("not-a-uuid ended without a close frame".into()),
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn websocket_in_any_spelling_in_memory() {
    websocket_in_any_spelling(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn websocket_in_any_spelling_on_the_production_stack() {
    let Some(r) = production_stack().await else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    websocket_in_any_spelling(r).await;
}

/// A store that already holds two records whose keys spell one UUID differently keeps each
/// key bound to its own record on the WebSocket, as the HTTP routes do.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn websocket_keeps_existing_thread_keys_separate() {
    use quantum_agent_api::{AppState, ServerConfig, model::Thread};

    let (app, routes) = AppState::build(ServerConfig::in_memory(graphs())).await;
    let canonical = "c0ffee00-1234-4567-89ab-cdef01234567".to_owned();
    let legacy = canonical.to_uppercase();
    for id in [&canonical, &legacy] {
        app.meta
            .thread_put(Thread::new(id.clone(), Default::default()))
            .await
            .unwrap();
    }
    let r = quantum_agent_api::api::router(app.clone(), routes);
    let addr = serve(&r).await;
    for (id, count) in [(&legacy, 10), (&canonical, 20)] {
        let mut ws = Ws::open(addr, id).await;
        ws.send(
            1,
            "subscription.subscribe",
            json!({"channels": ["lifecycle"]}),
        )
        .await;
        ws.send(2, "run.start", chain(count)).await;
        ws.until_completed()
            .await
            .unwrap_or_else(|e| panic!("{id}: {e}"));
    }
    for (id, count) in [(&legacy, 12), (&canonical, 22)] {
        let runs = app.meta.run_list(id).await.unwrap();
        assert_eq!(runs.len(), 1, "{id}: {runs:?}");
        let state = json_call(&r, "GET", &format!("/threads/{id}/state"), None).await;
        assert_eq!(state["values"]["count"], count, "{id}: {state}");
    }
}
