//! v3 thread-centric streaming (`_async/stream.py` `AsyncThreadStream`,
//! `stream/transport/http.py`, `stream/subscription.py`): commands go to
//! `POST /threads/{id}/commands`, events come from filtered SSE streams
//! (`POST /threads/{id}/stream/events`).
//!
//! As upstream: one shared SSE whose filter is the union of the open subscriptions plus
//! `lifecycle` (re-opened with the wider union and `since=<cursor>` when a new subscription is
//! not covered, events de-duplicated by `event_id`), a fan-out routing each event to the
//! matching subscriptions, and an always-on lifecycle watcher (`lifecycle` + `input`) that
//! tracks `interrupted` / `interrupts` and the run's end for [`ThreadStream::output`].
//! Subscriptions end when the root run ends or pauses at an interrupt.
//!
//! Events come over SSE (default) or, with [`Transport::WebSocket`], over one WebSocket per
//! filtered stream (`stream/transport/ws.py`, see [`crate::ws`]). The typed projections
//! (`messages`, `tool_calls`, `subgraphs`, `extensions`, `interleave_projections`) are in
//! [`crate::projections`]; the blocking counterpart is `blocking::SyncThreadStream`.

use std::collections::HashSet;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_core::Stream;
use futures_util::StreamExt;
use reqwest::Method;
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, watch};

use crate::errors::{Error, Result};
use crate::http::{Headers, HttpClient, quote_path_param as q};

/// Every public channel (`_ALL_CHANNELS`): what [`ThreadStream::events`] subscribes to.
pub const ALL_CHANNELS: [&str; 9] = ["values", "updates", "messages", "tools", "lifecycle", "input", "checkpoints", "tasks", "custom"];

/// The event transport of a thread stream (`transport="sse" | "websocket"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Transport {
    #[default]
    Sse,
    WebSocket,
}

/// A subscription filter (`SubscribeParams`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubscribeParams {
    pub channels: Vec<String>,
    /// Namespace prefixes; `None` = every namespace.
    pub namespaces: Option<Vec<Vec<String>>>,
    /// Levels below a prefix; `None` = unbounded.
    pub depth: Option<i64>,
}

impl SubscribeParams {
    pub fn channels<S: AsRef<str>>(channels: &[S]) -> Self {
        SubscribeParams { channels: channels.iter().map(|c| c.as_ref().to_string()).collect(), ..Default::default() }
    }

    /// The request body (`build_event_stream_body`).
    fn body(&self, since: Option<i64>) -> Value {
        let mut m = Map::new();
        m.insert("channels".into(), json!(self.channels));
        if let Some(n) = &self.namespaces {
            m.insert("namespaces".into(), json!(n));
        }
        if let Some(d) = self.depth {
            m.insert("depth".into(), json!(d));
        }
        if let Some(s) = since {
            m.insert("since".into(), json!(s));
        }
        Value::Object(m)
    }
}

// ------------------------------------------------------------------------- matching

fn normalize_segment(s: &str) -> &str {
    s.split(':').next().unwrap_or(s)
}

/// `is_prefix_match`: segments compare literally, or (when the prefix segment has no `:`) after
/// stripping the candidate's `:<id>` suffix.
pub fn is_prefix_match(ns: &[String], prefix: &[String]) -> bool {
    prefix.len() <= ns.len()
        && prefix.iter().zip(ns).all(|(seg, cand)| cand == seg || (!seg.contains(':') && normalize_segment(cand) == seg))
}

/// `namespace_matches`.
pub fn namespace_matches(ns: &[String], prefixes: Option<&[Vec<String>]>, depth: Option<i64>) -> bool {
    let Some(prefixes) = prefixes.filter(|p| !p.is_empty()) else { return true };
    prefixes.iter().any(|p| is_prefix_match(ns, p) && depth.is_none_or(|d| (ns.len() - p.len()) as i64 <= d))
}

/// `infer_channel`: the subscription channel of an event's `method`.
pub fn infer_channel(event: &Value) -> Option<String> {
    let method = event.get("method")?.as_str()?;
    match method {
        "values" | "checkpoints" | "updates" | "messages" | "tools" | "lifecycle" | "tasks" => Some(method.to_string()),
        "custom" => match event.pointer("/params/data/name").and_then(Value::as_str).filter(|n| !n.is_empty()) {
            Some(n) => Some(format!("custom:{n}")),
            None => Some("custom".into()),
        },
        "input.requested" => Some("input".into()),
        _ => None,
    }
}

fn event_ns(event: &Value) -> Vec<String> {
    event
        .pointer("/params/namespace")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

/// `matches_subscription`.
pub fn matches_subscription(event: &Value, p: &SubscribeParams) -> bool {
    let Some(ch) = infer_channel(event) else { return false };
    if !p.channels.contains(&ch) && !(ch.starts_with("custom:") && p.channels.iter().any(|c| c == "custom")) {
        return false;
    }
    namespace_matches(&event_ns(event), p.namespaces.as_deref(), p.depth)
}

/// `compute_union_filter`.
pub fn compute_union_filter(subs: &[SubscribeParams]) -> SubscribeParams {
    if subs.is_empty() {
        return SubscribeParams::default();
    }
    let mut channels: Vec<String> = Vec::new();
    let mut wildcard = false;
    let mut namespaces: Vec<Vec<String>> = Vec::new();
    let mut unbounded = false;
    let mut max_depth = 0;
    for s in subs {
        for c in &s.channels {
            if !channels.contains(c) {
                channels.push(c.clone());
            }
        }
        match &s.namespaces {
            None => wildcard = true,
            Some(ns) if !wildcard => {
                for n in ns {
                    if !namespaces.contains(n) {
                        namespaces.push(n.clone());
                    }
                }
            }
            _ => {}
        }
        match s.depth {
            None => unbounded = true,
            Some(d) if !unbounded && d > max_depth => max_depth = d,
            _ => {}
        }
    }
    channels.sort();
    SubscribeParams {
        channels,
        namespaces: (!wildcard && !namespaces.is_empty()).then_some(namespaces),
        depth: (!unbounded).then_some(max_depth),
    }
}

/// `filter_covers`: whether `c` delivers everything `t` asks for.
pub fn filter_covers(c: &SubscribeParams, t: &SubscribeParams) -> bool {
    if !t.channels.iter().all(|ch| c.channels.contains(ch)) {
        return false;
    }
    let Some(cns) = &c.namespaces else {
        return match (c.depth, t.depth) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(cd), Some(td)) => td <= cd,
        };
    };
    let Some(tns) = &t.namespaces else { return false };
    tns.iter().all(|tp| {
        cns.iter().any(|cp| {
            is_prefix_match(tp, cp)
                && match (c.depth, t.depth) {
                    (None, _) => true,
                    (Some(_), None) => false,
                    (Some(cd), Some(td)) => (tp.len() - cp.len()) as i64 + td <= cd,
                }
        })
    })
}

fn is_root_terminal(event: &Value) -> bool {
    event.get("method").and_then(Value::as_str) == Some("lifecycle")
        && event_ns(event).is_empty()
        && matches!(event.pointer("/params/data/event").and_then(Value::as_str), Some("completed" | "failed"))
}

/// `stream_error_frame`: an unsolicited `{"type": "error", "id": null}` frame.
fn error_frame(event: &Value) -> Option<Error> {
    (event.get("type").and_then(Value::as_str) == Some("error") && event.get("id").is_none_or(Value::is_null)).then(|| protocol_error(event))
}

fn protocol_error(r: &Value) -> Error {
    let code = r.get("error").map_or("unknown".to_string(), |v| v.as_str().map_or_else(|| v.to_string(), String::from));
    let msg = r.get("message").and_then(Value::as_str).unwrap_or("");
    Error::Runtime(format!("Protocol error [{code}]: {msg}"))
}

/// `is_non_retryable_stream_error`: a 4xx other than 408/429 (the response status, the
/// refused WebSocket upgrade's, or a WebSocket close code minus 4000).
fn non_retryable(e: &Error) -> bool {
    e.stream_status().is_some_and(|s| (400..500).contains(&s) && s != 408 && s != 429)
}

// -------------------------------------------------------------------------- stream

/// An outstanding interrupt (`InterruptPayload`).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct InterruptPayload {
    pub interrupt_id: String,
    pub value: Value,
    pub namespace: Vec<String>,
}

#[derive(Clone, Debug)]
pub(crate) enum Terminal {
    Completed,
    Errored(Error),
}

struct Sub {
    id: u64,
    params: SubscribeParams,
    tx: mpsc::UnboundedSender<Option<Value>>,
}

#[derive(Default)]
struct St {
    cursor: Option<i64>,
    lifecycle_cursor: Option<i64>,
    interrupted: bool,
    interrupts: Vec<InterruptPayload>,
    run_seen: bool,
    subs: Vec<Sub>,
    seen: HashSet<String>,
    shared_filter: Option<SubscribeParams>,
    shared_gen: u64,
    fanout: Option<tokio::task::JoinHandle<()>>,
    watcher: Option<tokio::task::JoinHandle<()>>,
    watcher_rejected: bool,
}

/// A pending `run.start` (`_run_start_ready`): `None` while in flight, then its outcome.
type RunStartGate = watch::Receiver<Option<std::result::Result<(), Error>>>;

pub(crate) struct Shared {
    http: HttpClient,
    thread_id: String,
    assistant_id: String,
    headers: Headers,
    explicit: bool,
    transport: Transport,
    run_start_timeout: Option<Duration>,
    run_start_gate: Mutex<Option<(u64, RunStartGate)>>,
    next_gate: AtomicU64,
    active_messages: Mutex<Vec<crate::chat_stream::ChatModelStream>>,
    active_tools: Mutex<Vec<crate::projections::ToolCallHandle>>,
    pub(crate) root_messages_inbox: Mutex<Option<Arc<crate::projections::Inbox>>>,
    closed: AtomicBool,
    next_cmd: AtomicU64,
    next_sub: AtomicU64,
    st: Mutex<St>,
    run_done: Mutex<watch::Sender<Option<Terminal>>>,
    /// Serializes `respond`'s snapshot+send with the terminal clear (`_interrupts_lock`).
    interrupts_lock: tokio::sync::Mutex<()>,
}

impl Shared {
    /// The run's terminal outcome, once known.
    pub(crate) fn terminal(&self) -> Option<Terminal> {
        self.run_done.lock().unwrap().borrow().clone()
    }
    pub(crate) fn register_message(&self, s: &crate::chat_stream::ChatModelStream) {
        self.active_messages.lock().unwrap().push(s.clone());
    }
    pub(crate) fn unregister_messages(&self, keys: &[u64]) {
        if !keys.is_empty() {
            self.active_messages.lock().unwrap().retain(|s| !keys.contains(&s.key()));
        }
    }
    pub(crate) fn register_tool(&self, h: &crate::projections::ToolCallHandle) {
        self.active_tools.lock().unwrap().push(h.clone());
    }
    pub(crate) fn unregister_tools(&self, keys: &[u64]) {
        if !keys.is_empty() {
            self.active_tools.lock().unwrap().retain(|h| !keys.contains(&h.key()));
        }
    }
    /// `_fail_active_message_streams` + `_fail_active_tool_calls`.
    fn fail_active(&self, e: &Error) {
        for s in std::mem::take(&mut *self.active_messages.lock().unwrap()) {
            s.fail(e.clone());
        }
        for h in std::mem::take(&mut *self.active_tools.lock().unwrap()) {
            h.fail(e.clone());
        }
    }
    /// `_activate_root_messages_inbox`.
    pub(crate) fn activate_root_messages_inbox(&self) -> Arc<crate::projections::Inbox> {
        self.root_messages_inbox.lock().unwrap().get_or_insert_with(Default::default).clone()
    }
}

/// `threads.stream(...)` options.
#[derive(Clone, Debug, Default)]
pub struct ThreadStreamOptions {
    /// Sent on every command and event request of the session.
    pub headers: Option<Headers>,
    /// `transport=`: SSE (default) or WebSocket event streams.
    pub transport: Transport,
    /// `run_start_timeout=`: how long a subscription waits for an in-flight `run.start`
    /// (`None` = as long as it takes); on timeout the subscription ends without events.
    pub run_start_timeout: Option<Duration>,
}

/// One thread's v3 streaming session (`AsyncThreadStream`, already entered).
#[derive(Clone)]
pub struct ThreadStream {
    pub(crate) sh: Arc<Shared>,
}

/// A stream of raw protocol events (dicts `{type, event_id, seq, method, params}`).
pub type EventStream = Pin<Box<dyn Stream<Item = Value> + Send>>;

impl ThreadStream {
    /// `client.threads.stream(thread_id, assistant_id=…)` + `__aenter__`. Without a thread id a
    /// UUIDv4 is minted (the server creates the thread on the first `run.start`).
    pub fn open(http: HttpClient, thread_id: Option<&str>, assistant_id: &str, o: ThreadStreamOptions) -> Self {
        let explicit = thread_id.is_some();
        let sh = Arc::new(Shared {
            http,
            thread_id: thread_id.map_or_else(|| uuid::Uuid::new_v4().to_string(), String::from),
            assistant_id: assistant_id.to_string(),
            headers: o.headers.unwrap_or_default(),
            explicit,
            transport: o.transport,
            run_start_timeout: o.run_start_timeout,
            run_start_gate: Mutex::new(None),
            next_gate: AtomicU64::new(1),
            active_messages: Mutex::new(Vec::new()),
            active_tools: Mutex::new(Vec::new()),
            root_messages_inbox: Mutex::new(None),
            closed: AtomicBool::new(false),
            next_cmd: AtomicU64::new(1),
            next_sub: AtomicU64::new(1),
            st: Mutex::new(St::default()),
            run_done: Mutex::new(watch::channel(None).0),
            interrupts_lock: tokio::sync::Mutex::new(()),
        });
        let ts = ThreadStream { sh };
        if explicit {
            ts.ensure_watcher();
        }
        ts
    }

    pub fn thread_id(&self) -> &str {
        &self.sh.thread_id
    }

    pub fn assistant_id(&self) -> &str {
        &self.sh.assistant_id
    }

    /// The session's event transport.
    pub fn transport(&self) -> Transport {
        self.sh.transport
    }

    /// `thread.interrupted`.
    pub fn interrupted(&self) -> bool {
        self.sh.st.lock().unwrap().interrupted
    }

    /// `thread.interrupts`.
    pub fn interrupts(&self) -> Vec<InterruptPayload> {
        self.sh.st.lock().unwrap().interrupts.clone()
    }

    fn check_open(&self) -> Result<()> {
        if self.sh.closed.load(Ordering::SeqCst) {
            return Err(Error::Runtime("AsyncThreadStream is closed.".into()));
        }
        Ok(())
    }

    /// `_send_command`: `POST /threads/{id}/commands`; returns `result` (`{}` for 202/204).
    pub async fn send_command(&self, method: &str, params: Value) -> Result<Value> {
        self.check_open()?;
        let id = self.sh.next_cmd.fetch_add(1, Ordering::SeqCst);
        let body = json!({"id": id, "method": method, "params": params});
        let (status, bytes) = self.sh.http.post_raw(&format!("/threads/{}/commands", q(&self.sh.thread_id)), &body, &self.sh.headers).await?;
        if status == 202 || status == 204 {
            return Ok(json!({}));
        }
        let resp: Value = serde_json::from_slice(&bytes).map_err(|_| Error::Runtime("Protocol command did not return a valid response.".into()))?;
        if !resp.as_object().is_some_and(|o| o.contains_key("id")) {
            return Err(Error::Runtime("Protocol command did not return a valid response.".into()));
        }
        if resp.get("type").and_then(Value::as_str) == Some("error") {
            return Err(protocol_error(&resp));
        }
        if let Some(seq) = resp.pointer("/meta/applied_through_seq").and_then(Value::as_i64) {
            let mut st = self.sh.st.lock().unwrap();
            if st.cursor.is_none_or(|c| seq > c) {
                st.cursor = Some(seq);
            }
        }
        Ok(resp.get("result").cloned().unwrap_or_else(|| json!({})))
    }

    /// `thread.run.start(input=…, config=…, metadata=…, langsmith_tracing=…)`: `{"run_id": …}`.
    pub async fn run_start(&self, input: Option<Value>, config: Option<Value>, metadata: Option<Value>, langsmith_tracing: Option<Value>) -> Result<Value> {
        let mut p = Map::new();
        p.insert("assistant_id".into(), json!(self.sh.assistant_id));
        for (k, v) in [("input", input), ("config", config), ("metadata", metadata), ("langsmith_tracer", langsmith_tracing)] {
            if let Some(v) = v.filter(|v| !v.is_null()) {
                p.insert(k.into(), v);
            }
        }
        let gen_id = self.sh.next_gate.fetch_add(1, Ordering::SeqCst);
        let (gate_tx, gate_rx) = watch::channel(None);
        *self.sh.run_start_gate.lock().unwrap() = Some((gen_id, gate_rx));
        let r = self.send_command("run.start", Value::Object(p)).await;
        let _ = gate_tx.send(Some(r.as_ref().map(|_| ()).map_err(Clone::clone)));
        {
            // a later run.start may have replaced the gate already
            let mut g = self.sh.run_start_gate.lock().unwrap();
            if g.as_ref().is_some_and(|(id, _)| *id == gen_id) {
                *g = None;
            }
        }
        let r = r?;
        self.sh.st.lock().unwrap().run_seen = true;
        self.ensure_watcher();
        Ok(r)
    }

    /// `_await_run_start_gate`: wait for an in-flight `run.start` (bounded by
    /// `run_start_timeout`); its error, or a timeout, is returned.
    async fn await_run_start_gate(&self) -> Result<()> {
        let Some((_, mut rx)) = self.sh.run_start_gate.lock().unwrap().clone() else { return Ok(()) };
        let wait = async {
            loop {
                if let Some(r) = rx.borrow_and_update().clone() {
                    return r;
                }
                if rx.changed().await.is_err() {
                    return Ok(());
                }
            }
        };
        match self.sh.run_start_timeout {
            None => wait.await,
            Some(t) => tokio::time::timeout(t, wait).await.map_err(|_| Error::Transport { kind: crate::errors::TransportKind::Timeout, message: "TimeoutError: run.start did not finish within run_start_timeout".into() })?,
        }
    }

    /// `thread.run.respond(response, interrupt_id=…)`: answer an outstanding interrupt
    /// (`input.respond`); without an id there must be exactly one.
    pub async fn run_respond(&self, response: Value, interrupt_id: Option<&str>) -> Result<Value> {
        let _g = self.sh.interrupts_lock.lock().await;
        let outstanding = self.interrupts();
        let m = match interrupt_id {
            None => match outstanding.as_slice() {
                [] => {
                    return Err(Error::Runtime(
                        "thread.run.respond: no outstanding interrupt. Provide an explicit `interrupt_id` or wait for `thread.interrupted`.".into(),
                    ));
                }
                [one] => one.clone(),
                many => {
                    let ids: Vec<&str> = many.iter().map(|p| p.interrupt_id.as_str()).collect();
                    return Err(Error::Runtime(format!(
                        "thread.run.respond: ambiguous — {} outstanding interrupts ({ids:?}). Provide an explicit `interrupt_id`.",
                        many.len()
                    )));
                }
            },
            Some(id) => outstanding.iter().find(|p| p.interrupt_id == id).cloned().ok_or_else(|| {
                Error::Runtime(format!("thread.run.respond: interrupt_id '{id}' does not match any outstanding interrupt in `thread.interrupts`."))
            })?,
        };
        self.send_command("input.respond", json!({"interrupt_id": m.interrupt_id, "namespace": m.namespace, "response": response})).await
    }

    /// `thread.agent.get_tree(xray=…)`: `GET /assistants/{id}/graph`.
    pub async fn agent_get_tree(&self, xray: Option<Value>) -> Result<Value> {
        self.check_open()?;
        let mut params = Vec::new();
        if let Some(x) = xray.filter(crate::util::truthy) {
            params.push(("xray".to_string(), x));
        }
        let h = (!self.sh.headers.is_empty()).then(|| self.sh.headers.clone());
        self.sh.http.get(&format!("/assistants/{}/graph", q(&self.sh.assistant_id)), &params, h.as_ref(), None).await
    }

    /// `thread.events`: an independent stream of every channel (not shared, not ended by the
    /// run's end: it lasts until the server or [`Self::close`] ends it).
    pub fn events(&self) -> EventStream {
        let sh = self.sh.clone();
        let s = open_event_stream(&sh, &SubscribeParams::channels(&ALL_CHANNELS), None);
        Box::pin(async_stream::stream! {
            futures_util::pin_mut!(s);
            while let Some(e) = s.next().await {
                match e {
                    Ok(v) => yield v,
                    Err(_) => break,
                }
                if sh.closed.load(Ordering::SeqCst) { break; }
            }
        })
    }

    /// `thread.subscribe(channels, namespaces=…, depth=…)`: events of the shared SSE that match;
    /// ends when the root run ends or pauses at an interrupt.
    pub fn subscribe(&self, params: SubscribeParams) -> EventStream {
        let this = self.clone();
        Box::pin(async_stream::stream! {
            let (id, mut rx) = this.register(params.clone());
            let _guard = SubGuard { sh: this.sh.clone(), id };
            if !this.sh.closed.load(Ordering::SeqCst) && this.await_run_start_gate().await.is_ok() {
                this.reconcile(&params);
                while let Some(Some(e)) = rx.recv().await {
                    yield e;
                }
            }
        })
    }

    /// `thread.values`: the current state's values (REST), then each `values` payload.
    pub fn values(&self) -> EventStream {
        let this = self.clone();
        Box::pin(async_stream::stream! {
            let params = SubscribeParams::channels(&["values"]);
            let (id, mut rx) = this.register(params.clone());
            let _guard = SubGuard { sh: this.sh.clone(), id };
            if this.await_run_start_gate().await.is_err() {
                return;
            }
            this.reconcile(&params);
            if let Ok(state) = this.fetch_state().await {
                yield state.get("values").cloned().unwrap_or(Value::Null);
                while let Some(Some(e)) = rx.recv().await {
                    if e.get("method").and_then(Value::as_str) == Some("values")
                        && let Some(d) = e.pointer("/params/data").filter(|d| !d.is_null())
                    {
                        yield d.clone();
                    }
                }
            }
        })
    }

    /// `subscribe([channel])` decoded to `params.data` (`DataDecoder`): what RemoteGraph's
    /// `extensions["updates" | "checkpoints" | "tasks" | "custom"]` yield.
    pub fn channel_data(&self, channel: &str) -> EventStream {
        let method = channel.to_string();
        let s = self.subscribe(SubscribeParams::channels(&[channel]));
        Box::pin(s.filter_map(move |e| {
            let m = method.clone();
            async move { (e.get("method").and_then(Value::as_str) == Some(m.as_str())).then(|| e.pointer("/params/data").cloned()).flatten().filter(|d| !d.is_null()) }
        }))
    }

    /// `await thread.output`: wait for the run to end, then the thread's values (REST). With an
    /// explicit thread id and no run seen yet, an already finished thread answers at once.
    pub async fn output(&self) -> Result<Value> {
        self.output_inner(None).await
    }

    /// `await thread.output.with_timeout(seconds)`: as [`Self::output`], with the wait for the
    /// run's end (only that wait) bounded; a timeout is a [`crate::TransportKind::Timeout`]
    /// error (`asyncio.TimeoutError`).
    pub async fn output_with_timeout(&self, timeout: Duration) -> Result<Value> {
        self.output_inner(Some(timeout)).await
    }

    async fn output_inner(&self, timeout: Option<Duration>) -> Result<Value> {
        if self.sh.explicit && !self.sh.st.lock().unwrap().run_seen {
            let state = self.fetch_state().await?;
            if state.get("next").is_none_or(|n| !crate::util::truthy(n)) && state.get("tasks").is_none_or(|t| !crate::util::truthy(t)) {
                return Ok(state.get("values").cloned().unwrap_or(Value::Null));
            }
        }
        if !self.sh.st.lock().unwrap().run_seen && !self.sh.explicit {
            return Err(Error::Runtime(
                "thread.output: no run has been started and no explicit thread_id was provided. Call thread.run.start() first.".into(),
            ));
        }
        self.check_open()?;
        let mut rx = self.sh.run_done.lock().unwrap().subscribe();
        let wait = async {
            loop {
                if let Some(t) = rx.borrow().clone() {
                    return Ok(t);
                }
                if rx.changed().await.is_err() {
                    return Err(Error::Runtime("AsyncThreadStream is closed.".into()));
                }
            }
        };
        let t = match timeout {
            None => wait.await?,
            Some(d) => tokio::time::timeout(d, wait).await.map_err(|_| Error::Transport { kind: crate::errors::TransportKind::Timeout, message: "TimeoutError: the run did not end within the output timeout".into() })??,
        };
        if let Terminal::Errored(e) = t {
            return Err(e);
        }
        Ok(self.fetch_state().await?.get("values").cloned().unwrap_or(Value::Null))
    }

    /// `close()`: stop every stream of the session. Idempotent.
    pub async fn close(&self) {
        if self.sh.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        let (fanout, watcher, subs) = {
            let mut st = self.sh.st.lock().unwrap();
            (st.fanout.take(), st.watcher.take(), std::mem::take(&mut st.subs))
        };
        for s in subs {
            let _ = s.tx.send(None);
        }
        for t in [fanout, watcher].into_iter().flatten() {
            t.abort();
        }
        self.sh.fail_active(&Error::Runtime("CancelledError: the thread stream was closed".into()));
        // wake `output()` waiters: dropping the sender closes their receivers
        *self.sh.run_done.lock().unwrap() = watch::channel(None).0;
    }

    async fn fetch_state(&self) -> Result<Value> {
        let h = (!self.sh.headers.is_empty()).then(|| self.sh.headers.clone());
        self.sh.http.get(&format!("/threads/{}/state", q(&self.sh.thread_id)), &Vec::new(), h.as_ref(), None).await
    }

    fn register(&self, params: SubscribeParams) -> (u64, mpsc::UnboundedReceiver<Option<Value>>) {
        let id = self.sh.next_sub.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::unbounded_channel();
        self.sh.st.lock().unwrap().subs.push(Sub { id, params, tx });
        (id, rx)
    }


    /// `_reconcile_stream`: make the shared SSE cover `candidate`, re-opening it with the union
    /// (plus `lifecycle`) and `since=<cursor>` if needed.
    fn reconcile(&self, candidate: &SubscribeParams) {
        let mut st = self.sh.st.lock().unwrap();
        if st.shared_filter.as_ref().is_some_and(|f| filter_covers(f, candidate)) && st.fanout.as_ref().is_some_and(|t| !t.is_finished()) {
            return;
        }
        let mut filters: Vec<SubscribeParams> = st.subs.iter().map(|s| s.params.clone()).collect();
        filters.push(candidate.clone());
        filters.push(SubscribeParams::channels(&["lifecycle"]));
        let union = compute_union_filter(&filters);
        st.shared_gen += 1;
        let generation = st.shared_gen;
        let since = st.cursor;
        st.shared_filter = Some(union.clone());
        let old = st.fanout.take();
        let sh = self.sh.clone();
        st.fanout = Some(tokio::spawn(fanout(sh, union, since, generation)));
        drop(st);
        if let Some(o) = old {
            o.abort();
        }
    }

    /// `_ensure_lifecycle_watcher_running`.
    fn ensure_watcher(&self) {
        let mut st = self.sh.st.lock().unwrap();
        if st.watcher.is_some() && !st.watcher_rejected {
            return;
        }
        if st.watcher.is_some() {
            *self.sh.run_done.lock().unwrap() = watch::channel(None).0;
            st.watcher_rejected = false;
        }
        st.watcher = Some(tokio::spawn(lifecycle_watcher(self.sh.clone())));
    }
}

/// Unregisters a subscription when its stream ends or is dropped.
struct SubGuard {
    sh: Arc<Shared>,
    id: u64,
}

impl Drop for SubGuard {
    fn drop(&mut self) {
        self.sh.st.lock().unwrap().subs.retain(|s| s.id != self.id);
    }
}

/// `open_event_stream`: one filtered event stream. SSE: parts whose data is a dict are the
/// events. WebSocket: see [`crate::ws`]; the handshake carries the client's default headers,
/// the session's headers and the client's cookies for the stream URL.
fn open_event_stream(sh: &Arc<Shared>, p: &SubscribeParams, since: Option<i64>) -> Pin<Box<dyn Stream<Item = Result<Value>> + Send + 'static>> {
    let path = format!("/threads/{}/stream/events", q(&sh.thread_id));
    match sh.transport {
        Transport::Sse => {
            let mut headers = sh.headers.clone();
            crate::http::merge_headers(&mut headers, &vec![("content-type".into(), "application/json".into())]);
            let s = sh.http.stream(&path, Method::POST, Some(p.body(since)), Vec::new(), Some(headers), None);
            Box::pin(s.filter_map(|r| async move {
                match r {
                    Ok(part) => part.data.is_object().then_some(Ok(part.data)),
                    Err(e) => Some(Err(e)),
                }
            }))
        }
        Transport::WebSocket => {
            let url = match crate::ws::websocket_url(sh.http.base_url(), &path) {
                Ok(u) => u,
                Err(e) => return Box::pin(futures_util::stream::once(async move { Err(e) })),
            };
            let mut headers = sh.http.default_headers().clone();
            crate::http::merge_headers(&mut headers, &sh.headers);
            let http_url = format!("{}{}", sh.http.base_url().trim_end_matches('/'), path);
            if let Some(c) = sh.http.cookie_header(&http_url) {
                headers.push(("Cookie".into(), c));
            }
            Box::pin(crate::ws::event_stream(url, headers, p.body(since)))
        }
    }
}

fn signal_paused(sh: &Shared) {
    for s in sh.st.lock().unwrap().subs.iter() {
        let _ = s.tx.send(None);
    }
}

/// `_fanout`: the shared SSE's single consumer; routes events, ends subscriptions at the root
/// run's end, reconnects (`since=<cursor>`) after a drop.
async fn fanout(sh: Arc<Shared>, filter: SubscribeParams, since: Option<i64>, generation: u64) {
    let mut since = since;
    let mut attempts = 0u32;
    loop {
        let s = open_event_stream(&sh, &filter, since);
        futures_util::pin_mut!(s);
        let mut failed: Option<Error> = None;
        while let Some(item) = s.next().await {
            let e = match item {
                Ok(e) => e,
                Err(err) => {
                    failed = Some(err);
                    break;
                }
            };
            attempts = 0;
            if let Some(id) = e.get("event_id").and_then(Value::as_str)
                && !sh.st.lock().unwrap().seen.insert(id.to_string())
            {
                continue;
            }
            if error_frame(&e).is_some() {
                continue;
            }
            {
                let mut st = sh.st.lock().unwrap();
                if let Some(seq) = e.get("seq").and_then(Value::as_i64)
                    && st.cursor.is_none_or(|c| seq > c)
                {
                    st.cursor = Some(seq);
                }
                for sub in st.subs.iter() {
                    if matches_subscription(&e, &sub.params) {
                        let _ = sub.tx.send(Some(e.clone()));
                    }
                }
            }
            if is_root_terminal(&e) {
                signal_paused(&sh);
            }
        }
        if sh.st.lock().unwrap().shared_gen != generation || sh.closed.load(Ordering::SeqCst) {
            return;
        }
        match failed {
            Some(err) if !non_retryable(&err) && attempts < 5 => {
                tokio::time::sleep(crate::http::reconnect_delay(attempts, 0.1, 2.0)).await;
                attempts += 1;
                since = sh.st.lock().unwrap().cursor;
            }
            _ => break,
        }
    }
    signal_paused(&sh);
}

fn set_run_done(sh: &Shared, t: Terminal) {
    sh.run_done.lock().unwrap().send_if_modified(|cur| {
        if cur.is_none() {
            *cur = Some(t);
            true
        } else {
            false
        }
    });
}

/// `_run_lifecycle_watcher`: an always-on SSE of `lifecycle` + `input`.
async fn lifecycle_watcher(sh: Arc<Shared>) {
    let mut attempts = 0u32;
    let mut frame_err: Option<Error> = None;
    while !sh.closed.load(Ordering::SeqCst) {
        let opened_before_run = !sh.st.lock().unwrap().run_seen;
        let since = sh.st.lock().unwrap().lifecycle_cursor;
        let s = open_event_stream(&sh, &SubscribeParams::channels(&["lifecycle", "input"]), since);
        futures_util::pin_mut!(s);
        let mut failed: Option<Error> = None;
        while let Some(item) = s.next().await {
            match item {
                Ok(e) => {
                    if let Some(err) = error_frame(&e) {
                        frame_err = Some(err);
                    }
                    if let Some(seq) = e.get("seq").and_then(Value::as_i64) {
                        let mut st = sh.st.lock().unwrap();
                        if st.lifecycle_cursor.is_none_or(|c| seq > c) {
                            st.lifecycle_cursor = Some(seq);
                        }
                    }
                    apply_lifecycle(&sh, &e).await;
                }
                Err(err) => {
                    failed = Some(err);
                    break;
                }
            }
        }
        match failed {
            None => {
                set_run_done(&sh, Terminal::Errored(frame_err.unwrap_or_else(|| Error::Runtime("lifecycle stream ended before terminal event".into()))));
                return;
            }
            Some(err) if non_retryable(&err) => {
                if opened_before_run && sh.st.lock().unwrap().run_seen {
                    continue;
                }
                sh.st.lock().unwrap().watcher_rejected = true;
                set_run_done(&sh, Terminal::Errored(err));
                return;
            }
            Some(err) => {
                attempts += 1;
                if attempts > 5 {
                    set_run_done(&sh, Terminal::Errored(frame_err.unwrap_or_else(|| Error::Runtime(format!("Lifecycle transport failed: {err}")))));
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

/// `_apply_lifecycle_event`.
async fn apply_lifecycle(sh: &Arc<Shared>, e: &Value) {
    match e.get("method").and_then(Value::as_str) {
        Some("input.requested") => {
            let Some(id) = e.pointer("/params/data/interrupt_id").and_then(Value::as_str) else { return };
            let p = InterruptPayload { interrupt_id: id.to_string(), value: e.pointer("/params/data/value").cloned().unwrap_or(Value::Null), namespace: event_ns(e) };
            let was = {
                let _g = sh.interrupts_lock.lock().await;
                let mut st = sh.st.lock().unwrap();
                let was = st.interrupted;
                st.interrupts.push(p);
                st.interrupted = true;
                was
            };
            if !was {
                signal_paused(sh);
            }
        }
        Some("lifecycle") => {
            let phase = e.pointer("/params/data/event").and_then(Value::as_str).unwrap_or("");
            if phase == "started" || phase == "running" {
                sh.st.lock().unwrap().run_seen = true;
            } else if is_root_terminal(e) {
                {
                    let _g = sh.interrupts_lock.lock().await;
                    let mut st = sh.st.lock().unwrap();
                    st.interrupted = false;
                    st.interrupts.clear();
                }
                if phase == "failed" {
                    let msg = e.pointer("/params/data/error").filter(|v| crate::util::truthy(v)).map(|v| v.as_str().map_or_else(|| v.to_string(), String::from));
                    let err = Error::Runtime(msg.map_or_else(|| "Run errored".to_string(), |m| format!("Run errored: {m}")));
                    if sh.terminal().is_none() {
                        sh.fail_active(&err);
                    }
                    set_run_done(sh, Terminal::Errored(err));
                } else {
                    set_run_done(sh, Terminal::Completed);
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ns(x: &[&str]) -> Vec<String> {
        x.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn matching() {
        let e = json!({"method": "values", "params": {"namespace": ["sub:1", "x:2"], "data": {}}});
        assert!(matches_subscription(&e, &SubscribeParams::channels(&["values"])));
        let p = SubscribeParams { channels: vec!["values".into()], namespaces: Some(vec![ns(&["sub"])]), depth: Some(1) };
        assert!(matches_subscription(&e, &p));
        let p0 = SubscribeParams { depth: Some(0), ..p.clone() };
        assert!(!matches_subscription(&e, &p0));
        let c = json!({"method": "custom", "params": {"namespace": [], "data": {"name": "n"}}});
        assert_eq!(infer_channel(&c).as_deref(), Some("custom:n"));
        assert!(matches_subscription(&c, &SubscribeParams::channels(&["custom"])));
    }

    #[test]
    fn union_and_cover() {
        let a = SubscribeParams { channels: vec!["values".into()], namespaces: Some(vec![ns(&["a"])]), depth: Some(0) };
        let b = SubscribeParams { channels: vec!["updates".into()], namespaces: Some(vec![ns(&["b"])]), depth: Some(2) };
        let u = compute_union_filter(&[a.clone(), b.clone()]);
        assert_eq!(u.channels, vec!["updates", "values"]);
        assert_eq!(u.depth, Some(2));
        assert!(filter_covers(&u, &a) && filter_covers(&u, &b));
        let w = compute_union_filter(&[a.clone(), SubscribeParams::channels(&["lifecycle"])]);
        assert_eq!((w.namespaces, w.depth), (None, None));
        assert!(!filter_covers(&a, &SubscribeParams::channels(&["values"])));
    }
}
