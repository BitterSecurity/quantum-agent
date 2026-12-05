//! `client.threads` (`_async/threads.py`): conversation threads and their state.

use reqwest::Method;
use serde_json::{Value, json};

use crate::errors::Result;
use crate::http::{HttpClient, SseStream, merge_params, quote_path_param as q};
use crate::schema::*;
use crate::util::*;

/// `get(thread_id, include=…)`.
#[derive(Clone, Debug, Default)]
pub struct ThreadGet {
    /// Extra fields to include (sent comma-joined).
    pub include: Option<Vec<String>>,
    pub request: RequestOptions,
}

/// `create(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadCreate {
    pub metadata: Option<Value>,
    pub thread_id: Option<String>,
    pub if_exists: Option<OnConflictBehavior>,
    /// `[{"updates": [{"values": …, "command": …, "as_node": …}]}]`.
    pub supersteps: Option<Vec<Value>>,
    /// Stored as `metadata.graph_id`.
    pub graph_id: Option<String>,
    pub ttl: Option<Ttl>,
    pub request: RequestOptions,
}

/// `update(thread_id, metadata=…, …)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadUpdate {
    pub ttl: Option<Ttl>,
    /// Send `Prefer: return=minimal` (the server answers without a body).
    pub return_minimal: bool,
    pub request: RequestOptions,
}

/// `search(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadSearch {
    pub metadata: Option<Value>,
    pub values: Option<Value>,
    pub ids: Option<Vec<String>>,
    pub status: Option<ThreadStatus>,
    /// Default 10.
    pub limit: Option<i64>,
    /// Default 0.
    pub offset: Option<i64>,
    pub sort_by: Option<ThreadSortBy>,
    pub sort_order: Option<SortOrder>,
    pub select: Option<Vec<String>>,
    /// `{"alias": "values.path"}`: values to extract into `extracted`.
    pub extract: Option<indexmap::IndexMap<String, String>>,
    pub request: RequestOptions,
}

/// `count(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadCount {
    pub metadata: Option<Value>,
    pub values: Option<Value>,
    pub status: Option<ThreadStatus>,
    pub request: RequestOptions,
}

/// `prune(thread_ids, strategy=…)`.
#[derive(Clone, Debug, Default)]
pub struct ThreadPrune {
    /// Default `delete`.
    pub strategy: Option<PruneStrategy>,
    pub request: RequestOptions,
}

/// `get_state(thread_id, …)` arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadGetState {
    /// A `Checkpoint` dict (`POST …/state/checkpoint`).
    pub checkpoint: Option<Value>,
    /// `GET …/state/{checkpoint_id}`.
    pub checkpoint_id: Option<String>,
    pub subgraphs: bool,
    pub select: Option<Vec<String>>,
    pub request: RequestOptions,
}

/// `update_state(thread_id, values, …)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadUpdateState {
    pub as_node: Option<String>,
    pub checkpoint: Option<Value>,
    pub checkpoint_id: Option<String>,
    pub request: RequestOptions,
}

/// `get_history(thread_id, …)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadHistory {
    /// Default 10.
    pub limit: Option<i64>,
    /// A checkpoint id string, or a config/checkpoint dict.
    pub before: Option<Value>,
    pub metadata: Option<Value>,
    pub checkpoint: Option<Value>,
    pub select: Option<Vec<String>>,
    pub request: RequestOptions,
}

/// `join_stream(thread_id, …)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct ThreadJoinStream {
    pub last_event_id: Option<String>,
    /// Default `run_modes`.
    pub stream_mode: Option<Vec<ThreadStreamMode>>,
    pub request: RequestOptions,
}

/// Client for threads (`ThreadsClient`).
#[derive(Clone)]
pub struct ThreadsClient {
    pub http: HttpClient,
}

impl ThreadsClient {
    pub fn new(http: HttpClient) -> Self {
        ThreadsClient { http }
    }

    /// `GET /threads/{id}[?include=a,b]`.
    pub async fn get(&self, thread_id: &str, o: ThreadGet) -> Result<Thread> {
        let mut params = Vec::new();
        if let Some(inc) = o.include.filter(|i| !i.is_empty()) {
            params.push(p("include", inc.join(",")));
        }
        let params = merge_params(params, o.request.params.as_ref());
        conv(self.http.get(&format!("/threads/{}", q(thread_id)), &params, o.request.headers.as_ref(), None).await?)
    }

    /// `POST /threads`.
    pub async fn create(&self, o: ThreadCreate) -> Result<Thread> {
        let mut b = Payload::new();
        b.truthy("thread_id", &o.thread_id);
        let meta_truthy = o.metadata.as_ref().is_some_and(truthy);
        let graph_truthy = o.graph_id.as_ref().is_some_and(|g| !g.is_empty());
        if meta_truthy || graph_truthy {
            let mut m = match o.metadata.as_ref().filter(|m| truthy(m)) {
                Some(Value::Object(m)) => m.clone(),
                _ => serde_json::Map::new(),
            };
            if let Some(g) = o.graph_id.as_ref().filter(|g| !g.is_empty()) {
                m.insert("graph_id".into(), json!(g));
            }
            b.set("metadata", Value::Object(m));
        }
        b.truthy("if_exists", &o.if_exists);
        if let Some(steps) = o.supersteps.as_ref().filter(|s| !s.is_empty()) {
            let steps: Vec<Value> = steps
                .iter()
                .map(|s| {
                    let ups: Vec<Value> = s
                        .get("updates")
                        .and_then(Value::as_array)
                        .map(|us| {
                            us.iter()
                                .map(|u| {
                                    json!({
                                        "values": u.get("values").cloned().unwrap_or(Value::Null),
                                        "command": u.get("command").cloned().unwrap_or(Value::Null),
                                        "as_node": u.get("as_node").cloned().unwrap_or(Value::Null),
                                    })
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    json!({ "updates": ups })
                })
                .collect();
            b.set("supersteps", steps);
        }
        if let Some(t) = &o.ttl {
            b.set("ttl", t.to_value());
        }
        conv(self.http.post("/threads", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `PATCH /threads/{id}`: `None` when `return_minimal`.
    pub async fn update(&self, thread_id: &str, metadata: Value, o: ThreadUpdate) -> Result<Option<Thread>> {
        let mut b = Payload::new();
        b.set("metadata", metadata);
        if let Some(t) = &o.ttl {
            b.set("ttl", t.to_value());
        }
        let mut headers = o.request.headers.clone().unwrap_or_default();
        if o.return_minimal {
            crate::http::merge_headers(&mut headers, &vec![("Prefer".into(), "return=minimal".into())]);
        }
        let headers = (!headers.is_empty()).then_some(headers);
        let v = self
            .http
            .patch(&format!("/threads/{}", q(thread_id)), &b.value(), &o.request.params.unwrap_or_default(), headers.as_ref(), None)
            .await?;
        Ok(if v.is_null() { None } else { Some(conv(v)?) })
    }

    /// `DELETE /threads/{id}`.
    pub async fn delete(&self, thread_id: &str, o: RequestOptions) -> Result<()> {
        self.http.delete(&format!("/threads/{}", q(thread_id)), None, &o.params.unwrap_or_default(), o.headers.as_ref(), None).await
    }

    /// `POST /threads/search`.
    pub async fn search(&self, o: ThreadSearch) -> Result<Vec<Thread>> {
        let mut b = Payload::new();
        b.set("limit", o.limit.unwrap_or(10)).set("offset", o.offset.unwrap_or(0));
        b.truthy("metadata", &o.metadata)
            .truthy("values", &o.values)
            .truthy("ids", &o.ids)
            .truthy("status", &o.status)
            .truthy("sort_by", &o.sort_by)
            .truthy("sort_order", &o.sort_order)
            .truthy("select", &o.select)
            .truthy("extract", &o.extract);
        conv(self.http.post("/threads/search", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `POST /threads/count`.
    pub async fn count(&self, o: ThreadCount) -> Result<i64> {
        let mut b = Payload::new();
        b.truthy("metadata", &o.metadata).truthy("values", &o.values).truthy("status", &o.status);
        conv(self.http.post("/threads/count", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `POST /threads/{id}/copy` (no body); returns what the server answers.
    pub async fn copy(&self, thread_id: &str, o: RequestOptions) -> Result<Value> {
        self.http.post(&format!("/threads/{}/copy", q(thread_id)), None, &o.params.unwrap_or_default(), o.headers.as_ref(), None).await
    }

    /// `POST /threads/prune`.
    pub async fn prune<S: AsRef<str>>(&self, thread_ids: &[S], o: ThreadPrune) -> Result<Value> {
        let mut b = Payload::new();
        b.set("thread_ids", str_list(thread_ids));
        if let Some(s) = o.strategy.filter(|s| *s != PruneStrategy::Delete) {
            b.set("strategy", s);
        }
        self.http.post("/threads/prune", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await
    }

    /// The thread's state: at `checkpoint` (`POST …/state/checkpoint`), at `checkpoint_id`
    /// (`GET …/state/{id}`), or the latest (`GET …/state`).
    pub async fn get_state(&self, thread_id: &str, o: ThreadGetState) -> Result<ThreadState> {
        if let Some(cp) = o.checkpoint.as_ref().filter(|c| truthy(c)) {
            let mut b = Payload::new();
            b.set("checkpoint", cp).set("subgraphs", o.subgraphs);
            b.truthy("select", &o.select);
            let v = self
                .http
                .post(&format!("/threads/{}/state/checkpoint", q(thread_id)), Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None)
                .await?;
            return conv(v);
        }
        let mut params = vec![p("subgraphs", o.subgraphs)];
        if let Some(sel) = o.select.as_ref().filter(|s| !s.is_empty()) {
            params.push(p("select", sel));
        }
        let params = merge_params(params, o.request.params.as_ref());
        let path = match o.checkpoint_id.as_ref().filter(|c| !c.is_empty()) {
            Some(id) => format!("/threads/{}/state/{}", q(thread_id), q(id)),
            None => format!("/threads/{}/state", q(thread_id)),
        };
        conv(self.http.get(&path, &params, o.request.headers.as_ref(), None).await?)
    }

    /// `POST /threads/{id}/state`: write `values` (`Null` allowed) as a new checkpoint.
    pub async fn update_state(&self, thread_id: &str, values: Value, o: ThreadUpdateState) -> Result<ThreadUpdateStateResponse> {
        let mut b = Payload::new();
        b.set("values", values);
        b.truthy("checkpoint_id", &o.checkpoint_id).truthy("checkpoint", &o.checkpoint).truthy("as_node", &o.as_node);
        let v = self
            .http
            .post(&format!("/threads/{}/state", q(thread_id)), Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None)
            .await?;
        conv(v)
    }

    /// `POST /threads/{id}/history`.
    pub async fn get_history(&self, thread_id: &str, o: ThreadHistory) -> Result<Vec<ThreadState>> {
        let mut b = Payload::new();
        b.set("limit", o.limit.unwrap_or(10));
        b.truthy("before", &o.before).truthy("metadata", &o.metadata).truthy("checkpoint", &o.checkpoint).truthy("select", &o.select);
        let v = self
            .http
            .post(&format!("/threads/{}/history", q(thread_id)), Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None)
            .await?;
        conv(v)
    }

    /// `threads.stream(thread_id, assistant_id=…)`: a v3 thread streaming session (entered).
    /// Must be called inside a tokio runtime (it starts the lifecycle watcher for an explicit
    /// thread id).
    pub fn stream(&self, thread_id: Option<&str>, assistant_id: &str, o: crate::thread_stream::ThreadStreamOptions) -> crate::thread_stream::ThreadStream {
        crate::thread_stream::ThreadStream::open(self.http.clone(), thread_id, assistant_id, o)
    }

    /// `GET /threads/{id}/stream`: the thread's events (runs, lifecycle, state updates) as SSE.
    pub fn join_stream(&self, thread_id: &str, o: ThreadJoinStream) -> SseStream {
        let mode = match &o.stream_mode {
            None => json!("run_modes"),
            Some(ms) => Value::Array(ms.iter().map(|m| json!(m.as_str())).collect()),
        };
        let params = merge_params(vec![p("stream_mode", mode)], o.request.params.as_ref());
        let mut headers = Vec::new();
        if let Some(id) = o.last_event_id.filter(|i| !i.is_empty()) {
            headers.push(("Last-Event-ID".to_string(), id));
        }
        crate::http::merge_headers(&mut headers, &o.request.headers.unwrap_or_default());
        self.http.stream(&format!("/threads/{}/stream", q(thread_id)), Method::GET, None, params, Some(headers), None)
    }
}
