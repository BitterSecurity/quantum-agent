//! `client.runs` (`_async/runs.py`): create, stream, wait for, join and cancel runs.

use std::pin::Pin;
use std::sync::Arc;

use futures_core::Stream;
use futures_util::StreamExt;
use reqwest::Method;
use serde_json::Value;

use crate::errors::{Error, Result};
use crate::http::{HttpClient, OnResponse, SseStream, merge_params, quote_path_param as q, run_metadata_from_content_location};
use crate::schema::*;
use crate::util::*;

/// `on_run_created=`: called with the new run's ids (from `Content-Location`).
pub type OnRunCreated = Arc<dyn Fn(RunCreateMetadata) + Send + Sync>;

/// Keyword arguments of `runs.stream`, `runs.create` and `runs.wait`. Each method sends only
/// the fields upstream's method accepts, and drops unset (`None`) ones.
#[derive(Clone, Default)]
pub struct RunOptions {
    pub input: Option<Value>,
    pub command: Option<Command>,
    /// `stream`/`create`: default `values`.
    pub stream_mode: Option<StreamModes>,
    /// `stream`/`create`.
    pub stream_subgraphs: bool,
    /// `stream`/`create`: keep the run's events so a reconnect can resume with `Last-Event-ID`.
    pub stream_resumable: bool,
    pub metadata: Option<Value>,
    pub config: Option<Value>,
    pub context: Option<Value>,
    pub checkpoint: Option<Value>,
    pub checkpoint_id: Option<String>,
    /// Deprecated upstream (use `durability`).
    pub checkpoint_during: Option<bool>,
    pub interrupt_before: Option<Interrupts>,
    pub interrupt_after: Option<Interrupts>,
    /// `stream` only.
    pub feedback_keys: Option<Vec<String>>,
    /// `stream`/`wait`.
    pub on_disconnect: Option<DisconnectMode>,
    pub on_completion: Option<OnCompletionBehavior>,
    pub webhook: Option<String>,
    pub multitask_strategy: Option<MultitaskStrategy>,
    pub if_not_exists: Option<IfNotExists>,
    pub after_seconds: Option<f64>,
    pub langsmith_tracing: Option<LangSmithTracing>,
    pub durability: Option<Durability>,
    pub strict_resume: Option<bool>,
    /// `wait` only: fail with [`Error::Run`] when the output has an `__error__` (default true).
    pub raise_error: Option<bool>,
    pub on_run_created: Option<OnRunCreated>,
    pub request: RequestOptions,
}

/// `runs.list(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct RunList {
    /// Default 10.
    pub limit: Option<i64>,
    /// Default 0.
    pub offset: Option<i64>,
    pub status: Option<RunStatus>,
    pub select: Option<Vec<String>>,
    pub request: RequestOptions,
}

/// `runs.cancel(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct RunCancel {
    /// Wait for the run to stop (the response follows `Location` if cut off).
    pub wait: bool,
    /// Default `interrupt`.
    pub action: Option<CancelAction>,
    pub request: RequestOptions,
}

/// `runs.cancel_many(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct RunCancelMany {
    pub thread_id: Option<String>,
    pub run_ids: Option<Vec<String>>,
    pub status: Option<BulkCancelRunsStatus>,
    /// Default `interrupt`.
    pub action: Option<CancelAction>,
    pub request: RequestOptions,
}

/// `runs.join_stream(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct RunJoinStream {
    pub cancel_on_disconnect: bool,
    /// `None` is sent as an empty `stream_mode=` (the run's own modes).
    pub stream_mode: Option<StreamModes>,
    pub last_event_id: Option<String>,
    pub request: RequestOptions,
}

/// A stream of v2 parts.
pub type StreamV2 = Pin<Box<dyn Stream<Item = Result<StreamPartV2>> + Send>>;

fn on_created(cb: &Option<OnRunCreated>) -> Option<OnResponse> {
    cb.clone().map(|cb| {
        Arc::new(move |r: &crate::http::ResponseInfo| {
            if let Some(m) = r.headers.get("content-location").and_then(|v| v.to_str().ok()).and_then(run_metadata_from_content_location) {
                cb(m)
            }
        }) as OnResponse
    })
}

fn after(v: Option<f64>) -> Option<Value> {
    v.map(num)
}

/// Python `str()` of a JSON value inside an f-string.
fn py_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True".into() } else { "False".into() },
        Some(other) => other.to_string(),
    }
}

/// Client for runs (`RunsClient`).
#[derive(Clone)]
pub struct RunsClient {
    pub http: HttpClient,
}

impl RunsClient {
    pub fn new(http: HttpClient) -> Self {
        RunsClient { http }
    }

    fn stream_payload(assistant_id: &str, o: &RunOptions) -> Value {
        let mut b = Payload::new();
        b.set("input", &o.input)
            .set("command", o.command.as_ref().map(Command::to_value))
            .set("config", &o.config)
            .set("context", &o.context)
            .set("metadata", &o.metadata)
            .set("stream_mode", o.stream_mode.clone().unwrap_or(StreamModes::One(StreamMode::Values)))
            .set("stream_subgraphs", o.stream_subgraphs)
            .set("stream_resumable", o.stream_resumable)
            .set("assistant_id", assistant_id)
            .set("interrupt_before", &o.interrupt_before)
            .set("interrupt_after", &o.interrupt_after)
            .set("feedback_keys", &o.feedback_keys)
            .set("webhook", &o.webhook)
            .set("checkpoint", &o.checkpoint)
            .set("checkpoint_id", &o.checkpoint_id)
            .set("checkpoint_during", o.checkpoint_during)
            .set("multitask_strategy", o.multitask_strategy)
            .set("if_not_exists", o.if_not_exists)
            .set("on_disconnect", o.on_disconnect)
            .set("on_completion", o.on_completion)
            .set("after_seconds", after(o.after_seconds))
            .set("durability", o.durability)
            .set("strict_resume", o.strict_resume)
            .set("langsmith_tracer", &o.langsmith_tracing);
        b.drop_nulls().value()
    }

    /// `POST /threads/{id}/runs/stream` (or `/runs/stream` without a thread): create a run and
    /// stream its events as SSE parts (`event` is `mode` or `mode|ns…`).
    pub fn stream(&self, thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> SseStream {
        let endpoint = match thread_id {
            Some(t) => format!("/threads/{}/runs/stream", q(t)),
            None => "/runs/stream".to_string(),
        };
        let body = Self::stream_payload(assistant_id, &o);
        self.http.stream(
            &endpoint,
            Method::POST,
            Some(body),
            o.request.params.clone().unwrap_or_default(),
            o.request.headers.clone(),
            on_created(&o.on_run_created),
        )
    }

    /// `runs.stream(version="v2")`: parts as `{type, ns, data, interrupts}`; `end` is dropped.
    pub fn stream_v2(&self, thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> StreamV2 {
        let raw = self.stream(thread_id, assistant_id, o);
        Box::pin(raw.filter_map(|r| async move {
            match r {
                Ok(p) => StreamPartV2::from_sse(&p.event, p.data).map(Ok),
                Err(e) => Some(Err(e)),
            }
        }))
    }

    /// `POST /threads/{id}/runs` (or `/runs`): create a background run.
    pub async fn create(&self, thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> Result<Run> {
        let mut b = Payload::new();
        b.set("input", &o.input)
            .set("command", o.command.as_ref().map(Command::to_value))
            .set("stream_mode", o.stream_mode.clone().unwrap_or(StreamModes::One(StreamMode::Values)))
            .set("stream_subgraphs", o.stream_subgraphs)
            .set("stream_resumable", o.stream_resumable)
            .set("config", &o.config)
            .set("context", &o.context)
            .set("metadata", &o.metadata)
            .set("assistant_id", assistant_id)
            .set("interrupt_before", &o.interrupt_before)
            .set("interrupt_after", &o.interrupt_after)
            .set("webhook", &o.webhook)
            .set("checkpoint", &o.checkpoint)
            .set("checkpoint_id", &o.checkpoint_id)
            .set("checkpoint_during", o.checkpoint_during)
            .set("multitask_strategy", o.multitask_strategy)
            .set("if_not_exists", o.if_not_exists)
            .set("on_completion", o.on_completion)
            .set("after_seconds", after(o.after_seconds))
            .set("durability", o.durability)
            .set("strict_resume", o.strict_resume)
            .set("langsmith_tracer", &o.langsmith_tracing);
        let body = b.drop_nulls().value();
        let path = match thread_id.filter(|t| !t.is_empty()) {
            Some(t) => format!("/threads/{}/runs", q(t)),
            None => "/runs".to_string(),
        };
        let hook = on_created(&o.on_run_created);
        conv(self.http.post(&path, Some(&body), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), hook.as_ref()).await?)
    }

    /// `POST /runs/batch`: create several stateless runs (`None` fields of each dropped).
    pub async fn create_batch(&self, payloads: Vec<Value>, o: RequestOptions) -> Result<Vec<Run>> {
        let filtered: Vec<Value> = payloads
            .into_iter()
            .map(|p| match p {
                Value::Object(mut m) => {
                    m.retain(|_, v| !v.is_null());
                    Value::Object(m)
                }
                other => other,
            })
            .collect();
        conv(self.http.post("/runs/batch", Some(&Value::Array(filtered)), &o.params.unwrap_or_default(), o.headers.as_ref(), None).await?)
    }

    /// `POST /threads/{id}/runs/wait` (or `/runs/wait`): create a run and return its final
    /// output; follows `Location` if the response is cut off.
    pub async fn wait(&self, thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> Result<Value> {
        let mut b = Payload::new();
        b.set("input", &o.input)
            .set("command", o.command.as_ref().map(Command::to_value))
            .set("config", &o.config)
            .set("context", &o.context)
            .set("metadata", &o.metadata)
            .set("assistant_id", assistant_id)
            .set("interrupt_before", &o.interrupt_before)
            .set("interrupt_after", &o.interrupt_after)
            .set("webhook", &o.webhook)
            .set("checkpoint", &o.checkpoint)
            .set("checkpoint_id", &o.checkpoint_id)
            .set("multitask_strategy", o.multitask_strategy)
            .set("checkpoint_during", o.checkpoint_during)
            .set("if_not_exists", o.if_not_exists)
            .set("on_disconnect", o.on_disconnect)
            .set("on_completion", o.on_completion)
            .set("after_seconds", after(o.after_seconds))
            .set("durability", o.durability)
            .set("strict_resume", o.strict_resume)
            .set("langsmith_tracer", &o.langsmith_tracing);
        let body = b.drop_nulls().value();
        let endpoint = match thread_id {
            Some(t) => format!("/threads/{}/runs/wait", q(t)),
            None => "/runs/wait".to_string(),
        };
        let hook = on_created(&o.on_run_created);
        let response = self
            .http
            .request_reconnect(&endpoint, Method::POST, Some(&body), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), hook.as_ref(), 5)
            .await?;
        if o.raise_error.unwrap_or(true)
            && let Some(Value::Object(err)) = response.get("__error__")
        {
            return Err(Error::Run(format!("{}: {}", py_str(err.get("error")), py_str(err.get("message")))));
        }
        Ok(response)
    }

    /// `GET /threads/{id}/runs`.
    pub async fn list(&self, thread_id: &str, o: RunList) -> Result<Vec<Run>> {
        let mut params = vec![p("limit", o.limit.unwrap_or(10)), p("offset", o.offset.unwrap_or(0))];
        if let Some(s) = o.status {
            params.push(p("status", s));
        }
        if let Some(sel) = o.select.filter(|s| !s.is_empty()) {
            params.push(p("select", sel));
        }
        let params = merge_params(params, o.request.params.as_ref());
        conv(self.http.get(&format!("/threads/{}/runs", q(thread_id)), &params, o.request.headers.as_ref(), None).await?)
    }

    /// `GET /threads/{id}/runs/{run_id}`.
    pub async fn get(&self, thread_id: &str, run_id: &str, o: RequestOptions) -> Result<Run> {
        conv(self.http.get(&format!("/threads/{}/runs/{}", q(thread_id), q(run_id)), &o.params.unwrap_or_default(), o.headers.as_ref(), None).await?)
    }

    /// `POST /threads/{id}/runs/{run_id}/cancel?wait=0|1&action=…`.
    pub async fn cancel(&self, thread_id: &str, run_id: &str, o: RunCancel) -> Result<Value> {
        let params = merge_params(
            vec![p("wait", if o.wait { 1 } else { 0 }), p("action", o.action.unwrap_or(CancelAction::Interrupt))],
            o.request.params.as_ref(),
        );
        let path = format!("/threads/{}/runs/{}/cancel", q(thread_id), q(run_id));
        if o.wait {
            self.http.request_reconnect(&path, Method::POST, None, &params, o.request.headers.as_ref(), None, 5).await
        } else {
            self.http.post(&path, None, &params, o.request.headers.as_ref(), None).await
        }
    }

    /// `POST /runs/cancel?action=…`: cancel runs by thread, ids or status.
    pub async fn cancel_many(&self, o: RunCancelMany) -> Result<()> {
        let mut b = Payload::new();
        b.truthy("thread_id", &o.thread_id).truthy("run_ids", &o.run_ids).truthy("status", &o.status);
        let params = merge_params(vec![p("action", o.action.unwrap_or(CancelAction::Interrupt))], o.request.params.as_ref());
        self.http.post("/runs/cancel", Some(&b.value()), &params, o.request.headers.as_ref(), None).await?;
        Ok(())
    }

    /// `GET /threads/{id}/runs/{run_id}/join`: wait for the run and return its output.
    pub async fn join(&self, thread_id: &str, run_id: &str, o: RequestOptions) -> Result<Value> {
        self.http
            .request_reconnect(&format!("/threads/{}/runs/{}/join", q(thread_id), q(run_id)), Method::GET, None, &o.params.unwrap_or_default(), o.headers.as_ref(), None, 5)
            .await
    }

    /// `GET /threads/{id}/runs/{run_id}/stream`: stream an existing run's events.
    pub fn join_stream(&self, thread_id: &str, run_id: &str, o: RunJoinStream) -> SseStream {
        let params = merge_params(
            vec![p("cancel_on_disconnect", o.cancel_on_disconnect), p("stream_mode", o.stream_mode.as_ref().map(StreamModes::to_value))],
            o.request.params.as_ref(),
        );
        let mut headers = Vec::new();
        if let Some(id) = o.last_event_id.filter(|i| !i.is_empty()) {
            headers.push(("Last-Event-ID".to_string(), id));
        }
        crate::http::merge_headers(&mut headers, &o.request.headers.unwrap_or_default());
        let headers = (!headers.is_empty()).then_some(headers);
        self.http.stream(&format!("/threads/{}/runs/{}/stream", q(thread_id), q(run_id)), Method::GET, None, params, headers, None)
    }

    /// `DELETE /threads/{id}/runs/{run_id}`.
    pub async fn delete(&self, thread_id: &str, run_id: &str, o: RequestOptions) -> Result<()> {
        self.http.delete(&format!("/threads/{}/runs/{}", q(thread_id), q(run_id)), None, &o.params.unwrap_or_default(), o.headers.as_ref(), None).await
    }
}
