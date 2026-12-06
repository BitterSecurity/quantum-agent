//! AG-UI 1.0 HTTP/SSE adapter for a registered Quantum Agent graph.
//!
//! `POST /ag-ui/{assistant_id}` accepts a `RunAgentInput` and streams AG-UI events as
//! `data: {json}\n\n` frames. The graph owns its conversation state; this adapter passes
//! new request messages through the graph's `messages` channel and translates the
//! existing run log. A2A and its optional A2UI extension are separate routes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::api::runs::{api_only, remote_stream, run_output, sse_headers};
use crate::api::threads::authorized_thread;
use crate::error::{ApiError, ApiResult};
use crate::model::RunStatus;
use crate::runs::{DISCONNECT_REASON, RunHandle, RunRequest, SseEvent, cancel_run, create_run};
use crate::state::{App, ReqAuth};

pub fn routes() -> Router<App> {
    Router::new().route("/ag-ui/{assistant_id}", post(run))
}

/// The AG-UI 1.0 request envelope. The message and tool bodies remain JSON because the
/// graph accepts application-defined content, but their fields are checked at the boundary.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RunAgentInput {
    thread_id: String,
    run_id: String,
    messages: Vec<Value>,
    protocol_version: Option<String>,
    parent_run_id: Option<String>,
    state: Option<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    context: Vec<Value>,
    forwarded_props: Option<Value>,
    #[serde(default)]
    resume: Vec<Value>,
}

impl RunAgentInput {
    fn graph_input(&self, persisted_values: Option<&Value>) -> ApiResult<Map<String, Value>> {
        if self.thread_id.is_empty() || self.run_id.is_empty() {
            return Err(ApiError::bad_request(
                "AG-UI threadId and runId must be nonempty",
            ));
        }
        if self.protocol_version.as_deref().is_some_and(|v| v != "1.0") {
            return Err(ApiError::bad_request("Unsupported AG-UI protocolVersion"));
        }
        let mut input = match self.state.as_ref() {
            None => Map::new(),
            Some(Value::Object(s)) if !s.contains_key("messages") => s.clone(),
            Some(Value::Object(_)) => {
                return Err(ApiError::bad_request(
                    "AG-UI state.messages cannot replace stored conversation messages",
                ));
            }
            Some(_) => {
                return Err(ApiError::bad_request(
                    "AG-UI state must be an object for a Quantum graph",
                ));
            }
        };
        let known_ids: HashSet<&str> = persisted_values
            .and_then(|v| v.get("messages"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|m| m.get("id").and_then(Value::as_str))
            .collect();
        let mut messages = Vec::new();
        for message in &self.messages {
            let id = message
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| ApiError::bad_request("AG-UI message needs a nonempty id"))?;
            if known_ids.contains(id) {
                continue;
            }
            if persisted_values.is_some()
                && message.get("role").and_then(Value::as_str) != Some("user")
            {
                return Err(ApiError::bad_request(
                    "Only new user messages can be added to an existing AG-UI thread",
                ));
            }
            messages.push(graph_message(message)?);
        }
        if !self.resume.is_empty() && !messages.is_empty() {
            return Err(ApiError::bad_request(
                "An AG-UI resume request cannot add new messages in the same run",
            ));
        }
        if !messages.is_empty() {
            input.insert("messages".into(), Value::Array(messages));
        }
        Ok(input)
    }

    fn resume_command(&self) -> ApiResult<Option<Value>> {
        if self.resume.is_empty() {
            return Ok(None);
        }
        let mut answers = Map::new();
        for entry in &self.resume {
            let id = entry
                .get("interruptId")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ApiError::bad_request("AG-UI resume entry needs interruptId"))?;
            if entry.get("status").and_then(Value::as_str) != Some("resolved") {
                return Err(ApiError::bad_request(
                    "Only resolved AG-UI resume entries can continue a Quantum graph",
                ));
            }
            let payload = entry
                .get("payload")
                .filter(|v| !v.is_null())
                .ok_or_else(|| {
                    ApiError::bad_request("Resolved AG-UI resume entry needs payload")
                })?;
            answers.insert(id.into(), payload.clone());
        }
        Ok(Some(json!({"resume": answers})))
    }
}

fn graph_message(message: &Value) -> ApiResult<Value> {
    let m = message
        .as_object()
        .ok_or_else(|| ApiError::bad_request("AG-UI messages must be objects"))?;
    let role = m
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("AG-UI message needs role"))?;
    let role = match role {
        "user" => "human",
        "assistant" => "ai",
        "developer" | "system" => "system",
        "tool" => "tool",
        _ => {
            return Err(ApiError::bad_request(format!(
                "Unsupported AG-UI message role: {role}"
            )));
        }
    };
    let content = match m.get("content") {
        Some(value) if value.is_string() || value.is_array() => value.clone(),
        None if role == "ai" => json!(""),
        _ => {
            return Err(ApiError::bad_request(
                "AG-UI message content must be text or an array of parts",
            ));
        }
    };
    let mut out = Map::new();
    out.insert("role".into(), json!(role));
    out.insert("content".into(), content);
    if let Some(id) = m.get("id").and_then(Value::as_str) {
        out.insert("id".into(), json!(id));
    }
    if role == "tool" {
        let id = m
            .get("toolCallId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ApiError::bad_request("AG-UI tool message needs toolCallId"))?;
        out.insert("tool_call_id".into(), json!(id));
    }
    if let Some(calls) = m.get("toolCalls").and_then(Value::as_array) {
        let calls = calls
            .iter()
            .map(|call| {
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::bad_request("AG-UI tool call needs id"))?;
                let function = call
                    .get("function")
                    .ok_or_else(|| ApiError::bad_request("AG-UI tool call needs function"))?;
                let name = function
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::bad_request("AG-UI tool call needs function name"))?;
                let args = function
                    .get("arguments")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ApiError::bad_request("AG-UI tool call arguments must be a string")
                    })?;
                let args = serde_json::from_str::<Value>(args).unwrap_or_else(|_| json!(args));
                Ok(json!({"id": id, "name": name, "args": args}))
            })
            .collect::<ApiResult<Vec<_>>>()?;
        out.insert("tool_calls".into(), Value::Array(calls));
    }
    Ok(Value::Object(out))
}

struct DisconnectGuard {
    app: App,
    handle: Arc<RunHandle>,
}

/// Holds admission through the run's persisted completion, independently of the SSE client.
/// The execution worker uses a different lock, so it can finish while this one is held.
struct Admission {
    app: App,
    thread_id: String,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl Admission {
    async fn acquire(app: App, thread_id: String) -> Self {
        let guard = app.runs.agui_lock(&thread_id).lock_owned().await;
        Self {
            app,
            thread_id,
            guard: Some(guard),
        }
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        self.guard.take();
        self.app.runs.prune_agui_lock(&self.thread_id);
    }
}

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        if self.handle.is_done() {
            return;
        }
        let (app, run_id) = (self.app.clone(), self.handle.run_id.clone());
        tokio::spawn(async move {
            if let Some(run) = app
                .meta
                .run_get(&run_id)
                .await
                .ok()
                .flatten()
                .filter(|r| r.status.is_active())
            {
                cancel_run(&app, &run, "interrupt", DISCONNECT_REASON).await;
            }
        });
    }
}

async fn run(
    State(app): State<App>,
    who: ReqAuth,
    headers: HeaderMap,
    Path(assistant_id): Path<String>,
    axum::Json(request): axum::Json<RunAgentInput>,
) -> ApiResult<Response> {
    if app.cluster.is_some() {
        return Err(ApiError::new(
            StatusCode::NOT_IMPLEMENTED,
            "AG-UI requires a single API instance; shared-cluster admission is not supported yet",
        ));
    }
    let admission = Admission::acquire(app.clone(), request.thread_id.clone()).await;
    let persisted = if app.meta.thread_get(&request.thread_id).await?.is_some() {
        authorized_thread(&app, &who, &request.thread_id, "read", json!({}))
            .await?
            .values
    } else {
        None
    };
    let input = request.graph_input(persisted.as_ref())?;
    let command = request.resume_command()?;
    let mut body = Map::new();
    body.insert("assistant_id".into(), json!(assistant_id));
    body.insert("input".into(), Value::Object(input));
    body.insert("if_not_exists".into(), json!("create"));
    body.insert("multitask_strategy".into(), json!("reject"));
    body.insert(
        "stream_mode".into(),
        json!(["messages", "tools", "values", "custom"]),
    );
    if let Some(command) = command {
        body.insert("command".into(), command);
    }
    let mut context = Map::new();
    if !request.context.is_empty() {
        context.insert("context".into(), json!(request.context));
    }
    if !request.tools.is_empty() {
        context.insert("tools".into(), json!(request.tools));
    }
    if let Some(v) = request.forwarded_props {
        context.insert("forwardedProps".into(), v);
    }
    if let Some(v) = request.parent_run_id {
        context.insert("parentRunId".into(), json!(v));
    }
    if !context.is_empty() {
        body.insert("context".into(), json!({"ag_ui": context}));
    }
    let notices = api_only(&app).map(|cl| cl.subscribe());
    let mut req = RunRequest::from(body, who, app.http_cfg.configurable_headers(&headers));
    req.run_id = Some(request.run_id.clone());
    let created = create_run(&app, Some(&request.thread_id), req).await?;
    let settled = created.handle.clone();
    tokio::spawn(async move {
        settled.wait_output().await;
        drop(admission);
    });
    let events: Pin<Box<dyn Stream<Item = Arc<SseEvent>> + Send>> = match (api_only(&app), notices)
    {
        (Some(cluster), Some(rx)) => Box::pin(remote_stream(
            app.clone(),
            cluster,
            rx,
            created.run.run_id.clone(),
            None,
            Vec::new(),
            true,
            created.handle.resumable,
            false,
        )),
        _ => Box::pin(created.handle.subscribe(0)),
    };
    let initial = json!({"type": "RUN_STARTED", "threadId": request.thread_id, "runId": request.run_id, "protocolVersion": "1.0"});
    let stream = futures::stream::unfold(
        (
            events,
            VecDeque::from([initial]),
            AgUiTranslator::default(),
            app.clone(),
            created.handle.clone(),
            Some(DisconnectGuard {
                app,
                handle: created.handle,
            }),
            false,
        ),
        |(mut events, mut pending, mut translator, app, handle, guard, mut terminated)| async move {
            loop {
                if let Some(event) = pending.pop_front() {
                    return Some((
                        Ok::<Bytes, Infallible>(frame(&event)),
                        (events, pending, translator, app, handle, guard, terminated),
                    ));
                }
                if terminated {
                    return None;
                }
                if let Some(event) = events.next().await {
                    pending.extend(translator.convert(&event));
                    continue;
                }
                let output = run_output(&app, &handle).await;
                pending.extend(translator.finish());
                pending.push_back(terminal(&app, &handle, output).await);
                terminated = true;
            }
        },
    );
    let mut response = Response::new(Body::from_stream(stream));
    sse_headers(&mut response);
    response
        .headers_mut()
        .insert(header::VARY, "Accept".parse().unwrap());
    Ok(response)
}

fn frame(event: &Value) -> Bytes {
    Bytes::from(format!("data: {}\n\n", event))
}

async fn terminal(app: &App, handle: &RunHandle, output: ApiResult<Value>) -> Value {
    let result = match output {
        Ok(value) => value,
        Err(error) => {
            return json!({"type": "RUN_ERROR", "message": error.detail, "code": "run_output_error"});
        }
    };
    let status = app
        .meta
        .run_get(&handle.run_id)
        .await
        .ok()
        .flatten()
        .map(|r| r.status);
    if let Some(err) = result.get("__error__") {
        if status == Some(RunStatus::Interrupted) {
            return json!({"type": "RUN_FINISHED", "threadId": handle.thread_id, "runId": handle.run_id, "outcome": {"type": "cancelled"}});
        }
        return json!({"type": "RUN_ERROR", "message": err.get("message").and_then(Value::as_str).unwrap_or("The graph run failed"), "code": err.get("error").and_then(Value::as_str).unwrap_or("run_error")});
    }
    if matches!(status, Some(RunStatus::Error | RunStatus::Timeout)) {
        return json!({"type": "RUN_ERROR", "message": "The graph run failed", "code": "run_error"});
    }
    if let Some(interrupts) = result
        .get("__interrupt__")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
    {
        let interrupts: Vec<Value> = interrupts
            .iter()
            .filter_map(|v| {
                let id = v.get("id")?.as_str()?;
                let reason = v
                    .get("value")
                    .and_then(Value::as_str)
                    .unwrap_or("Input required");
                Some(json!({"id": id, "reason": reason, "metadata": {"value": v.get("value")}}))
            })
            .collect();
        if !interrupts.is_empty() {
            return json!({"type": "RUN_FINISHED", "threadId": handle.thread_id, "runId": handle.run_id, "outcome": {"type": "interrupt", "interrupts": interrupts}});
        }
        return json!({"type": "RUN_ERROR", "message": "The graph returned interrupts without IDs", "code": "invalid_interrupt"});
    }
    let mut finished = json!({"type": "RUN_FINISHED", "threadId": handle.thread_id, "runId": handle.run_id, "outcome": {"type": "success"}});
    if !result.is_null() {
        finished["result"] = result;
    }
    finished
}

#[derive(Default)]
struct OpenMessage {
    id: String,
    text_started: bool,
    text_by_block: HashMap<i64, String>,
}

/// One run owns one translator. The `messages` stream can contain either chat-model
/// protocol events or complete LangChain-style messages; `tools` is a separate source.
#[derive(Default)]
struct AgUiTranslator {
    message: Option<OpenMessage>,
    tool_calls: HashSet<String>,
    tool_results: HashSet<String>,
}

impl AgUiTranslator {
    fn open_text(&mut self, out: &mut Vec<Value>) -> Option<String> {
        let message = self.message.as_mut()?;
        if !message.text_started {
            out.push(
                json!({"type": "TEXT_MESSAGE_START", "messageId": message.id, "role": "assistant"}),
            );
            message.text_started = true;
        }
        Some(message.id.clone())
    }

    fn append_text(&mut self, delta: &str, out: &mut Vec<Value>) {
        if delta.is_empty() {
            return;
        }
        if let Some(id) = self.open_text(out) {
            out.push(json!({"type": "TEXT_MESSAGE_CONTENT", "messageId": id, "delta": delta}));
        }
    }

    fn close_text(&mut self, out: &mut Vec<Value>) {
        if let Some(message) = self.message.take()
            && message.text_started
        {
            out.push(json!({"type": "TEXT_MESSAGE_END", "messageId": message.id}));
        }
    }

    fn convert(&mut self, event: &SseEvent) -> Vec<Value> {
        let mut out = Vec::new();
        match event.event.split('|').next().unwrap_or("") {
            "messages" => {
                if let Some(message) = event.data.as_array().and_then(|parts| parts.first()) {
                    self.message_event(message, &mut out);
                }
            }
            "tools" => self.tool_event(&event.data, &mut out),
            "values" => out.push(json!({"type": "STATE_SNAPSHOT", "snapshot": event.data})),
            "custom" => {
                let name = event
                    .data
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("quantum.custom");
                let value = event.data.get("value").unwrap_or(&event.data);
                out.push(json!({"type": "CUSTOM", "name": name, "value": value}));
            }
            _ => {}
        }
        out
    }

    fn message_event(&mut self, message: &Value, out: &mut Vec<Value>) {
        match message.get("event").and_then(Value::as_str) {
            Some("message-start") => {
                self.close_text(out);
                let id = message
                    .get("id")
                    .or_else(|| message.get("message_id"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
                self.message = Some(OpenMessage {
                    id,
                    ..Default::default()
                });
            }
            Some("content-block-delta") => {
                let index = message.get("index").and_then(Value::as_i64).unwrap_or(0);
                let delta = message.get("delta");
                if delta.and_then(|v| v.get("type")).and_then(Value::as_str) == Some("text-delta")
                    && let Some(text) = delta.and_then(|v| v.get("text")).and_then(Value::as_str)
                {
                    if let Some(open) = self.message.as_mut() {
                        open.text_by_block.entry(index).or_default().push_str(text);
                    }
                    self.append_text(text, out);
                }
            }
            Some("content-block-finish") => {
                let index = message.get("index").and_then(Value::as_i64).unwrap_or(0);
                let content = message.get("content");
                if content.and_then(|v| v.get("type")).and_then(Value::as_str) == Some("text")
                    && let Some(full) = content.and_then(|v| v.get("text")).and_then(Value::as_str)
                {
                    let seen = self
                        .message
                        .as_ref()
                        .and_then(|m| m.text_by_block.get(&index))
                        .map(String::as_str)
                        .unwrap_or("");
                    let tail = full.strip_prefix(seen).unwrap_or("").to_string();
                    self.append_text(&tail, out);
                }
            }
            Some("message-finish") => self.close_text(out),
            Some(_) => {}
            None => {
                let kind = message
                    .get("type")
                    .and_then(Value::as_str)
                    .or_else(|| message.get("role").and_then(Value::as_str));
                match kind {
                    Some("ai" | "assistant" | "AIMessageChunk") => {
                        let id = message
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(String::from)
                            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
                        if self.message.as_ref().is_none_or(|m| m.id != id) {
                            self.close_text(out);
                            self.message = Some(OpenMessage {
                                id,
                                ..Default::default()
                            });
                        }
                        if let Some(text) = message.get("content").and_then(Value::as_str) {
                            self.append_text(text, out);
                        }
                        if kind != Some("AIMessageChunk") {
                            self.close_text(out);
                        }
                    }
                    Some("tool") => {
                        if let Some(call_id) = message.get("tool_call_id").and_then(Value::as_str) {
                            self.tool_result(
                                call_id,
                                message.get("id").and_then(Value::as_str),
                                message.get("content").unwrap_or(&Value::Null),
                                out,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn tool_event(&mut self, payload: &Value, out: &mut Vec<Value>) {
        let Some(id) = payload.get("tool_call_id").and_then(Value::as_str) else {
            return;
        };
        match payload.get("event").and_then(Value::as_str) {
            Some("tool-started") => {
                if self.tool_calls.insert(id.into()) {
                    let name = payload
                        .get("tool_name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool");
                    out.push(
                        json!({"type": "TOOL_CALL_START", "toolCallId": id, "toolCallName": name}),
                    );
                    let args = payload
                        .get("input")
                        .map(Value::to_string)
                        .unwrap_or_else(|| "{}".into());
                    out.push(json!({"type": "TOOL_CALL_ARGS", "toolCallId": id, "delta": args}));
                    out.push(json!({"type": "TOOL_CALL_END", "toolCallId": id}));
                }
            }
            Some("tool-finished") => {
                let output = payload.get("output").unwrap_or(&Value::Null);
                self.tool_result(id, None, output.get("content").unwrap_or(output), out)
            }
            Some("tool-error") => self.tool_result(
                id,
                None,
                payload.get("message").unwrap_or(&Value::Null),
                out,
            ),
            _ => {}
        }
    }

    fn tool_result(
        &mut self,
        call_id: &str,
        message_id: Option<&str>,
        content: &Value,
        out: &mut Vec<Value>,
    ) {
        if !self.tool_results.insert(call_id.into()) {
            return;
        }
        let id = message_id
            .map(String::from)
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let content = content
            .as_str()
            .map(String::from)
            .unwrap_or_else(|| content.to_string());
        out.push(json!({"type": "TOOL_CALL_RESULT", "messageId": id, "toolCallId": call_id, "content": content}));
    }

    fn finish(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        self.close_text(&mut out);
        out
    }
}
