//! `AsyncSubAgentMiddleware` (`deepagents/middleware/async_subagents.py`, 0.7.41): async
//! sub-agents running as background runs on an Agent Protocol server, driven
//! through the Quantum Agent SDK (`quantum-agent-sdk` crate). Five tools (`start_async_task`,
//! `check_async_task`, `update_async_task`, `cancel_async_task`, `list_async_tasks`), the
//! `async_tasks` state channel (merge reducer), task notifications (a human message labeled with
//! notification metadata, source `async_subagent`) and the pull hooks: before the agent (record
//! the notification that started the run, then pull), before each model call (pull) and after a
//! final answer (pull; on a new outcome, jump back to the model).
//!
//! Rust has one (async) path, so this is upstream's async path (`ainvoke`, which the Agent Server
//! uses): `abefore_agent`, `abefore_model`, `aafter_model`, `_aobserve`, `get_async`.
//!
//! Not ported: LangSmith trace headers (`_trace_headers`; no run tree in Rust, so `{}`, as
//! upstream with tracing off), blob hydration of fork snapshots (no blob offload in the port),
//! log lines.
//!
//! Run, thread and task records are kept as JSON (`Run`, `Thread` and `AsyncTask` are
//! `TypedDict`s upstream: plain dicts read leniently), so the pure functions below match
//! upstream's dict handling exactly; the offline tests check them case by case.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quantum_agent::prelude::*;
use quantum_agent::pycompat::py_repr;
use quantum_agent_sdk::runs::{RunCancel, RunList, RunOptions};
use quantum_agent_sdk::threads::{ThreadCreate, ThreadGet};
use quantum_agent_sdk::{
    ApiKey, Client, MultitaskStrategy, RequestOptions, StreamMode, StreamModes,
};
use serde_json::{Map, Value, json};

use crate::agents::messages::{
    content_blocks, iso_now, json_dumps_ascii, json_dumps_ascii_entries, msg_list, tool_message,
};
use crate::agents::{Fut, HookOut, Middleware, ModelCall, ModelResult, Next, append_to_system};
use crate::middleware::subagents::fork_messages_with;
use quantum_agent::errors::fail;
use quantum_agent_llm::tool::{ToolOutput, ToolRef, tool_fn};

/// `AsyncSubAgent`: a background sub-agent on an Agent Protocol server.
#[derive(Clone, Debug, Default)]
pub struct AsyncSubAgent {
    pub name: String,
    pub description: String,
    /// The graph name or assistant id on the server.
    pub graph_id: String,
    /// `None`: this deployment (in-process transport).
    pub url: Option<String>,
    pub headers: Vec<(String, String)>,
    pub webhook: Option<String>,
    /// `"interrupt"` (default) or `"enqueue"`.
    pub update_strategy: Option<String>,
    /// Default `true`.
    pub notify_parent: Option<bool>,
    /// `"isolated"` (default) or `"fork"`.
    pub mode: Option<String>,
}

impl AsyncSubAgent {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        graph_id: impl Into<String>,
    ) -> Self {
        AsyncSubAgent {
            name: name.into(),
            description: description.into(),
            graph_id: graph_id.into(),
            ..Default::default()
        }
    }
    /// From an `AsyncSubAgent` dict.
    pub fn from_json(v: &Value) -> Self {
        let st = |k: &str| v.get(k).and_then(Value::as_str).map(String::from);
        AsyncSubAgent {
            name: st("name").unwrap_or_default(),
            description: st("description").unwrap_or_default(),
            graph_id: st("graph_id").unwrap_or_default(),
            url: st("url"),
            headers: v
                .get("headers")
                .and_then(Value::as_object)
                .map(|h| h.iter().map(|(k, x)| (k.clone(), py_str(x))).collect())
                .unwrap_or_default(),
            webhook: st("webhook"),
            update_strategy: st("update_strategy"),
            notify_parent: v.get("notify_parent").and_then(Value::as_bool),
            mode: st("mode"),
        }
    }
    fn strategy(&self) -> &str {
        self.update_strategy.as_deref().unwrap_or("interrupt")
    }
    fn is_fork(&self) -> bool {
        self.mode.as_deref() == Some("fork")
    }
}

/// `_WAITING`.
pub const WAITING: &str = "waiting";
/// `_PARENT_KEY`.
pub const PARENT_KEY: &str = "deepagents_parent";
/// `_NOTIFICATION_SOURCE`.
pub const NOTIFICATION_SOURCE: &str = "async_subagent";
/// `_NOTIFICATION_KEY`.
pub const NOTIFICATION_KEY: &str = "deepagents_notification";
const NOTIFICATION_NOTE: &str = "An async subagent task you started has an update. This is not a message from the user: don't treat it as their answer to any question.";
/// `_MAX_RESULT_CHARS` (`NUM_CHARS_PER_TOKEN * 20_000`).
const MAX_RESULT_CHARS: usize = 4 * 20_000;
const TERMINAL: [&str; 5] = ["cancelled", "success", "error", "timeout", "interrupted"];
const UNFINISHED: [&str; 3] = ["running", "pending", WAITING];
const MEDIA: [&str; 4] = ["image", "audio", "video", "file"];
const PULL_TIMEOUT: Duration = Duration::from_secs(5);

pub const ASYNC_TASK_TOOL_DESCRIPTION: &str = "Start an async subagent on a remote server. The subagent runs in the background and returns a task ID immediately.\n\nAvailable async agent types:\n{available_agents}\n\n## Usage notes:\n1. This tool launches a background task and returns immediately with a task ID for internal coordination. Briefly describe the delegated work and whether you are continuing other work or waiting for results. Omit task IDs from user-facing replies unless explicitly requested or necessary for actionable troubleshooting. Do NOT immediately check status.\n2. You'll usually be told when a task finishes, fails or needs input, so don't check just to see if it's done; use `check_async_task` when the user asks or a notification says to.\n3. Use `update_async_task` to send new instructions to a running task.\n4. Multiple async subagents can run concurrently \u{2014} launch several and let them run in the background.\n5. The subagent runs on a remote server, so it has its own tools and capabilities.\n6. A task with status `waiting` is waiting for a human (an approval or an answer). The user answers it directly; you can't answer or approve it for them. Keep working, and tell the user it's waiting if they ask.";

/// `_ASYNC_FORK_TASK_PREAMBLE`.
pub const ASYNC_FORK_TASK_PREAMBLE: &str = "[The messages above are prior conversation inherited from the parent agent. You are the background subagent it has already invoked. Use the established context to complete the task below, not to repeat the prior delegation. You have your own tools and runtime; the parent's resources may not be available.]\n\n";

const WAITING_NOTE: &str = "The subagent is waiting for a human. The user answers it directly; you can't answer or approve it. Keep working; check again later for its result.";

const CHECK_DESCRIPTION: &str = "Check the status of an async subagent task. Returns the current status and, if complete, the result. If the status is `waiting`, it also returns what the subagent is asking the user. Statuses shown earlier in the conversation are always stale, so call this to get the current status rather than reporting a status from a previous tool result.";
const CANCEL_DESCRIPTION: &str = "Cancel a running, pending, or waiting async subagent task. Use this to stop a task that is no longer needed.";
const LIST_DESCRIPTION: &str = "List tracked async subagent tasks with their current live statuses. By default shows all tasks. Use `status_filter` to narrow by status (e.g. 'running', 'pending', 'waiting', 'success', 'error', 'cancelled'). Use `check_async_task` to get the full result of a specific completed task, or what a `waiting` task is asking the user. Statuses shown earlier in the conversation are always stale, so call this to read current statuses rather than reporting one from a previous tool result.";

// ------------------------------------------------------------------ small helpers

fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

fn text_block(text: impl Into<String>) -> Value {
    json!({"type": "text", "text": text.into()})
}

/// `datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")`.
pub fn now_z() -> String {
    format!("{}Z", &iso_now()[..19])
}

/// `html.escape(text, quote=False)`.
pub fn escape(text: &str) -> String {
    // one pass over the bytes (the three `str.replace` calls of upstream give the same text:
    // no replacement introduces a character a later one rewrites)
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for (i, &c) in b.iter().enumerate() {
        let rep = match c {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            _ => continue,
        };
        out.push_str(&text[last..i]);
        out.push_str(rep);
        last = i + 1;
    }
    out.push_str(&text[last..]);
    out
}

/// `_clip`: the text itself when it has at most `_MAX_RESULT_CHARS` code points.
pub fn clip(text: &str) -> std::borrow::Cow<'_, str> {
    // byte length bounds the code point count; ASCII text indexes by byte
    let cut = if text.len() <= MAX_RESULT_CHARS {
        None
    } else if text.is_ascii() {
        Some(MAX_RESULT_CHARS)
    } else {
        text.char_indices().nth(MAX_RESULT_CHARS).map(|(i, _)| i)
    };
    match cut {
        None => std::borrow::Cow::Borrowed(text),
        Some(i) => std::borrow::Cow::Owned(format!(
            "{}\n... [cut off; use `check_async_task` for the full details]",
            &text[..i]
        )),
    }
}

/// `str(value)` for a JSON value.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

// ------------------------------------------------------------------ content blocks

/// `_refusal_notice`.
pub fn refusal_notice(refusal: &Value) -> String {
    let mut notice = String::from("The subagent stopped because a model refused the request.");
    if let Some(c) = refusal
        .get("extras")
        .and_then(|e| e.get("category"))
        .filter(|c| quantum_agent_sdk::truthy(c))
    {
        notice += &format!(" Category: {}.", py_str(c));
    }
    if let Some(t) = refusal
        .get("refusal")
        .filter(|t| quantum_agent_sdk::truthy(t))
    {
        notice += &format!(" Explanation: \"{}\"", py_str(t));
    }
    notice
        + " Retrying the same request is unlikely to succeed; rephrase it or continue without it."
}

/// Whether `convert_to_messages` reads this value as a message.
fn readable_message(m: &Value) -> bool {
    match m {
        Value::String(_) => true,
        Value::Object(o) => {
            let ty = o
                .get("type")
                .or_else(|| o.get("role"))
                .and_then(Value::as_str);
            matches!(
                ty,
                Some(
                    "human"
                        | "user"
                        | "ai"
                        | "assistant"
                        | "system"
                        | "developer"
                        | "tool"
                        | "function"
                        | "remove"
                )
            ) && o.contains_key("content")
        }
        _ => false,
    }
}

/// `_final_content`: the sub-agent's last message as standard content blocks.
pub fn final_content(values: &Value) -> Vec<Value> {
    let msgs = values
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let Some(last) = msgs.last() else {
        return vec![text_block("(completed with no output messages)")];
    };
    if !readable_message(last) {
        let text = match last {
            Value::Object(o) => py_str(o.get("content").unwrap_or(&json!(""))),
            other => py_str(other),
        };
        return vec![text_block(text)];
    }
    let last = match last {
        Value::String(t) => json!({"type": "human", "content": t}),
        other => other.clone(),
    };
    let blocks = content_blocks(&last);
    if let Some(r) = blocks.iter().find(|b| s(b, "type") == "refusal") {
        return vec![text_block(refusal_notice(r))];
    }
    blocks
}

// ------------------------------------------------------------------ status

/// `_task_status`.
pub fn task_status(run: &Value, thread: Option<&Value>) -> String {
    py_str(&task_status_value(run, thread))
}

/// `_task_status` as upstream returns it: a finished run's status passes through as the run
/// holds it (a missing status is `None`).
pub fn task_status_value(run: &Value, thread: Option<&Value>) -> Value {
    let st = s(run, "status");
    if st == "interrupted" {
        return json!("cancelled");
    }
    let Some(thread) = thread.filter(|_| st == "success") else {
        return run.get("status").cloned().unwrap_or(Value::Null);
    };
    json!(match thread.get("status").and_then(Value::as_str) {
        Some("interrupted") => WAITING,
        Some("busy") => "running",
        Some("error") => "error",
        _ => "success",
    })
}

/// `_needs_latest_run`.
pub fn needs_latest_run(run: &Value, thread: Option<&Value>) -> bool {
    s(run, "status") == "success"
        && thread.is_some_and(|t| matches!(s(t, "status"), "busy" | "error"))
}

/// `_pending_interrupts`.
pub fn pending_interrupts(thread: Option<&Value>) -> Vec<Value> {
    let Some(t) = thread.filter(|t| quantum_agent_sdk::truthy(t)) else {
        return Vec::new();
    };
    t.get("interrupts")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|m| m.values())
        .flat_map(|items| items.as_array().cloned().unwrap_or_default())
        .collect()
}

/// `_build_check_result`.
pub fn build_check_result(
    run: &Value,
    thread_id: &str,
    thread: Option<&Value>,
) -> Map<String, Value> {
    let status = task_status(run, thread);
    let mut r = Map::new();
    r.insert("status".into(), json!(status));
    r.insert("thread_id".into(), json!(thread_id));
    match status.as_str() {
        "pending" => {
            r.insert("note".into(), json!("The latest run hasn't started yet. If it is a queued follow-up, an earlier run may still be working."));
        }
        "success" => {
            let values = thread
                .and_then(|t| t.get("values"))
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or(json!({}));
            r.insert("result".into(), Value::Array(final_content(&values)));
        }
        "error" => {
            let e = run.get("error").filter(|e| quantum_agent_sdk::truthy(e));
            r.insert(
                "error".into(),
                json!(
                    e.map(py_str)
                        .unwrap_or_else(|| "The async subagent encountered an error.".into())
                ),
            );
        }
        WAITING => {
            let items: Vec<Value> = pending_interrupts(thread)
                .iter()
                .map(|i| json!({"id": i.get("id").cloned().unwrap_or(Value::Null), "value": i.get("value").cloned().unwrap_or(Value::Null)}))
                .collect();
            r.insert("interrupts".into(), Value::Array(items));
            r.insert("note".into(), json!(WAITING_NOTE));
        }
        _ => {}
    }
    r
}

/// `_check_output`: JSON, with a text-only answer's text in `result`; media answers follow the
/// JSON as their own blocks.
pub fn check_output(result: &Map<String, Value>) -> Value {
    let Some(Value::Array(blocks)) = result.get("result") else {
        return json!(json_dumps_ascii(&Value::Object(result.clone())));
    };
    let ty = |b: &Value| s(b, "type").to_string();
    if !blocks.iter().any(|b| MEDIA.contains(&ty(b).as_str())) {
        let text: String = blocks
            .iter()
            .filter(|b| ty(b) == "text")
            .map(|b| s(b, "text").to_string())
            .collect();
        let mut r = result.clone();
        r.insert("result".into(), json!(text));
        return json!(json_dumps_ascii(&Value::Object(r)));
    }
    let mut status = result.clone();
    status.shift_remove("result");
    let mut out = vec![text_block(json_dumps_ascii(&Value::Object(status)))];
    for b in blocks {
        let t = ty(b);
        if t == "text" {
            out.push(text_block(s(b, "text")));
        } else if MEDIA.contains(&t.as_str()) {
            out.push(b.clone());
        }
    }
    Value::Array(out)
}

/// `_keep_cancelled`: `result` itself unless the task was cancelled while paused.
pub fn keep_cancelled<'a>(
    task: &Value,
    result: &'a Map<String, Value>,
) -> Cow<'a, Map<String, Value>> {
    if s(task, "status") == "cancelled"
        && result.get("status").and_then(Value::as_str) == Some(WAITING)
    {
        let mut r = Map::new();
        r.insert("status".into(), json!("cancelled"));
        r.insert("thread_id".into(), result["thread_id"].clone());
        return Cow::Owned(r);
    }
    Cow::Borrowed(result)
}

/// `{**task, "run_id", "status", "last_checked_at", "last_updated_at"}` (`_observed`, and the
/// check and list commands).
pub fn observed(task: &Value, status: &str, run_id: &str, now: &str) -> Value {
    let changed = status != s(task, "status") || run_id != s(task, "run_id");
    let mut t = task.as_object().cloned().unwrap_or_default();
    t.insert("run_id".into(), json!(run_id));
    t.insert("status".into(), json!(status));
    t.insert("last_checked_at".into(), json!(now));
    let updated = if changed {
        json!(now)
    } else {
        task.get("last_updated_at").cloned().unwrap_or(Value::Null)
    };
    t.insert("last_updated_at".into(), updated);
    Value::Object(t)
}

/// `_superseded_after_update`.
pub fn superseded_after_update(tracked: &Value) -> Vec<Value> {
    let mut earlier: Vec<Value> = if UNFINISHED.contains(&s(tracked, "status")) {
        tracked
            .get("superseded_run_ids")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    earlier.push(tracked.get("run_id").cloned().unwrap_or(Value::Null));
    earlier
}

/// `_build_update_command`'s task record.
pub fn updated_task(tracked: &Value, run: &Value, strategy: &str, now: &str) -> Value {
    let mut t = tracked.as_object().cloned().unwrap_or_default();
    t.insert(
        "run_id".into(),
        run.get("run_id").cloned().unwrap_or(Value::Null),
    );
    t.insert("status".into(), json!("running"));
    t.insert("last_updated_at".into(), json!(now));
    if strategy == "enqueue" {
        t.insert(
            "status".into(),
            run.get("status").cloned().unwrap_or(Value::Null),
        );
        t.insert(
            "superseded_run_ids".into(),
            Value::Array(superseded_after_update(tracked)),
        );
    }
    Value::Object(t)
}

/// `_update_message`.
pub fn update_message(tracked: &Value, strategy: &str) -> String {
    let st = s(tracked, "status");
    let id = s(tracked, "task_id");
    if strategy == "enqueue" && matches!(st, "running" | "pending") {
        return format!(
            "Queued follow-up to async subagent without interrupting its current run. task_id: {id}"
        );
    }
    let mut msg = format!("Updated async subagent. task_id: {id}");
    if st == WAITING {
        msg += ". It was waiting for a human; that request was dropped.";
    }
    msg
}

/// `_parallel_update_error`.
pub fn parallel_update_error(task_id: &str, msgs: &[Value], tool_call_id: &str) -> Option<String> {
    let turn = msgs
        .iter()
        .rev()
        .find(|m| quantum_agent_llm::messages::is_ai(m));
    let ids: Vec<String> = turn
        .and_then(|t| t.get("tool_calls"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|c| s(c, "name") == "update_async_task")
        .filter(|c| {
            c.get("args")
                .and_then(|a| a.get("task_id"))
                .map(|v| py_str(v).trim().to_string())
                .unwrap_or_default()
                == task_id
        })
        .map(|c| s(c, "id").to_string())
        .collect();
    if !ids.iter().skip(1).any(|i| i == tool_call_id) {
        return None;
    }
    Some(format!(
        "Not sent: an earlier `update_async_task` call in this turn already queues a follow-up for task {task_id}. Send this follow-up in a later turn, or combine the two into one message."
    ))
}

/// `_filter_tasks`: by cached status.
pub fn filter_tasks<'a>(
    tasks: &'a Map<String, Value>,
    status_filter: Option<&str>,
) -> Vec<&'a Value> {
    let f = status_filter.filter(|f| !f.is_empty() && *f != "all");
    tasks
        .values()
        .filter(|t| f.is_none_or(|f| s(t, "status") == f))
        .collect()
}

/// `_format_task_entry`.
pub fn format_task_entry(task: &Value, status: &str) -> String {
    format!(
        "- task_id: {}  agent: {}  status: {status}",
        s(task, "task_id"),
        s(task, "agent_name")
    )
}

/// `_build_list_command`: the listing and the updated records.
pub fn list_result<'a>(
    filtered: impl IntoIterator<Item = &'a Value>,
    live: &[(String, String)],
    now: &str,
) -> (String, Map<String, Value>) {
    let mut entries = Vec::new();
    let mut updated = Map::new();
    for (task, (status, run_id)) in filtered.into_iter().zip(live) {
        entries.push(format_task_entry(task, status));
        updated.insert(
            s(task, "task_id").into(),
            observed(task, status, run_id, now),
        );
    }
    (
        format!("{} tracked task(s):\n{}", entries.len(), entries.join("\n")),
        updated,
    )
}

/// `_describe_async_subagent`.
pub fn describe_async_subagent(spec: &AsyncSubAgent) -> String {
    let suffix = if spec.is_fork() {
        " (inherits your conversation at launch; uses its own system prompt and tools)"
    } else {
        ""
    };
    format!("- {}: {}{suffix}", spec.name, spec.description)
}

// ------------------------------------------------------------------ notifications

/// `_event`: a task update; `details` are `result`, `error` or `interrupts`.
pub fn event(
    task_id: &str,
    agent_name: &str,
    status: &str,
    run_id: Option<&str>,
    details: Map<String, Value>,
) -> Map<String, Value> {
    let mut e = Map::new();
    e.insert("task_id".into(), json!(task_id));
    e.insert("agent_name".into(), json!(agent_name));
    e.insert("status".into(), json!(status));
    e.extend(details);
    if let Some(r) = run_id.filter(|r| !r.is_empty()) {
        e.insert("run_id".into(), json!(r));
    }
    e
}

/// `_task_header`.
pub fn task_header(event: &Value) -> Value {
    text_block(format!(
        "<task-notification>\n<task-id>{}</task-id>\n<agent-name>{}</agent-name>\n<status>{}</status>\n",
        escape(&py_str(&event["task_id"])),
        escape(&py_str(&event["agent_name"])),
        escape(&py_str(&event["status"]))
    ))
}

/// `_header_blocks`.
pub fn header_blocks(event: &Value) -> Vec<Value> {
    vec![
        text_block(format!("{NOTIFICATION_NOTE}\n")),
        task_header(event),
    ]
}

/// `_result_blocks`.
fn result_blocks(blocks: &[Value]) -> Vec<Value> {
    let mut kept = Vec::new();
    for b in blocks {
        let t = s(b, "type");
        if t == "text" {
            kept.push(text_block(escape(&clip(s(b, "text")))));
        } else if MEDIA.contains(&t) {
            kept.push(b.clone());
        }
    }
    kept
}

/// `_notification_body`.
pub fn notification_body(update: &Map<String, Value>) -> Vec<Value> {
    let st = update.get("status").and_then(Value::as_str).unwrap_or("");
    let next_step = match st {
        "success" => {
            "Use the result to continue; report back to the user if they're waiting on it."
        }
        "error" => {
            "Use `check_async_task` for details, then decide whether to retry, try another approach, or tell the user."
        }
        "timeout" => {
            "The task ran too long and was stopped. Decide whether to retry with a smaller task, or tell the user."
        }
        "cancelled" => {
            "The task's run was cancelled before it finished, outside your tools. Decide whether to start it again, or tell the user."
        }
        "waiting" => {
            "The subagent is waiting for the user, who answers it on the subagent's own thread; you can't answer or approve it. Keep working."
        }
        _ => "",
    };
    let mut blocks = Vec::new();
    if let Some(r) = update.get("result") {
        blocks.push(text_block("<result>\n"));
        blocks.extend(result_blocks(
            r.as_array().map(Vec::as_slice).unwrap_or(&[]),
        ));
        blocks.push(text_block("\n</result>\n"));
    }
    // `json.dumps({k: update[k] for k in ("error", "interrupts") if k in update})`, written
    // from the update's own values
    let details: Vec<(&str, &Value)> = ["error", "interrupts"]
        .iter()
        .filter_map(|k| update.get(*k).map(|v| (*k, v)))
        .collect();
    if !details.is_empty() {
        blocks.push(text_block(format!(
            "<details>{}</details>\n",
            escape(&clip(&json_dumps_ascii_entries(details)))
        )));
    }
    blocks.push(text_block(format!("</task-notification>\n{next_step}")));
    blocks
}

/// `_superseded_notification_content`.
pub fn superseded_notification_content(message: &Value, event: &Value) -> Vec<Value> {
    let content = message.get("content");
    let closing = content.and_then(Value::as_array).and_then(|a| a.last());
    let mut body: Vec<Value> = match (content, closing) {
        (Some(Value::Array(a)), Some(c))
            if c.is_object()
                && py_str(c.get("text").unwrap_or(&json!("")))
                    .starts_with("</task-notification>") =>
        {
            a[..a.len() - 1]
                .iter()
                .filter(|b| b.is_object())
                .cloned()
                .collect()
        }
        _ => header_blocks(event),
    };
    body.push(text_block("</task-notification>\nThis update is from an earlier run of this task, before your latest follow-up. It is not the result of the follow-up. Use `check_async_task` to get the current status of the task."));
    body
}

/// The `TaskEvent` part of an update (`task_id`, `agent_name`, `status`, `run_id`).
fn event_of(update: &Map<String, Value>) -> Map<String, Value> {
    ["task_id", "agent_name", "status", "run_id"]
        .iter()
        .filter_map(|k| update.get(*k).map(|v| (k.to_string(), v.clone())))
        .collect()
}

/// `_notification_message`: the update as the message the parent's model sees.
pub fn notification_message(update: &Map<String, Value>) -> Value {
    let ev = Value::Object(event_of(update));
    let mut content = header_blocks(&ev);
    content.extend(notification_body(update));
    json!({
        "role": "user",
        "content": content,
        "additional_kwargs": {"lc_source": NOTIFICATION_SOURCE, "lc_data": ev.clone(), NOTIFICATION_KEY: ev},
    })
}

/// `_notification_event`: the task event a notification message carries.
pub fn notification_event(message: &Value) -> Option<Map<String, Value>> {
    let ak = message.get("additional_kwargs");
    let source = ak.and_then(|a| a.get("lc_source")).and_then(Value::as_str);
    let mut ev = None;
    if source == Some(NOTIFICATION_SOURCE) {
        ev = ak
            .and_then(|a| a.get("lc_data"))
            .filter(|d| d.is_object())
            .cloned();
    }
    if ev.is_none() {
        ev = ak.and_then(|a| a.get(NOTIFICATION_KEY)).cloned();
    }
    ev.and_then(|e| e.as_object().cloned())
}

/// `_check_event`: the notification for an outcome a check found.
pub fn check_event(
    task: &Value,
    run: &Value,
    thread: Option<&Value>,
    status: &str,
) -> Result<Option<Map<String, Value>>, Fail> {
    if !["success", "error", "timeout", "cancelled", WAITING].contains(&status) {
        return Ok(None);
    }
    let result = build_check_result(run, s(task, "thread_id"), thread);
    let mut details = Map::new();
    if let Some(i) = result.get("interrupts") {
        details.insert("interrupts".into(), i.clone());
    }
    if status == "success" {
        let r = result
            .get("result")
            .ok_or_else(|| fail("KeyError", "'result'"))?;
        details.insert("result".into(), r.clone());
    }
    if status == "error" {
        details.insert("error".into(), json!("The subagent failed."));
    }
    let run_id = run
        .get("run_id")
        .map(py_str)
        .unwrap_or_else(|| s(task, "run_id").into());
    Ok(Some(event(
        s(task, "task_id"),
        s(task, "agent_name"),
        status,
        Some(&run_id),
        details,
    )))
}

/// `_record_notification` on the state's `messages` and `async_tasks`: when a task notification
/// started this run, record the task's outcome (or reframe an earlier run's notification).
pub fn record_notification(
    messages: Option<&Value>,
    tasks: Option<&Value>,
    now: &str,
) -> Option<Map<String, Value>> {
    let msgs = msg_list(messages);
    let last = msgs.last()?;
    let ev = notification_event(last)?;
    let task_id = py_str(ev.get("task_id").unwrap_or(&Value::Null));
    let task = tasks?.get(&task_id)?;
    let run_id = ev
        .get("run_id")
        .map(py_str)
        .unwrap_or_else(|| s(task, "run_id").into());
    let superseded = task
        .get("superseded_run_ids")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|r| r.as_str() == Some(run_id.as_str())));
    let mut out = Map::new();
    if superseded {
        let mut m = last.clone();
        m["content"] = Value::Array(superseded_notification_content(last, &Value::Object(ev)));
        out.insert("messages".into(), json!([m]));
        return Some(out);
    }
    if run_id != s(task, "run_id") && !UNFINISHED.contains(&s(task, "status")) {
        return None;
    }
    let status = py_str(ev.get("status").unwrap_or(&Value::Null));
    out.insert(
        "async_tasks".into(),
        json!({ s(task, "task_id"): observed(task, &status, &run_id, now) }),
    );
    Some(out)
}

// ------------------------------------------------------------------ run config

/// What upstream reads off a run's `RunnableConfig`: `configurable` (`thread_id`,
/// `checkpoint_ns`, `deepagents_parent`) and `metadata` (`run_id`, `assistant_id`, `graph_id`,
/// and the task thread's `subagent_name` / `parent_thread_id` / `parent_assistant_id`).
#[derive(Clone, Debug, Default)]
pub struct RunConfig {
    pub thread_id: Option<String>,
    pub checkpoint_ns: String,
    /// `configurable["deepagents_parent"]`.
    pub parent: Option<Value>,
    /// `config["metadata"]`.
    pub metadata: Map<String, Value>,
    /// `configurable["assistant_id"]`.
    pub assistant_id: Option<String>,
}

impl RunConfig {
    /// From a `RunnableConfig` dict (`{"configurable": …, "metadata": …}`).
    pub fn from_config(config: &Value) -> RunConfig {
        let c = config.get("configurable").cloned().unwrap_or(json!({}));
        let st = |k: &str| c.get(k).filter(|v| !v.is_null()).map(py_str);
        RunConfig {
            thread_id: st("thread_id"),
            checkpoint_ns: st("checkpoint_ns").unwrap_or_default(),
            parent: c.get(PARENT_KEY).cloned(),
            metadata: config
                .get("metadata")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
            assistant_id: c
                .get("assistant_id")
                .filter(|a| quantum_agent_sdk::truthy(a))
                .map(py_str),
        }
    }

    /// From a running node. `NodeCtx::run_metadata()` is the task's `config["metadata"]` (the
    /// server's run metadata: `assistant_id` forced, `graph_id` and the task thread's
    /// `subagent_name` / `parent_thread_id` / `parent_assistant_id` when the run is on one, the
    /// configurable's scalars, `run_id`). LangGraph Server mirrors a run's `configurable` into its
    /// context when no context is given, so `deepagents_parent` is read there; `assistant_id`
    /// also comes from the server info.
    pub fn from_ctx(ctx: &NodeCtx) -> RunConfig {
        let info = ctx.info();
        let metadata = ctx.run_metadata().cloned().unwrap_or_default();
        RunConfig {
            thread_id: Some(info.thread_id.clone()).filter(|t| !t.is_empty()),
            checkpoint_ns: info.checkpoint_ns.clone(),
            parent: ctx.context().and_then(|c| c.get(PARENT_KEY)).cloned(),
            metadata,
            assistant_id: ctx.server_info().map(|si| si.assistant_id.clone()),
        }
    }
}

/// `_parent_reference`.
pub fn parent_reference(config: &RunConfig) -> Map<String, Value> {
    let mut r = Map::new();
    if let Some(t) = config.thread_id.as_ref().filter(|t| !t.is_empty()) {
        r.insert("thread_id".into(), json!(t));
    }
    let a = config
        .metadata
        .get("assistant_id")
        .filter(|a| quantum_agent_sdk::truthy(a))
        .map(py_str)
        .or_else(|| config.assistant_id.clone().filter(|a| !a.is_empty()));
    if let Some(a) = a {
        r.insert("assistant_id".into(), json!(a));
    }
    r
}

/// `_reference_for`.
pub fn reference_for(spec: &AsyncSubAgent, config: &RunConfig) -> Map<String, Value> {
    let mut r = parent_reference(config);
    if spec.url.is_some() || spec.notify_parent == Some(false) {
        r.shift_remove("assistant_id");
    }
    r
}

/// `_thread_metadata`.
pub fn thread_metadata(spec: &AsyncSubAgent, config: &RunConfig) -> Map<String, Value> {
    let r = reference_for(spec, config);
    let mut m = Map::new();
    m.insert("subagent_name".into(), json!(spec.name));
    if let Some(t) = r.get("thread_id") {
        m.insert("parent_thread_id".into(), t.clone());
    }
    if let Some(a) = r.get("assistant_id") {
        m.insert("parent_assistant_id".into(), a.clone());
    }
    m
}

/// `_forwarded_context`: a run context as JSON for another run, without the parent reference.
pub fn forwarded_context(context: Option<&Value>) -> Option<Value> {
    let m: Map<String, Value> = context?
        .as_object()?
        .iter()
        .filter(|(k, _)| *k != PARENT_KEY)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    (!m.is_empty()).then_some(Value::Object(m))
}

/// `_launching_agent`.
pub fn launching_agent(config: &RunConfig) -> Option<Map<String, Value>> {
    if let Some(Value::Object(r)) = &config.parent {
        return Some(r.clone());
    }
    let pt = config.metadata.get("parent_thread_id")?;
    let mut f = Map::new();
    f.insert("thread_id".into(), json!(py_str(pt)));
    if let Some(a) = config.metadata.get("parent_assistant_id") {
        f.insert("assistant_id".into(), json!(py_str(a)));
    }
    Some(f)
}

/// `_STREAM_OPTIONS`.
fn stream_options(o: &mut RunOptions) {
    o.stream_mode = Some(StreamModes::Many(vec![
        StreamMode::Values,
        StreamMode::Updates,
        StreamMode::MessagesTuple,
        StreamMode::Custom,
    ]));
    o.stream_subgraphs = true;
    o.stream_resumable = true;
}

/// `_run_options`.
pub fn run_options(
    spec: &AsyncSubAgent,
    config: &RunConfig,
    context: Option<&Value>,
) -> RunOptions {
    let mut o = RunOptions::default();
    if spec.url.is_none() {
        stream_options(&mut o);
    }
    o.webhook = spec.webhook.clone().filter(|w| !w.is_empty());
    let ctx = if spec.url.is_some() {
        None
    } else {
        forwarded_context(context)
    };
    if let Some(c) = ctx {
        o.context = Some(c);
    } else {
        let r = reference_for(spec, config);
        if !r.is_empty() {
            o.config = Some(json!({"configurable": {PARENT_KEY: r}}));
        }
    }
    o
}

// ------------------------------------------------------------------ clients

type ClientKey = (Option<String>, Vec<(String, String)>);

/// `_resolve_headers`.
pub fn resolve_headers(spec: &AsyncSubAgent) -> Vec<(String, String)> {
    let mut h = spec.headers.clone();
    if !h.iter().any(|(k, _)| k == "x-auth-scheme") {
        h.push(("x-auth-scheme".into(), "langsmith".into()));
    }
    h
}

/// `_ClientCache` (async clients): one client per (url, headers).
#[derive(Default)]
pub struct ClientCache {
    agents: HashMap<String, AsyncSubAgent>,
    clients: Mutex<HashMap<ClientKey, Client>>,
}

impl ClientCache {
    pub fn new(agents: &[AsyncSubAgent]) -> Self {
        ClientCache {
            agents: agents.iter().map(|a| (a.name.clone(), a.clone())).collect(),
            clients: Mutex::default(),
        }
    }
    /// `get_async`.
    pub fn get(&self, name: &str) -> Result<Client, String> {
        let spec = self.agents.get(name).ok_or_else(|| py_repr(&json!(name)))?;
        let headers = resolve_headers(spec);
        let mut key_h = headers.clone();
        key_h.sort();
        let key = (spec.url.clone(), key_h);
        let mut g = self.clients.lock().unwrap();
        if let Some(c) = g.get(&key) {
            return Ok(c.clone());
        }
        let c = quantum_agent_sdk::get_client(
            spec.url.as_deref(),
            ApiKey::FromEnv,
            Some(headers),
            None,
        )
        .map_err(|e| e.to_string())?;
        g.insert(key, c.clone());
        Ok(c)
    }
}

/// `_aobserve`: a task's latest run and, when that run finished, its thread.
pub async fn observe(client: &Client, task: &Value) -> Result<(Value, Option<Value>), String> {
    let tid = s(task, "thread_id");
    let latest = || async {
        client
            .runs
            .list(
                tid,
                RunList {
                    limit: Some(1),
                    ..Default::default()
                },
            )
            .await
            .map(|v| v.into_iter().next().map(|r| r.raw))
            .map_err(|e| e.to_string())
    };
    let mut run = client
        .runs
        .get(tid, s(task, "run_id"), RequestOptions::default())
        .await
        .map_err(|e| e.to_string())?
        .raw;
    if s(&run, "status") == "interrupted"
        && s(task, "status") != "cancelled"
        && let Some(r) = latest().await?
    {
        run = r;
    }
    if s(&run, "status") != "success" {
        return Ok((run, None));
    }
    let thread = client
        .threads
        .get(tid, ThreadGet::default())
        .await
        .map_err(|e| e.to_string())?
        .raw;
    if needs_latest_run(&run, Some(&thread))
        && let Some(r) = latest().await?
    {
        run = r;
    }
    Ok((run, Some(thread)))
}

// ------------------------------------------------------------------ tools

struct Shared {
    agents: Vec<AsyncSubAgent>,
    clients: ClientCache,
}

impl Shared {
    fn spec(&self, name: &str) -> Option<&AsyncSubAgent> {
        self.agents.iter().find(|a| a.name == name)
    }
}

fn command(msg: impl Into<Value>, tool_call_id: &str, tasks: Value) -> ToolOutput {
    let tm = tool_message(msg, tool_call_id, None, "success");
    ToolOutput::Command(Command {
        update: vec![
            ("messages".into(), CVal::Seq(Arc::new(vec![Arc::new(tm)]))),
            ("async_tasks".into(), CVal::json(tasks)),
        ],
        update_dict: true,
        ..Default::default()
    })
}

fn content(s: impl Into<String>) -> Result<ToolOutput, Fail> {
    Ok(ToolOutput::Content(json!(s.into())))
}

/// `_resolve_tracked_task`.
fn resolve_tracked(task_id: &str, state: &Value) -> Result<Value, String> {
    state
        .get("async_tasks")
        .and_then(|t| t.get(task_id.trim()))
        .filter(|t| quantum_agent_sdk::truthy(t))
        .cloned()
        .ok_or_else(|| {
            format!(
                "No tracked task found for task_id: {}",
                py_repr(&json!(task_id))
            )
        })
}

fn arg(a: &Map<String, Value>, k: &str) -> String {
    a.get(k).map(py_str).unwrap_or_default()
}

fn schema(title: &str, props: Value, required: &[&str]) -> Value {
    let mut m = Map::new();
    m.insert("properties".into(), props);
    if !required.is_empty() {
        m.insert("required".into(), json!(required));
    }
    m.insert("title".into(), json!(title));
    m.insert("type".into(), json!("object"));
    Value::Object(m)
}

const TASK_ID_DESC: &str =
    "The exact task_id string returned by start_async_task. Pass it verbatim.";

fn start_tool(sh: Arc<Shared>, description: String) -> ToolRef {
    let sc = schema(
        "StartAsyncTaskSchema",
        json!({
            "description": {"description": "A detailed description of the task for the async subagent to perform.", "type": "string"},
            "subagent_type": {"description": "The type of async subagent to use. Must be one of the available types listed in the tool description.", "type": "string"}
        }),
        &["description", "subagent_type"],
    );
    tool_fn("start_async_task", &description, sc, move |a, rt| {
        let sh = sh.clone();
        async move {
            let description = arg(&a, "description");
            let ty = arg(&a, "subagent_type");
            let Some(spec) = sh.spec(&ty).cloned() else {
                let allowed = sh.agents.iter().map(|k| format!("`{}`", k.name)).collect::<Vec<_>>().join(", ");
                return content(format!("Unknown async subagent type `{ty}`. Available types: {allowed}"));
            };
            let messages = start_task_messages(&spec, &rt.state, &description);
            let config = RunConfig::from_ctx(&rt.ctx);
            let launched: Result<(String, String), String> = async {
                let client = sh.clients.get(&ty)?;
                let thread = client
                    .threads
                    .create(ThreadCreate { metadata: Some(Value::Object(thread_metadata(&spec, &config))), ..Default::default() })
                    .await
                    .map_err(|e| e.to_string())?;
                let mut o = run_options(&spec, &config, rt.ctx.context());
                o.input = Some(json!({"messages": messages}));
                let run = client.runs.create(Some(&thread.thread_id), &spec.graph_id, o).await.map_err(|e| e.to_string())?;
                Ok((thread.thread_id, s(&run.raw, "run_id").to_string()))
            }
            .await;
            let (task_id, run_id) = match launched {
                Ok(v) => v,
                Err(e) => return content(format!("Failed to launch async subagent '{ty}': {e}")),
            };
            let now = now_z();
            let task = json!({
                "task_id": task_id, "agent_name": ty, "thread_id": task_id, "run_id": run_id,
                "status": "running", "created_at": now, "last_checked_at": now, "last_updated_at": now,
            });
            Ok(command(
                format!("Launched async subagent. task_id: {task_id}"),
                &rt.tool_call_id,
                json!({ task_id.clone(): task }),
            ))
        }
    })
    .into_ref()
}

/// `_astart_task_messages`: the effective conversation for forks, else only the task.
pub fn start_task_messages(spec: &AsyncSubAgent, state: &Value, description: &str) -> Vec<Value> {
    if !spec.is_fork() {
        return vec![json!({"role": "user", "content": description})];
    }
    let msgs = msg_list(state.get("messages"));
    fork_messages_with(
        &msgs,
        state.get("_summarization_event"),
        description,
        ASYNC_FORK_TASK_PREAMBLE,
        None,
    )
    .into_iter()
    .map(|mut m| {
        // `_serialize_fork_messages`: no artifacts, no parent-local eviction tags
        if let Some(o) = m.as_object_mut() {
            o.shift_remove("artifact");
            if let Some(Value::Object(ak)) = o.get_mut("additional_kwargs") {
                ak.shift_remove("lc_evicted_to");
            }
        }
        m
    })
    .collect()
}

fn task_id_schema(title: &str) -> Value {
    schema(
        title,
        json!({"task_id": {"description": TASK_ID_DESC, "type": "string"}}),
        &["task_id"],
    )
}

fn check_tool(sh: Arc<Shared>) -> ToolRef {
    tool_fn(
        "check_async_task",
        CHECK_DESCRIPTION,
        task_id_schema("CheckAsyncTaskSchema"),
        move |a, rt| {
            let sh = sh.clone();
            async move {
                let task = match resolve_tracked(&arg(&a, "task_id"), &rt.state) {
                    Ok(t) => t,
                    Err(e) => return content(e),
                };
                let observed_run = async {
                    let c = sh.clients.get(s(&task, "agent_name"))?;
                    observe(&c, &task).await
                }
                .await;
                let (run, thread) = match observed_run {
                    Ok(v) => v,
                    Err(e) => return content(format!("Failed to get run status: {e}")),
                };
                let built = build_check_result(&run, s(&task, "thread_id"), thread.as_ref());
                let result = keep_cancelled(&task, &built);
                let st = py_str(&result["status"]);
                let updated = observed(&task, &st, s(&run, "run_id"), &now_z());
                Ok(command(
                    check_output(&result),
                    &rt.tool_call_id,
                    json!({ s(&task, "task_id"): updated }),
                ))
            }
        },
    )
    .into_ref()
}

fn update_description(agents: &[AsyncSubAgent]) -> String {
    let mut d = String::from(
        "Send updated instructions to an async subagent. Interrupts the current run and starts a new one on the same thread, so the subagent sees the full conversation history plus your new message. The task_id remains the same.",
    );
    let queued: Vec<String> = agents
        .iter()
        .filter(|a| a.update_strategy.as_deref() == Some("enqueue"))
        .map(|a| format!("`{}`", a.name))
        .collect();
    if !queued.is_empty() {
        d += &format!(
            "\n\nException: for {}, follow-ups queue behind the current run without interrupting it. A pending status means the latest follow-up is queued and earlier work may still be running. If the current run stops to ask the user something, the queued follow-up still starts and that request is dropped. Send one follow-up per task per turn; combine several into one message.",
            queued.join(", ")
        );
    }
    d
}

fn update_tool(sh: Arc<Shared>) -> ToolRef {
    let sc = schema(
        "UpdateAsyncTaskSchema",
        json!({
            "task_id": {"description": TASK_ID_DESC, "type": "string"},
            "message": {"description": "Follow-up instructions or context to send to the subagent.", "type": "string"}
        }),
        &["task_id", "message"],
    );
    let desc = update_description(&sh.agents);
    tool_fn("update_async_task", &desc, sc, move |a, rt| {
        let sh = sh.clone();
        async move {
            let tracked = match resolve_tracked(&arg(&a, "task_id"), &rt.state) {
                Ok(t) => t,
                Err(e) => return content(e),
            };
            let Some(spec) = sh.spec(s(&tracked, "agent_name")).cloned() else {
                return Err(fail("KeyError", py_repr(&json!(s(&tracked, "agent_name")))));
            };
            let strategy = spec.strategy().to_string();
            if strategy == "enqueue" {
                let msgs = msg_list(rt.state.get("messages"));
                if let Some(e) =
                    parallel_update_error(s(&tracked, "task_id"), &msgs, &rt.tool_call_id)
                {
                    return content(e);
                }
            }
            let config = RunConfig::from_ctx(&rt.ctx);
            let created = async {
                let c = sh.clients.get(s(&tracked, "agent_name"))?;
                let mut o = run_options(&spec, &config, rt.ctx.context());
                o.input =
                    Some(json!({"messages": [{"role": "user", "content": arg(&a, "message")}]}));
                o.multitask_strategy = MultitaskStrategy::parse(&strategy);
                c.runs
                    .create(Some(s(&tracked, "thread_id")), &spec.graph_id, o)
                    .await
                    .map(|r| r.raw)
                    .map_err(|e| e.to_string())
            }
            .await;
            let run = match created {
                Ok(r) => r,
                Err(e) => return content(format!("Failed to update async subagent: {e}")),
            };
            let task = updated_task(&tracked, &run, &strategy, &now_z());
            Ok(command(
                update_message(&tracked, &strategy),
                &rt.tool_call_id,
                json!({ s(&tracked, "task_id"): task }),
            ))
        }
    })
    .into_ref()
}

/// `_acancel_earlier_runs`: newest first; a run that can't be read or cancelled is skipped.
async fn cancel_earlier_runs(client: &Client, task: &Value) {
    let tid = s(task, "thread_id");
    let ids: Vec<String> = task
        .get("superseded_run_ids")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(py_str)
        .collect();
    for run_id in ids.iter().rev() {
        if let Ok(run) = client
            .runs
            .get(tid, run_id, RequestOptions::default())
            .await
            && matches!(s(&run.raw, "status"), "running" | "pending")
        {
            let _ = client.runs.cancel(tid, run_id, RunCancel::default()).await;
        }
    }
}

fn cancel_tool(sh: Arc<Shared>) -> ToolRef {
    tool_fn(
        "cancel_async_task",
        CANCEL_DESCRIPTION,
        task_id_schema("CancelAsyncTaskSchema"),
        move |a, rt| {
            let sh = sh.clone();
            async move {
                let tracked = match resolve_tracked(&arg(&a, "task_id"), &rt.state) {
                    Ok(t) => t,
                    Err(e) => return content(e),
                };
                if s(&tracked, "status") != WAITING {
                    let r = async {
                        let c = sh.clients.get(s(&tracked, "agent_name"))?;
                        c.runs
                            .cancel(
                                s(&tracked, "thread_id"),
                                s(&tracked, "run_id"),
                                RunCancel::default(),
                            )
                            .await
                            .map_err(|e| e.to_string())?;
                        cancel_earlier_runs(&c, &tracked).await;
                        Ok::<_, String>(())
                    }
                    .await;
                    if let Err(e) = r {
                        return content(format!("Failed to cancel run: {e}"));
                    }
                }
                let now = now_z();
                let mut t = tracked.as_object().cloned().unwrap_or_default();
                t.insert("status".into(), json!("cancelled"));
                t.insert("last_checked_at".into(), json!(now));
                t.insert("last_updated_at".into(), json!(now));
                Ok(command(
                    format!("Cancelled async subagent task: {}", s(&tracked, "task_id")),
                    &rt.tool_call_id,
                    json!({ s(&tracked, "task_id"): t }),
                ))
            }
        },
    )
    .into_ref()
}

/// `_afetch_live_status`: current status and run id, the cached ones on error.
async fn fetch_live_status(clients: &ClientCache, task: &Value) -> (String, String) {
    let cached = (s(task, "status").to_string(), s(task, "run_id").to_string());
    if TERMINAL.contains(&s(task, "status")) {
        return cached;
    }
    let r = async {
        let c = clients.get(s(task, "agent_name"))?;
        observe(&c, task).await
    }
    .await;
    match r {
        Ok((run, thread)) => (
            task_status(&run, thread.as_ref()),
            s(&run, "run_id").to_string(),
        ),
        Err(_) => cached,
    }
}

fn list_tool(sh: Arc<Shared>) -> ToolRef {
    let sc = json!({
        "properties": {"status_filter": {
            "anyOf": [{"enum": ["running", "pending", "waiting", "success", "error", "cancelled", "all"], "type": "string"}, {"type": "null"}],
            "default": null,
            "description": "Filter tasks by status. One of: 'running', 'pending', 'waiting', 'success', 'error', 'cancelled', 'all'. Defaults to 'all'."
        }},
        "title": "ListAsyncTasksSchema",
        "type": "object"
    });
    tool_fn("list_async_tasks", LIST_DESCRIPTION, sc, move |a, rt| {
        let sh = sh.clone();
        async move {
            let none = Map::new();
            let tasks = rt
                .state
                .get("async_tasks")
                .and_then(Value::as_object)
                .unwrap_or(&none);
            let f = a.get("status_filter").and_then(Value::as_str);
            let filtered = filter_tasks(tasks, f);
            if filtered.is_empty() {
                return content("No async subagent tasks tracked.");
            }
            let live = futures_util::future::join_all(
                filtered.iter().map(|t| fetch_live_status(&sh.clients, t)),
            )
            .await;
            let (msg, updated) = list_result(filtered, &live, &now_z());
            Ok(command(msg, &rt.tool_call_id, Value::Object(updated)))
        }
    })
    .into_ref()
}

// ------------------------------------------------------------------ middleware

/// `async_tasks` (`_tasks_reducer`): updates merge into the existing dict.
pub fn tasks_channel() -> Channel {
    Channel::BinOp {
        reducer: Arc::new(|a: &CVal, b: &CVal| {
            let mut m = a.to_value().as_object().cloned().unwrap_or_default();
            if let Value::Object(u) = b.to_value() {
                m.extend(u);
            }
            Ok(CVal::json(Value::Object(m)))
        }),
        init: None,
    }
}

pub struct AsyncSubAgentMiddleware {
    shared: Arc<Shared>,
    tools: Vec<ToolRef>,
    system_prompt: Option<String>,
}

impl AsyncSubAgentMiddleware {
    /// `AsyncSubAgentMiddleware(async_subagents=…, system_prompt=…)`.
    pub fn new(agents: Vec<AsyncSubAgent>, system_prompt: Option<String>) -> Result<Self, Fail> {
        if agents.is_empty() {
            return Err(fail(
                "ValueError",
                "At least one async subagent must be specified",
            ));
        }
        let mut dupes: Vec<String> = Vec::new();
        for (i, a) in agents.iter().enumerate() {
            if agents[..i].iter().any(|b| b.name == a.name) && !dupes.contains(&a.name) {
                dupes.push(a.name.clone());
            }
        }
        if !dupes.is_empty() {
            let set = dupes
                .iter()
                .map(|d| py_repr(&json!(d)))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(fail(
                "ValueError",
                format!("Duplicate async subagent names: {{{set}}}"),
            ));
        }
        for a in &agents {
            let st = a.strategy();
            if st != "interrupt" && st != "enqueue" {
                return Err(fail(
                    "ValueError",
                    format!(
                        "AsyncSubAgent '{}' has invalid update_strategy '{st}'; expected 'interrupt' or 'enqueue'",
                        a.name
                    ),
                ));
            }
            let mode = a.mode.as_deref().unwrap_or("isolated");
            if mode != "isolated" && mode != "fork" {
                return Err(fail(
                    "ValueError",
                    format!(
                        "AsyncSubAgent '{}' has invalid mode '{mode}'; expected 'isolated' or 'fork'",
                        a.name
                    ),
                ));
            }
        }
        let desc = agents
            .iter()
            .map(describe_async_subagent)
            .collect::<Vec<_>>()
            .join("\n");
        let shared = Arc::new(Shared {
            clients: ClientCache::new(&agents),
            agents,
        });
        let tools = vec![
            start_tool(
                shared.clone(),
                ASYNC_TASK_TOOL_DESCRIPTION.replace("{available_agents}", &desc),
            ),
            check_tool(shared.clone()),
            update_tool(shared.clone()),
            cancel_tool(shared.clone()),
            list_tool(shared.clone()),
        ];
        // `if system_prompt:` adds the agent list; an empty prompt stays as given
        let system_prompt = system_prompt.map(|p| {
            if p.is_empty() {
                p
            } else {
                format!("{p}\n\nAvailable async subagent types:\n\n{desc}")
            }
        });
        Ok(AsyncSubAgentMiddleware {
            shared,
            tools,
            system_prompt,
        })
    }

    /// `self.system_prompt`.
    pub fn system_prompt(&self) -> Option<&str> {
        self.system_prompt.as_deref()
    }

    async fn observe_task(&self, task: &Value) -> Option<(Value, Option<Value>)> {
        let c = self.shared.clients.get(s(task, "agent_name")).ok()?;
        tokio::time::timeout(PULL_TIMEOUT, observe(&c, task))
            .await
            .ok()?
            .ok()
    }

    /// `_apull`: check unfinished tasks; their updated records and a notification per new outcome.
    pub async fn pull(&self, tasks: &Map<String, Value>) -> Result<Map<String, Value>, Fail> {
        let unfinished: Vec<&Value> = tasks
            .values()
            .filter(|t| UNFINISHED.contains(&s(t, "status")))
            .collect();
        let found =
            futures_util::future::join_all(unfinished.iter().map(|t| self.observe_task(t))).await;
        let now = now_z();
        let mut records = Map::new();
        let mut msgs = Vec::new();
        for (task, f) in unfinished.iter().zip(found) {
            let Some((run, thread)) = f else { continue };
            let status = task_status(&run, thread.as_ref());
            if status == s(task, "status") && s(&run, "run_id") == s(task, "run_id") {
                continue;
            }
            records.insert(
                s(task, "task_id").into(),
                observed(task, &status, s(&run, "run_id"), &now),
            );
            if status != s(task, "status")
                && let Some(ev) = check_event(task, &run, thread.as_ref(), &status)?
            {
                msgs.push(notification_message(&ev));
            }
        }
        let mut u = Map::new();
        if !records.is_empty() {
            u.insert("async_tasks".into(), Value::Object(records));
        }
        if !msgs.is_empty() {
            u.insert("messages".into(), Value::Array(msgs));
        }
        Ok(u)
    }
}

fn tasks_of(state: &Map<String, Value>) -> Map<String, Value> {
    state
        .get("async_tasks")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

fn to_update(m: Map<String, Value>) -> HookOut {
    (!m.is_empty()).then(|| m.into_iter().collect())
}

impl Middleware for AsyncSubAgentMiddleware {
    fn name(&self) -> String {
        "AsyncSubAgentMiddleware".into()
    }
    fn tools(&self) -> Vec<ToolRef> {
        self.tools.clone()
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![("async_tasks".into(), tasks_channel().into())]
    }
    fn has_before_agent(&self) -> bool {
        true
    }
    fn before_agent<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            let recorded =
                record_notification(state.get("messages"), state.get("async_tasks"), &now_z())
                    .unwrap_or_default();
            let mut tasks = tasks_of(state);
            if let Some(Value::Object(r)) = recorded.get("async_tasks") {
                tasks.extend(r.clone());
            }
            let updates = self.pull(&tasks).await?;
            // `{**recorded, **updates, "async_tasks": {…}}`, recorded messages first
            let mut out = recorded.clone();
            for (k, v) in &updates {
                out.insert(k.clone(), v.clone());
            }
            if let Some(Value::Array(rm)) = recorded.get("messages") {
                let mut all = rm.clone();
                all.extend(
                    updates
                        .get("messages")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default(),
                );
                out.insert("messages".into(), Value::Array(all));
            }
            let mut merged = recorded
                .get("async_tasks")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            merged.extend(
                updates
                    .get("async_tasks")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
            );
            out.insert("async_tasks".into(), Value::Object(merged));
            Ok(Some(out.into_iter().collect()))
        })
    }
    fn has_before_model(&self) -> bool {
        true
    }
    fn before_model<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move { Ok(to_update(self.pull(&tasks_of(state)).await?)) })
    }
    fn has_after_model(&self) -> bool {
        true
    }
    fn after_model<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            let msgs = msg_list(state.get("messages"));
            match msgs.last() {
                None => return Ok(None),
                Some(m) if m.get("tool_calls").is_some_and(quantum_agent_sdk::truthy) => {
                    return Ok(None);
                }
                _ => {}
            }
            let mut u = self.pull(&tasks_of(state)).await?;
            if !u.contains_key("messages") {
                return Ok(to_update(u));
            }
            u.insert("jump_to".into(), json!("model"));
            Ok(to_update(u))
        })
    }
    fn can_jump_to(&self, hook: &str) -> Vec<&'static str> {
        if hook == "after_model" {
            vec!["model"]
        } else {
            Vec::new()
        }
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        mut req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        if let Some(p) = &self.system_prompt {
            req.system = Some(append_to_system(req.system.as_ref(), p));
        }
        next.run(req)
    }
}

// ------------------------------------------------------------------ parent notifier

/// `_failure_text`.
pub fn failure_text(e: &Fail) -> String {
    format!("The subagent failed ({}).", e.kind())
}

/// `_is_top_level_graph`.
pub fn is_top_level_graph(checkpoint_ns: &str) -> bool {
    !checkpoint_ns.contains('|')
}

/// `_task_event`: how this run's task ended.
pub fn task_event(
    config: &RunConfig,
    agent_name: &str,
    status: &str,
    details: Map<String, Value>,
) -> Map<String, Value> {
    let run_id = config
        .metadata
        .get("run_id")
        .filter(|r| quantum_agent_sdk::truthy(r))
        .map(py_str);
    event(
        config.thread_id.as_deref().unwrap_or(""),
        agent_name,
        status,
        run_id.as_deref(),
        details,
    )
}

/// `_awake_parent`: start a notification run on the parent's thread only while it's idle (or
/// its last run failed). Never fails.
pub async fn awake_parent(
    parent_thread_id: &str,
    assistant_id: &str,
    event: &Map<String, Value>,
    context: Option<Value>,
) {
    let Ok(client) = quantum_agent_sdk::get_client(None, ApiKey::FromEnv, None, None) else {
        return;
    };
    let Ok(t) = client
        .threads
        .get(parent_thread_id, ThreadGet::default())
        .await
    else {
        return;
    };
    if !matches!(s(&t.raw, "status"), "idle" | "error") {
        return;
    }
    let mut o = RunOptions {
        input: Some(json!({"messages": [notification_message(event)]})),
        multitask_strategy: Some(MultitaskStrategy::Reject),
        context,
        ..Default::default()
    };
    stream_options(&mut o);
    let _ = client
        .runs
        .create(Some(parent_thread_id), assistant_id, o)
        .await;
}

/// `_notify_parent`.
pub async fn notify_parent(
    config: &RunConfig,
    event: &Map<String, Value>,
    context: Option<&Value>,
) {
    let parent = launching_agent(config).unwrap_or_default();
    if let (Some(t), Some(a)) = (parent.get("thread_id"), parent.get("assistant_id")) {
        awake_parent(&py_str(t), &py_str(a), event, forwarded_context(context)).await;
    }
}

/// `_ParentNotifierMiddleware`: wakes the agent that started this run with `start_async_task`,
/// when the run ends (its final answer) or a model call fails it.
#[derive(Default)]
pub struct ParentNotifierMiddleware {
    reported: Mutex<Reported>,
}

/// Run ids already reported, oldest first (upstream's `_reported` dict, bounded at 1000).
#[derive(Default)]
struct Reported {
    order: std::collections::VecDeque<String>,
    set: std::collections::HashSet<String>,
}

impl ParentNotifierMiddleware {
    async fn report(&self, ctx: &NodeCtx, status: &str, details: Map<String, Value>) {
        let config = RunConfig::from_ctx(ctx);
        if launching_agent(&config).is_none() || !is_top_level_graph(&config.checkpoint_ns) {
            return;
        }
        let Some(run_key) = config
            .metadata
            .get("run_id")
            .filter(|r| quantum_agent_sdk::truthy(r))
            .map(py_str)
        else {
            return;
        };
        {
            let mut g = self.reported.lock().unwrap();
            if g.set.contains(&run_key) {
                return;
            }
            g.set.insert(run_key.clone());
            g.order.push_back(run_key);
            if g.order.len() > 1000
                && let Some(old) = g.order.pop_front()
            {
                g.set.remove(&old);
            }
        }
        let name = ["subagent_name", "graph_id"]
            .iter()
            .find_map(|k| {
                config
                    .metadata
                    .get(*k)
                    .filter(|v| quantum_agent_sdk::truthy(v))
                    .map(py_str)
            })
            .unwrap_or_else(|| "subagent".into());
        let ev = task_event(&config, &name, status, details);
        notify_parent(&config, &ev, ctx.context()).await;
    }
}

impl Middleware for ParentNotifierMiddleware {
    fn name(&self) -> String {
        "_ParentNotifierMiddleware".into()
    }
    fn has_after_agent(&self) -> bool {
        true
    }
    fn after_agent<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            let mut d = Map::new();
            d.insert(
                "result".into(),
                Value::Array(final_content(&Value::Object(state.clone()))),
            );
            self.report(ctx, "success", d).await;
            Ok(None)
        })
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        Box::pin(async move {
            let ctx = req.ctx.clone();
            match next.run(req).await {
                Err(e) if !matches!(e, Fail::Interrupt(_)) => {
                    let mut d = Map::new();
                    d.insert("error".into(), json!(failure_text(&e)));
                    self.report(&ctx, "error", d).await;
                    Err(e)
                }
                r => r,
            }
        })
    }
}
