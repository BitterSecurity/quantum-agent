//! deepagents' `SummarizationMiddleware` (`deepagents/middleware/summarization.py`, on
//! langchain's `SummarizationMiddleware` helpers): in `wrap_model_call`, apply the last
//! `_summarization_event` to the messages, count tokens (`count_tokens_approximately` with
//! usage-metadata scaling, tools included), and when a trigger is met: offload the older
//! messages to `/conversation_history/<session>.md` in the backend, summarize them with the
//! model, call the model on `[summary, *kept]`, and record the new event. State messages stay
//! intact. Also: tool-argument truncation in older messages, fraction thresholds from the
//! model profile (`max_input_tokens`), the input budget (profile limit less 5% and the output
//! reserve) with one smaller retry on a provider context-overflow error (tail tool results
//! offloaded or clipped), and [`SummarizationToolMiddleware`]'s `compact_conversation` tool.
//!
//! The summarizing side: inline `data:` media in the evicted messages is uploaded to
//! `<artifacts_root>/conversation_history/media/<sha256[:16]>.<ext>` and replaced by path
//! references before both the history file and the summary see them (`_offload_inline_media`);
//! the evicted messages are trimmed to `trim_tokens_to_summarize` (`trim_messages`, last
//! strategy); the summary comes from the model (or `summary_model`) with `with_retry` (3
//! attempts, `default_retry_on`, exponential jitter), or from a custom `summarizer` function.

use std::borrow::Cow;
use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent_llm::{messages, *};
use serde_json::{Map, Value, json};

use crate::agents::messages::{
    CountTool, buffer_string_xml, count_tokens_approximately, msg_list, msg_text, pydantic_params,
    with_notification,
};
use crate::agents::{Fut, Middleware, ModelCall, ModelResult, Next, StateUpdate};
use crate::backends::{BackendCx, BackendRef};
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::fail;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::tool::{ToolOutput, ToolRef, tool_fn};

pub const DEFAULT_SUMMARY_PROMPT: &str = "<role>\nContext Extraction Assistant\n</role>\n\n<primary_objective>\nYour sole objective in this task is to extract the highest quality/most relevant context from the conversation history below.\n</primary_objective>\n\n<objective_information>\nYou're nearing the total number of input tokens you can accept, so you must extract the highest quality/most relevant pieces of information from your conversation history.\nThis context will then overwrite the conversation history presented below. Because of this, ensure the context you extract is only the most important information to continue working toward your overall goal.\n</objective_information>\n\n<instructions>\nThe conversation history below will be replaced with the context you extract in this step.\nYou want to ensure that you don't repeat any actions you've already completed, so the context you extract from the conversation history should be focused on the most important information to your overall goal.\n\nYou should structure your summary using the following sections. Each section acts as a checklist - you must populate it with relevant information or explicitly state \"None\" if there is nothing to report for that section:\n\n## SESSION INTENT\n\nWhat is the user's primary goal or request? What overall task are you trying to accomplish? This should be concise but complete enough to understand the purpose of the entire session.\n\n## SUMMARY\n\nExtract and record all of the most important context from the conversation history. Include important choices, conclusions, or strategies determined during this conversation. Include the reasoning behind key decisions. Document any rejected options and why they were not pursued.\n\n## ARTIFACTS\n\nWhat artifacts, files, or resources were created, modified, or accessed during this conversation? For file modifications, list specific file paths and briefly describe the changes made to each. This section prevents silent loss of artifact information.\n\n## NEXT STEPS\n\nWhat specific tasks remain to be completed to achieve the session intent? What should you do next?\n\n</instructions>\n\nThe user will message you with the full message history from which you'll extract context to create a replacement. Carefully read through it all and think deeply about what information is most important to your overall goal and should be saved:\n\nWith all of this in mind, please carefully read over the entire conversation history, and extract the most important and relevant context to replace it so that you can free up space in the conversation history.\nRespond ONLY with the extracted context. Do not include any additional information, or text before or after the extracted context.\n\n<messages>\nMessages to summarize:\n{messages}\n</messages>";

const MEDIA_REFERENCE_SUMMARY_PROMPT: &str = "<media_reference_information>\nConversation history may include XML media reference tags, for example:\n<image url=\"/conversation_history/media/{{hash}}.png\" />\nThese tags mean the original message included media that was preserved at the referenced backend path.\nTreat the tag and path as part of the conversation context. Do not infer visual details that are not available from surrounding text.\nWhen the media could be important for future context, preserve the media reference in your summary.\nThe model consuming the summary can call `read_file` on the referenced path if it needs to inspect the media.\n</media_reference_information>";

/// `DEEPAGENTS_DEFAULT_SUMMARY_PROMPT`.
pub fn default_summary_prompt() -> String {
    DEFAULT_SUMMARY_PROMPT.replacen(
        "\n<messages>\n",
        &format!("\n{MEDIA_REFERENCE_SUMMARY_PROMPT}\n\n<messages>\n"),
        1,
    )
}

pub const EVENT_KEY: &str = "_summarization_event";
pub const SESSION_KEY: &str = "_summarization_session_id";

/// `ContextSize`.
#[derive(Clone, Copy, Debug)]
pub enum Size {
    Tokens(i64),
    Messages(i64),
    /// A fraction of the model's `max_input_tokens`.
    Fraction(f64),
}

/// `_DEFAULT_MESSAGES_TO_KEEP`.
const DEFAULT_MESSAGES_TO_KEEP: usize = 20;

#[derive(Clone)]
pub struct SummarizationMiddleware {
    /// Where evicted history is offloaded.
    pub backend: BackendRef,
    /// Trigger clauses (OR); each clause's thresholds are AND-ed.
    pub trigger: Vec<Vec<Size>>,
    pub keep: Size,
    pub summary_prompt: String,
    /// The tool schema used to count `write_todos` (pydantic `$defs` form).
    pub count_overrides: Vec<(String, Value)>,
    /// `truncate_args_settings` (`None`: off).
    pub truncate_args: Option<TruncateArgs>,
    /// The summarized model's `profile["max_input_tokens"]` (fraction thresholds).
    pub max_input_tokens: Option<i64>,
    /// The summarized model's `ls_provider` (`openai`, `anthropic`, ...): the vendor behind it,
    /// not the wire. A reply counts for the trigger when it carries the same `model_provider`.
    pub provider: Option<String>,
    /// A different model writes the summaries (`summarizer=<chat model>`); `None`: the agent's model.
    pub summary_model: Option<std::sync::Arc<dyn ChatModel>>,
    /// `summarizer=<function>`: writes the summary text from the messages to summarize
    /// (`summary_prompt` unused). Takes precedence over the model.
    pub summarizer: Option<SummarizerFn>,
    /// `trim_tokens_to_summarize` (`None`: no trimming, `create_summarization_middleware`'s
    /// default; the class's own default is 4000).
    pub trim_tokens_to_summarize: Option<i64>,
    /// Optional observer. Install a request-local observer on a request-local
    /// middleware clone when the callback captures mutable state.
    pub observer: Option<SummarizationObserver>,
}

/// A custom summarizer (`summarizer=` a function or `Runnable`): the messages to summarize in,
/// the summary out (a string; anything else is a `TypeError`).
pub type SummarizerFn =
    std::sync::Arc<dyn Fn(Vec<Value>) -> BoxFut<Result<Value, Fail>> + Send + Sync>;

/// Milestones in one summarization wrapper call. The main-generation event is emitted
/// before the first call to the next model middleware, including the no-compaction path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SummarizationStage {
    CheckStarted,
    MainGenerationStarted,
    SummarizerFailed,
}

/// Observes one wrapper call. Callers can capture request-local state in the closure.
pub type SummarizationObserver = Arc<dyn Fn(SummarizationStage, &ModelCall) + Send + Sync>;

struct SummaryTrace {
    observer: Option<SummarizationObserver>,
    main_started: bool,
}

impl SummaryTrace {
    fn emit(&self, stage: SummarizationStage, request: &ModelCall) {
        if let Some(observer) = &self.observer {
            observer(stage, request);
        }
    }

    fn before_main(&mut self, request: &ModelCall) {
        if !self.main_started {
            self.main_started = true;
            self.emit(SummarizationStage::MainGenerationStarted, request);
        }
    }
}

/// `_OFFLOAD_FAILED_PLACEHOLDER`.
const OFFLOAD_FAILED_PLACEHOLDER: &str = "<image error=\"failed_to_offload\" />";
/// `_DEFAULT_TRIM_TOKEN_LIMIT`.
pub const DEFAULT_TRIM_TOKEN_LIMIT: i64 = 4000;

/// `TruncateArgsSettings`: clip large `write_file`/`edit_file` arguments in older messages.
#[derive(Clone, Debug)]
pub struct TruncateArgs {
    pub trigger: Size,
    pub keep: Size,
    pub max_length: usize,
    pub truncation_text: String,
}

impl SummarizationMiddleware {
    /// `create_summarization_middleware(model, backend)` for a model without a profile.
    pub fn defaults(backend: BackendRef) -> Self {
        Self::for_model(backend, &crate::agents::ModelInfo::default())
    }

    /// `create_summarization_middleware(model, backend)`: `compute_summarization_defaults` from
    /// the model profile (fractions with `max_input_tokens`, else fixed counts).
    pub fn for_model(backend: BackendRef, model: &crate::agents::ModelInfo) -> Self {
        let limit = model.max_input_tokens();
        let (trigger, keep, ta) = if limit.is_some() {
            (
                Size::Fraction(0.85),
                Size::Fraction(0.10),
                (Size::Fraction(0.85), Size::Fraction(0.10)),
            )
        } else {
            (
                Size::Tokens(170000),
                Size::Messages(6),
                (Size::Messages(20), Size::Messages(20)),
            )
        };
        SummarizationMiddleware {
            backend,
            trigger: vec![vec![trigger]],
            keep,
            summary_prompt: default_summary_prompt(),
            count_overrides: default_overrides(),
            truncate_args: Some(TruncateArgs {
                trigger: ta.0,
                keep: ta.1,
                max_length: 2000,
                truncation_text: "...(argument truncated)".into(),
            }),
            max_input_tokens: limit,
            provider: model.provider.clone(),
            summary_model: None,
            summarizer: None,
            trim_tokens_to_summarize: None,
            observer: None,
        }
    }

    /// `SummarizationMiddleware(model, backend=…, trigger=…, keep=…, trim_tokens_to_summarize=None)`.
    pub fn new(backend: BackendRef, trigger: Size, keep: Size) -> Self {
        SummarizationMiddleware {
            backend,
            trigger: vec![vec![trigger]],
            keep,
            summary_prompt: default_summary_prompt(),
            count_overrides: default_overrides(),
            truncate_args: None,
            max_input_tokens: None,
            provider: None,
            summary_model: None,
            summarizer: None,
            trim_tokens_to_summarize: None,
            observer: None,
        }
    }

    /// A threshold from a fraction of `max_input_tokens` (at least 1), `None` without a profile.
    fn fraction_threshold(&self, f: f64) -> Option<i64> {
        self.max_input_tokens
            .map(|m| ((m as f64 * f) as i64).max(1))
    }

    /// `_truncate_args`: older `write_file`/`edit_file` arguments clipped once the trigger is met.
    fn truncate_args(&self, msgs: &[Value], total: i64) -> Option<Vec<Value>> {
        let t = self.truncate_args.as_ref()?;
        let fire = match t.trigger {
            Size::Messages(n) => msgs.len() as i64 >= n,
            Size::Tokens(n) => total >= n,
            Size::Fraction(f) => self.fraction_threshold(f).is_some_and(|th| total >= th),
        };
        if !fire {
            return None;
        }
        let cutoff = match t.keep {
            Size::Messages(k) => {
                let k = k as usize;
                if msgs.len() <= k {
                    msgs.len()
                } else {
                    msgs.len() - k
                }
            }
            Size::Fraction(_) if self.max_input_tokens.is_none() => {
                if msgs.len() <= DEFAULT_MESSAGES_TO_KEEP {
                    msgs.len()
                } else {
                    msgs.len() - DEFAULT_MESSAGES_TO_KEEP
                }
            }
            Size::Tokens(_) | Size::Fraction(_) => {
                let target = match t.keep {
                    Size::Fraction(f) => (self.max_input_tokens.unwrap_or(0) as f64 * f) as i64,
                    Size::Tokens(n) => n,
                    Size::Messages(_) => 0,
                }
                .max(1);
                let mut kept = 0i64;
                let mut c = 0usize;
                let mut found = false;
                for i in (0..msgs.len()).rev() {
                    let n = count_tokens_approximately(std::slice::from_ref(&msgs[i]), None, false);
                    if kept + n > target {
                        c = i + 1;
                        found = true;
                        break;
                    }
                    kept += n;
                }
                if found { c } else { 0 }
            }
        };
        if cutoff >= msgs.len() {
            return None;
        }
        let mut modified = false;
        let out = msgs
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if i >= cutoff || !messages::is_ai(m) {
                    return m.clone();
                }
                let Some(Value::Array(calls)) = m.get("tool_calls") else {
                    return m.clone();
                };
                let mut changed = false;
                let new_calls: Vec<Value> = calls
                    .iter()
                    .map(|c| {
                        let name = c.get("name").and_then(Value::as_str).unwrap_or("");
                        if !matches!(name, "write_file" | "edit_file") {
                            return c.clone();
                        }
                        let Some(args) = c.get("args").and_then(Value::as_object) else {
                            return c.clone();
                        };
                        let mut na = Map::new();
                        let mut any = false;
                        for (k, v) in args {
                            match v.as_str() {
                                Some(sv) if crate::agents::messages::plen(sv) > t.max_length => {
                                    na.insert(
                                        k.clone(),
                                        json!(format!(
                                            "{}{}",
                                            sv.chars().take(20).collect::<String>(),
                                            t.truncation_text
                                        )),
                                    );
                                    any = true;
                                }
                                _ => {
                                    na.insert(k.clone(), v.clone());
                                }
                            }
                        }
                        if !any {
                            return c.clone();
                        }
                        changed = true;
                        let mut nc = c.clone();
                        nc["args"] = Value::Object(na);
                        nc
                    })
                    .collect();
                if !changed {
                    return m.clone();
                }
                modified = true;
                let mut nm = m.clone();
                nm["tool_calls"] = Value::Array(new_calls);
                nm
            })
            .collect();
        modified.then_some(out)
    }

    fn history_prefix(&self) -> String {
        format!(
            "{}/conversation_history",
            self.backend.artifacts_root().trim_end_matches('/')
        )
    }

    fn count_tools(&self, tools: &[ToolRef]) -> Vec<CountTool> {
        tools
            .iter()
            .map(|t| {
                let spec = t.spec();
                let params = self
                    .count_overrides
                    .iter()
                    .find(|(n, _)| *n == spec.name)
                    .map(|(_, p)| p.clone())
                    .unwrap_or_else(|| pydantic_params(&spec.parameters));
                CountTool {
                    name: spec.name,
                    description: spec.description,
                    parameters: params,
                }
            })
            .collect()
    }

    /// `_should_summarize` (`tokens`/`fraction` clauses also fire on the reported usage of the
    /// last AI message).
    fn should_summarize(&self, msgs: &[Value], total: i64) -> bool {
        self.trigger.iter().any(|clause| {
            clause.iter().all(|s| match s {
                Size::Messages(n) => msgs.len() as i64 >= *n,
                Size::Tokens(n) => {
                    total >= *n || reported_tokens(msgs, self.provider.as_deref()) >= *n as f64
                }
                Size::Fraction(f) => self.fraction_threshold(*f).is_some_and(|th| {
                    total >= th || reported_tokens(msgs, self.provider.as_deref()) >= th as f64
                }),
            })
        })
    }

    /// `_determine_cutoff_index`.
    fn cutoff(&self, msgs: &[Value]) -> usize {
        let keep_msgs = |k: usize| {
            if msgs.len() <= k {
                0
            } else {
                safe_cutoff_point(msgs, msgs.len() - k)
            }
        };
        let t = match self.keep {
            Size::Messages(k) => return keep_msgs(k as usize),
            Size::Fraction(f) => match self.max_input_tokens {
                Some(m) => (m as f64 * f) as i64,
                None => return keep_msgs(DEFAULT_MESSAGES_TO_KEEP),
            },
            Size::Tokens(t) => t,
        };
        if msgs.is_empty() {
            return 0;
        }
        let t = t.max(1);
        {
            {
                // `_find_token_based_cutoff`
                if count_tokens_approximately(msgs, None, true) <= t {
                    return 0;
                }
                let (mut left, mut right) = (0usize, msgs.len());
                let mut cand = msgs.len();
                let iters = usize::BITS - msgs.len().leading_zeros() + 1;
                for _ in 0..iters {
                    if left >= right {
                        break;
                    }
                    let mid = (left + right) / 2;
                    if count_tokens_approximately(&msgs[mid..], None, false) <= t {
                        cand = mid;
                        right = mid;
                    } else {
                        left = mid + 1;
                    }
                }
                if cand == msgs.len() {
                    cand = left;
                }
                if cand >= msgs.len() {
                    if msgs.len() == 1 {
                        return 0;
                    }
                    cand = msgs.len() - 1;
                }
                safe_cutoff_point(msgs, cand)
            }
        }
    }
}

fn default_overrides() -> Vec<(String, Value)> {
    vec![(
        "write_todos".into(),
        crate::agents::todo::write_todos_count_params(),
    )]
}

/// The last AI message's reported `total_tokens`, when its `model_provider` is the summarized
/// model's own `ls_provider` (`provider`; `openai` when the model does not say).
fn reported_tokens(msgs: &[Value], provider: Option<&str>) -> f64 {
    let Some(ai) = msgs.iter().rev().find(|m| messages::is_ai(m)) else {
        return -1.0;
    };
    let total = ai
        .pointer("/usage_metadata/total_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(-1);
    let replied_by = ai
        .pointer("/response_metadata/model_provider")
        .and_then(Value::as_str);
    if total > 0 && replied_by == Some(provider.unwrap_or("openai")) {
        total as f64
    } else {
        -1.0
    }
}

/// `_find_safe_cutoff_point`.
fn safe_cutoff_point(msgs: &[Value], cutoff: usize) -> usize {
    if cutoff >= msgs.len() || !messages::is_tool(&msgs[cutoff]) {
        return cutoff;
    }
    let mut ids = std::collections::HashSet::new();
    let mut idx = cutoff;
    while idx < msgs.len() && messages::is_tool(&msgs[idx]) {
        if let Some(i) = msgs[idx]
            .get("tool_call_id")
            .and_then(Value::as_str)
            .filter(|i| !i.is_empty())
        {
            ids.insert(i.to_string());
        }
        idx += 1;
    }
    for i in (0..cutoff).rev() {
        let calls = messages::tool_calls(&msgs[i]);
        if messages::is_ai(&msgs[i])
            && !calls.is_empty()
            && calls
                .iter()
                .any(|c| c.id.as_ref().is_some_and(|x| ids.contains(x)))
        {
            return i;
        }
    }
    idx
}

/// `_resolve_cutoff_index`.
fn resolve_cutoff(msgs: &[Value], event: &Value) -> usize {
    if let Some(id) = event
        .get("cutoff_message_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        && let Some(i) = msgs.iter().position(|m| messages::msg_id(m) == Some(id))
    {
        return i;
    }
    event
        .get("cutoff_index")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize
}

/// `_bound_reasoning_types`: the reasoning blocks bound to the history before them (Claude only;
/// untagged messages: the native block types).
fn bound_reasoning_types(m: &Value) -> Vec<&'static str> {
    const NATIVE: [&str; 3] = ["thinking", "redacted_thinking", "reasoning_content"];
    let provider = m
        .pointer("/response_metadata/model_provider")
        .and_then(Value::as_str);
    let Some(p) = provider else {
        return NATIVE.to_vec();
    };
    let model = m
        .pointer("/response_metadata/model_name")
        .map(|v| match v {
            Value::String(s) => s.to_lowercase(),
            other => other.to_string().to_lowercase(),
        })
        .unwrap_or_default();
    if p == "anthropic"
        || (["bedrock", "bedrock_converse"].contains(&p)
            && (model.contains("claude") || model.contains("anthropic")))
    {
        let mut v = NATIVE.to_vec();
        v.push("reasoning");
        return v;
    }
    Vec::new()
}

/// `_drop_bound_reasoning`.
fn drop_bound_reasoning(m: &Value) -> Value {
    if !messages::is_ai(m) {
        return m.clone();
    }
    let bound = bound_reasoning_types(m);
    let mut out = m.clone();
    let mut changed = false;
    if let Some(Value::Array(blocks)) = m.get("content") {
        let kept: Vec<Value> = blocks
            .iter()
            .filter(|b| {
                !b.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| bound.contains(&t))
            })
            .cloned()
            .collect();
        if kept.len() != blocks.len() {
            changed = true;
            out["content"] = Value::Array(kept);
        }
    }
    // Claude through Chat Completions keeps its signed thinking beside the content
    if bound.contains(&"thinking")
        && let Some(ak) = out
            .get_mut("additional_kwargs")
            .and_then(Value::as_object_mut)
    {
        for key in ["thinking_blocks", "reasoning_content"] {
            changed |= ak.shift_remove(key).is_some();
        }
    }
    if changed { out } else { m.clone() }
}

/// `_apply_event_to_messages`.
pub(crate) fn apply_event<'a>(msgs: &'a [Value], event: Option<&Value>) -> Cow<'a, [Value]> {
    let Some(ev) = event.filter(|e| !e.is_null()) else {
        return Cow::Borrowed(msgs);
    };
    let (Some(summary), Some(stored)) = (ev.get("summary_message"), ev.get("cutoff_index")) else {
        return Cow::Borrowed(msgs);
    };
    let c = resolve_cutoff(msgs, ev);
    if c > msgs.len() {
        return Cow::Owned(vec![summary.clone()]);
    }
    let kept_from = match ev.get("created_at_index").and_then(Value::as_i64) {
        None => c as i64,
        Some(k) => match stored.as_i64() {
            Some(sc) => k + c as i64 - sc,
            None => k,
        },
    };
    let mut out = vec![summary.clone()];
    for (i, m) in msgs.iter().enumerate().skip(c) {
        out.push(if (i as i64) < kept_from {
            drop_bound_reasoning(m)
        } else {
            m.clone()
        });
    }
    Cow::Owned(out)
}

fn is_summary_message(m: &Value) -> bool {
    messages::msg_type(m) == "human"
        && m.pointer("/additional_kwargs/lc_source")
            .and_then(Value::as_str)
            == Some("summarization")
}

/// `_is_context_overflow`: a provider error saying the input does not fit.
pub fn is_context_overflow(e: &Fail) -> bool {
    let Fail::Py(kind, msg) = e else {
        return false;
    };
    if kind.ends_with("ContextOverflowError") {
        return true;
    }
    let status = msg
        .strip_prefix("Error code: ")
        .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|d| d.parse::<u16>().ok());
    if !matches!(status, Some(400 | 413 | 422)) {
        return false;
    }
    let t = msg.to_lowercase();
    [
        "context_length_exceeded",
        "contextwindowexceedederror",
        "maximum context length",
        "exceeds the context window",
        "exceeds the available context size",
        "context window exceeded",
        "context limit exceeded",
        "input tokens exceed the configured limit",
        "prompt is too long",
    ]
    .iter()
    .any(|m| t.contains(m))
}

fn context_overflow(msg: &str) -> Fail {
    fail("ContextOverflowError", msg)
}

/// `_raise_recovery_exhausted`.
fn recovery_exhausted() -> Fail {
    context_overflow(
        "Model input still does not fit after recovery; reduce input, tools, or configured output tokens.",
    )
}

/// `_cutoff_message_id`.
fn cutoff_message_id(msgs: &[Value], i: usize) -> Value {
    msgs.get(i)
        .and_then(|m| m.get("id"))
        .cloned()
        .unwrap_or(Value::Null)
}

impl SummarizationMiddleware {
    /// `_count_tokens(messages, system_message, tools)`.
    fn count(&self, msgs: &[Value], system: Option<&Value>, tools: &[ToolRef]) -> i64 {
        let mut counted = Vec::with_capacity(msgs.len() + 1);
        if let Some(s) = system {
            counted.push(s.clone());
        }
        counted.extend(msgs.iter().cloned());
        count_tokens_approximately(&counted, Some(&self.count_tools(tools)), true)
    }

    /// `_input_budget`: the profile's `max_input_tokens` less 5% and the output reserve.
    fn input_budget(req: &ModelCall) -> Option<i64> {
        let limit = req.model_info.max_input_tokens()?;
        let mut output = 0i64;
        for k in ["max_tokens", "max_completion_tokens", "max_output_tokens"] {
            let v = match req.model_settings.get(k) {
                Some(v) => v.as_i64(),
                None => req.model_info.max_output_tokens,
            };
            if let Some(v) = v {
                output = output.max(v);
            }
        }
        Some(((limit as f64 * 0.95) as i64 - output).max(0))
    }

    fn over_budget(&self, req: &ModelCall, total: Option<i64>) -> bool {
        let Some(b) = Self::input_budget(req) else {
            return false;
        };
        let count =
            total.unwrap_or_else(|| self.count(&req.messages, req.system.as_ref(), &req.tools));
        count > b
    }

    /// `_check_reduction`.
    fn check_reduction(
        &self,
        original: &ModelCall,
        reduced: &ModelCall,
        error: bool,
    ) -> Result<(), Fail> {
        let count = self.count(&reduced.messages, reduced.system.as_ref(), &reduced.tools);
        if error
            && count
                >= self.count(
                    &original.messages,
                    original.system.as_ref(),
                    &original.tools,
                )
        {
            return Err(recovery_exhausted());
        }
        if let Some(b) = Self::input_budget(reduced)
            && count > b
        {
            return Err(context_overflow(
                "Context remains above the input budget after compaction; reduce input, tools, or configured output tokens.",
            ));
        }
        Ok(())
    }

    fn large_results_prefix(&self) -> String {
        format!(
            "{}/large_tool_results",
            self.backend.artifacts_root().trim_end_matches('/')
        )
    }

    /// `_clip_overflow_tail`: offload (or, for `read_file`, slice) a large trailing tool batch.
    async fn clip_overflow_tail(
        &self,
        msgs: &[Value],
        cx: &mut BackendCx,
    ) -> (Vec<Value>, Vec<Value>) {
        if msgs.last().is_none_or(|m| !messages::is_tool(m)) {
            return (msgs.to_vec(), Vec::new());
        }
        let mut start = msgs.len();
        while start > 0 && messages::is_tool(&msgs[start - 1]) {
            start -= 1;
        }
        let tail = &msgs[start..];
        // `keep=("tokens", 1)`: the threshold is 1 token
        if count_tokens_approximately(tail, None, true) < 1 {
            return (msgs.to_vec(), Vec::new());
        }
        let mut index: Vec<(String, Value)> = Vec::new();
        for m in msgs.iter().filter(|m| messages::is_ai(m)) {
            for c in m
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(id) = c
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|i| !i.is_empty())
                {
                    match index.iter_mut().find(|(i, _)| i == id) {
                        Some(slot) => slot.1 = c.clone(),
                        None => index.push((id.to_string(), c.clone())),
                    }
                }
            }
        }
        let prefix = self.large_results_prefix();
        let mut new_tail = Vec::new();
        let mut any = false;
        for m in tail {
            let tcid = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
            let read_path = index
                .iter()
                .find(|(i, _)| !tcid.is_empty() && i == tcid)
                .map(|(_, c)| c)
                .filter(|c| c.get("name").and_then(Value::as_str) == Some("read_file"))
                .and_then(|c| c.pointer("/args/file_path"))
                .and_then(Value::as_str)
                .filter(|p| !p.is_empty());
            let text = crate::middleware::filesystem::message_text(m);
            let clipped = match read_path {
                Some(p) => {
                    let mut n = m.clone();
                    n["content"] = json!(format!(
                        "{}\n\n[Output was truncated due to context window size limits. The full content is at {p}. Use read_file with offset and limit parameters to retrieve specific portions. For example, to read the first 100 lines, call read_file with file_path='{p}', offset=0, limit=100.]",
                        text.chars().take(4_000).collect::<String>()
                    ));
                    Some(n)
                }
                None => {
                    crate::middleware::filesystem::offload_tool_message(
                        m,
                        &text,
                        &self.backend,
                        cx,
                        &prefix,
                    )
                    .await
                }
            };
            match clipped {
                Some(mut r) => {
                    if r.get("id").is_none_or(Value::is_null) {
                        r["id"] = json!(uuid::Uuid::new_v4().to_string());
                    }
                    new_tail.push(r);
                    any = true;
                }
                None => new_tail.push(m.clone()),
            }
        }
        if !any {
            return (msgs.to_vec(), Vec::new());
        }
        let mut out = msgs[..start].to_vec();
        out.extend(new_tail.iter().cloned());
        (out, new_tail)
    }

    /// `_call_with_budget`: check the complete request, allowing one strictly smaller tail
    /// recovery. Returns the response, the tail replacements and the backend `files` writes.
    async fn call_with_budget<'a>(
        &'a self,
        mut req: ModelCall,
        next: Next<'a>,
        mut error: bool,
        rejected: Option<ModelCall>,
        trace: &mut SummaryTrace,
    ) -> Result<(ModelResult, Vec<Value>, Map<String, Value>), Fail> {
        let mut original = rejected.unwrap_or_else(|| req.clone());
        let mut files = Map::new();
        loop {
            let mut replacements = Vec::new();
            if error || self.over_budget(&req, None) {
                let mut cx = BackendCx::new(
                    &Value::Object((*req.state).clone()),
                    req.ctx.store(),
                    req.ctx.context().cloned(),
                );
                let (msgs, reps) = self.clip_overflow_tail(&req.messages, &mut cx).await;
                files.extend(cx.pending);
                replacements = reps;
                req.messages = Arc::new(msgs);
                self.check_reduction(&original, &req, error)?;
            }
            trace.before_main(&req);
            match next.run(req.clone()).await {
                Ok(r) => return Ok((r, replacements, files)),
                Err(e) if is_context_overflow(&e) => {
                    if error || !replacements.is_empty() {
                        return Err(recovery_exhausted());
                    }
                    error = true;
                    original = req.clone();
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// `_trim_messages_for_summary`.
    pub fn trim_for_summary(&self, msgs: &[Value]) -> Vec<Value> {
        match self.trim_tokens_to_summarize {
            None => msgs.to_vec(),
            Some(n) => crate::agents::trim::trim_messages_last(
                msgs,
                n,
                &|m| count_tokens_approximately(m, None, true),
                true,
                true,
                Some("human"),
            ),
        }
    }

    /// `_create_summary`: the summary text of the trimmed messages, from the custom summarizer or
    /// the (retried) summary model, retried once with the middle of the history cut out if the
    /// summary prompt overflows.
    pub async fn create_summary(
        &self,
        model: &std::sync::Arc<dyn ChatModel>,
        to_sum: &[Value],
    ) -> Result<String, Fail> {
        if to_sum.is_empty() {
            return Ok("No previous conversation history.".into());
        }
        let trimmed = self.trim_for_summary(to_sum);
        if trimmed.is_empty() {
            return Ok("Previous conversation was too long to summarize.".into());
        }
        if let Some(f) = &self.summarizer {
            return check_summary(f(trimmed).await?);
        }
        let to_sum = &trimmed[..];
        let model = self.summary_model.as_ref().unwrap_or(model);
        let formatted = buffer_string_xml(to_sum);
        let render = |m: &str| -> String {
            // `summary_prompt.format(messages=…)`: `{{`/`}}` unescape in the template only
            let unesc = |s: &str| s.replace("{{", "{").replace("}}", "}");
            self.summary_prompt
                .split("{messages}")
                .map(unesc)
                .collect::<Vec<_>>()
                .join(m)
                .trim_end()
                .to_string()
        };
        let call = |p: String| {
            let model = model.clone();
            async move {
                let req = ModelRequest::new(vec![messages::human(&p, None)], Vec::new());
                let out = invoke_with_retry(&model, req).await?;
                Ok::<_, Fail>(msg_text(&out).trim().to_string())
            }
        };
        match call(render(&formatted)).await {
            Ok(s) => Ok(s),
            Err(e)
                if e.kind() == "ContextOverflowError"
                    || e.kind().ends_with("ContextOverflowError") =>
            {
                // `_overflow_retry_prompt`
                let tokens =
                    count_tokens_approximately(&[messages::human(&formatted, None)], None, false);
                let mut budget = tokens / 2;
                if let Some(m) = self.max_input_tokens {
                    budget = budget.min(m * 2 / 5);
                }
                let n = formatted.chars().count() as i64;
                let keep = n * budget / tokens.max(1);
                if keep <= 0 {
                    return Err(e);
                }
                let head = (keep / 4) as usize;
                let tail = (keep - keep / 4) as usize;
                let chars: Vec<char> = formatted.chars().collect();
                let h: String = chars[..head.min(chars.len())].iter().collect();
                let t: String = chars[chars.len().saturating_sub(tail)..].iter().collect();
                call(render(&format!(
                    "{h}\n\n[... middle of conversation omitted ...]\n\n{t}"
                )))
                .await
            }
            Err(e) => Err(e),
        }
    }

    /// `_media_prefix`.
    fn media_prefix(&self) -> String {
        format!("{}/media", self.history_prefix())
    }

    /// `_offload_inline_media`: upload each distinct inline `data:` media once and rewrite the
    /// blocks to path references (or the failed-offload placeholder); the messages and the
    /// number of failed blocks.
    pub async fn offload_inline_media(
        &self,
        cx: &mut BackendCx,
        msgs: &[Value],
    ) -> (Vec<Value>, usize) {
        let mut path_map: std::collections::HashMap<String, String> = Default::default();
        let mut failed: std::collections::HashSet<String> = Default::default();
        let mut saw = false;
        for m in msgs {
            for block in crate::agents::messages::content_blocks(m) {
                let Some(url) = media::extract_data_url(&block) else {
                    continue;
                };
                saw = true;
                let Some((raw, ext, _mime)) = media::decode_data_url(&url) else {
                    continue;
                };
                let key = media::sha256_key(&raw);
                if path_map.contains_key(&key) || failed.contains(&key) {
                    continue;
                }
                let path = format!("{}/{key}.{ext}", self.media_prefix());
                let files = vec![(path.clone(), raw)];
                let ok = match self.backend.upload_files(cx, &files) {
                    Some(f) => f.await.first().is_some_and(|r| r.error.is_none()),
                    None => false,
                };
                if ok {
                    path_map.insert(key, path);
                } else {
                    failed.insert(key);
                }
            }
        }
        if !saw {
            return (msgs.to_vec(), 0);
        }
        media::rewrite_data_url_blocks(msgs, &path_map)
    }

    /// `_offload_to_backend`: append the evicted messages to the session's history file.
    async fn offload(&self, cx: &mut BackendCx, to_sum: &[Value], session: &str) -> Option<String> {
        let path = format!("{}/{session}.md", self.history_prefix());
        let filtered: Vec<Value> = to_sum
            .iter()
            .filter(|m| !is_summary_message(m))
            .cloned()
            .collect();
        let section = format!(
            "## Summarized at {}\n\n{}\n\n",
            crate::agents::messages::iso_now(),
            buffer_string_xml(&filtered)
        );
        let existing = match self
            .backend
            .download_files(cx, std::slice::from_ref(&path))
            .await
            .into_iter()
            .next()
        {
            Some(r) if r.error.is_none() => r
                .content
                .map(|c| String::from_utf8_lossy(&c).into_owned())
                .unwrap_or_default(),
            _ => String::new(),
        };
        let combined = format!("{existing}{section}");
        let ok = if existing.is_empty() {
            self.backend
                .write(cx, &path, &combined)
                .await
                .error
                .is_none()
        } else {
            self.backend
                .edit(cx, &path, &existing, &combined, false)
                .await
                .error
                .is_none()
        };
        ok.then_some(path)
    }

    /// `_build_new_messages_with_path`.
    fn summary_message(summary: &str, file_path: Option<&str>) -> Value {
        let content = match file_path {
            Some(path) => format!(
                "You are in the middle of a conversation that has been summarized.\n\nThe full conversation history has been saved to {path} should you need to refer back to it for details.\n\nA condensed summary follows:\n\n<summary>\n{summary}\n</summary>"
            ),
            None => format!("Here is a summary of the conversation to date:\n\n{summary}"),
        };
        let mut sm = crate::agents::messages::message("human", json!(content));
        sm.insert("id".into(), Value::Null);
        with_notification(Value::Object(sm), "summarization", None)
    }

    /// `_compute_state_cutoff`.
    fn state_cutoff(event: Option<&Value>, effective_cutoff: usize, state_msgs: &[Value]) -> usize {
        match event.filter(|e| !e.is_null()) {
            None => effective_cutoff,
            Some(ev) => match ev.get("cutoff_index").and_then(Value::as_u64) {
                Some(_) => (resolve_cutoff(state_msgs, ev) + effective_cutoff).saturating_sub(1),
                None => effective_cutoff,
            },
        }
    }

    fn session_id(state: &Map<String, Value>) -> String {
        state
            .get(SESSION_KEY)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| format!("session_{}", uuid::Uuid::new_v4().simple()))
    }
}

/// `_check_summary`: a custom summarizer's text, stripped.
fn check_summary(v: Value) -> Result<String, Fail> {
    match v {
        Value::String(s) => Ok(s.trim().to_string()),
        other => Err(fail(
            "TypeError",
            format!(
                "`summarizer` must return a str, got {}.",
                quantum_agent::pycompat::py_type(&other)
            ),
        )),
    }
}

/// `default_retry_on`: every error but a `ModelError` not marked retryable. The provider
/// error kinds of `quantum_agent_llm::model::LlmError` (`OpenAI…`, `Anthropic…`) are matched by
/// their class suffix, so a wire added later needs no entry here.
pub fn default_retry_on(e: &Fail) -> bool {
    if matches!(e, Fail::Interrupt(_) | Fail::Parent(_)) {
        return false;
    }
    // a gateway's budget refusal (`…QuotaExhaustedError`) and request validation
    // (`UnprocessableEntityError`) fail the same way again
    const FINAL: [&str; 8] = [
        "AuthenticationError",
        "PermissionDeniedError",
        "InvalidRequestError",
        "ModelNotFoundError",
        "ContextOverflowError",
        "RefusalError",
        "QuotaExhaustedError",
        "UnprocessableEntityError",
    ];
    let kind = e.kind();
    kind != "ModelError" && !FINAL.iter().any(|s| kind.ends_with(s))
}

/// `RunnableRetry` defaults (`with_retry`): 3 attempts.
pub const RETRY_ATTEMPTS: u32 = 3;

/// `tenacity.wait_exponential_jitter()` after attempt `n` (1-based): `2**(n-1) + U(0, 1)` seconds.
fn retry_wait(attempt: u32) -> std::time::Duration {
    let jitter = (uuid::Uuid::new_v4().as_u128() >> 64) as f64 / (u64::MAX as f64 + 1.0);
    std::time::Duration::from_secs_f64(2f64.powi(attempt as i32 - 1) + jitter)
}

/// `model.with_retry(retry_if_exception_type=default_retry_on).invoke(…)`.
pub async fn invoke_with_retry(
    model: &std::sync::Arc<dyn ChatModel>,
    req: ModelRequest,
) -> Result<Value, Fail> {
    let mut attempt = 1;
    loop {
        match model.invoke(req.clone()).await {
            Ok(v) => return Ok(v),
            Err(e) if attempt < RETRY_ATTEMPTS && default_retry_on(&e) => {
                tokio::time::sleep(retry_wait(attempt)).await;
                attempt += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Inline media in evicted messages (`_extract_data_url`, `_decode_data_url`,
/// `_media_reference_block`, `_rewrite_data_url_blocks`).
pub mod media {
    use serde_json::{Value, json};

    /// `_extract_data_url`: the block's inline `data:` URL, if it carries one.
    pub fn extract_data_url(block: &Value) -> Option<String> {
        let o = block.as_object()?;
        if let Some(b) = o
            .get("base64")
            .filter(|b| quantum_agent::pycompat::truthy(b))
        {
            let mime = o
                .get("mime_type")
                .filter(|m| quantum_agent::pycompat::truthy(m))
                .and_then(Value::as_str)
                .unwrap_or("application/octet-stream");
            return Some(format!("data:{mime};base64,{}", b.as_str().unwrap_or("")));
        }
        if let Some(Value::String(u)) = o.get("url")
            && u.starts_with("data:")
        {
            return Some(u.clone());
        }
        if let Some(Value::Object(iu)) = o.get("image_url")
            && let Some(Value::String(u)) = iu.get("url")
            && u.starts_with("data:")
        {
            return Some(u.clone());
        }
        None
    }

    /// `mimetypes.guess_extension(mime)` (CPython 3.12 table, common types) or `bin`.
    pub fn extension(mime: &str) -> &'static str {
        match mime {
            "image/png" => "png",
            "image/jpeg" => "jpg",
            "image/gif" => "gif",
            "image/webp" => "webp",
            "image/svg+xml" => "svg",
            "image/bmp" => "bmp",
            "image/tiff" => "tiff",
            "image/heic" => "heic",
            "image/avif" => "avif",
            "image/x-icon" | "image/vnd.microsoft.icon" => "ico",
            "audio/mpeg" => "mp3",
            "audio/x-wav" => "wav",
            "audio/ogg" => "oga",
            "audio/flac" => "flac",
            "audio/aac" => "aac",
            "audio/mp4" => "m4a",
            "video/mp4" => "mp4",
            "video/webm" => "webm",
            "video/quicktime" => "mov",
            "video/mpeg" => "mpeg",
            "application/pdf" => "pdf",
            "text/plain" => "txt",
            "text/html" => "html",
            "text/csv" => "csv",
            "application/json" => "json",
            "application/zip" => "zip",
            _ => "bin",
        }
    }

    /// `base64.b64decode` (non-strict `binascii.a2b_base64`): characters outside the alphabet
    /// are skipped; a short final quad is an error.
    pub fn b64decode(s: &str) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let (mut acc, mut bits, mut quad, mut pads) = (0u32, 0u32, 0u32, 0u32);
        for c in s.bytes() {
            if c == b'=' {
                pads += 1;
                if quad >= 2 && quad + pads >= 4 {
                    return Some(out);
                }
                continue;
            }
            let v = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => continue,
            } as u32;
            pads = 0;
            acc = (acc << 6) | v;
            bits += 6;
            quad = (quad + 1) % 4;
            if bits >= 8 {
                bits -= 8;
                out.push((acc >> bits) as u8);
                acc &= (1 << bits) - 1;
            }
        }
        (quad == 0).then_some(out)
    }

    /// `urllib.parse.unquote_to_bytes`.
    pub fn unquote_to_bytes(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%'
                && i + 2 < b.len()
                && let (Some(h), Some(l)) = (
                    (b[i + 1] as char).to_digit(16),
                    (b[i + 2] as char).to_digit(16),
                )
            {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
            out.push(b[i]);
            i += 1;
        }
        out
    }

    /// `_decode_data_url`: bytes, extension and MIME type, `None` when it doesn't decode.
    pub fn decode_data_url(url: &str) -> Option<(Vec<u8>, String, String)> {
        let (header, payload) = url.split_once(',')?;
        let mime = if header.contains(':') {
            header
                .split(':')
                .nth(1)?
                .split(';')
                .next()
                .unwrap_or("")
                .to_string()
        } else {
            "application/octet-stream".to_string()
        };
        let ext = extension(&mime).to_string();
        let lower = header.to_lowercase();
        let raw = if lower.split(';').any(|p| p == "base64") {
            b64decode(payload)?
        } else {
            unquote_to_bytes(payload)
        };
        Some((raw, ext, mime))
    }

    /// `hashlib.sha256(raw).hexdigest()[:16]`.
    pub fn sha256_key(raw: &[u8]) -> String {
        use sha2::Digest;
        let d = sha2::Sha256::digest(raw);
        d.iter().take(8).map(|b| format!("{b:02x}")).collect()
    }

    /// `_media_reference_block`.
    pub fn media_reference_block(path: &str, mime: &str) -> Value {
        let major = mime.split('/').next().unwrap_or("");
        if matches!(major, "image" | "audio" | "video") {
            json!({"type": major, "url": path})
        } else {
            json!({"type": "text", "text": format!("<file url=\"{path}\" />")})
        }
    }

    /// `_rewrite_data_url_blocks`.
    pub fn rewrite_data_url_blocks(
        msgs: &[Value],
        path_map: &std::collections::HashMap<String, String>,
    ) -> (Vec<Value>, usize) {
        let mut failed = 0;
        let mut out = Vec::with_capacity(msgs.len());
        for m in msgs {
            let mut blocks = Vec::new();
            let mut modified = false;
            for block in crate::agents::messages::content_blocks(m) {
                let Some(url) = extract_data_url(&block) else {
                    blocks.push(block);
                    continue;
                };
                modified = true;
                if let Some((raw, _ext, mime)) = decode_data_url(&url)
                    && let Some(p) = path_map.get(&sha256_key(&raw))
                {
                    blocks.push(media_reference_block(p, &mime));
                    continue;
                }
                failed += 1;
                blocks.push(json!({"type": "text", "text": super::OFFLOAD_FAILED_PLACEHOLDER}));
            }
            if modified {
                let mut n = m.clone();
                n["content"] = Value::Array(blocks);
                out.push(n);
            } else {
                out.push(m.clone());
            }
        }
        (out, failed)
    }
}

/// `_with_replacements` + the backend writes: the state update a response carries.
fn with_updates(
    mut res: ModelResult,
    replacements: Vec<Value>,
    files: Map<String, Value>,
) -> ModelResult {
    let mut up: StateUpdate = Vec::new();
    if !files.is_empty() {
        up.push(("files".into(), Value::Object(files)));
    }
    if !replacements.is_empty() {
        up.push(("messages".into(), Value::Array(replacements)));
    }
    if !up.is_empty() {
        res.commands.insert(0, up);
    }
    res
}

impl Middleware for SummarizationMiddleware {
    fn name(&self) -> String {
        "SummarizationMiddleware".into()
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![
            (EVENT_KEY.into(), Channel::LastValue.into()),
            (SESSION_KEY.into(), Channel::LastValue.into()),
        ]
    }
    fn private_keys(&self) -> Vec<String> {
        vec![EVENT_KEY.into(), SESSION_KEY.into()]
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
            let mut trace = SummaryTrace {
                observer: self.observer.clone(),
                main_started: false,
            };
            trace.emit(SummarizationStage::CheckStarted, &req);
            let event = req.state.get(EVENT_KEY).cloned();
            let effective = match apply_event(&req.messages, event.as_ref()) {
                Cow::Borrowed(_) => req.messages.clone(),
                Cow::Owned(v) => Arc::new(v),
            };
            let mut total = self.count(&effective, req.system.as_ref(), &req.tools);
            let effective = match self.truncate_args(&effective, total) {
                Some(t) => {
                    total = self.count(&t, req.system.as_ref(), &req.tools);
                    Arc::new(t)
                }
                None => effective,
            };
            let should =
                self.should_summarize(&effective, total) || self.over_budget(&req, Some(total));
            let mut overflow = false;
            if !should {
                let mut r = req.clone();
                r.messages = effective.clone();
                trace.before_main(&r);
                match next.run(r).await {
                    Ok(res) => return Ok(res),
                    Err(e) if is_context_overflow(&e) => overflow = true,
                    Err(e) => return Err(e),
                }
            }
            let cutoff = self.cutoff(&effective);
            if cutoff == 0 {
                let mut r = req.clone();
                r.messages = effective;
                let (res, reps, files) = self
                    .call_with_budget(r, next, overflow, None, &mut trace)
                    .await?;
                return Ok(with_updates(res, reps, files));
            }
            let (to_sum, kept) = effective.split_at(cutoff);
            let session = Self::session_id(&req.state);
            let mut cx = BackendCx::new(
                &Value::Object((*req.state).clone()),
                req.ctx.store(),
                req.ctx.context().cloned(),
            );
            // upload inline media once so both the history file and the summary see references
            let (to_sum, _failed_media) = self.offload_inline_media(&mut cx, to_sum).await;
            let file_path = self.offload(&mut cx, &to_sum, &session).await;
            let summary = match self.create_summary(&req.model, &to_sum).await {
                Ok(summary) => summary,
                Err(error) => {
                    if !trace.main_started {
                        trace.emit(SummarizationStage::SummarizerFailed, &req);
                    }
                    return Err(error);
                }
            };
            let summary_msg = Self::summary_message(&summary, file_path.as_deref());
            let state_msgs = msg_list(req.state.get("messages"));
            let state_cutoff = Self::state_cutoff(event.as_ref(), cutoff, &state_msgs);
            let mut ev = Map::new();
            ev.insert("cutoff_index".into(), json!(state_cutoff));
            ev.insert(
                "cutoff_message_id".into(),
                cutoff_message_id(&state_msgs, state_cutoff),
            );
            ev.insert("summary_message".into(), summary_msg.clone());
            ev.insert("file_path".into(), json!(file_path));
            ev.insert("created_at_index".into(), json!(req.messages.len()));
            let mut rejected = req.clone();
            rejected.messages = effective.clone();
            let mut r = req;
            let mut msgs = vec![summary_msg];
            msgs.extend(kept.iter().map(drop_bound_reasoning));
            r.messages = Arc::new(msgs);
            let (mut res, reps, more_files) = self
                .call_with_budget(r, next, overflow, Some(rejected), &mut trace)
                .await?;
            let mut files = cx.pending;
            files.extend(more_files);
            let mut update: StateUpdate = Vec::new();
            if !files.is_empty() {
                update.push(("files".into(), Value::Object(files)));
            }
            update.push((EVENT_KEY.into(), Value::Object(ev)));
            update.push((SESSION_KEY.into(), json!(session)));
            if !reps.is_empty() {
                update.push(("messages".into(), Value::Array(reps)));
            }
            res.commands.insert(0, update);
            Ok(res)
        })
    }
}

/// `SummarizationToolMiddleware` (`create_summarization_tool_middleware`): a
/// `compact_conversation` tool that runs the summarization engine on demand, once reported usage
/// reaches about half of the auto-summarization trigger.
pub struct SummarizationToolMiddleware {
    pub summarization: std::sync::Arc<SummarizationMiddleware>,
    /// The nudge appended to the system prompt (`None`: none).
    pub system_prompt: Option<String>,
    /// The model that writes summaries when the tool runs.
    pub model: std::sync::Arc<dyn ChatModel>,
}

impl SummarizationToolMiddleware {
    /// `create_summarization_tool_middleware(model, backend)`.
    pub fn create(
        model: std::sync::Arc<dyn ChatModel>,
        info: &crate::agents::ModelInfo,
        backend: BackendRef,
    ) -> Self {
        SummarizationToolMiddleware {
            summarization: std::sync::Arc::new(SummarizationMiddleware::for_model(backend, info)),
            system_prompt: None,
            model,
        }
    }

    fn threshold(v: f64) -> i64 {
        ((v * 0.5) as i64).max(1)
    }

    /// `_is_eligible_for_compaction`.
    fn eligible(&self, msgs: &[Value]) -> bool {
        let s = &self.summarization;
        s.trigger.iter().any(|clause| {
            clause.iter().all(|c| match c {
                Size::Messages(n) => msgs.len() as i64 >= Self::threshold(*n as f64),
                Size::Tokens(n) => {
                    reported_tokens(msgs, s.provider.as_deref())
                        >= Self::threshold(*n as f64) as f64
                }
                Size::Fraction(f) => s.max_input_tokens.is_some_and(|m| {
                    reported_tokens(msgs, s.provider.as_deref())
                        >= Self::threshold(m as f64 * f) as f64
                }),
            })
        })
    }

    fn tool(self: &std::sync::Arc<Self>) -> ToolRef {
        let me = self.clone();
        tool_fn(
            "compact_conversation",
            "Compact the conversation by summarizing older messages into a concise summary. Use this proactively when the conversation is getting long to free up context window space. Use it when moving on to a completely new, unrelated task, or after finishing synthesis or extraction when the previous working context is no longer needed. This tool takes no arguments.",
            json!({"properties": {}, "type": "object"}),
            move |_a, rt| {
                let me = me.clone();
                async move { Ok::<_, Fail>(me.run_compact(rt).await) }
            },
        )
        .into_ref()
    }

    fn reply(tcid: &str, content: String, status: &str) -> ToolOutput {
        let mut m = crate::agents::messages::tool_message(content, tcid, None, status);
        if let Some(o) = m.as_object_mut() {
            o.remove("name");
        }
        ToolOutput::Command(Command {
            update: vec![("messages".into(), CVal::json(json!([m])))],
            update_dict: true,
            ..Default::default()
        })
    }

    /// `_run_compact`.
    async fn run_compact(&self, rt: ToolRuntime) -> ToolOutput {
        let s = &self.summarization;
        let tcid = rt.tool_call_id.clone();
        let state = rt.state.as_object().cloned().unwrap_or_default();
        let msgs = msg_list(state.get("messages"));
        let event = state.get(EVENT_KEY).cloned();
        let effective = apply_event(&msgs, event.as_ref());
        let nothing = || {
            Self::reply(
                &tcid,
                "Nothing to compact yet \u{2014} conversation is within the token budget.".into(),
                "success",
            )
        };
        if !self.eligible(&effective) {
            return nothing();
        }
        let cutoff = s.cutoff(&effective);
        if cutoff == 0 {
            return nothing();
        }
        let session = SummarizationMiddleware::session_id(&state);
        let to_sum = &effective[..cutoff];
        let mut cx = BackendCx::new(
            &Value::Object(state.clone()),
            rt.ctx.store(),
            rt.ctx.context().cloned(),
        );
        let summary = match s.create_summary(&self.model, to_sum).await {
            Ok(x) => x,
            Err(e) => {
                return Self::reply(
                    &tcid,
                    format!(
                        "Compaction failed: an error occurred while generating the summary ({}: {}). The conversation has not been compacted \u{2014} no messages were summarized or removed.",
                        e.kind(),
                        e.str_py()
                    ),
                    "error",
                );
            }
        };
        let file_path = s.offload(&mut cx, to_sum, &session).await;
        let summary_msg = SummarizationMiddleware::summary_message(&summary, file_path.as_deref());
        let state_cutoff = SummarizationMiddleware::state_cutoff(event.as_ref(), cutoff, &msgs);
        let mut ev = Map::new();
        ev.insert("cutoff_index".into(), json!(state_cutoff));
        ev.insert(
            "cutoff_message_id".into(),
            cutoff_message_id(&msgs, state_cutoff),
        );
        ev.insert("summary_message".into(), summary_msg);
        ev.insert("file_path".into(), json!(file_path));
        ev.insert("created_at_index".into(), json!(msgs.len()));
        let mut tm = crate::agents::messages::tool_message(
            format!(
                "Conversation compacted. Summarized {} messages into a concise summary.",
                to_sum.len()
            ),
            &tcid,
            None,
            "success",
        );
        if let Some(o) = tm.as_object_mut() {
            o.remove("name");
        }
        let mut update: Vec<(String, CVal)> = Vec::new();
        if !cx.pending.is_empty() {
            update.push(("files".into(), CVal::json(Value::Object(cx.pending))));
        }
        update.push((EVENT_KEY.into(), CVal::json(Value::Object(ev))));
        update.push((SESSION_KEY.into(), CVal::json(json!(session))));
        update.push(("messages".into(), CVal::json(json!([tm]))));
        ToolOutput::Command(Command {
            update,
            update_dict: true,
            ..Default::default()
        })
    }
}

/// The middleware itself (`SummarizationToolMiddleware` as registered).
pub struct SummarizationToolRef(pub std::sync::Arc<SummarizationToolMiddleware>);

impl Middleware for SummarizationToolRef {
    fn name(&self) -> String {
        "SummarizationToolMiddleware".into()
    }
    fn tools(&self) -> Vec<ToolRef> {
        vec![self.0.tool()]
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![
            (EVENT_KEY.into(), Channel::LastValue.into()),
            (SESSION_KEY.into(), Channel::LastValue.into()),
        ]
    }
    fn private_keys(&self) -> Vec<String> {
        vec![EVENT_KEY.into(), SESSION_KEY.into()]
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        mut req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        if let Some(p) = &self.0.system_prompt {
            req.system = Some(crate::agents::append_to_system(req.system.as_ref(), p));
        }
        next.run(req)
    }
}

#[cfg(test)]
mod provider_tests {
    use serde_json::json;

    use super::*;

    fn ai(provider: &str, total: i64) -> Value {
        json!({"type": "ai", "content": "x", "usage_metadata": {"total_tokens": total},
            "response_metadata": {"model_provider": provider}})
    }

    #[test]
    fn a_reply_counts_when_its_vendor_is_the_summarized_models() {
        let msgs = [ai("anthropic", 900)];
        assert_eq!(reported_tokens(&msgs, Some("anthropic")), 900.0);
        assert_eq!(reported_tokens(&msgs, Some("openai")), -1.0);
        // a model that does not say is read as openai, as before
        assert_eq!(reported_tokens(&msgs, None), -1.0);
        assert_eq!(reported_tokens(&[ai("openai", 5)], None), 5.0);
    }

    #[test]
    fn signed_thinking_kept_beside_the_content_is_dropped_with_the_bound_reasoning() {
        let m = json!({"type": "ai", "content": "answer",
            "additional_kwargs": {"thinking_blocks": [{"type": "thinking", "signature": "S"}], "reasoning_content": "hm", "keep": 1},
            "response_metadata": {"model_provider": "anthropic"}});
        let out = drop_bound_reasoning(&m);
        assert_eq!(out["additional_kwargs"], json!({"keep": 1}));
        assert_eq!(out["content"], "answer");
        // a vendor whose reasoning is not bound to the history keeps everything
        let mut openai = m.clone();
        openai["response_metadata"]["model_provider"] = json!("openai");
        assert_eq!(drop_bound_reasoning(&openai), openai);
    }
}
