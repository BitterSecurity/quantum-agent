//! langchain-core 1.8.4 message utilities (`langchain_core.messages`): `BaseMessage.pretty_repr`
//! / `pretty_print`, `count_tokens_approximately` and `trim_messages`, over message dicts
//! (`{"type", "content", …}`; OpenAI-style `{"role", …}` dicts, strings and `[role, content]`
//! pairs are converted as `convert_to_messages` does).

use std::sync::Arc;

use serde_json::Value;

use quantum_agent::__private::convert_message;
use quantum_agent::errors::{Fail, fail};
use quantum_agent::pycompat::{py_json_dumps, py_repr, py_type};

/// `convert_to_messages(messages)` (no ids assigned).
pub fn convert_to_messages(messages: &[Value]) -> Result<Vec<Value>, Fail> {
    messages.iter().map(|m| convert_message(&Arc::new(m.clone())).map(|v| (*v).clone())).collect()
}

fn s_len(s: &str) -> usize {
    s.chars().count()
}

/// Python `str(x)`: strings bare, everything else its `repr`.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// Python `str.title()`.
fn title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            if prev_alpha { out.extend(c.to_lowercase()) } else { out.extend(c.to_uppercase()) }
            prev_alpha = true;
        } else {
            out.push(c);
            prev_alpha = false;
        }
    }
    out
}

/// `get_msg_title_repr(title)` (not bold).
pub fn get_msg_title_repr(t: &str) -> String {
    let padded = format!(" {t} ");
    let n = s_len(&padded);
    let sep = "=".repeat(80usize.saturating_sub(n) / 2);
    let second = if n % 2 == 1 { format!("{sep}=") } else { sep.clone() };
    format!("{sep}{padded}{second}")
}

/// `message.pretty_repr()`: a title line (`=… Human Message …=`), the name, then the content;
/// an AI message lists its tool calls and invalid tool calls.
pub fn pretty_repr(message: &Value) -> Result<String, Fail> {
    let m = convert_to_messages(std::slice::from_ref(message))?.remove(0);
    let typ = m["type"].as_str().unwrap_or_default();
    let mut t = get_msg_title_repr(&format!("{} Message", title(typ)));
    if let Some(n) = m.get("name").filter(|n| !n.is_null()) {
        t.push_str(&format!("\nName: {}", py_str(n)));
    }
    let base = format!("{t}\n\n{}", py_str(m.get("content").unwrap_or(&Value::Null)));
    if typ != "ai" {
        return Ok(base);
    }
    let mut lines: Vec<String> = Vec::new();
    let fmt = |tc: &Value, lines: &mut Vec<String>| {
        let name = tc.get("name").filter(|n| !n.is_null()).map_or("Tool".to_string(), py_str);
        let id = py_str(tc.get("id").unwrap_or(&Value::Null));
        lines.push(format!("  {name} ({id})"));
        lines.push(format!(" Call ID: {id}"));
        if let Some(e) = tc.get("error").filter(|e| quantum_agent::pycompat::truthy(e)) {
            lines.push(format!("  Error: {}", py_str(e)));
        }
        lines.push("  Args:".into());
        match tc.get("args") {
            Some(Value::String(a)) => lines.push(format!("    {a}")),
            Some(Value::Object(a)) => {
                for (k, v) in a {
                    lines.push(format!("    {k}: {}", py_str(v)));
                }
            }
            _ => {}
        }
    };
    let calls = m.get("tool_calls").and_then(Value::as_array).filter(|a| !a.is_empty());
    if let Some(calls) = calls {
        lines.push("Tool Calls:".into());
        for tc in calls {
            fmt(tc, &mut lines);
        }
    }
    if let Some(bad) = m.get("invalid_tool_calls").and_then(Value::as_array).filter(|a| !a.is_empty()) {
        lines.push("Invalid Tool Calls:".into());
        for tc in bad {
            fmt(tc, &mut lines);
        }
    }
    Ok(format!("{}\n{}", base.trim(), lines.join("\n")).trim().to_string())
}

/// `message.pretty_print()` (non-interactive: no bold title).
pub fn pretty_print(message: &Value) -> Result<(), Fail> {
    println!("{}", pretty_repr(message)?);
    Ok(())
}

/// `count_tokens_approximately`'s keyword arguments.
#[derive(Clone, Debug)]
pub struct CountTokensOpts {
    pub chars_per_token: f64,
    pub extra_tokens_per_message: f64,
    pub count_name: bool,
    pub tokens_per_image: usize,
    pub use_usage_metadata_scaling: bool,
    /// Tool definitions as dicts (`{"name", "description", "parameters"}`), counted as their
    /// `json.dumps` length.
    pub tools: Vec<Value>,
}

impl Default for CountTokensOpts {
    fn default() -> Self {
        CountTokensOpts { chars_per_token: 4.0, extra_tokens_per_message: 3.0, count_name: true, tokens_per_image: 85, use_usage_metadata_scaling: false, tools: Vec::new() }
    }
}

/// `_get_message_openai_role`.
fn openai_role(m: &Value) -> Result<String, Fail> {
    Ok(match m["type"].as_str().unwrap_or_default() {
        "ai" => "assistant".into(),
        "human" => "user".into(),
        "tool" => "tool".into(),
        "system" => match m.get("additional_kwargs").and_then(|k| k.get("__openai_role__")) {
            None => "system".into(),
            Some(Value::String(r)) => r.clone(),
            Some(other) => return Err(fail("TypeError", format!("Expected '__openai_role__' to be a str, got {}", py_type(other)))),
        },
        "function" => "function".into(),
        "chat" => m.get("role").and_then(Value::as_str).unwrap_or_default().to_string(),
        other => return Err(fail("ValueError", format!("Unknown BaseMessage type {other}."))),
    })
}

/// `count_tokens_approximately(messages, …)`: characters / `chars_per_token` per message (content,
/// tool calls, tool call id, role, name) plus `extra_tokens_per_message`, images at
/// `tokens_per_image`; optionally scaled by the last AI message's reported `total_tokens`.
pub fn count_tokens_approximately(messages: &[Value], o: &CountTokensOpts) -> Result<usize, Fail> {
    let converted = convert_to_messages(messages)?;
    let mut token_count = 0.0f64;
    let (mut provider, mut invalid_provider): (Option<Value>, bool) = (None, false);
    let (mut last_total, mut approx_at_last): (Option<i64>, Option<f64>) = (None, None);
    if !o.tools.is_empty() {
        let chars: usize = o.tools.iter().map(|t| s_len(&json_dumps_ascii(t))).sum();
        token_count += (chars as f64 / o.chars_per_token).ceil();
    }
    for (m, orig) in converted.iter().zip(messages) {
        // a plain dict's `usage_metadata` lands in `additional_kwargs` when converted
        // (`_create_message_from_message_type`); a message object keeps it
        let is_object = orig.get("additional_kwargs").is_some() && orig.get("response_metadata").is_some();
        let mut chars = 0usize;
        match m.get("content") {
            Some(Value::String(s)) => chars += s_len(s),
            Some(Value::Array(blocks)) => {
                for b in blocks {
                    match b {
                        Value::String(s) => chars += s_len(s),
                        Value::Object(d) => match d.get("type").and_then(Value::as_str).unwrap_or("") {
                            "image" | "image_url" => token_count += o.tokens_per_image as f64,
                            "text" => chars += d.get("text").map_or(0, |t| match t {
                                Value::String(s) => s_len(s),
                                other => s_len(&py_repr(other)),
                            }),
                            _ => chars += s_len(&py_repr(b)),
                        },
                        other => chars += s_len(&py_repr(other)),
                    }
                }
            }
            Some(other) => chars += s_len(&py_repr(other)),
            None => {}
        }
        let typ = m["type"].as_str().unwrap_or_default();
        if typ == "ai"
            && !m["content"].is_array()
            && let Some(calls) = m.get("tool_calls").and_then(Value::as_array).filter(|c| !c.is_empty())
        {
            chars += s_len(&py_repr(&Value::Array(calls.iter().map(tool_call_repr_form).collect())));
        }
        if typ == "tool" {
            chars += s_len(m.get("tool_call_id").and_then(Value::as_str).unwrap_or_default());
        }
        chars += s_len(&openai_role(m)?);
        if o.count_name
            && let Some(Value::String(n)) = m.get("name")
        {
            chars += s_len(n);
        }
        token_count += (chars as f64 / o.chars_per_token).ceil();
        token_count += o.extra_tokens_per_message;
        if o.use_usage_metadata_scaling && typ == "ai" {
            let mp = m.get("response_metadata").and_then(|r| r.get("model_provider")).cloned().unwrap_or(Value::Null);
            if provider.as_ref().is_none_or(Value::is_null) {
                provider = Some(mp);
            } else if provider.as_ref() != Some(&mp) {
                invalid_provider = true;
            }
            if let Some(t) = m.get("usage_metadata").filter(|_| is_object).and_then(|u| u.get("total_tokens")).and_then(Value::as_i64) {
                last_total = Some(t);
                approx_at_last = Some(token_count);
            }
        }
    }
    if o.use_usage_metadata_scaling
        && converted.len() > 1
        && !invalid_provider
        && provider.as_ref().is_some_and(|p| !p.is_null())
        && let (Some(total), Some(approx)) = (last_total, approx_at_last)
        && approx > 0.0
    {
        let scale = total as f64 / approx;
        token_count *= scale.clamp(1.0, 1.25);
    }
    Ok(token_count.ceil() as usize)
}

/// A tool call as `AIMessage.tool_calls` holds it (`{name, args, id, type}`).
fn tool_call_repr_form(tc: &Value) -> Value {
    serde_json::json!({"name": tc.get("name"), "args": tc.get("args").cloned().unwrap_or(serde_json::json!({})), "id": tc.get("id"), "type": "tool_call"})
}

/// `json.dumps(x)` (`ensure_ascii=True`).
fn json_dumps_ascii(v: &Value) -> String {
    let s = py_json_dumps(v);
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for u in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
    }
    out
}

/// How `trim_messages` counts tokens.
#[derive(Clone)]
pub enum TokenCounter {
    /// `"approximate"`: [`count_tokens_approximately`] with its defaults.
    Approximate,
    /// `len`: the number of messages.
    Len,
    /// A function of the message list.
    List(Arc<dyn Fn(&[Value]) -> usize + Send + Sync>),
    /// A function of one message (summed over the list).
    PerMessage(Arc<dyn Fn(&Value) -> usize + Send + Sync>),
}

impl TokenCounter {
    fn count(&self, ms: &[Value]) -> Result<usize, Fail> {
        Ok(match self {
            TokenCounter::Approximate => count_tokens_approximately(ms, &CountTokensOpts::default())?,
            TokenCounter::Len => ms.len(),
            TokenCounter::List(f) => f(ms),
            TokenCounter::PerMessage(f) => ms.iter().map(|m| f(m)).sum(),
        })
    }
}

/// `trim_messages`' keyword arguments (`max_tokens` and `token_counter` are required).
#[derive(Clone)]
pub struct TrimOpts {
    pub max_tokens: usize,
    pub token_counter: TokenCounter,
    /// `"first"` or `"last"` (default).
    pub strategy: String,
    pub allow_partial: bool,
    /// Message types (`"human"`, `"ai"`, …) to end on / start on.
    pub end_on: Vec<String>,
    pub start_on: Vec<String>,
    pub include_system: bool,
    /// Splits a partial message's text; default: on newlines, keeping them.
    pub text_splitter: Option<Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>>,
}

impl TrimOpts {
    pub fn new(max_tokens: usize, token_counter: TokenCounter) -> Self {
        TrimOpts { max_tokens, token_counter, strategy: "last".into(), allow_partial: false, end_on: Vec::new(), start_on: Vec::new(), include_system: false, text_splitter: None }
    }
}

/// `_default_text_splitter`.
fn default_splitter(text: &str) -> Vec<String> {
    let parts: Vec<&str> = text.split('\n').collect();
    let n = parts.len();
    parts.iter().enumerate().map(|(i, p)| if i + 1 < n { format!("{p}\n") } else { p.to_string() }).collect()
}

fn is_type(m: &Value, types: &[String]) -> bool {
    m["type"].as_str().is_some_and(|t| types.iter().any(|x| x == t))
}

/// `trim_messages(messages, max_tokens=…, token_counter=…, strategy=…, …)`: the messages kept
/// within `max_tokens`, from the start (`"first"`) or the end (`"last"`).
pub fn trim_messages(messages: &[Value], o: &TrimOpts) -> Result<Vec<Value>, Fail> {
    if !o.start_on.is_empty() && o.strategy == "first" {
        return Err(fail("ValueError", "start_on parameter is only valid with strategy='last'"));
    }
    if o.include_system && o.strategy == "first" {
        return Err(fail("ValueError", "include_system parameter is only valid with strategy='last'"));
    }
    let messages = convert_to_messages(messages)?;
    let split: Arc<dyn Fn(&str) -> Vec<String> + Send + Sync> = o.text_splitter.clone().unwrap_or_else(|| Arc::new(default_splitter));
    match o.strategy.as_str() {
        "first" => first_max_tokens(messages, o.max_tokens, &o.token_counter, &*split, o.allow_partial.then_some("first"), &o.end_on),
        "last" => last_max_tokens(messages, o, &*split),
        s => Err(fail("ValueError", format!("Unrecognized strategy={}. Supported strategies are 'last' and 'first'.", py_repr(&Value::String(s.into()))))),
    }
}

/// `int.bit_length()`.
fn bit_length(n: usize) -> u32 {
    usize::BITS - n.leading_zeros()
}

fn first_max_tokens(
    mut messages: Vec<Value>,
    max_tokens: usize,
    counter: &TokenCounter,
    split: &(dyn Fn(&str) -> Vec<String> + Send + Sync),
    partial: Option<&str>,
    end_on: &[String],
) -> Result<Vec<Value>, Fail> {
    if messages.is_empty() {
        return Ok(messages);
    }
    if counter.count(&messages)? <= max_tokens {
        if !end_on.is_empty() {
            for _ in 0..messages.len() {
                if !is_type(messages.last().unwrap(), end_on) {
                    messages.pop();
                } else {
                    break;
                }
            }
        }
        return Ok(messages);
    }
    let (mut left, mut right) = (0usize, messages.len());
    for _ in 0..bit_length(messages.len()) {
        if left >= right {
            break;
        }
        let mid = (left + right).div_ceil(2);
        if counter.count(&messages[..mid])? <= max_tokens {
            left = mid;
        } else {
            right = mid - 1;
        }
    }
    let mut idx = left;
    if let Some(ps) = partial
        && idx < messages.len()
    {
        let mut included = false;
        let mut excluded: Option<Value> = None;
        if let Some(blocks) = messages[idx]["content"].as_array().cloned() {
            let mut ex = messages[idx].clone();
            let mut content: Vec<Value> = blocks.clone();
            if ps == "last" {
                content.reverse();
            }
            for _ in 1..blocks.len() {
                content.pop();
                ex["content"] = Value::Array(content.clone());
                let mut trial = messages[..idx].to_vec();
                trial.push(ex.clone());
                if counter.count(&trial)? <= max_tokens {
                    included = true;
                    if ps == "last" {
                        let mut c = content.clone();
                        c.reverse();
                        ex["content"] = Value::Array(c);
                    }
                    messages.truncate(idx);
                    messages.push(ex.clone());
                    idx += 1;
                    break;
                }
            }
            excluded = Some(ex);
        }
        if !included {
            let mut ex = excluded.unwrap_or_else(|| messages[idx].clone());
            let text: Option<String> = match &ex["content"] {
                Value::String(s) => Some(s.clone()),
                Value::Array(a) => a.iter().find_map(|b| match b {
                    Value::String(s) => Some(Some(s.clone())),
                    Value::Object(d) if d.get("type").and_then(Value::as_str) == Some("text") => Some(d.get("text").and_then(Value::as_str).map(String::from)),
                    _ => None,
                }).flatten(),
                _ => None,
            };
            if let Some(text) = text.filter(|t| !t.is_empty()) {
                let mut parts = split(&text);
                let base = counter.count(&messages[..idx])?;
                if ps == "last" {
                    parts.reverse();
                }
                let (mut l, mut r) = (0usize, parts.len());
                for _ in 0..bit_length(parts.len()) {
                    if l >= r {
                        break;
                    }
                    let mid = (l + r).div_ceil(2);
                    ex["content"] = Value::String(parts[..mid].concat());
                    if base + counter.count(std::slice::from_ref(&ex))? <= max_tokens {
                        l = mid;
                    } else {
                        r = mid - 1;
                    }
                }
                if l > 0 {
                    let mut kept: Vec<String> = parts[..l].to_vec();
                    if ps == "last" {
                        kept.reverse();
                    }
                    ex["content"] = Value::String(kept.concat());
                    messages.truncate(idx);
                    messages.push(ex);
                    idx += 1;
                }
            }
        }
    }
    if !end_on.is_empty() {
        for _ in 0..idx {
            if idx > 0 && !is_type(&messages[idx - 1], end_on) {
                idx -= 1;
            } else {
                break;
            }
        }
    }
    messages.truncate(idx);
    Ok(messages)
}

fn last_max_tokens(mut messages: Vec<Value>, o: &TrimOpts, split: &(dyn Fn(&str) -> Vec<String> + Send + Sync)) -> Result<Vec<Value>, Fail> {
    if messages.is_empty() {
        return Ok(Vec::new());
    }
    if !o.end_on.is_empty() {
        for _ in 0..messages.len() {
            if !is_type(messages.last().unwrap(), &o.end_on) {
                messages.pop();
            } else {
                break;
            }
        }
    }
    let mut system = None;
    if o.include_system && messages.first().is_some_and(|m| m["type"] == "system") {
        system = Some(messages.remove(0));
    }
    messages.reverse();
    let mut remaining = o.max_tokens;
    if let Some(s) = &system {
        remaining = o.max_tokens.saturating_sub(o.token_counter.count(std::slice::from_ref(s))?);
    }
    let mut out = first_max_tokens(messages, remaining, &o.token_counter, split, o.allow_partial.then_some("last"), &o.start_on)?;
    out.reverse();
    if let Some(s) = system {
        out.insert(0, s);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn title_and_repr() {
        assert_eq!(get_msg_title_repr("Human Message"), "================================\u{20}Human Message\u{20}=================================");
        let r = pretty_repr(&json!({"role": "assistant", "content": "", "tool_calls": [{"name": "f", "args": {"a": 1}, "id": "c1"}]})).unwrap();
        assert!(r.ends_with("Tool Calls:\n  f (c1)\n Call ID: c1\n  Args:\n    a: 1"), "{r}");
    }

    #[test]
    fn approximate_counts() {
        let ms = vec![json!({"role": "user", "content": "hello there"}), json!({"type": "ai", "content": "hi"})];
        // ceil((11 + 4) / 4) + 3 + ceil((2 + 9) / 4) + 3
        assert_eq!(count_tokens_approximately(&ms, &CountTokensOpts::default()).unwrap(), 13);
    }
}
