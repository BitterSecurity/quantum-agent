//! LangChain message dicts to the Anthropic Messages request (`langchain_anthropic`'s
//! `_format_messages`), with the guards FreeHand's Anthropic provider adds for compatible
//! endpoints: parallel tool results go out in one user message, a thinking block without its
//! signature is not sent, and tool-call ids are made to fit `^[a-zA-Z0-9_-]{1,64}$`.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::chat_model::ToolSpec;
use crate::messages::{content_text, msg_type};
use quantum_agent::errors::{Fail, fail};

/// The API's limit of cache breakpoints per request, the top-level automatic one included.
pub const CACHE_BREAKPOINTS: usize = 4;

/// A request's conversation in the Messages wire shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Wired {
    /// The `system` parameter: a string, or a block list when a system message has blocks.
    pub system: Option<Value>,
    /// The `messages` parameter: alternating `user` and `assistant` messages with block content.
    pub messages: Vec<Value>,
}

/// Tool-call ids as the wire needs them. An id that already fits stays; any other becomes a
/// stem of itself with a hash, the same for every request so a call and its result agree.
#[derive(Default)]
struct IdMap(HashMap<String, String>);

impl IdMap {
    fn wire(&mut self, raw: &str) -> String {
        if let Some(w) = self.0.get(raw) {
            return w.clone();
        }
        let fits = !raw.is_empty()
            && raw.len() <= 64
            && raw
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        let wire = if fits && !self.0.values().any(|w| w == raw) {
            raw.to_string()
        } else {
            let stem: String = raw
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .take(48)
                .collect();
            let stem = stem.trim_matches('_');
            let stem = if stem.is_empty() { "call" } else { stem };
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in raw.bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
            let mut id = format!("{stem}_{h:016x}");
            id.truncate(64);
            id
        };
        self.0.insert(raw.to_string(), wire.clone());
        wire
    }
}

/// `data:<mime>;base64,<data>` as (mime, data).
fn data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (head, data) = rest.split_once(',')?;
    let mime = head.strip_suffix(";base64")?;
    Some((mime, data))
}

fn source(kind: &str, mime: Option<&str>, data: Option<&str>, url: Option<&str>) -> Option<Value> {
    match (kind, data, url) {
        ("base64", Some(d), _) => {
            Some(json!({"type": "base64", "media_type": mime.unwrap_or(""), "data": d}))
        }
        ("url", _, Some(u)) => Some(json!({"type": "url", "url": u})),
        _ => None,
    }
}

/// A LangChain standard data block (v0 `source_type` or v1 `base64`/`url`) as an Anthropic image
/// or document block.
fn data_block(b: &Map<String, Value>) -> Option<Value> {
    let ty = b
        .get("type")
        .and_then(Value::as_str)
        .filter(|t| matches!(*t, "image" | "file"))?;
    let s = |k: &str| b.get(k).and_then(Value::as_str);
    let mime = s("mime_type");
    let (kind, data, url) = match s("source_type") {
        Some("base64") => ("base64", s("data"), None),
        Some("url") => ("url", None, s("url")),
        Some(_) => return None,
        None if s("base64").is_some() => ("base64", s("base64"), None),
        None => ("url", None, s("url")),
    };
    if ty == "file" && mime == Some("text/plain") && kind == "base64" {
        let src = json!({"type": "text", "media_type": "text/plain", "data": data.unwrap_or("")});
        return Some(json!({"type": "document", "source": src}));
    }
    let mut out = Map::new();
    out.insert(
        "type".into(),
        json!(if ty == "image" { "image" } else { "document" }),
    );
    out.insert("source".into(), source(kind, mime, data, url)?);
    if let Some(c) = b.get("cache_control") {
        out.insert("cache_control".into(), c.clone());
    }
    Some(Value::Object(out))
}

/// One content block as the wire takes it. Provider-native blocks go through unchanged apart
/// from the streaming bookkeeping (`index`, `partial_json`), which is never sent.
fn block(b: &Value, ids: &mut IdMap) -> Option<Value> {
    let Some(o) = b.as_object() else {
        return b
            .as_str()
            .filter(|t| !t.is_empty())
            .map(|t| json!({"type": "text", "text": t}));
    };
    let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
    match ty {
        "text" => {
            let t = o.get("text").and_then(Value::as_str).unwrap_or("");
            (!t.is_empty())
                .then(|| Value::Object(keep(o, &["type", "text", "cache_control", "citations"])))
        }
        "image_url" => {
            let url = o
                .get("image_url")
                .and_then(|u| u.get("url").or(Some(u)))
                .and_then(Value::as_str)?;
            let src = match data_url(url) {
                Some((mime, d)) => json!({"type": "base64", "media_type": mime, "data": d}),
                None => json!({"type": "url", "url": url}),
            };
            Some(json!({"type": "image", "source": src}))
        }
        "image" | "file" if !o.contains_key("source") => data_block(o),
        "thinking" => Some(Value::Object(keep(
            o,
            &["type", "thinking", "signature", "cache_control"],
        ))),
        "redacted_thinking" => Some(Value::Object(keep(o, &["type", "data", "cache_control"]))),
        "tool_use" => {
            let mut m = keep(o, &["type", "id", "name", "input", "cache_control"]);
            if let Some(id) = o.get("id").and_then(Value::as_str) {
                m.insert("id".into(), json!(ids.wire(id)));
            }
            if o.get("input")
                .is_none_or(|i| i.as_object().is_some_and(Map::is_empty))
                && let Some(parsed) = o
                    .get("partial_json")
                    .and_then(Value::as_str)
                    .and_then(|p| serde_json::from_str::<Value>(p).ok())
            {
                m.insert("input".into(), parsed);
            }
            Some(Value::Object(m))
        }
        "tool_result" => {
            let mut m = o.clone();
            m.shift_remove("index");
            if let Some(id) = o.get("tool_use_id").and_then(Value::as_str) {
                m.insert("tool_use_id".into(), json!(ids.wire(id)));
            }
            Some(Value::Object(m))
        }
        _ => {
            let mut m = o.clone();
            m.shift_remove("index");
            m.shift_remove("partial_json");
            Some(Value::Object(m))
        }
    }
}

fn keep(o: &Map<String, Value>, keys: &[&str]) -> Map<String, Value> {
    o.iter()
        .filter(|(k, _)| keys.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn blocks(content: &Value, ids: &mut IdMap) -> Vec<Value> {
    match content {
        Value::String(s) => block(&json!(s), ids).into_iter().collect(),
        Value::Array(a) => a.iter().filter_map(|b| block(b, ids)).collect(),
        _ => Vec::new(),
    }
}

fn tool_use_from_call(c: &Value, ids: &mut IdMap) -> Value {
    let id = c.get("id").and_then(Value::as_str).unwrap_or("");
    let input = c.get("args").cloned().unwrap_or(json!({}));
    json!({"type": "tool_use", "id": ids.wire(id), "name": c.get("name"), "input": input})
}

fn ai_blocks(m: &Value, ids: &mut IdMap) -> Vec<Value> {
    let calls: Vec<&Value> = m
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .collect();
    let mut used = vec![false; calls.len()];
    let mut out = Vec::new();
    for b in blocks(m.get("content").unwrap_or(&Value::Null), ids) {
        if b["type"] == "tool_use" {
            // a tool call with the same id replaces the content block (it holds the parsed arguments)
            let wire_id = b["id"].as_str().map(String::from);
            let found = calls
                .iter()
                .position(|c| c.get("id").and_then(Value::as_str).map(|i| ids.wire(i)) == wire_id);
            if let Some(i) = found {
                used[i] = true;
                out.push(tool_use_from_call(calls[i], ids));
                continue;
            }
        }
        out.push(b);
    }
    for (c, u) in calls.iter().zip(used) {
        if !u {
            out.push(tool_use_from_call(c, ids));
        }
    }
    out
}

fn tool_result(m: &Value, ids: &mut IdMap) -> Value {
    let id = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
    let content = match m.get("content") {
        Some(Value::Array(a)) => Value::Array(a.iter().filter_map(|b| block(b, ids)).collect()),
        _ => json!(content_text(m)),
    };
    let mut r = json!({"type": "tool_result", "tool_use_id": ids.wire(id), "content": content});
    if m.get("status").and_then(Value::as_str) == Some("error") {
        r["is_error"] = json!(true);
    }
    json!({"role": "user", "content": [r]})
}

/// What can go out: the API rejects a thinking block without its signature (a reply cut off
/// mid-thinking), redacted thinking without data and an empty text block, and a message left
/// with no content; any of them would fail every later request.
fn sendable(b: &Value) -> bool {
    match b.get("type").and_then(Value::as_str) {
        Some("thinking") => b
            .get("signature")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        Some("redacted_thinking") => b
            .get("data")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        Some("text") => b
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        _ => true,
    }
}

fn as_blocks(content: &Value) -> Vec<Value> {
    match content {
        Value::Array(a) => a.clone(),
        Value::String(s) if !s.is_empty() => vec![json!({"type": "text", "text": s})],
        _ => Vec::new(),
    }
}

/// `_format_messages`: the system prompt and the alternating messages of a conversation.
pub fn format_messages(msgs: &[Value]) -> Result<Wired, Fail> {
    let lead = msgs.iter().take_while(|m| msg_type(m) == "system").count();
    let system = system_param(&msgs[..lead]);
    let mut ids = IdMap::default();
    let mut wired: Vec<Value> = Vec::new();
    for m in &msgs[lead..] {
        let one = match msg_type(m) {
            "human" => {
                json!({"role": "user", "content": blocks(m.get("content").unwrap_or(&Value::Null), &mut ids)})
            }
            "ai" => json!({"role": "assistant", "content": ai_blocks(m, &mut ids)}),
            "tool" => tool_result(m, &mut ids),
            "system" => {
                return Err(fail(
                    "ValueError",
                    "Received multiple non-consecutive system messages.",
                ));
            }
            other => return Err(fail("TypeError", format!("Got unknown type {other}"))),
        };
        let role = one["role"].as_str().unwrap_or("user").to_string();
        let kept: Vec<Value> = as_blocks(&one["content"])
            .into_iter()
            .filter(sendable)
            .collect();
        if kept.is_empty() {
            continue;
        }
        match wired.last_mut() {
            Some(last) if last["role"] == json!(role) => {
                if let Some(a) = last["content"].as_array_mut() {
                    a.extend(kept);
                }
            }
            _ => wired.push(json!({"role": role, "content": kept})),
        }
    }
    // the results of parallel calls come first in the user message that answers them
    for m in wired.iter_mut().filter(|m| m["role"] == "user") {
        if let Some(a) = m["content"].as_array_mut() {
            a.sort_by_key(|b| b["type"] != "tool_result");
        }
    }
    Ok(Wired {
        system,
        messages: wired,
    })
}

fn system_param(sys: &[Value]) -> Option<Value> {
    if sys.is_empty() {
        return None;
    }
    let mut ids = IdMap::default();
    if sys
        .iter()
        .all(|m| m.get("content").is_some_and(Value::is_string))
    {
        let text: Vec<String> = sys
            .iter()
            .map(content_text)
            .filter(|t| !t.is_empty())
            .collect();
        return (!text.is_empty()).then(|| json!(text.join("\n")));
    }
    let blocks: Vec<Value> = sys
        .iter()
        .flat_map(|m| blocks(m.get("content").unwrap_or(&Value::Null), &mut ids))
        .collect();
    (!blocks.is_empty()).then_some(Value::Array(blocks))
}

/// A tool as the wire takes it.
pub fn tool_json(t: &ToolSpec, eager_input_streaming: bool) -> Value {
    let schema = match &t.parameters {
        Value::Object(o) if !o.is_empty() => t.parameters.clone(),
        _ => json!({"type": "object", "properties": {}}),
    };
    let mut v = json!({"name": t.name, "description": t.description, "input_schema": schema});
    if eager_input_streaming {
        v["eager_input_streaming"] = json!(true);
    }
    v
}

/// `tool_choice` (`auto`, `any`/`required`, `none`, a tool name, or a ready object) with
/// `parallel_tool_calls=false` as `disable_parallel_tool_use`. `None`: nothing to send.
pub fn tool_choice(choice: Option<&Value>, parallel: Option<bool>) -> Option<Value> {
    let mut c = match choice {
        None | Some(Value::Null) if parallel == Some(false) => json!({"type": "auto"}),
        None | Some(Value::Null) => return None,
        Some(Value::Object(o)) => Value::Object(o.clone()),
        Some(Value::Bool(true)) => json!({"type": "any"}),
        Some(Value::Bool(false)) => return None,
        Some(Value::String(s)) => match s.as_str() {
            "auto" => json!({"type": "auto"}),
            "any" | "required" => json!({"type": "any"}),
            "none" => json!({"type": "none"}),
            name => json!({"type": "tool", "name": name}),
        },
        Some(_) => return None,
    };
    if parallel == Some(false) && c["type"] != "none" {
        c["disable_parallel_tool_use"] = json!(true);
    }
    Some(c)
}

fn cacheable(m: &Value) -> bool {
    let Some(c) = m
        .get("content")
        .and_then(Value::as_array)
        .filter(|c| !c.is_empty())
    else {
        return false;
    };
    let last = &c[c.len() - 1];
    matches!(m["role"].as_str(), Some("user" | "assistant"))
        && !matches!(
            last["type"].as_str(),
            Some("thinking" | "redacted_thinking")
        )
        && !(last["type"] == "text" && last["text"].as_str().is_none_or(str::is_empty))
        && last.get("cache_control").is_none()
}

/// Messages that get an explicit prompt-cache breakpoint: where each of the last requests ended.
///
/// The top-level automatic breakpoint caches every request whole, but a read only finds an entry
/// written at an earlier breakpoint within about 20 blocks. When the history is edited near its
/// end, the last request's entry no longer matches and the edit is usually further back than
/// that, so the whole prefix would be written again at the cache-write price. A breakpoint where
/// each earlier request ended leaves an entry from before the edit. Breakpoints already in the
/// messages count against the API's limit, as do the `reserved` ones (1 with a top-level
/// `cache_control`).
pub fn cache_points(ends: &[usize], msgs: &[Value], reserved: usize) -> Vec<usize> {
    let used = msgs
        .iter()
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|b| b.get("cache_control").is_some())
        .count();
    let limit = CACHE_BREAKPOINTS.saturating_sub(reserved + used);
    let mut sorted = ends.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    sorted.dedup();
    let mut points: Vec<usize> = Vec::new();
    for end in sorted {
        if points.len() >= limit {
            break;
        }
        // the final message has the automatic breakpoint
        let Some(mut i) = end
            .checked_sub(1)
            .map(|e| e.min(msgs.len().saturating_sub(2)))
            .filter(|_| msgs.len() >= 2)
        else {
            continue;
        };
        loop {
            if cacheable(&msgs[i]) {
                if !points.contains(&i) {
                    points.push(i);
                }
                break;
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
    points.sort_unstable();
    points
}

/// `msgs` with an ephemeral breakpoint on the last block of each message in `points`.
pub fn mark_cache_points(msgs: &mut [Value], points: &[usize]) {
    for &i in points {
        if let Some(last) = msgs
            .get_mut(i)
            .and_then(|m| m["content"].as_array_mut())
            .and_then(|c| c.last_mut())
        {
            last["cache_control"] = json!({"type": "ephemeral"});
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn human(t: &str) -> Value {
        json!({"type": "human", "content": t})
    }

    fn ai_calls(calls: &[(&str, &str)]) -> Value {
        let calls: Vec<Value> = calls
            .iter()
            .map(
                |(id, name)| json!({"id": id, "name": name, "args": {"x": 1}, "type": "tool_call"}),
            )
            .collect();
        json!({"type": "ai", "content": "", "tool_calls": calls})
    }

    fn tool(id: &str, text: &str) -> Value {
        json!({"type": "tool", "content": text, "tool_call_id": id, "status": "success"})
    }

    #[test]
    fn the_leading_system_messages_become_the_system_parameter() {
        let w = format_messages(&[
            json!({"type": "system", "content": "a"}),
            json!({"type": "system", "content": "b"}),
            human("hi"),
        ])
        .unwrap();
        assert_eq!(w.system, Some(json!("a\nb")));
        assert_eq!(
            w.messages,
            [json!({"role": "user", "content": [{"type": "text", "text": "hi"}]})]
        );
        let e = format_messages(&[human("hi"), json!({"type": "system", "content": "late"})])
            .unwrap_err();
        assert_eq!(e.kind(), "ValueError");
        let marked = json!({"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}});
        let blocks =
            format_messages(&[json!({"type": "system", "content": [marked]}), human("x")]).unwrap();
        assert_eq!(
            blocks.system.unwrap()[0]["cache_control"],
            json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn parallel_tool_results_go_out_in_one_user_message_after_the_calls() {
        let w = format_messages(&[
            human("go"),
            ai_calls(&[("c1", "bash"), ("c2", "bash")]),
            tool("c1", "one"),
            tool("c2", "two"),
            human("next"),
        ])
        .unwrap();
        assert_eq!(w.messages.len(), 3);
        let results = w.messages[2]["content"].as_array().unwrap();
        let types: Vec<&str> = results
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, ["tool_result", "tool_result", "text"]);
        assert_eq!(
            (
                results[0]["tool_use_id"].as_str(),
                results[1]["tool_use_id"].as_str()
            ),
            (Some("c1"), Some("c2"))
        );
        assert_eq!(
            w.messages[1]["content"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|b| b["type"] == "tool_use")
                .count(),
            2
        );
    }

    #[test]
    fn thinking_blocks_are_kept_verbatim_and_an_unsigned_one_is_not_sent() {
        let ai = json!({"type": "ai", "content": [
            {"type": "thinking", "thinking": "hmm", "signature": "sig", "index": 0},
            {"type": "thinking", "thinking": "cut off", "signature": ""},
            {"type": "redacted_thinking", "data": "xyz"},
            {"type": "text", "text": "done", "index": 3},
        ]});
        let w = format_messages(&[human("q"), ai]).unwrap();
        assert_eq!(
            w.messages[1]["content"],
            json!([
                {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                {"type": "redacted_thinking", "data": "xyz"},
                {"type": "text", "text": "done"},
            ])
        );
        let only_unsigned = json!({"type": "ai", "content": [{"type": "thinking", "thinking": "x", "signature": ""}]});
        assert_eq!(
            format_messages(&[human("q"), only_unsigned])
                .unwrap()
                .messages
                .len(),
            1
        );
    }

    #[test]
    fn a_tool_call_replaces_the_streamed_tool_use_block_with_the_same_id() {
        let ai = json!({"type": "ai",
        "content": [
            {"type": "text", "text": "ok"},
            {"type": "tool_use", "id": "t1", "name": "f", "input": {}, "partial_json": "{\"a\":", "index": 1}
        ],
        "tool_calls": [
            {"id": "t1", "name": "f", "args": {"a": 2}, "type": "tool_call"},
            {"id": "t2", "name": "g", "args": {}, "type": "tool_call"}
        ]});
        let w = format_messages(&[human("q"), ai]).unwrap();
        assert_eq!(
            w.messages[1]["content"],
            json!([
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 2}},
                {"type": "tool_use", "id": "t2", "name": "g", "input": {}},
            ])
        );
    }

    #[test]
    fn a_tool_id_outside_the_allowed_set_is_mapped_the_same_for_call_and_result() {
        let raw = "call|abc/def+ghi==";
        let w = format_messages(&[human("q"), ai_calls(&[(raw, "f")]), tool(raw, "r")]).unwrap();
        let use_id = w.messages[1]["content"][0]["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            use_id.len() <= 64
                && use_id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "{use_id}"
        );
        assert_eq!(w.messages[2]["content"][0]["tool_use_id"], json!(use_id));
        assert_ne!(
            use_id,
            format_messages(&[human("q"), ai_calls(&[("call|abc/def+ghi=!", "f")])])
                .unwrap()
                .messages[1]["content"][0]["id"]
                .as_str()
                .unwrap()
        );
    }

    #[test]
    fn images_and_an_error_result_take_the_wire_shapes() {
        let h = json!({"type": "human", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            {"type": "image", "base64": "QUJD", "mime_type": "image/jpeg"},
        ]});
        let call = json!({"type": "ai", "content": "", "tool_calls": [{"id": "a", "name": "f", "args": {}}]});
        let failed =
            json!({"type": "tool", "content": "boom", "tool_call_id": "a", "status": "error"});
        let w = format_messages(&[h, call, failed]).unwrap();
        let c = &w.messages[0]["content"];
        assert_eq!(
            c[1]["source"],
            json!({"type": "base64", "media_type": "image/png", "data": "QUJD"})
        );
        assert_eq!(
            c[2]["source"],
            json!({"type": "url", "url": "https://example.com/a.png"})
        );
        assert_eq!(
            c[3]["source"],
            json!({"type": "base64", "media_type": "image/jpeg", "data": "QUJD"})
        );
        assert_eq!(w.messages[2]["content"][0]["is_error"], json!(true));
    }

    #[test]
    fn tool_choice_and_parallel_calls() {
        assert_eq!(tool_choice(None, None), None);
        assert_eq!(
            tool_choice(None, Some(false)),
            Some(json!({"type": "auto", "disable_parallel_tool_use": true}))
        );
        assert_eq!(
            tool_choice(Some(&json!("required")), None),
            Some(json!({"type": "any"}))
        );
        assert_eq!(
            tool_choice(Some(&json!("get_weather")), Some(false)),
            Some(json!({"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}))
        );
        assert_eq!(
            tool_choice(Some(&json!("none")), Some(false)),
            Some(json!({"type": "none"}))
        );
    }

    fn text_msg(role: &str, t: &str) -> Value {
        json!({"role": role, "content": [{"type": "text", "text": t}]})
    }

    #[test]
    fn cache_breakpoints_sit_where_earlier_requests_ended_never_on_the_last_message_or_thinking() {
        let msgs = vec![
            text_msg("user", "a"),
            json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "t", "signature": "s"}]}),
            text_msg("user", "b"),
            text_msg("user", "c"),
        ];
        assert_eq!(cache_points(&[2, 3, 4], &msgs, 1), [0, 2]);
        // breakpoints already in the messages count against the limit
        let mut used = msgs.clone();
        mark_cache_points(&mut used, &[0]);
        assert_eq!(cache_points(&[2, 3, 4], &used, 1), [2]);
        assert_eq!(
            used[0]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(cache_points(&[1], &msgs[..1], 1).is_empty());
    }
}
