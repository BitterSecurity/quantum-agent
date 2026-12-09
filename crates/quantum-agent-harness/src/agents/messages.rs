//! Python text forms and LangChain helpers the harness needs byte-for-byte: `json.dumps`
//! (ASCII), `xml.sax.saxutils.escape`/`quoteattr`, `datetime.now(UTC).isoformat()`,
//! `count_tokens_approximately`, `get_buffer_string(format="xml")`, message accessors.

use std::time::{SystemTime, UNIX_EPOCH};

use quantum_agent::pycompat::py_repr;
use quantum_agent_llm::messages;
use serde_json::{Map, Value, json};

/// `json.dumps(v)` with the defaults: `ensure_ascii=True`, `", "` / `": "` separators.
pub fn json_dumps_ascii(v: &Value) -> String {
    let mut out = String::new();
    dump(v, &mut out);
    out
}

/// `json.dumps(v)` of a dict given as (key, value) pairs, without building the dict.
pub fn json_dumps_ascii_entries<'a>(
    entries: impl IntoIterator<Item = (&'a str, &'a Value)>,
) -> String {
    let mut out = String::new();
    out.push('{');
    for (i, (k, x)) in entries.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        dump_str(k, &mut out);
        out.push_str(": ");
        dump(x, &mut out);
    }
    out.push('}');
    out
}

fn dump_str(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.reserve(s.len() + 2);
    out.push('"');
    // runs of printable ASCII other than `"` and `\` are copied as they are
    let b = s.as_bytes();
    let (mut i, mut last) = (0, 0);
    while i < b.len() {
        let c = b[i];
        if (0x20..=0x7e).contains(&c) && c != b'"' && c != b'\\' {
            i += 1;
            continue;
        }
        out.push_str(&s[last..i]);
        let ch = s[i..].chars().next().unwrap_or_default();
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str("\\u");
                    for sh in [12, 8, 4, 0] {
                        out.push(HEX[(*u >> sh & 0xf) as usize] as char);
                    }
                }
            }
        }
        i += ch.len_utf8();
        last = i;
    }
    out.push_str(&s[last..]);
    out.push('"');
}

fn dump(v: &Value, out: &mut String) {
    match v {
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_str(k, out);
                out.push_str(": ");
                dump(x, out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out);
            }
            out.push(']');
        }
        Value::String(s) => dump_str(s, out),
        other => out.push_str(&quantum_agent::pycompat::py_json_dumps(other)),
    }
}

/// `len(s)` (code points).
pub fn plen(s: &str) -> usize {
    s.chars().count()
}

/// `xml.sax.saxutils.escape`.
pub fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('>', "&gt;")
        .replace('<', "&lt;")
}

/// `xml.sax.saxutils.quoteattr`.
pub fn quoteattr(s: &str) -> String {
    let d = xml_escape(s)
        .replace('\n', "&#10;")
        .replace('\r', "&#13;")
        .replace('\t', "&#9;");
    if d.contains('"') {
        if d.contains('\'') {
            format!("\"{}\"", d.replace('"', "&quot;"))
        } else {
            format!("'{d}'")
        }
    } else {
        format!("\"{d}\"")
    }
}

/// `datetime.now(UTC).isoformat()`: `2026-11-23T01:18:45.886668+00:00`.
pub fn iso_now() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs() as i64;
    let micros = d.subsec_micros();
    let days = secs.div_euclid(86400);
    let tod = secs.rem_euclid(86400);
    // civil_from_days (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dd = doy - (153 * mp + 2) / 5 + 1;
    let mm = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mm <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{mm:02}-{dd:02}T{:02}:{:02}:{:02}.{micros:06}+00:00",
        tod / 3600,
        tod % 3600 / 60,
        tod % 60
    )
}

/// pydantic's default field title: `name.title().replace("_", " ")`.
pub fn field_title(name: &str) -> String {
    let mut out = String::new();
    let mut prev_alpha = false;
    for c in name.chars() {
        if c.is_alphabetic() {
            if prev_alpha {
                out.extend(c.to_lowercase())
            } else {
                out.extend(c.to_uppercase())
            }
            prev_alpha = true;
        } else {
            out.push(if c == '_' { ' ' } else { c });
            prev_alpha = false;
        }
    }
    out
}

fn sorted_obj(o: &Map<String, Value>) -> Map<String, Value> {
    let mut keys: Vec<&String> = o.keys().collect();
    keys.sort();
    keys.into_iter()
        .map(|k| (k.clone(), o[k].clone()))
        .collect()
}

/// A tool's `tool_call_schema` as pydantic renders it (what `count_tokens_approximately`
/// serializes), derived from the model-facing schema: each property gets its field title and
/// its keys sorted; the schema's own `title`/`description` are dropped.
pub fn pydantic_params(model_facing: &Value) -> Value {
    let Some(o) = model_facing.as_object() else {
        return model_facing.clone();
    };
    let mut out = Map::new();
    if let Some(Value::Object(props)) = o.get("properties") {
        let mut p = Map::new();
        for (k, v) in props {
            let mut f = v.as_object().cloned().unwrap_or_default();
            f.entry("title").or_insert_with(|| json!(field_title(k)));
            p.insert(k.clone(), Value::Object(sorted_obj(&f)));
        }
        out.insert("properties".into(), Value::Object(p));
    }
    for k in ["required", "type"] {
        if let Some(v) = o.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    out.entry("type").or_insert(json!("object"));
    Value::Object(out)
}

/// The tool of a token count: `{"name", "description", "parameters"}`.
#[derive(Clone, Debug)]
pub struct CountTool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl CountTool {
    /// Characters of `json.dumps({"name", "description", "parameters"})`.
    pub fn json_chars(&self) -> usize {
        plen(&json_dumps_ascii(
            &json!({"name": self.name, "description": self.description, "parameters": self.parameters}),
        ))
    }
}

fn msg_role(m: &Value) -> String {
    match messages::msg_type(m) {
        "ai" => "assistant".into(),
        "human" => "user".into(),
        "tool" => "tool".into(),
        "system" => m
            .pointer("/additional_kwargs/__openai_role__")
            .and_then(Value::as_str)
            .unwrap_or("system")
            .into(),
        "function" => "function".into(),
        other => m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or(other)
            .into(),
    }
}

/// `repr(message.tool_calls)`: the tool calls as LangChain `ToolCall` dicts.
pub fn tool_calls_repr(m: &Value) -> String {
    let calls: Vec<Value> = messages::tool_calls(m)
        .iter()
        .map(|c| c.to_json())
        .collect();
    py_repr(&Value::Array(calls))
}

/// `count_tokens_approximately(messages, tools=…, use_usage_metadata_scaling=…)` with the
/// defaults (4 chars/token, 3 extra tokens/message, names counted, 85 tokens/image).
pub fn count_tokens_approximately(
    msgs: &[Value],
    tools: Option<&[CountTool]>,
    scaling: bool,
) -> i64 {
    let cpt = 4.0f64;
    let mut count = 0.0f64;
    if let Some(ts) = tools.filter(|t| !t.is_empty()) {
        let chars: usize = ts.iter().map(CountTool::json_chars).sum();
        count += (chars as f64 / cpt).ceil();
    }
    let mut provider: Option<Option<String>> = None;
    let mut invalid = false;
    let mut last_total: Option<i64> = None;
    let mut approx_at_last: Option<f64> = None;
    for m in msgs {
        let mut chars = 0usize;
        match m.get("content") {
            Some(Value::String(s)) => chars += plen(s),
            Some(Value::Array(blocks)) => {
                for b in blocks {
                    match b {
                        Value::String(s) => chars += plen(s),
                        Value::Object(o) => {
                            match o.get("type").and_then(Value::as_str).unwrap_or("") {
                                "image" | "image_url" => count += 85.0,
                                "text" => {
                                    chars +=
                                        plen(o.get("text").and_then(Value::as_str).unwrap_or(""))
                                }
                                _ => chars += plen(&py_repr(b)),
                            }
                        }
                        other => chars += plen(&py_repr(other)),
                    }
                }
            }
            Some(other) => chars += plen(&py_repr(other)),
            None => {}
        }
        let is_ai = messages::is_ai(m);
        if is_ai
            && !m.get("content").is_some_and(Value::is_array)
            && !messages::tool_calls(m).is_empty()
        {
            chars += plen(&tool_calls_repr(m));
        }
        if messages::is_tool(m) {
            chars += plen(m.get("tool_call_id").and_then(Value::as_str).unwrap_or(""));
        }
        chars += plen(&msg_role(m));
        if let Some(n) = m
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
        {
            chars += plen(n);
        }
        count += (chars as f64 / cpt).ceil();
        count += 3.0;
        if scaling && is_ai {
            let mp = m
                .pointer("/response_metadata/model_provider")
                .and_then(Value::as_str)
                .map(String::from);
            match &provider {
                None => provider = Some(mp),
                Some(p) if *p != mp => invalid = true,
                _ => {}
            }
            if let Some(t) = m
                .pointer("/usage_metadata/total_tokens")
                .and_then(Value::as_i64)
            {
                last_total = Some(t);
                approx_at_last = Some(count);
            }
        }
    }
    if scaling
        && msgs.len() > 1
        && !invalid
        && matches!(provider, Some(Some(_)))
        && let (Some(t), Some(a)) = (last_total, approx_at_last)
        && a > 0.0
    {
        count *= (t as f64 / a).clamp(1.0, 1.25);
    }
    count.ceil() as i64
}

/// `message.text`: string content, or the text blocks joined.
pub fn msg_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| match p {
                Value::String(s) => Some(s.clone()),
                Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => {
                    o.get("text").and_then(Value::as_str).map(String::from)
                }
                _ => None,
            })
            .collect(),
        _ => String::new(),
    }
}

/// `_has_base64_data`.
fn has_base64_data(b: &Value) -> bool {
    if b.get("base64").is_some_and(quantum_agent::pycompat::truthy) {
        return true;
    }
    if let Some(Value::String(u)) = b.get("url")
        && u.starts_with("data:")
    {
        return true;
    }
    matches!(b.get("image_url").and_then(|i| i.get("url")), Some(Value::String(u)) if u.starts_with("data:"))
}

/// `_truncate` (500 characters, then `...`).
fn truncate500(s: &str) -> String {
    match s.char_indices().nth(500) {
        None => s.to_string(),
        Some((i, _)) => format!("{}...", &s[..i]),
    }
}

/// `_format_content_block_xml`: a content block in the XML history (`None`: skipped).
pub fn format_block_xml(b: &Value) -> Option<String> {
    if has_base64_data(b) {
        return None;
    }
    let st = |k: &str| b.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
    let media = |tag: &str| -> Option<String> {
        if let Some(u) = st("url") {
            return Some(format!("<{tag} url={} />", quoteattr(u)));
        }
        st("file_id").map(|f| format!("<{tag} file_id={} />", quoteattr(f)))
    };
    let pystr = |v: Option<&Value>| match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) if !quantum_agent::pycompat::truthy(other) => String::new(),
        Some(other) => quantum_agent::pycompat::py_repr(other),
    };
    match b.get("type").and_then(Value::as_str).unwrap_or("") {
        "text" => st("text").map(xml_escape),
        "reasoning" => st("reasoning").map(|r| format!("<reasoning>{}</reasoning>", xml_escape(r))),
        "image" => media("image"),
        "image_url" => match b.get("image_url").and_then(|i| i.get("url")) {
            Some(Value::String(u)) if !u.is_empty() && !u.starts_with("data:") => {
                Some(format!("<image url={} />", quoteattr(u)))
            }
            _ => None,
        },
        "audio" => media("audio"),
        "video" => media("video"),
        "text-plain" => st("text").map(|t| xml_escape(&truncate500(t))),
        "server_tool_call" => {
            let args = quantum_agent::pycompat::py_json_dumps(b.get("args").unwrap_or(&json!({})));
            Some(format!(
                "<server_tool_call id={} name={}>{}</server_tool_call>",
                quoteattr(&pystr(b.get("id"))),
                quoteattr(&pystr(b.get("name"))),
                xml_escape(&truncate500(&args))
            ))
        }
        "server_tool_result" => {
            let out = b
                .get("output")
                .filter(|o| quantum_agent::pycompat::truthy(o))
                .map(|o| xml_escape(&truncate500(&quantum_agent::pycompat::py_json_dumps(o))))
                .unwrap_or_default();
            Some(format!(
                "<server_tool_result tool_call_id={} status={}>{out}</server_tool_result>",
                quoteattr(&pystr(b.get("tool_call_id"))),
                quoteattr(&pystr(b.get("status")))
            ))
        }
        _ => None,
    }
}

/// `get_buffer_string(messages, format="xml")`.
pub fn buffer_string_xml(msgs: &[Value]) -> String {
    let mut out = Vec::new();
    for m in msgs {
        let ty = match messages::msg_type(m) {
            "human" => "human".to_string(),
            "ai" => "ai".into(),
            "system" => "system".into(),
            "function" => "function".into(),
            "tool" => "tool".into(),
            other => m
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or(other)
                .to_string(),
        };
        let mut parts = Vec::new();
        match m.get("content") {
            Some(Value::String(s)) if !s.is_empty() => parts.push(xml_escape(s)),
            Some(Value::Array(blocks)) => {
                for b in blocks {
                    match b {
                        Value::String(s) if !s.is_empty() => parts.push(xml_escape(s)),
                        Value::Object(_) => {
                            if let Some(f) = format_block_xml(b) {
                                parts.push(f);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        let calls = messages::tool_calls(m);
        if messages::is_ai(m) && !calls.is_empty() {
            let mut lines = vec![format!("<message type={}>", quoteattr(&ty))];
            if !parts.is_empty() {
                lines.push(format!("  <content>{}</content>", parts.join(" ")));
            }
            for c in &calls {
                let id = c.id_str();
                let id = if plen(id) > 64 {
                    format!("{}...", id.chars().take(64).collect::<String>())
                } else {
                    id.to_string()
                };
                lines.push(format!(
                    "  <tool_call id={} name={}>{}</tool_call>",
                    quoteattr(&id),
                    quoteattr(&c.name),
                    xml_escape(&quantum_agent::pycompat::py_json_dumps(&c.args))
                ));
            }
            lines.push("</message>".into());
            out.push(lines.join("\n"));
        } else {
            out.push(format!(
                "<message type={}>{}</message>",
                quoteattr(&ty),
                parts.join(" ")
            ));
        }
    }
    out.join("\n")
}

/// A message dict: the BaseMessage fields every message has.
pub fn message(ty: &str, content: Value) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("type".into(), json!(ty));
    m.insert("content".into(), content);
    m.insert("additional_kwargs".into(), json!({}));
    m.insert("response_metadata".into(), json!({}));
    m
}

/// `ToolMessage(content, name=…, tool_call_id=…, status=…)`.
pub fn tool_message(
    content: impl Into<Value>,
    tool_call_id: &str,
    name: Option<&str>,
    status: &str,
) -> Value {
    let mut m = message("tool", content.into());
    m.insert("tool_call_id".into(), json!(tool_call_id));
    if let Some(n) = name {
        m.insert("name".into(), json!(n));
    }
    m.insert("status".into(), json!(status));
    Value::Object(m)
}

/// `add_notification_metadata(message, source=…, data=…)`.
pub fn with_notification(mut m: Value, source: &str, data: Option<Value>) -> Value {
    if let Some(ak) = m
        .get_mut("additional_kwargs")
        .and_then(Value::as_object_mut)
    {
        ak.remove("lc_source");
        ak.remove("lc_data");
        ak.insert("lc_source".into(), json!(source));
        if let Some(d) = data {
            ak.insert("lc_data".into(), d);
        }
    }
    m
}

/// `message.content_blocks` (langchain-core 1.x) for the messages a sub-agent returns: string
/// content as one text block (none when empty), list items as standard blocks (a string as text,
/// an OpenAI `image_url` as an image), then an AI message's tool calls.
pub fn content_blocks(m: &Value) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    match m.get("content") {
        Some(Value::String(t)) if !t.is_empty() => out.push(json!({"type": "text", "text": t})),
        Some(Value::Array(items)) => {
            for item in items {
                match item {
                    Value::String(t) => out.push(json!({"type": "text", "text": t})),
                    Value::Object(o) => match o.get("type").and_then(Value::as_str) {
                        Some("image_url") => {
                            let url = o
                                .get("image_url")
                                .and_then(|u| u.get("url").or(Some(u)))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let id = format!("lc_{}", uuid::Uuid::new_v4());
                            if let Some(rest) = url.strip_prefix("data:")
                                && let Some((mime, data)) = rest.split_once(";base64,")
                            {
                                out.push(json!({"type": "image", "id": id, "base64": data, "mime_type": mime}));
                            } else {
                                out.push(json!({"type": "image", "id": id, "url": url}));
                            }
                        }
                        Some(_) => out.push(item.clone()),
                        None => out.push(json!({"type": "non_standard", "value": item})),
                    },
                    other => out.push(json!({"type": "non_standard", "value": other})),
                }
            }
        }
        _ => {}
    }
    if quantum_agent_llm::messages::is_ai(m) {
        for c in m
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let id = c.get("id").cloned().unwrap_or(Value::Null);
            if out.iter().any(|b| {
                b.get("type").and_then(Value::as_str) == Some("tool_call")
                    && b.get("id") == Some(&id)
            }) {
                continue;
            }
            out.push(json!({"type": "tool_call", "id": id, "name": c.get("name").cloned().unwrap_or(Value::Null), "args": c.get("args").cloned().unwrap_or(json!({}))}));
        }
    }
    out
}

/// A state value as a message list.
pub fn msg_list(v: Option<&Value>) -> Vec<Value> {
    v.map(messages::as_list).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_ascii() {
        assert_eq!(
            json_dumps_ascii(&json!({"a": "é—x", "b": [1, null]})),
            "{\"a\": \"\\u00e9\\u2014x\", \"b\": [1, null]}"
        );
    }

    #[test]
    fn titles() {
        assert_eq!(field_title("file_path"), "File Path");
        assert_eq!(field_title("subagent_type"), "Subagent Type");
    }

    #[test]
    fn quote() {
        assert_eq!(quoteattr("ai"), "\"ai\"");
        assert_eq!(quoteattr("a\"b"), "'a\"b'");
    }
}
