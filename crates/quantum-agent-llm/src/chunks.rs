//! Chunk and message-dict helpers shared by the provider wires: Python truthiness, the
//! `AIMessageChunk` skeletons, `AIMessageChunk + AIMessageChunk` (`add_ai_message_chunks`) and
//! `message_chunk_to_message`. No HTTP: compiled with or without a provider feature.

use serde_json::{Map, Value, json};

use crate::pyjson;
use quantum_agent::errors::{Fail, fail};

/// Python truthiness of a JSON value.
#[cfg(feature = "openai")]
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `json.dumps(v, separators=(",", ":"))`.
#[cfg(feature = "openai")]
pub(crate) fn compact_json(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

#[cfg(feature = "openai")]
pub(crate) fn closing_chunk(id: &str, content: Value) -> Value {
    json!({
        "content": content, "additional_kwargs": {}, "response_metadata": {}, "type": "AIMessageChunk", "name": null,
        "id": id, "tool_calls": [], "invalid_tool_calls": [], "usage_metadata": null, "tool_call_chunks": [],
        "chunk_position": "last"
    })
}

static EMPTY_CHUNK: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    json!({
        "content": "", "additional_kwargs": {}, "response_metadata": {}, "type": "AIMessageChunk", "name": null,
        "id": null, "tool_calls": [], "invalid_tool_calls": [], "usage_metadata": null, "tool_call_chunks": [], "chunk_position": null
    })
});

pub(crate) fn empty_chunk(id: &str) -> Value {
    let mut c = EMPTY_CHUNK.clone();
    *slot(&mut c, "id") = Value::String(id.to_string());
    c
}

/// `&mut v[key]` without allocating `key` when the object has it (`IndexMut` builds a `String`
/// for every lookup). A missing key or a non-object takes `IndexMut` itself: inserted at the
/// end, Null made an object, any other value a panic.
pub(crate) fn slot<'a>(v: &'a mut Value, key: &str) -> &'a mut Value {
    if v.as_object().is_some_and(|o| o.contains_key(key)) {
        return v
            .as_object_mut()
            .and_then(|o| o.get_mut(key))
            .expect("checked");
    }
    &mut v[key]
}

/// The chunk reaches `emit` before a merge error is returned, so the stream still shows the
/// chunk that failed to merge.
pub(crate) fn push_chunk(
    acc: &mut Option<Value>,
    chunk: Value,
    emit: &mut (dyn FnMut(Value) + Send),
) -> Result<(), Fail> {
    let merged = match acc.take() {
        None => Ok(chunk.clone()),
        Some(a) => add_chunks(a, &chunk),
    };
    emit(chunk);
    *acc = Some(merged?);
    Ok(())
}

/// `AIMessageChunk.init_tool_calls`: `tool_calls`/`invalid_tool_calls` from `tool_call_chunks`.
pub(crate) fn init_chunk_tool_calls(c: &mut Value) {
    let mut ok = Vec::new();
    let mut bad = Vec::new();
    for t in c["tool_call_chunks"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
    {
        let args = t.get("args").and_then(Value::as_str).unwrap_or("");
        let parsed = if args.is_empty() {
            Some(json!({}))
        } else {
            parse_partial_json(args)
        };
        match parsed {
            Some(a) if a.is_object() => ok.push(json!({
                "name": t.get("name").and_then(Value::as_str).unwrap_or(""), "args": a, "id": t.get("id"), "type": "tool_call"
            })),
            _ => bad.push(json!({"name": t.get("name"), "args": t.get("args"), "id": t.get("id"), "error": null, "type": "invalid_tool_call"})),
        }
    }
    *slot(c, "tool_calls") = Value::Array(ok);
    *slot(c, "invalid_tool_calls") = Value::Array(bad);
}

/// `parse_partial_json` (its `None` and decode errors both as `None`).
pub fn parse_partial_json(s: &str) -> Option<Value> {
    pyjson::parse_partial_json(s).ok().flatten()
}

// ------------------------------------------------------------------------------ chunk addition

/// `merge_dicts`.
fn merge_dicts(left: &mut Map<String, Value>, right: &Map<String, Value>) -> Result<(), Fail> {
    for (k, rv) in right {
        let Some(lv) = left.get_mut(k) else {
            left.insert(k.clone(), rv.clone());
            continue;
        };
        if lv.is_null() {
            *lv = rv.clone();
            continue;
        }
        if rv.is_null() {
            continue;
        }
        match (lv, rv) {
            (Value::String(l), Value::String(r)) => {
                let keep = (k == "index" && l.starts_with("lc_"))
                    || (matches!(k.as_str(), "id" | "output_version" | "model_provider") && l == r);
                if !keep {
                    l.push_str(r);
                }
            }
            (Value::Object(l), Value::Object(r)) => merge_dicts(l, r)?,
            (Value::Array(l), Value::Array(r)) => merge_lists(l, r)?,
            (l, r) if *l == *r => {}
            (Value::Number(l), Value::Number(r)) if l.is_i64() && r.is_i64() => {
                *l = if matches!(k.as_str(), "index" | "created" | "timestamp") {
                    r.clone()
                } else {
                    (l.as_i64().unwrap_or(0) + r.as_i64().unwrap_or(0)).into()
                };
            }
            _ => {
                return Err(fail(
                    "TypeError",
                    format!(
                        "Additional kwargs key {k} already exists in left dict and value has unsupported type."
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// `merge_lists`: elements with an integer `index` merge into the element with that index.
fn merge_lists(left: &mut Vec<Value>, right: &[Value]) -> Result<(), Fail> {
    for e in right {
        let idx = e
            .get("index")
            .filter(|i| i.is_i64() || i.as_str().is_some_and(|s| s.starts_with("lc_")));
        let Some(idx) = idx else {
            left.push(e.clone());
            continue;
        };
        let blank = |v: Option<&Value>| v.is_none_or(|v| v.is_null() || v.as_str() == Some(""));
        let pos = left.iter().position(|l| {
            l.get("index") == Some(idx)
                && (blank(l.get("id")) || blank(e.get("id")) || l.get("id") == e.get("id"))
        });
        match pos {
            Some(p) => {
                let mut ne = e.as_object().cloned().unwrap_or_default();
                ne.shift_remove("type");
                if let Some(l) = left[p].as_object_mut() {
                    merge_dicts(l, &ne)?;
                }
            }
            None => left.push(e.clone()),
        }
    }
    Ok(())
}

/// `add_usage`: integer fields summed recursively.
fn add_usage(l: &Value, r: &Value) -> Value {
    match (l, r) {
        (Value::Null, x) | (x, Value::Null) => x.clone(),
        (Value::Object(a), Value::Object(b)) => {
            let mut m = a.clone();
            for (k, v) in b {
                let s = m
                    .get(k)
                    .map(|x| add_usage(x, v))
                    .unwrap_or_else(|| v.clone());
                m.insert(k.clone(), s);
            }
            Value::Object(m)
        }
        (Value::Number(a), Value::Number(b)) => {
            json!(a.as_i64().unwrap_or(0) + b.as_i64().unwrap_or(0))
        }
        (_, b) => b.clone(),
    }
}

/// The merged chunk's id (`add_ai_message_chunks`): the first provider id, else the first
/// `lc_run-` id, else the first id. True when that is `b`'s.
fn id_from_b(a: &Value, b: &Value) -> bool {
    let provider = |v: &Value| {
        v.as_str()
            .is_some_and(|s| !s.is_empty() && !s.starts_with("lc_"))
    };
    let run = |v: &Value| v.as_str().is_some_and(|s| s.starts_with("lc_run-"));
    if provider(a) {
        false
    } else if provider(b) {
        true
    } else if run(a) {
        false
    } else if run(b) {
        true
    } else {
        !a.as_str().is_some_and(|s| !s.is_empty())
    }
}

/// `merge_content`: strings concatenate, lists merge by `index`.
fn merge_content(l: Value, r: &Value) -> Result<Value, Fail> {
    Ok(match (l, r) {
        (Value::String(mut l), Value::String(r)) => {
            l.push_str(r);
            Value::String(l)
        }
        (Value::Array(mut l), Value::Array(r)) => {
            merge_lists(&mut l, r)?;
            Value::Array(l)
        }
        (Value::String(l), Value::Array(r)) => {
            let mut v = if l.is_empty() { vec![] } else { vec![json!(l)] };
            v.extend(r.iter().cloned());
            Value::Array(v)
        }
        (Value::Array(mut l), Value::String(r)) => {
            if !r.is_empty() {
                l.push(json!(r));
            }
            Value::Array(l)
        }
        (l, _) => l,
    })
}

/// `AIMessageChunk + AIMessageChunk` (`add_ai_message_chunks`).
pub fn add_chunks(mut a: Value, b: &Value) -> Result<Value, Fail> {
    let content = slot(&mut a, "content").take();
    *slot(&mut a, "content") = merge_content(content, &b["content"])?;
    for key in ["additional_kwargs", "response_metadata"] {
        let mut l = match slot(&mut a, key).take() {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        if let Some(r) = b[key].as_object() {
            merge_dicts(&mut l, r)?;
        }
        *slot(&mut a, key) = Value::Object(l);
    }
    let mut tcc = match slot(&mut a, "tool_call_chunks").take() {
        Value::Array(v) => v,
        _ => Vec::new(),
    };
    merge_lists(
        &mut tcc,
        b["tool_call_chunks"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]),
    )?;
    for t in &mut tcc {
        if let Some(o) = t.as_object_mut() {
            o.insert("type".into(), json!("tool_call_chunk"));
        }
    }
    *slot(&mut a, "tool_call_chunks") = Value::Array(tcc);
    let usage = slot(&mut a, "usage_metadata").take();
    *slot(&mut a, "usage_metadata") = match (usage, &b["usage_metadata"]) {
        (l, Value::Null) => l,
        (l, r) => add_usage(&l, r),
    };
    if id_from_b(&a["id"], &b["id"]) {
        *slot(&mut a, "id") = b["id"].clone();
    }
    if b["chunk_position"] == "last" {
        *slot(&mut a, "chunk_position") = json!("last");
    }
    init_chunk_tool_calls(&mut a);
    Ok(a)
}

/// `message_chunk_to_message`: the merged chunk as an `AIMessage` dict.
pub fn chunk_to_message(mut c: Value) -> Value {
    if let Some(o) = c.as_object_mut() {
        o.shift_remove("tool_call_chunks");
        o.shift_remove("chunk_position");
        o.insert("type".into(), json!("ai"));
    }
    c
}
