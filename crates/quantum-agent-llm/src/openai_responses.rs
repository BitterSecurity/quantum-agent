//! The Responses API side of `ChatOpenAI` (`use_responses_api=True`): request payload
//! (`_construct_responses_api_payload` / `_construct_responses_api_input`), result message
//! (`_construct_lc_result_from_responses_api`) and stream events
//! (`_convert_responses_chunk_to_generation_chunk`), for the default `output_version`
//! (`"responses/v1"`: content is a list of blocks).

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use super::pyjson;
use super::{convert_message_to_dict, convert_to_openai_response_format, truthy};
use quantum_agent::errors::{Fail, fail};

/// `str()` of the SDK's `ResponseError` (its `__str__` is the repr): typed fields
/// `code, message, misalignment, param, type` (unset ones `None`), then extras.
fn pydantic_str(v: &Value) -> String {
    let Value::Object(o) = v else { return quantum_agent::pycompat::py_repr(v) };
    const FIELDS: [&str; 5] = ["code", "message", "misalignment", "param", "type"];
    let mut parts: Vec<String> = FIELDS.iter().map(|f| format!("{f}={}", quantum_agent::pycompat::py_repr(o.get(*f).unwrap_or(&Value::Null)))).collect();
    parts.extend(o.iter().filter(|(k, _)| !FIELDS.contains(&k.as_str())).map(|(k, x)| format!("{k}={}", quantum_agent::pycompat::py_repr(x))));
    format!("ResponseError({})", parts.join(", "))
}

/// `exclude_none=True` of a model dump: nulls dropped at every level.
pub fn drop_nulls(v: &Value) -> Value {
    match v {
        Value::Object(o) => Value::Object(o.iter().filter(|(_, x)| !x.is_null()).map(|(k, x)| (k.clone(), drop_nulls(x))).collect()),
        Value::Array(a) => Value::Array(a.iter().map(drop_nulls).collect()),
        other => other.clone(),
    }
}

fn is_builtin_tool(t: &Value) -> bool {
    t.get("type").and_then(Value::as_str).is_some_and(|ty| ty != "function")
}

/// `_use_responses_api(payload)`: built-in tools or a Responses-only argument.
pub fn payload_needs_responses(payload: &Map<String, Value>) -> bool {
    let builtin = payload.get("tools").and_then(Value::as_array).is_some_and(|ts| ts.iter().any(is_builtin_tool));
    builtin || ["context_management", "include", "previous_response_id", "reasoning", "text", "truncation"].iter().any(|k| payload.contains_key(*k))
}

/// `_model_prefers_responses_api`.
pub fn model_prefers_responses(model: &str) -> bool {
    ["gpt-5-pro", "gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro", "gpt-5.6-sol"].iter().any(|p| model.starts_with(p)) || model.contains("codex")
}

/// `_get_last_messages`: the messages after the newest AI message with a `resp_` response id.
pub fn last_messages(msgs: &[Value]) -> (Vec<Value>, Option<String>) {
    for (i, m) in msgs.iter().enumerate().rev() {
        if m.get("type").and_then(Value::as_str) == Some("ai")
            && let Some(id) = m.pointer("/response_metadata/id").and_then(Value::as_str)
            && id.starts_with("resp_")
        {
            return (msgs[i + 1..].to_vec(), Some(id.to_string()));
        }
    }
    (msgs.to_vec(), None)
}

/// `_construct_responses_api_payload`.
pub fn construct_payload(msgs: &[Value], mut p: Map<String, Value>) -> Result<Map<String, Value>, Fail> {
    for legacy in ["max_tokens", "max_completion_tokens"] {
        if let Some(v) = p.shift_remove(legacy) {
            p.insert("max_output_tokens".into(), v);
        }
    }
    if p.contains_key("reasoning_effort") && !p.contains_key("reasoning") {
        let e = p.shift_remove("reasoning_effort").unwrap_or(Value::Null);
        p.insert("reasoning".into(), json!({"effort": e}));
    }
    p.shift_remove("stop");
    let model = p.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let effort = p.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str).map(String::from);
    if model.starts_with("gpt-5") && !model.contains("chat") && effort.as_deref() != Some("none") {
        p.shift_remove("temperature");
    }
    let store = p.get("store").and_then(Value::as_bool);
    p.insert("input".into(), Value::Array(construct_input(msgs, store)?));
    if let Some(Value::Array(tools)) = p.shift_remove("tools")
        && !tools.is_empty()
    {
        let mut new = Vec::new();
        for t in tools {
            if t.get("type").and_then(Value::as_str) == Some("function")
                && let Some(Value::Object(f)) = t.get("function")
            {
                let mut o = Map::new();
                o.insert("type".into(), json!("function"));
                for (k, v) in f {
                    o.insert(k.clone(), v.clone());
                }
                for (k, v) in t.as_object().into_iter().flatten() {
                    if k != "type" && k != "function" {
                        o.insert(k.clone(), v.clone());
                    }
                }
                new.push(Value::Object(o));
            } else if t.get("type").and_then(Value::as_str) == Some("image_generation") {
                if t.get("partial_images").is_some() {
                    return Err(fail(
                        "NotImplementedError",
                        "Partial image generation is not yet supported via the LangChain ChatOpenAI client. Please drop the 'partial_images' key from the image_generation tool.",
                    ));
                }
                let mut t = t;
                if p.get("stream").is_some_and(truthy) {
                    t["partial_images"] = json!(1);
                }
                new.push(t);
            } else {
                new.push(t);
            }
        }
        p.insert("tools".into(), Value::Array(new));
    }
    if let Some(tc) = p.shift_remove("tool_choice").filter(truthy) {
        let v = match tc.get("function") {
            Some(Value::Object(f)) if tc.get("type").and_then(Value::as_str) == Some("function") => {
                let mut o = Map::new();
                o.insert("type".into(), json!("function"));
                o.extend(f.clone());
                Value::Object(o)
            }
            _ => tc,
        };
        p.insert("tool_choice".into(), v);
    }
    if let Some(schema) = p.shift_remove("response_format").filter(truthy) {
        let strict = p.shift_remove("strict").and_then(|s| s.as_bool());
        let format = if schema == json!({"type": "json_object"}) {
            Some(json!({"type": "json_object"}))
        } else {
            let rf = convert_to_openai_response_format(&schema, strict)?;
            (rf.get("type").and_then(Value::as_str) == Some("json_schema")).then(|| {
                let mut o = Map::new();
                o.insert("type".into(), json!("json_schema"));
                o.extend(rf["json_schema"].as_object().cloned().unwrap_or_default());
                Value::Object(o)
            })
        };
        if let Some(f) = format {
            match p.get_mut("text") {
                Some(Value::Object(t)) => {
                    t.insert("format".into(), f);
                }
                _ => {
                    p.insert("text".into(), json!({"format": f}));
                }
            }
        }
    }
    if let Some(v) = p.shift_remove("verbosity").filter(|v| !v.is_null()) {
        match p.get_mut("text") {
            Some(Value::Object(t)) => {
                t.insert("verbosity".into(), v);
            }
            _ => {
                p.insert("text".into(), json!({"verbosity": v}));
            }
        }
    }
    Ok(p)
}

/// `_convert_chat_completions_blocks_to_responses`.
fn cc_block_to_responses(b: &Value) -> Value {
    let mut nb = match b.get("type").and_then(Value::as_str) {
        Some("text") => json!({"type": "input_text", "text": b["text"]}),
        Some("image_url") => {
            let mut o = json!({"type": "input_image", "image_url": b["image_url"]["url"]});
            if let Some(d) = b["image_url"].get("detail").filter(|d| truthy(d)) {
                o["detail"] = d.clone();
            }
            o
        }
        Some("file") => {
            let mut o = Map::new();
            o.insert("type".into(), json!("input_file"));
            o.extend(b["file"].as_object().cloned().unwrap_or_default());
            Value::Object(o)
        }
        _ => return b.clone(),
    };
    if let Some(bp) = b.get("prompt_cache_breakpoint") {
        nb["prompt_cache_breakpoint"] = bp.clone();
    }
    nb
}

/// `_ensure_valid_tool_message_content`.
fn tool_output(v: &Value) -> Value {
    const OK: [&str; 6] = ["input_text", "input_image", "input_file", "text", "image_url", "file"];
    match v {
        Value::String(_) => v.clone(),
        Value::Array(a) if a.iter().all(|b| b.get("type").and_then(Value::as_str).is_some_and(|t| OK.contains(&t))) => {
            Value::Array(a.iter().map(cc_block_to_responses).collect())
        }
        // `_stringify`: json.dumps for JSON-like values
        other => Value::String(quantum_agent::pycompat::py_json_dumps(other)),
    }
}

fn pop_index(b: &Value) -> Value {
    let mut o = b.as_object().cloned().unwrap_or_default();
    o.shift_remove("index");
    if let Some(Value::Array(sum)) = o.get("summary").cloned() {
        o.insert(
            "summary".into(),
            Value::Array(
                sum.iter()
                    .map(|s| {
                        let mut m = s.as_object().cloned().unwrap_or_default();
                        m.shift_remove("index");
                        Value::Object(m)
                    })
                    .collect(),
            ),
        );
    }
    Value::Object(o)
}

const PASSTHROUGH_ITEMS: [&str; 14] = [
    "compaction",
    "web_search_call",
    "file_search_call",
    "function_call",
    "computer_call",
    "custom_tool_call",
    "code_interpreter_call",
    "mcp_call",
    "mcp_list_tools",
    "mcp_approval_request",
    "tool_search_call",
    "tool_search_output",
    "apply_patch_call",
    "apply_patch_call_output",
];

/// `_convert_from_v1_to_responses` for the block kinds this client produces and reads back.
fn from_v1_to_responses(content: &[Value], tool_calls: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for b in content {
        let Some(ty) = b.get("type").and_then(Value::as_str) else { continue };
        match ty {
            "refusal" => {
                if !b.get("refusal").is_some_and(truthy) {
                    continue;
                }
                let mut nb = json!({"type": "refusal", "refusal": b["refusal"]});
                if let Some(id) = b.get("id") {
                    nb["id"] = id.clone();
                }
                if let Some(ph) = b.get("phase").or_else(|| b.pointer("/extras/phase")) {
                    nb["phase"] = ph.clone();
                }
                out.push(nb);
            }
            "tool_call" => {
                let mut nb = Map::new();
                nb.insert("type".into(), json!("function_call"));
                nb.insert("call_id".into(), b.get("id").cloned().unwrap_or(Value::Null));
                if let Some(i) = b.pointer("/extras/item_id") {
                    nb.insert("id".into(), i.clone());
                }
                if let Some(n) = b.get("name") {
                    nb.insert("name".into(), n.clone());
                }
                if let Some(a) = b.pointer("/extras/arguments") {
                    nb.insert("arguments".into(), a.clone());
                }
                if (!nb.contains_key("name") || !nb.contains_key("arguments"))
                    && let Some(tc) = tool_calls.iter().find(|c| c.get("id") == b.get("id"))
                {
                    nb.entry("name").or_insert_with(|| tc["name"].clone());
                    if !nb.contains_key("arguments") {
                        nb.insert("arguments".into(), json!(super::compact_json(&tc["args"])));
                    }
                }
                for k in ["status", "namespace", "async"] {
                    if let Some(v) = b.get("extras").and_then(|e| e.get(k)) {
                        nb.insert(k.into(), v.clone());
                    }
                }
                out.push(Value::Object(nb));
            }
            "non_standard" if b.get("value").is_some() => out.push(b["value"].clone()),
            "reasoning" if b.get("summary").is_none() && b.get("reasoning").is_none() => {
                // {"type": "reasoning", "id": "rs_…"} (v1) to the Responses item
                let mut o = b.as_object().cloned().unwrap_or_default();
                o.insert("summary".into(), json!([]));
                if let Some(Value::Object(ex)) = o.shift_remove("extras") {
                    o.extend(ex);
                }
                let t = o.shift_remove("type").unwrap_or(json!("reasoning"));
                o.insert("type".into(), t);
                if let Some(ec) = o.shift_remove("encrypted_content") {
                    o.insert("encrypted_content".into(), ec);
                }
                out.push(Value::Object(o));
            }
            _ => out.push(b.clone()),
        }
    }
    out
}

/// `_construct_responses_api_input`.
pub fn construct_input(msgs: &[Value], store: Option<bool>) -> Result<Vec<Value>, Fail> {
    let mut input: Vec<Value> = Vec::new();
    for lc in msgs {
        let is_ai = lc.get("type").and_then(Value::as_str) == Some("ai");
        let mut msg = convert_message_to_dict(lc, true)?;
        if is_ai {
            if let Some(Value::Array(c)) = msg.get("content")
                && c.iter().all(Value::is_object)
            {
                let tcs: Vec<Value> = lc.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                let nc = from_v1_to_responses(c, &tcs);
                msg.insert("content".into(), Value::Array(nc));
            }
        } else if let Some(Value::Array(c)) = msg.get_mut("content") {
            for b in c.iter_mut() {
                if b.get("type").and_then(Value::as_str) == Some("non_standard") {
                    *b = b["value"].clone();
                }
            }
        }
        msg.shift_remove("name");
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("").to_string();
        match role.as_str() {
            "tool" => {
                let content = msg.get("content").cloned().unwrap_or(Value::Null);
                // computer / custom tool outputs
                let custom = content.as_array().and_then(|bs| {
                    bs.iter().find_map(|b| match b.get("type").and_then(Value::as_str) {
                        Some("custom_tool_call_output") => Some(json!({
                            "type": "custom_tool_call_output", "call_id": lc["tool_call_id"],
                            "output": b.get("output").filter(|o| truthy(o)).cloned().unwrap_or(json!(""))
                        })),
                        Some("non_standard") if b.pointer("/value/type").and_then(Value::as_str) == Some("custom_tool_call_output") => Some(b["value"].clone()),
                        _ => None,
                    })
                });
                let computer = computer_call_output(lc);
                if let Some(c) = computer {
                    input.push(c);
                } else if let Some(c) = custom {
                    input.push(c);
                } else {
                    input.push(json!({"type": "function_call_output", "output": tool_output(&content), "call_id": msg.get("tool_call_id").cloned().unwrap_or(Value::Null)}));
                }
            }
            "assistant" => {
                match msg.get("content").cloned() {
                    Some(Value::Array(blocks)) => {
                        for b in blocks {
                            let Some(bt) = b.get("type").and_then(Value::as_str).filter(|t| !t.is_empty()) else { continue };
                            match bt {
                                "text" | "output_text" | "refusal" => {
                                    let msg_id = b.get("id").and_then(Value::as_str).map(String::from);
                                    let phase = b.get("phase").cloned().filter(|p| !p.is_null());
                                    let nb = if bt == "refusal" {
                                        json!({"type": "refusal", "refusal": b["refusal"]})
                                    } else {
                                        let Some(text) = b.get("text").filter(|t| !t.is_null()) else { continue };
                                        let anns: Vec<Value> = b.get("annotations").and_then(Value::as_array).into_iter().flatten().map(annotation_from_lc).collect();
                                        json!({"type": "output_text", "text": text, "annotations": anns})
                                    };
                                    let existing = input.iter_mut().find(|it| it.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()).is_some_and(|i| Some(i) == msg_id.as_deref()));
                                    match existing {
                                        Some(it) => {
                                            if it.get("content").is_none() {
                                                it["content"] = json!([]);
                                            }
                                            if let Some(a) = it["content"].as_array_mut() {
                                                a.push(nb);
                                            }
                                            if let Some(ph) = phase {
                                                it["phase"] = ph;
                                            }
                                        }
                                        None => {
                                            let mut item = Map::new();
                                            item.insert("type".into(), json!("message"));
                                            item.insert("content".into(), json!([nb]));
                                            item.insert("role".into(), json!("assistant"));
                                            if store != Some(false)
                                                && let Some(id) = msg_id.as_deref().filter(|i| !i.is_empty() && !i.starts_with("lc_"))
                                            {
                                                item.insert("id".into(), json!(id));
                                            }
                                            if let Some(ph) = phase {
                                                item.insert("phase".into(), ph);
                                            }
                                            input.push(Value::Object(item));
                                        }
                                    }
                                }
                                "reasoning" => {
                                    if store != Some(false) || b.get("encrypted_content").is_some_and(truthy) {
                                        input.push(pop_index(&b));
                                    }
                                }
                                t if PASSTHROUGH_ITEMS.contains(&t) => input.push(pop_index(&b)),
                                "image_generation_call" => {
                                    if store != Some(false) {
                                        input.push(json!({"type": "image_generation_call", "id": b["id"]}));
                                    } else {
                                        let full = pop_index(&b);
                                        if full.as_object().is_some_and(|o| o.keys().any(|k| k != "type" && k != "id")) {
                                            input.push(full);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Some(Value::String(s)) => {
                        input.push(json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": s, "annotations": []}]}));
                    }
                    _ => {}
                }
                if let Some(Value::Array(tcs)) = msg.shift_remove("tool_calls")
                    && !tcs.is_empty()
                {
                    let present: Vec<Value> = input
                        .iter()
                        .filter(|b| matches!(b.get("type").and_then(Value::as_str), Some("function_call" | "custom_tool_call")))
                        .filter_map(|b| b.get("call_id").cloned())
                        .collect();
                    for tc in tcs {
                        if !present.contains(&tc["id"]) {
                            input.push(json!({"type": "function_call", "name": tc["function"]["name"], "arguments": tc["function"]["arguments"], "call_id": tc["id"]}));
                        }
                    }
                }
            }
            "user" | "system" | "developer" => match msg.get("content").cloned() {
                Some(Value::Array(blocks)) => {
                    let mut nbs = Vec::new();
                    for b in blocks {
                        match b.get("type").and_then(Value::as_str).unwrap_or("") {
                            "text" | "image_url" | "file" => nbs.push(cc_block_to_responses(&b)),
                            "input_text" | "input_image" | "input_file" => nbs.push(b),
                            "mcp_approval_response" | "tool_search_output" | "apply_patch_call_output" | "configuration_update" => input.push(b),
                            "additional_tools" if lc.get("type").and_then(Value::as_str) == Some("system") => input.push(b),
                            _ => {}
                        }
                    }
                    if !nbs.is_empty() {
                        msg.insert("content".into(), Value::Array(nbs));
                        msg.insert("type".into(), json!("message"));
                        input.push(Value::Object(msg));
                    }
                }
                _ => {
                    msg.insert("type".into(), json!("message"));
                    input.push(Value::Object(msg));
                }
            },
            _ => input.push(Value::Object(msg)),
        }
    }
    Ok(input)
}

fn computer_call_output(lc: &Value) -> Option<Value> {
    let ak = lc.get("additional_kwargs");
    let is_cc = ak.and_then(|a| a.get("type")).and_then(Value::as_str) == Some("computer_call_output");
    let mut out = match lc.get("content") {
        Some(Value::Array(bs)) => bs.iter().find_map(|b| {
            if is_cc && b.get("type").and_then(Value::as_str) == Some("input_image") {
                Some(json!({"call_id": lc["tool_call_id"], "type": "computer_call_output", "output": b}))
            } else if b.get("type").and_then(Value::as_str) == Some("non_standard") && b.pointer("/value/type").and_then(Value::as_str) == Some("computer_call_output") {
                Some(b["value"].clone())
            } else {
                None
            }
        }),
        Some(c @ Value::String(_)) if is_cc => Some(json!({"call_id": lc["tool_call_id"], "type": "computer_call_output", "output": {"type": "input_image", "image_url": c}})),
        _ => None,
    }?;
    if let Some(a) = ak.and_then(|a| a.get("acknowledged_safety_checks")) {
        out["acknowledged_safety_checks"] = a.clone();
    }
    Some(out)
}

fn annotation_to_lc(a: &Value) -> Value {
    if a.get("type").and_then(Value::as_str) == Some("file_citation")
        && let Some(o) = a.as_object()
        && o.contains_key("index")
    {
        let mut n = o.clone();
        let idx = n.shift_remove("index").unwrap_or(Value::Null);
        n.insert("file_index".into(), idx);
        return Value::Object(n);
    }
    a.clone()
}

fn annotation_from_lc(a: &Value) -> Value {
    if a.get("type").and_then(Value::as_str) == Some("file_citation")
        && let Some(o) = a.as_object()
        && o.contains_key("file_index")
    {
        let mut n = o.clone();
        let idx = n.shift_remove("file_index").unwrap_or(Value::Null);
        n.insert("index".into(), idx);
        return Value::Object(n);
    }
    a.clone()
}

/// `_create_usage_metadata_responses`.
pub fn usage_metadata(u: &Value, service_tier: Option<&str>) -> Value {
    let int = |v: Option<&Value>| v.and_then(Value::as_i64);
    let input = int(u.get("input_tokens")).unwrap_or(0);
    let output = int(u.get("output_tokens")).unwrap_or(0);
    let total = int(u.get("total_tokens")).unwrap_or(input + output);
    let tier = service_tier.filter(|t| matches!(*t, "priority" | "flex"));
    let pre = tier.map(|t| format!("{t}_")).unwrap_or_default();
    let otd = u.get("output_tokens_details").filter(|v| v.is_object());
    let itd = u.get("input_tokens_details").filter(|v| v.is_object());
    let mut out = Map::new();
    let mut inp = Map::new();
    let reasoning = otd.and_then(|d| int(d.get("reasoning_tokens")));
    let cache_read = itd.and_then(|d| int(d.get("cached_tokens")));
    if let Some(r) = reasoning {
        out.insert(format!("{pre}reasoning"), json!(r));
    }
    if let Some(c) = cache_read {
        inp.insert(format!("{pre}cache_read"), json!(c));
    }
    if let Some(c) = itd.and_then(|d| int(d.get("cache_write_tokens"))) {
        inp.insert(format!("{pre}cache_creation"), json!(c));
    }
    if let Some(t) = tier {
        out.insert(t.into(), json!(output - reasoning.unwrap_or(0)));
        inp.insert(t.into(), json!(input - cache_read.unwrap_or(0)));
    }
    json!({"input_tokens": input, "output_tokens": output, "total_tokens": total, "input_token_details": inp, "output_token_details": out})
}

const METADATA_KEYS: [&str; 9] = ["created_at", "id", "incomplete_details", "metadata", "object", "status", "user", "model", "service_tier"];

const OUTPUT_DUMPED: [&str; 14] = [
    "reasoning",
    "compaction",
    "web_search_call",
    "file_search_call",
    "computer_call",
    "code_interpreter_call",
    "mcp_call",
    "mcp_list_tools",
    "mcp_approval_request",
    "image_generation_call",
    "tool_search_call",
    "tool_search_output",
    "apply_patch_call",
    "apply_patch_call_output",
];

/// `_construct_lc_result_from_responses_api`: the `AIMessage` dict of a response. `structured`:
/// a schema was requested (the JSON text is parsed into `additional_kwargs["parsed"]`).
pub fn result_message(r: &Value, structured: bool, metadata: &Map<String, Value>) -> Result<Value, Fail> {
    if let Some(e) = r.get("error").filter(|e| truthy(e)) {
        return Err(fail("ValueError", pydantic_str(e)));
    }
    let dumped = drop_nulls(r);
    let mut rm = Map::new();
    for k in METADATA_KEYS {
        if let Some(v) = dumped.get(k) {
            // `Response.created_at` is a float field
            let v = match (k, v.as_f64()) {
                ("created_at", Some(f)) => serde_json::Number::from_f64(f).map(Value::Number).unwrap_or(v.clone()),
                _ => v.clone(),
            };
            rm.insert(k.into(), v);
        }
    }
    rm.extend(metadata.clone());
    rm.insert("model_provider".into(), json!("openai"));
    rm.insert("model_name".into(), rm.get("model").cloned().unwrap_or(Value::Null));
    let usage = r.get("usage").filter(|u| u.is_object()).map(|u| usage_metadata(u, r.get("service_tier").and_then(Value::as_str))).unwrap_or(Value::Null);
    let mut blocks = Vec::new();
    let mut tool_calls = Vec::new();
    let mut invalid = Vec::new();
    let mut ak = Map::new();
    for out in r.get("output").and_then(Value::as_array).into_iter().flatten() {
        let ty = out.get("type").and_then(Value::as_str).unwrap_or("");
        match ty {
            "message" => {
                let phase = out.get("phase").filter(|p| !p.is_null());
                for c in out.get("content").and_then(Value::as_array).into_iter().flatten() {
                    match c.get("type").and_then(Value::as_str) {
                        Some("output_text") => {
                            let anns: Vec<Value> = match c.get("annotations") {
                                Some(Value::Array(a)) => a.iter().map(|x| annotation_to_lc(&drop_nulls(x))).collect(),
                                _ => vec![],
                            };
                            let mut b = json!({"type": "text", "text": c["text"], "annotations": anns, "id": out["id"]});
                            if let Some(p) = phase {
                                b["phase"] = p.clone();
                            }
                            blocks.push(b);
                        }
                        Some("refusal") => {
                            let mut b = json!({"type": "refusal", "refusal": c["refusal"], "id": out["id"]});
                            if let Some(p) = phase {
                                b["phase"] = p.clone();
                            }
                            blocks.push(b);
                        }
                        _ => {}
                    }
                }
            }
            "function_call" => {
                blocks.push(drop_nulls(out));
                let args_s = out.get("arguments").and_then(Value::as_str).unwrap_or("");
                match pyjson::loads(args_s, false) {
                    Ok(a) => tool_calls.push(json!({"name": out["name"], "args": a, "id": out["call_id"], "type": "tool_call"})),
                    Err(e) => invalid.push(json!({"name": out["name"], "args": args_s, "id": out["call_id"], "error": e.text, "type": "invalid_tool_call"})),
                }
            }
            "custom_tool_call" => {
                blocks.push(drop_nulls(out));
                tool_calls.push(json!({"name": out["name"], "args": {"__arg1": out["input"]}, "id": out["call_id"], "type": "tool_call"}));
            }
            t if OUTPUT_DUMPED.contains(&t) => blocks.push(drop_nulls(out)),
            _ => {}
        }
    }
    let output_text: String = r
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|o| o.get("type").and_then(Value::as_str) == Some("message"))
        .flat_map(|o| o.get("content").and_then(Value::as_array).into_iter().flatten())
        .filter(|c| c.get("type").and_then(Value::as_str) == Some("output_text"))
        .filter_map(|c| c.get("text").and_then(Value::as_str))
        .collect();
    if structured
        && !output_text.is_empty()
        && r.pointer("/text/format/type").and_then(Value::as_str) == Some("json_schema")
        && let Ok(v) = pyjson::loads(&output_text, true)
    {
        ak.insert("parsed".into(), v);
    }
    Ok(json!({
        "content": blocks,
        "additional_kwargs": ak,
        "response_metadata": rm,
        "type": "ai",
        "name": null,
        "id": r.get("id").cloned().unwrap_or(Value::Null),
        "tool_calls": tool_calls,
        "invalid_tool_calls": invalid,
        "usage_metadata": usage,
    }))
}

/// Index bookkeeping across one Responses stream.
#[derive(Default)]
pub struct StreamState {
    current_index: i64,
    current_output_index: i64,
    current_sub_index: i64,
    item_output_indices: HashMap<String, i64>,
    function_call_arguments: HashMap<String, String>,
}

impl StreamState {
    pub fn new() -> Self {
        StreamState { current_index: -1, current_output_index: -1, current_sub_index: -1, ..Default::default() }
    }

    fn advance(&mut self, item_id: Option<&str>, output_idx: i64, sub_idx: Option<i64>) {
        let output_idx = item_id.and_then(|i| self.item_output_indices.get(i).copied()).unwrap_or(output_idx);
        match sub_idx {
            None => {
                if self.current_output_index != output_idx {
                    self.current_index += 1;
                }
            }
            Some(s) => {
                if self.current_output_index != output_idx || self.current_sub_index != s {
                    self.current_index += 1;
                }
                self.current_sub_index = s;
            }
        }
        self.current_output_index = output_idx;
    }

    /// One stream event to an `AIMessageChunk` dict (`None`: the event adds nothing).
    pub fn convert(&mut self, ev: &Value, structured: bool, metadata: Map<String, Value>) -> Result<Option<Value>, Fail> {
        let ty = ev.get("type").and_then(Value::as_str).unwrap_or("");
        let item = ev.get("item");
        let item_id = item.and_then(|i| i.get("id")).and_then(Value::as_str).filter(|s| !s.is_empty()).or_else(|| ev.get("item_id").and_then(Value::as_str)).map(String::from);
        let oi = ev.get("output_index").and_then(Value::as_i64);
        if let (Some(id), Some(o)) = (&item_id, oi) {
            self.item_output_indices.entry(id.clone()).or_insert(o);
        }
        let iid = item_id.as_deref();
        let item_type = item.and_then(|i| i.get("type")).and_then(Value::as_str).unwrap_or("");
        let oi = oi.unwrap_or(0);
        let ci = ev.get("content_index").and_then(Value::as_i64).unwrap_or(0);
        let mut content: Vec<Value> = Vec::new();
        let mut tcc: Vec<Value> = Vec::new();
        let mut ak = Map::new();
        let mut rm = metadata;
        rm.insert("model_provider".into(), json!("openai"));
        let mut usage = Value::Null;
        let mut position = Value::Null;
        let mut id = Value::Null;
        match ty {
            "response.output_text.delta" => {
                self.advance(iid, oi, Some(ci));
                content.push(json!({"type": "text", "text": ev["delta"], "index": self.current_index}));
            }
            "response.output_text.annotation.added" => {
                self.advance(iid, oi, Some(ci));
                content.push(json!({"type": "text", "annotations": [annotation_to_lc(&drop_nulls(&ev["annotation"]))], "index": self.current_index}));
            }
            "response.output_text.done" => {
                self.advance(iid, oi, Some(ci));
                content.push(json!({"type": "text", "text": "", "id": ev["item_id"], "index": self.current_index}));
            }
            "response.created" => {
                id = ev.pointer("/response/id").cloned().unwrap_or(Value::Null);
                rm.insert("id".into(), id.clone());
            }
            "response.failed" => {
                let resp = &ev["response"];
                let e = resp.get("error").filter(|e| !e.is_null());
                let msg = match e {
                    Some(e) => pydantic_str(e),
                    None => format!("Response {} failed.", resp.get("id").and_then(Value::as_str).unwrap_or("None")),
                };
                let code = e.and_then(|e| e.get("code")).and_then(Value::as_str);
                return Err(fail(if code == Some("server_error") { "OpenAIResponsesServerError" } else { "ValueError" }, msg));
            }
            "error" => {
                let m = ev.get("message").and_then(Value::as_str).unwrap_or("");
                let code = ev.get("code").and_then(Value::as_str).filter(|c| !c.is_empty());
                let msg = match code {
                    Some(c) => format!("{c}: {m}"),
                    None => m.to_string(),
                };
                return Err(fail(if code == Some("server_error") { "OpenAIResponsesServerError" } else { "ValueError" }, msg));
            }
            "response.completed" | "response.incomplete" => {
                let msg = result_message(&ev["response"], structured, &Map::new())?;
                if let Some(p) = msg.pointer("/additional_kwargs/parsed").filter(|p| truthy(p)) {
                    ak.insert("parsed".into(), p.clone());
                }
                usage = msg["usage_metadata"].clone();
                rm = msg["response_metadata"].as_object().cloned().unwrap_or_default();
                rm.shift_remove("id");
                position = json!("last");
            }
            "response.output_item.added" if item_type == "message" => {
                if let Some(ph) = item.and_then(|i| i.get("phase")).filter(|p| truthy(p)) {
                    self.advance(iid, oi, Some(0));
                    content.push(json!({"type": "text", "text": "", "phase": ph, "index": self.current_index}));
                }
            }
            "response.output_item.added" if item_type == "function_call" => {
                let it = item.unwrap_or(&Value::Null);
                self.advance(iid, oi, None);
                if let Some(i) = iid {
                    self.function_call_arguments.insert(i.into(), it.get("arguments").and_then(Value::as_str).unwrap_or("").into());
                }
                tcc.push(json!({"type": "tool_call_chunk", "name": it["name"], "args": it["arguments"], "id": it["call_id"], "index": self.current_index}));
                let mut fc = json!({"type": "function_call", "name": it["name"], "arguments": it["arguments"], "call_id": it["call_id"], "id": it["id"], "index": self.current_index});
                if let Some(ns) = it.get("namespace").filter(|n| !n.is_null()) {
                    fc["namespace"] = ns.clone();
                }
                if let Some(a) = it.get("async").filter(|n| !n.is_null()) {
                    fc["async"] = a.clone();
                }
                content.push(fc);
            }
            "response.output_item.done" if OUTPUT_DUMPED.contains(&item_type) && item_type != "reasoning" => {
                self.advance(iid, oi, None);
                let mut o = drop_nulls(item.unwrap_or(&Value::Null));
                o["index"] = json!(self.current_index);
                content.push(o);
            }
            "response.output_item.done" if item_type == "custom_tool_call" => {
                self.advance(iid, oi, None);
                let it = item.unwrap_or(&Value::Null);
                let mut o = drop_nulls(it);
                o["index"] = json!(self.current_index);
                content.push(o);
                let args = quantum_agent::pycompat::py_json_dumps(&json!({"__arg1": it["input"]}));
                tcc.push(json!({"type": "tool_call_chunk", "name": it["name"], "args": args, "id": it["call_id"], "index": self.current_index}));
            }
            "response.function_call_arguments.delta" => {
                self.advance(iid, oi, None);
                if let Some(i) = iid {
                    self.function_call_arguments.entry(i.into()).or_default().push_str(ev["delta"].as_str().unwrap_or(""));
                }
                tcc.push(json!({"type": "tool_call_chunk", "name": null, "args": ev["delta"], "id": null, "index": self.current_index}));
                content.push(json!({"type": "function_call", "arguments": ev["delta"], "index": self.current_index}));
            }
            "response.function_call_arguments.done" => {
                let id = ev.get("item_id").and_then(Value::as_str).unwrap_or("").to_string();
                let streamed = self.function_call_arguments.get(&id).cloned().unwrap_or_default();
                let args = ev.get("arguments").and_then(Value::as_str).unwrap_or("").to_string();
                self.function_call_arguments.insert(id, args.clone());
                let remaining = if args.starts_with(&streamed) { args[streamed.len()..].to_string() } else { String::new() };
                if remaining.is_empty() {
                    return Ok(None);
                }
                self.advance(iid, oi, None);
                tcc.push(json!({"type": "tool_call_chunk", "name": null, "args": remaining, "id": null, "index": self.current_index}));
                content.push(json!({"type": "function_call", "arguments": remaining, "index": self.current_index}));
            }
            "response.refusal.done" => content.push(json!({"type": "refusal", "refusal": ev["refusal"]})),
            "response.output_item.added" if item_type == "reasoning" => {
                self.advance(iid, oi, None);
                self.current_sub_index = 0;
                let mut o = drop_nulls(item.unwrap_or(&Value::Null));
                if let Some(m) = o.as_object_mut() {
                    m.shift_remove("encrypted_content");
                }
                o["index"] = json!(self.current_index);
                content.push(o);
            }
            "response.output_item.done" if item_type == "reasoning" && item.and_then(|i| i.get("encrypted_content")).is_some_and(truthy) => {
                self.advance(iid, oi, None);
                let it = item.unwrap_or(&Value::Null);
                content.push(json!({"type": "reasoning", "id": it["id"], "summary": [], "encrypted_content": it["encrypted_content"], "index": self.current_index}));
            }
            "response.reasoning_summary_part.added" => {
                self.advance(iid, oi, None);
                content.push(json!({"summary": [{"index": ev["summary_index"], "type": "summary_text", "text": ""}], "index": self.current_index, "type": "reasoning", "id": ev["item_id"]}));
            }
            "response.reasoning_summary_text.delta" => {
                self.advance(iid, oi, None);
                content.push(json!({"summary": [{"index": ev["summary_index"], "type": "summary_text", "text": ev["delta"]}], "index": self.current_index, "type": "reasoning"}));
            }
            _ => return Ok(None),
        }
        let mut chunk = json!({
            "content": content, "additional_kwargs": ak, "response_metadata": rm, "type": "AIMessageChunk", "name": null,
            "id": id, "tool_calls": [], "invalid_tool_calls": [], "usage_metadata": usage, "tool_call_chunks": tcc,
            "chunk_position": position
        });
        super::init_chunk_tool_calls(&mut chunk);
        Ok(Some(chunk))
    }
}
