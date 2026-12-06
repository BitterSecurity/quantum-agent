//! `langchain_core.messages.utils.trim_messages` (langchain-core 1.8.4) for message dicts: the
//! `strategy="last"` path with `allow_partial`, `include_system`, `start_on` and the default text
//! splitter, which is what langchain's `SummarizationMiddleware._trim_messages_for_summary` uses.

use serde_json::Value;

/// `_default_text_splitter`: split on newlines, keeping them.
pub fn default_text_splitter(text: &str) -> Vec<String> {
    let splits: Vec<&str> = text.split('\n').collect();
    let mut out: Vec<String> = splits[..splits.len() - 1]
        .iter()
        .map(|s| format!("{s}\n"))
        .collect();
    out.push(splits[splits.len() - 1].to_string());
    out
}

fn is_type(m: &Value, ty: &str) -> bool {
    quantum_agent_llm::messages::msg_type(m) == ty
}

/// `int.bit_length()`.
fn bit_length(n: usize) -> u32 {
    usize::BITS - n.leading_zeros()
}

/// `_first_max_tokens`.
fn first_max_tokens(
    messages: &[Value],
    max_tokens: i64,
    counter: &dyn Fn(&[Value]) -> i64,
    splitter: &dyn Fn(&str) -> Vec<String>,
    partial_last: Option<bool>,
    end_on: Option<&str>,
) -> Vec<Value> {
    let mut messages = messages.to_vec();
    if messages.is_empty() {
        return messages;
    }
    if counter(&messages) <= max_tokens {
        if let Some(e) = end_on {
            for _ in 0..messages.len() {
                if !is_type(messages.last().expect("non-empty"), e) {
                    // INFALLIBLE: len checked by the loop bound
                    messages.pop();
                } else {
                    break;
                }
                if messages.is_empty() {
                    break;
                }
            }
        }
        return messages;
    }
    let (mut left, mut right) = (0usize, messages.len());
    for _ in 0..bit_length(messages.len()) {
        if left >= right {
            break;
        }
        let mid = (left + right).div_ceil(2);
        if counter(&messages[..mid]) <= max_tokens {
            left = mid;
        } else {
            right = mid - 1;
        }
    }
    let mut idx = left;
    if let Some(last) = partial_last
        && idx < messages.len()
    {
        let mut included = false;
        // the copy the list-content attempt trims stays the one the text split reads
        let mut excluded = messages[idx].clone();
        if let Some(Value::Array(blocks)) = messages[idx].get("content") {
            let n = blocks.len();
            let mut content: Vec<Value> = blocks.clone();
            if last {
                content.reverse();
            }
            excluded["content"] = Value::Array(content.clone());
            for _ in 1..n {
                content.pop();
                excluded["content"] = Value::Array(content.clone());
                let mut probe = messages[..idx].to_vec();
                probe.push(excluded.clone());
                if counter(&probe) <= max_tokens {
                    messages = probe;
                    idx += 1;
                    included = true;
                    break;
                }
            }
            if included && last {
                let mut c = content;
                c.reverse();
                messages[idx - 1]["content"] = Value::Array(c);
            }
        }
        if !included {
            let text: Option<String> = match excluded.get("content") {
                Some(Value::String(s)) => Some(s.clone()),
                Some(Value::Array(blocks)) => blocks
                    .iter()
                    .find_map(|b| match b {
                        Value::String(s) => Some(Some(s.clone())),
                        Value::Object(o)
                            if o.get("type").and_then(Value::as_str) == Some("text") =>
                        {
                            Some(o.get("text").and_then(Value::as_str).map(String::from))
                        }
                        _ => None,
                    })
                    .flatten(),
                _ => None,
            };
            if let Some(text) = text.filter(|t| !t.is_empty()) {
                let mut splits = splitter(&text);
                let base = counter(&messages[..idx]);
                if last {
                    splits.reverse();
                }
                let (mut l, mut r) = (0usize, splits.len());
                for _ in 0..bit_length(splits.len()) {
                    if l >= r {
                        break;
                    }
                    let mid = (l + r).div_ceil(2);
                    excluded["content"] = Value::String(splits[..mid].concat());
                    if base + counter(std::slice::from_ref(&excluded)) <= max_tokens {
                        l = mid;
                    } else {
                        r = mid - 1;
                    }
                }
                if l > 0 {
                    let mut parts = splits[..l].to_vec();
                    if last {
                        parts.reverse();
                    }
                    excluded["content"] = Value::String(parts.concat());
                    messages.truncate(idx);
                    messages.push(excluded);
                    idx += 1;
                }
            }
        }
    }
    if let Some(e) = end_on {
        let rounds = idx;
        for _ in 0..rounds {
            if idx > 0 && !is_type(&messages[idx - 1], e) {
                idx -= 1;
            } else {
                break;
            }
        }
    }
    messages.truncate(idx);
    messages
}

/// `trim_messages(messages, max_tokens=…, token_counter=…, strategy="last", allow_partial=…,
/// include_system=…, start_on=…)` with the default text splitter.
pub fn trim_messages_last(
    messages: &[Value],
    max_tokens: i64,
    counter: &dyn Fn(&[Value]) -> i64,
    allow_partial: bool,
    include_system: bool,
    start_on: Option<&str>,
) -> Vec<Value> {
    if messages.is_empty() {
        return Vec::new();
    }
    let mut msgs = messages.to_vec();
    let mut system = None;
    if include_system && is_type(&msgs[0], "system") {
        system = Some(msgs.remove(0));
    }
    msgs.reverse();
    let mut remaining = max_tokens;
    if let Some(s) = &system {
        remaining = (max_tokens - counter(std::slice::from_ref(s))).max(0);
    }
    let mut out = first_max_tokens(
        &msgs,
        remaining,
        counter,
        &|t| default_text_splitter(t),
        allow_partial.then_some(true),
        start_on,
    );
    out.reverse();
    if let Some(s) = system {
        out.insert(0, s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitter() {
        assert_eq!(default_text_splitter("a\nb\n"), vec!["a\n", "b\n", ""]);
        assert_eq!(default_text_splitter("x"), vec!["x"]);
    }
}
