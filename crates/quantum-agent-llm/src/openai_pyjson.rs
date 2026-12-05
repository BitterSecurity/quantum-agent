//! Python's `json.loads` (CPython 3.12 `_json` scanner) with its exact error messages, and the
//! LangChain JSON helpers built on it (`parse_partial_json`, `parse_json_markdown`).
//!
//! `langchain-openai` keeps a tool call whose arguments do not parse as an `invalid_tool_call`
//! whose `error` embeds `str(JSONDecodeError)` (`"Expecting value: line 1 column 2 (char 1)"`),
//! and structured output goes through `parse_partial_json`, whose truncation search follows the
//! decoder's error offsets. Both need the CPython decoder's behaviour, not serde's.

use serde_json::{Map, Number, Value};

/// `json.JSONDecodeError`: message and character offset into the document.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeError {
    pub msg: &'static str,
    pub pos: usize,
    /// `str(err)`: `"{msg}: line {l} column {c} (char {pos})"`.
    pub text: String,
}

fn err(msg: &'static str, doc: &[char], pos: usize) -> DecodeError {
    let before = &doc[..pos.min(doc.len())];
    let lineno = before.iter().filter(|c| **c == '\n').count() + 1;
    let colno = match before.iter().rposition(|c| *c == '\n') {
        Some(nl) => pos - nl,
        None => pos + 1,
    };
    DecodeError { msg, pos, text: format!("{msg}: line {lineno} column {colno} (char {pos})") }
}

enum Fault {
    /// `StopIteration(idx)`: no value starts here (becomes "Expecting value").
    Stop(usize),
    Decode(DecodeError),
}

struct Scanner<'a> {
    s: &'a [char],
    strict: bool,
}

fn is_ws(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

impl Scanner<'_> {
    fn ws(&self, mut i: usize) -> usize {
        while i < self.s.len() && is_ws(self.s[i]) {
            i += 1;
        }
        i
    }

    fn scan_once(&self, idx: usize) -> Result<(Value, usize), Fault> {
        let s = self.s;
        if idx >= s.len() {
            return Err(Fault::Stop(idx));
        }
        let at = |i: usize, lit: &str| lit.chars().enumerate().all(|(k, c)| s.get(i + k) == Some(&c));
        match s[idx] {
            '"' => self.string(idx + 1).map(|(v, e)| (Value::String(v), e)),
            '{' => self.object(idx + 1),
            '[' => self.array(idx + 1),
            'n' if at(idx, "null") => Ok((Value::Null, idx + 4)),
            't' if at(idx, "true") => Ok((Value::Bool(true), idx + 4)),
            'f' if at(idx, "false") => Ok((Value::Bool(false), idx + 5)),
            // NaN / Infinity have no JSON value form: reported as null
            'N' if at(idx, "NaN") => Ok((Value::Null, idx + 3)),
            'I' if at(idx, "Infinity") => Ok((Value::Null, idx + 8)),
            '-' if at(idx, "-Infinity") => Ok((Value::Null, idx + 9)),
            _ => self.number(idx),
        }
    }

    fn number(&self, start: usize) -> Result<(Value, usize), Fault> {
        let s = self.s;
        let n = s.len();
        let digit = |i: usize| i < n && s[i].is_ascii_digit();
        let mut i = start;
        if s[i] == '-' {
            i += 1;
            if i >= n {
                return Err(Fault::Stop(start));
            }
        }
        if ('1'..='9').contains(&s[i]) {
            i += 1;
            while digit(i) {
                i += 1;
            }
        } else if s[i] == '0' {
            i += 1;
        } else {
            return Err(Fault::Stop(start));
        }
        let mut float = false;
        if i + 1 < n && s[i] == '.' && s[i + 1].is_ascii_digit() {
            float = true;
            i += 2;
            while digit(i) {
                i += 1;
            }
        }
        if i < n && (s[i] == 'e' || s[i] == 'E') {
            let e_start = i;
            i += 1;
            if i < n && (s[i] == '-' || s[i] == '+') {
                i += 1;
            }
            let ds = i;
            while digit(i) {
                i += 1;
            }
            if i > ds {
                float = true;
            } else {
                i = e_start;
            }
        }
        let text: String = s[start..i].iter().collect();
        let num = if float {
            text.parse::<f64>().ok().and_then(Number::from_f64).map(Value::Number).unwrap_or(Value::Null)
        } else if let Ok(v) = text.parse::<i64>() {
            Value::from(v)
        } else if let Ok(v) = text.parse::<u64>() {
            Value::from(v)
        } else {
            // beyond 64 bits: Python keeps an exact int; the JSON value is the nearest float
            text.parse::<f64>().ok().and_then(Number::from_f64).map(Value::Number).unwrap_or(Value::Null)
        };
        Ok((num, i))
    }

    /// `scanstring`: `end` is the index after the opening quote.
    fn string(&self, end: usize) -> Result<(String, usize), Fault> {
        let s = self.s;
        let n = s.len();
        let begin = end - 1;
        let mut out = String::new();
        let mut end = end;
        loop {
            let mut next = end;
            let mut c = '\0';
            let mut found = false;
            while next < n {
                c = s[next];
                if c == '"' || c == '\\' {
                    found = true;
                    break;
                }
                if (c as u32) <= 0x1f && self.strict {
                    return Err(Fault::Decode(err("Invalid control character at", s, next)));
                }
                next += 1;
            }
            if !found {
                return Err(Fault::Decode(err("Unterminated string starting at", s, begin)));
            }
            out.extend(&s[end..next]);
            next += 1;
            if c == '"' {
                end = next;
                break;
            }
            if next == n {
                return Err(Fault::Decode(err("Unterminated string starting at", s, begin)));
            }
            let e = s[next];
            if e != 'u' {
                end = next + 1;
                let ch = match e {
                    '"' => '"',
                    '\\' => '\\',
                    '/' => '/',
                    'b' => '\u{8}',
                    'f' => '\u{c}',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    _ => return Err(Fault::Decode(err("Invalid \\escape", s, end - 2))),
                };
                out.push(ch);
            } else {
                next += 1;
                end = next + 4;
                if end >= n {
                    return Err(Fault::Decode(err("Invalid \\uXXXX escape", s, next - 1)));
                }
                let hex = |from: usize, to: usize| -> Option<u32> {
                    s[from..to].iter().try_fold(0u32, |acc, d| d.to_digit(16).map(|v| (acc << 4) | v))
                };
                let Some(mut c1) = hex(next, end) else {
                    return Err(Fault::Decode(err("Invalid \\uXXXX escape", s, end - 5)));
                };
                next = end;
                if (0xd800..=0xdbff).contains(&c1) && end + 6 < n && s[next] == '\\' && s[next + 1] == 'u' {
                    let e2 = end + 6;
                    let Some(c2) = hex(next + 2, e2) else {
                        return Err(Fault::Decode(err("Invalid \\uXXXX escape", s, e2 - 5)));
                    };
                    if (0xdc00..=0xdfff).contains(&c2) {
                        c1 = 0x10000 + (((c1 - 0xd800) << 10) | (c2 - 0xdc00));
                        end = e2;
                    }
                }
                // a lone surrogate has no Rust char form
                out.push(char::from_u32(c1).unwrap_or('\u{fffd}'));
            }
        }
        Ok((out, end))
    }

    fn object(&self, start: usize) -> Result<(Value, usize), Fault> {
        let s = self.s;
        let n = s.len();
        let mut m = Map::new();
        let mut idx = self.ws(start);
        if idx >= n || s[idx] != '}' {
            loop {
                if idx >= n || s[idx] != '"' {
                    return Err(Fault::Decode(err("Expecting property name enclosed in double quotes", s, idx)));
                }
                let (key, next) = self.string(idx + 1)?;
                idx = self.ws(next);
                if idx >= n || s[idx] != ':' {
                    return Err(Fault::Decode(err("Expecting ':' delimiter", s, idx)));
                }
                idx = self.ws(idx + 1);
                let (val, next) = self.scan_once(idx)?;
                m.insert(key, val);
                idx = self.ws(next);
                if idx < n && s[idx] == '}' {
                    break;
                }
                if idx >= n || s[idx] != ',' {
                    return Err(Fault::Decode(err("Expecting ',' delimiter", s, idx)));
                }
                idx = self.ws(idx + 1);
            }
        }
        Ok((Value::Object(m), idx + 1))
    }

    fn array(&self, start: usize) -> Result<(Value, usize), Fault> {
        let s = self.s;
        let n = s.len();
        let mut out = Vec::new();
        let mut idx = self.ws(start);
        if idx >= n || s[idx] != ']' {
            loop {
                let (val, next) = self.scan_once(idx)?;
                out.push(val);
                idx = self.ws(next);
                if idx < n && s[idx] == ']' {
                    break;
                }
                if idx >= n || s[idx] != ',' {
                    return Err(Fault::Decode(err("Expecting ',' delimiter", s, idx)));
                }
                idx = self.ws(idx + 1);
            }
        }
        Ok((Value::Array(out), idx + 1))
    }
}

fn loads_chars(s: &[char], strict: bool) -> Result<Value, DecodeError> {
    let sc = Scanner { s, strict };
    let start = sc.ws(0);
    let (v, end) = match sc.scan_once(start) {
        Ok(x) => x,
        Err(Fault::Stop(i)) => return Err(err("Expecting value", s, i)),
        Err(Fault::Decode(e)) => return Err(e),
    };
    let end = sc.ws(end);
    if end != s.len() {
        return Err(err("Extra data", s, end));
    }
    Ok(v)
}

/// `json.loads(s, strict=strict)`.
pub fn loads(s: &str, strict: bool) -> Result<Value, DecodeError> {
    let chars: Vec<char> = s.chars().collect();
    loads_chars(&chars, strict)
}

/// `langchain_core.utils.json.parse_partial_json(s)` (strict=False): JSON that may lack closing
/// quotes and brackets. `Ok(None)` is the function's `None` (a mismatched closer).
pub fn parse_partial_json(s: &str) -> Result<Option<Value>, DecodeError> {
    let chars: Vec<char> = s.chars().collect();
    if let Ok(v) = loads_chars(&chars, false) {
        return Ok(Some(v));
    }
    let mut new: Vec<Vec<char>> = Vec::with_capacity(chars.len());
    let mut stack: Vec<char> = Vec::new();
    let mut in_str = false;
    let mut escaped = false;
    for &c in &chars {
        let mut nc = vec![c];
        if in_str {
            if c == '"' && !escaped {
                in_str = false;
            } else if c == '\n' && !escaped {
                nc = vec!['\\', 'n'];
            } else if c == '\\' {
                escaped = !escaped;
            } else {
                escaped = false;
            }
        } else if c == '"' {
            in_str = true;
            escaped = false;
        } else if c == '{' {
            stack.push('}');
        } else if c == '[' {
            stack.push(']');
        } else if c == '}' || c == ']' {
            if stack.last() == Some(&c) {
                stack.pop();
            } else {
                return Ok(None);
            }
        }
        new.push(nc);
    }
    if in_str {
        if escaped {
            new.pop();
        }
        new.push(vec!['"']);
    }
    stack.reverse();
    let mut ends: Vec<usize> = Vec::with_capacity(new.len());
    let mut acc = 0;
    for x in &new {
        acc += x.len();
        ends.push(acc);
    }
    while !new.is_empty() {
        let mut cand: Vec<char> = new.iter().flatten().copied().collect();
        cand.extend(stack.iter());
        match loads_chars(&cand, false) {
            Ok(v) => return Ok(Some(v)),
            Err(e) => {
                // bisect_right(ends, e.pos)
                let idx = ends.partition_point(|x| *x <= e.pos);
                if idx < new.len() {
                    new.truncate(idx);
                    ends.truncate(idx);
                } else {
                    new.pop();
                    ends.pop();
                }
            }
        }
    }
    loads_chars(&chars, false).map(Some)
}

/// `_custom_parser`: escape newlines, tabs and quotes inside `"action_input": "…"` values.
fn custom_parser(s: &str) -> String {
    const KEY: &str = "\"action_input\":";
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find(KEY) {
        let after = &rest[p + KEY.len()..];
        let ws = after.len() - after.trim_start().len();
        let body = &after[ws..];
        // `("action_input"\:\s*")(.*?)(")`: an opening quote, then the shortest run to a quote
        let Some(inner) = body.strip_prefix('"') else {
            out.push_str(&rest[..p + KEY.len()]);
            rest = after;
            continue;
        };
        let Some(close) = inner.find('"') else {
            out.push_str(&rest[..p + KEY.len()]);
            rest = after;
            continue;
        };
        out.push_str(&rest[..p + KEY.len() + ws + 1]);
        out.push_str(&inner[..close].replace('\n', "\\n").replace('\r', "\\r").replace('\t', "\\t"));
        out.push('"');
        rest = &inner[close + 1..];
    }
    out.push_str(rest);
    out
}

/// `_parse_json` with the default parser (`parse_partial_json`).
fn parse_json(s: &str) -> Result<Option<Value>, DecodeError> {
    let t = s.trim_matches(|c| matches!(c, ' ' | '\n' | '\r' | '\t' | '`'));
    parse_partial_json(&custom_parser(t))
}

/// `parse_json_markdown(s)`: the JSON in a model reply (optionally inside a ```json fence).
pub fn parse_json_markdown(s: &str) -> Result<Option<Value>, DecodeError> {
    match parse_json(s) {
        Ok(v) => Ok(v),
        Err(_) => {
            let inner = match s.find("```") {
                None => s,
                Some(p) => {
                    let r = &s[p + 3..];
                    r.strip_prefix("json").unwrap_or(r)
                }
            };
            parse_json(inner)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn e(s: &str) -> String {
        loads(s, true).unwrap_err().text
    }

    #[test]
    fn decoder_errors_match_cpython() {
        assert_eq!(e(""), "Expecting value: line 1 column 1 (char 0)");
        assert_eq!(e("{bad"), "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)");
        assert_eq!(e("{\"a\" 1}"), "Expecting ':' delimiter: line 1 column 6 (char 5)");
        assert_eq!(e("{\"a\": 1 \"b\"}"), "Expecting ',' delimiter: line 1 column 9 (char 8)");
        assert_eq!(e("[1,]"), "Expecting value: line 1 column 4 (char 3)");
        assert_eq!(e("{\"a\": \"x"), "Unterminated string starting at: line 1 column 7 (char 6)");
        assert_eq!(e("1 2"), "Extra data: line 1 column 3 (char 2)");
        assert_eq!(e("\n\n x"), "Expecting value: line 3 column 2 (char 3)");
        assert_eq!(loads("{\"a\": [1, 2.5, true, null, \"\\u00e9\"]}", true).unwrap(), json!({"a": [1, 2.5, true, null, "é"]}));
    }

    #[test]
    fn partial() {
        assert_eq!(parse_partial_json("{\"a\": \"x").unwrap(), Some(json!({"a": "x"})));
        assert_eq!(parse_partial_json("{\"a\": [1, 2").unwrap(), Some(json!({"a": [1, 2]})));
        assert_eq!(parse_partial_json("{\"a\":").unwrap(), Some(json!({})));
        assert_eq!(parse_partial_json("}").unwrap(), None);
        assert!(parse_partial_json("Here: x").is_err());
        assert_eq!(parse_json_markdown("```json\n{\"a\": 1}\n```").unwrap(), Some(json!({"a": 1})));
    }
}
