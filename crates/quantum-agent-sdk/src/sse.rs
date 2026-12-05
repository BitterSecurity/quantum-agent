//! Server-sent events (`langgraph_sdk/sse.py`): a byte line splitter that treats `\n`, `\r`
//! and `\r\n` as line ends, and the SSE field decoder.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::errors::Error;

/// One SSE event (`schema.StreamPart`): `event` is `mode` or `mode|ns1|ns2…`, `data` the
/// decoded JSON (`Null` for an empty data field), `id` the last event id seen.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamPart {
    pub event: String,
    pub data: Value,
    pub id: Option<String>,
}

/// Incremental line reader with Python `bytes.splitlines` semantics (`BytesLineDecoder`).
#[derive(Default, Debug)]
pub struct BytesLineDecoder {
    buffer: Vec<u8>,
    trailing_cr: bool,
}

/// `bytes.splitlines()` over SSE's line ends (`\n`, `\r`, `\r\n`). Python also splits on a few
/// other control bytes (`\x0b`, `\x0c`, `\x1c`-`\x1e`), so do we.
fn splitlines(text: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < text.len() {
        let c = text[i];
        if matches!(c, b'\n' | b'\r' | 0x0b | 0x0c | 0x1c | 0x1d | 0x1e) {
            out.push(text[start..i].to_vec());
            if c == b'\r' && i + 1 < text.len() && text[i + 1] == b'\n' {
                i += 1;
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < text.len() {
        out.push(text[start..].to_vec());
    }
    out
}

fn is_newline(c: u8) -> bool {
    matches!(c, b'\n' | b'\r' | 0x0b | 0x0c | 0x1c | 0x1d | 0x1e)
}

impl BytesLineDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a chunk; returns the complete lines it ends (without line terminators).
    pub fn decode(&mut self, text: &[u8]) -> Vec<Vec<u8>> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut text = text;
        if self.trailing_cr && text[0] == b'\n' {
            text = &text[1..];
        }
        self.trailing_cr = text.last() == Some(&b'\r');
        if text.is_empty() {
            return Vec::new();
        }
        let trailing_newline = is_newline(text[text.len() - 1]);
        let mut lines = splitlines(text);
        if lines.len() == 1 && !trailing_newline {
            self.buffer.extend_from_slice(&lines[0]);
            return Vec::new();
        }
        if !self.buffer.is_empty() {
            let mut first = std::mem::take(&mut self.buffer);
            first.extend_from_slice(&lines[0]);
            lines[0] = first;
        }
        if !trailing_newline {
            self.buffer = lines.pop().unwrap_or_default();
        }
        lines
    }

    /// The buffered partial line at end of input.
    pub fn flush(&mut self) -> Vec<Vec<u8>> {
        if self.buffer.is_empty() {
            return Vec::new();
        }
        self.trailing_cr = false;
        vec![std::mem::take(&mut self.buffer)]
    }
}

/// SSE field decoder (`SSEDecoder`, per the WHATWG event-stream interpretation).
#[derive(Debug)]
pub struct SseDecoder {
    event: String,
    data: Vec<u8>,
    last_event_id: Option<String>,
    retry: Option<i64>,
    at_stream_start: bool,
    has_data: bool,
    id_changed: bool,
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self::new(None)
    }
}

impl SseDecoder {
    pub fn new(last_event_id: Option<String>) -> Self {
        SseDecoder {
            event: String::new(),
            data: Vec::new(),
            last_event_id,
            retry: None,
            at_stream_start: true,
            has_data: false,
            id_changed: false,
        }
    }

    /// Whether the last dispatched block had a data field.
    pub fn has_data(&self) -> bool {
        self.has_data
    }

    /// The last event id seen: `None` until one is given, `""` after an empty one.
    pub fn last_event_id(&self) -> Option<&str> {
        self.last_event_id.as_deref()
    }

    /// The last `retry:` value of the current block.
    pub fn retry(&self) -> Option<i64> {
        self.retry
    }

    /// Feed one line (no terminator); an empty line dispatches the pending event.
    pub fn decode(&mut self, line: &[u8]) -> Result<Option<StreamPart>, Error> {
        let mut line = line;
        if self.at_stream_start {
            self.at_stream_start = false;
            line = line.strip_prefix(b"\xef\xbb\xbf").unwrap_or(line);
        }
        if line.is_empty() {
            self.has_data = !self.data.is_empty();
            if self.event.is_empty() && self.data.is_empty() && !self.id_changed && self.retry.is_none() {
                return Ok(None);
            }
            let body = &self.data[..self.data.len().saturating_sub(1)];
            let data = if !body.is_empty() && !body.iter().all(|c| c.is_ascii_whitespace() || *c == 0x0b) {
                match serde_json::from_slice(body) {
                    Ok(v) => v,
                    Err(_) => {
                        let lossy = String::from_utf8_lossy(body);
                        serde_json::from_str(&lossy).map_err(|e| Error::Decode(e.to_string()))?
                    }
                }
            } else {
                Value::Null
            };
            let part = StreamPart {
                event: std::mem::take(&mut self.event),
                data,
                id: self.last_event_id.clone().filter(|s| !s.is_empty()),
            };
            self.data.clear();
            self.retry = None;
            self.id_changed = false;
            return Ok(Some(part));
        }
        if line.starts_with(b":") {
            return Ok(None);
        }
        let (field, value) = match line.iter().position(|c| *c == b':') {
            Some(i) => (&line[..i], &line[i + 1..]),
            None => (line, &b""[..]),
        };
        let value = value.strip_prefix(b" ").unwrap_or(value);
        match field {
            b"event" => self.event = String::from_utf8_lossy(value).into_owned(),
            b"data" => {
                self.data.extend_from_slice(value);
                self.data.push(b'\n');
            }
            b"id" => {
                if !value.contains(&0) {
                    self.last_event_id = Some(String::from_utf8_lossy(value).into_owned());
                    self.id_changed = true;
                }
            }
            b"retry" => {
                if let Some(n) = std::str::from_utf8(value).ok().and_then(py_int) {
                    self.retry = Some(n);
                }
            }
            _ => {}
        }
        Ok(None)
    }
}

/// Python `int(bytes)`: surrounding whitespace, optional sign, digits with single `_` separators.
fn py_int(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    if digits.is_empty() || digits.starts_with('_') || digits.ends_with('_') || digits.contains("__") {
        return None;
    }
    let clean: String = digits.chars().filter(|c| *c != '_').collect();
    if !clean.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    clean.parse::<i64>().ok().map(|n| if neg { -n } else { n })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn lines(chunks: &[&[u8]]) -> Vec<Vec<u8>> {
        let mut d = BytesLineDecoder::new();
        let mut out = Vec::new();
        for c in chunks {
            out.extend(d.decode(c));
        }
        out.extend(d.flush());
        out
    }

    fn parse(chunks: &[&[u8]]) -> Vec<StreamPart> {
        let mut d = SseDecoder::new(None);
        let mut out = Vec::new();
        for l in lines(chunks) {
            if let Some(p) = d.decode(&l).unwrap() {
                out.push(p);
            }
        }
        if let Some(p) = d.decode(b"").unwrap() {
            out.push(p);
        }
        out
    }

    #[test]
    fn line_endings() {
        assert_eq!(lines(&[b"a\nb\r\nc\rd"]), vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec()]);
        // `\r` at the end of one chunk and `\n` at the start of the next is one line end
        assert_eq!(lines(&[b"a\r", b"\nb\n"]), vec![b"a".to_vec(), b"b".to_vec()]);
        // a line split over chunks
        assert_eq!(lines(&[b"da", b"ta: 1", b"\n\n"]), vec![b"data: 1".to_vec(), b"".to_vec()]);
        assert_eq!(lines(&[b"\n\n"]), vec![b"".to_vec(), b"".to_vec()]);
    }

    #[test]
    fn events() {
        let parts = parse(&[b"\xef\xbb\xbfevent: values\ndata: {\"a\":\ndata: 1}\nid: 7\n\n: comment\nevent: end\n\n"]);
        assert_eq!(
            parts,
            vec![
                StreamPart { event: "values".into(), data: json!({"a": 1}), id: Some("7".into()) },
                StreamPart { event: "end".into(), data: Value::Null, id: Some("7".into()) },
            ]
        );
    }

    #[test]
    fn id_rules() {
        // NUL in id is ignored; an empty id resets the cursor (reported as None)
        let parts = parse(&[b"id: 1\ndata: 1\n\nid: a\0b\ndata: 2\n\nid\ndata: 3\n\n"]);
        let ids: Vec<_> = parts.iter().map(|p| p.id.clone()).collect();
        assert_eq!(ids, vec![Some("1".into()), Some("1".into()), None]);
        // an id-only block dispatches an empty event
        let parts = parse(&[b"id: 5\n\n"]);
        assert_eq!(parts, vec![StreamPart { event: String::new(), data: Value::Null, id: Some("5".into()) }]);
        // retry alone dispatches too; a bad retry is ignored
        assert_eq!(parse(&[b"retry: 10\n\n"]).len(), 1);
        assert_eq!(parse(&[b"retry: x\n\n"]).len(), 0);
    }

    #[test]
    fn field_without_colon_and_no_space() {
        let parts = parse(&[b"event:custom\ndata\ndata:\"x\"\n\n"]);
        assert_eq!(parts[0].event, "custom");
        // `data` with no value adds an empty line: "\n\"x\""
        assert_eq!(parts[0].data, json!("x"));
    }

    #[test]
    fn whitespace_data_is_null() {
        let parts = parse(&[b"event: e\ndata:  \n\n"]);
        assert_eq!(parts[0].data, Value::Null);
    }

    #[test]
    fn crlf_stream() {
        let parts = parse(&[b"event: a\r\ndata: [1,2]\r\n\r\nevent: b\r", b"\ndata: null\r\n\r\n"]);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].data, json!([1, 2]));
        assert_eq!(parts[1].event, "b");
    }

    #[test]
    fn invalid_json_errors() {
        let mut d = SseDecoder::new(None);
        d.decode(b"data: {nope").unwrap();
        assert!(matches!(d.decode(b""), Err(Error::Decode(_))));
    }

    #[test]
    fn py_int_rules() {
        assert_eq!(py_int(" 1_000 "), Some(1000));
        assert_eq!(py_int("-3"), Some(-3));
        assert_eq!(py_int("1__0"), None);
        assert_eq!(py_int(""), None);
    }
}
