//! Incremental server-sent-event decoder (the `openai` client's `SSEDecoder`).
//!
//! Gateways pad a stream with whitespace (keep-alives) before the first event, and some answer a
//! streaming request with a plain JSON body (an error object, or a whole completion). The decoder
//! drops the padding, and hands a body that starts with `{` or `[` over as one event whose data is
//! the whole body, so the caller sees it instead of an empty stream.

/// Events that carry no reply: `event: ping` (the Messages stream's, and LiteLLM's keep-alive
/// on its Messages and Responses routes) and `litellm.*` (the proxy's own notices, e.g. a
/// fallback taking over). Comment lines (`: ping`) never reach the decoder's output.
fn is_noise(event: Option<&str>) -> bool {
    event.is_some_and(|e| e == "ping" || e.starts_with("litellm."))
}

/// A server-sent event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseEvent {
    /// The `event:` field.
    pub event: Option<String>,
    /// The `data:` lines joined with `\n`.
    pub data: String,
}

/// Where the decoder is in the body.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Phase {
    /// Only whitespace so far.
    #[default]
    Padding,
    /// Event lines.
    Events,
    /// A JSON body, not a stream.
    Json,
}

/// The decoder: feed bytes with [`Sse::push`], then call [`Sse::finish`].
#[derive(Debug, Default)]
pub struct Sse {
    buf: String,
    event: Option<String>,
    data: Option<String>,
    phase: Phase,
}

impl Sse {
    fn line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            if self.data.is_some() || self.event.is_some() {
                let event = self.event.take();
                let data = self.data.take().unwrap_or_default();
                if !is_noise(event.as_deref()) {
                    out.push(SseEvent { event, data });
                }
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = Some(value.to_string()),
            "data" => match &mut self.data {
                Some(d) => {
                    d.push('\n');
                    d.push_str(value);
                }
                None => self.data = Some(value.to_string()),
            },
            _ => {}
        }
    }

    /// Feed a chunk of the body; the events it completes.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        let mut buf = std::mem::take(&mut self.buf);
        buf.push_str(&String::from_utf8_lossy(bytes));
        if self.phase == Phase::Padding {
            let rest = buf.trim_start();
            match rest.chars().next() {
                None => {
                    buf.clear();
                    self.buf = buf;
                    return Vec::new();
                }
                Some(c) => {
                    self.phase = if matches!(c, '{' | '[') {
                        Phase::Json
                    } else {
                        Phase::Events
                    };
                    buf = rest.to_string();
                }
            }
        }
        if self.phase == Phase::Json {
            self.buf = buf;
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut start = 0;
        while let Some(p) = buf[start..].find('\n') {
            let line = &buf[start..start + p];
            self.line(line.strip_suffix('\r').unwrap_or(line), &mut out);
            start += p + 1;
        }
        buf.drain(..start);
        self.buf = buf;
        out
    }

    /// The end of the body: the event still being built, or the JSON body.
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        if self.phase == Phase::Json {
            out.push(SseEvent {
                event: None,
                data: rest.trim_end().to_string(),
            });
            self.phase = Phase::Events;
            return out;
        }
        if !rest.is_empty() {
            self.line(rest.trim_end_matches('\r'), &mut out);
        }
        self.line("", &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(evs: &[SseEvent]) -> Vec<&str> {
        evs.iter().map(|e| e.data.as_str()).collect()
    }

    #[test]
    fn events_split_across_chunks() {
        let mut s = Sse::default();
        let mut evs = s.push(b"event: response.created\ndata: {\"a\"");
        evs.extend(s.push(b":1}\n\ndata: [DONE]\n\n"));
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].event.as_deref(), Some("response.created"));
        assert_eq!(evs[0].data, "{\"a\":1}");
        assert_eq!(evs[1].data, "[DONE]");
        let mut s = Sse::default();
        let mut evs = s.push(b"data: a\r\ndata:\r\n: note\ndata: b\n\ndata");
        evs.extend(s.push(b": c\n"));
        evs.extend(s.finish());
        assert_eq!(data(&evs), ["a\n\nb", "c"]);
    }

    #[test]
    fn keep_alive_padding_before_the_first_event_is_dropped() {
        let mut s = Sse::default();
        let mut evs = s.push(b"  \n\n");
        evs.extend(s.push(b" \r\n"));
        evs.extend(s.push(b"  data: x\n\n"));
        evs.extend(s.push(b"data: y\n\n"));
        assert_eq!(data(&evs), ["x", "y"]);
    }

    #[test]
    fn a_json_body_is_one_event() {
        let mut s = Sse::default();
        let mut evs = s.push(b"\n\n  {\"error\": {\"mess");
        evs.extend(s.push(b"age\": \"no\"}}\n"));
        assert!(evs.is_empty());
        evs.extend(s.finish());
        assert_eq!(
            evs,
            [SseEvent {
                event: None,
                data: "{\"error\": {\"message\": \"no\"}}".into()
            }]
        );
    }

    #[test]
    fn pings_comments_and_proxy_notices_are_not_events() {
        let mut s = Sse::default();
        let mut evs = s.push(b": ping - 2026-12-09\n\nevent: ping\ndata: {\"type\": \"ping\"}\n\n");
        evs.extend(s.push(b"event: litellm.fallback\ndata: {\"to\": \"b\"}\n\ndata: x\n\n"));
        evs.extend(s.push(b"event: response.created\ndata: y\n\n"));
        evs.extend(s.finish());
        assert_eq!(data(&evs), ["x", "y"]);
    }

    #[test]
    fn an_empty_body_has_no_events() {
        let mut s = Sse::default();
        assert!(s.push(b" \n").is_empty());
        assert!(s.finish().is_empty());
    }
}
