//! The Messages stream as LangChain `AIMessageChunk` dicts (`_make_message_chunk_from_anthropic_event`)
//! and the message a non-streamed reply makes (`_format_output`).

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::chunks::{empty_chunk, init_chunk_tool_calls};
use crate::model::{Delivery, LlmError, Usage, Wire};

const WIRE: Wire = Wire::AnthropicMessages;

/// `_create_usage_metadata`: every input token, cached ones included, and the cache split.
pub fn usage_metadata(u: &Value, with_output: bool) -> Value {
    let n = |k: &str| u.get(k).and_then(Value::as_i64).unwrap_or(0);
    let (read, write) = (
        n("cache_read_input_tokens"),
        n("cache_creation_input_tokens"),
    );
    let input = n("input_tokens") + read + write;
    let output = if with_output { n("output_tokens") } else { 0 };
    json!({
        "input_tokens": input, "output_tokens": output, "total_tokens": input + output,
        "input_token_details": {"cache_read": read, "cache_creation": write}
    })
}

/// A block's partial tool input as the arguments it holds (`{}` when it is empty or cut off).
fn finish_tool_blocks(content: &mut Value) {
    for b in content.as_array_mut().into_iter().flatten() {
        let Some(o) = b
            .as_object_mut()
            .filter(|o| o.get("type") == Some(&json!("tool_use")))
        else {
            continue;
        };
        if let Some(Value::String(p)) = o.remove("partial_json") {
            let parsed = if p.is_empty() {
                Some(json!({}))
            } else {
                crate::chunks::parse_partial_json(&p)
            };
            o.insert("input".into(), parsed.unwrap_or_else(|| json!({})));
        }
    }
}

/// The `AIMessage` of a complete (non-streamed) reply.
pub fn message_from_reply(raw: &Value, run: &str) -> Value {
    let mut blocks: Vec<Value> = raw
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let tool_calls: Vec<Value> = blocks
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .map(|b| {
            let args = b.get("input").cloned().unwrap_or(json!({}));
            json!({"name": b["name"], "args": args, "id": b["id"], "type": "tool_call"})
        })
        .collect();
    let content = if blocks.len() == 1 && blocks[0]["type"] == "text" {
        blocks.swap_remove(0)["text"].take()
    } else {
        Value::Array(blocks)
    };
    let usage = raw.get("usage").cloned().unwrap_or(json!({}));
    json!({
        "content": content, "additional_kwargs": {}, "response_metadata": response_metadata(raw, &usage), "type": "ai",
        "name": null, "id": raw.get("id").and_then(Value::as_str).map_or_else(|| run.to_string(), String::from),
        "tool_calls": tool_calls, "invalid_tool_calls": [], "usage_metadata": usage_metadata(&usage, true)
    })
}

fn response_metadata(raw: &Value, usage: &Value) -> Value {
    json!({
        "id": raw.get("id"), "model": raw.get("model"), "model_name": raw.get("model"),
        "stop_reason": raw.get("stop_reason"), "stop_sequence": raw.get("stop_sequence"),
        "usage": usage, "model_provider": "anthropic"
    })
}

/// Where a streamed reply stands.
#[derive(Default)]
pub struct StreamState {
    /// The message id from `message_start`.
    id: Option<String>,
    /// The usage `message_start` reported, with the output count of `message_delta` once it arrives.
    pub usage: Usage,
    /// `message_stop` arrived: the stream's terminal event.
    ended: bool,
    /// The kind of each block by index.
    kinds: HashMap<u64, String>,
    /// A reply that arrived whole instead of as events (a gateway that ignores `stream`).
    pub whole: Option<Value>,
}

impl StreamState {
    fn chunk(&self, run: &str, content: Value) -> Value {
        let mut c = empty_chunk(self.id.as_deref().unwrap_or(run));
        c["content"] = content;
        c
    }

    fn block_chunk(&self, run: &str, block: Value, tool_chunk: Option<Value>) -> Value {
        let mut c = self.chunk(run, json!([block]));
        if let Some(t) = tool_chunk {
            c["tool_call_chunks"] = json!([t]);
            init_chunk_tool_calls(&mut c);
        }
        c
    }

    /// The chunks one event makes; an error event or error body is an `Err`.
    pub fn event(
        &mut self,
        name: Option<&str>,
        data: &Value,
        run: &str,
    ) -> Result<Vec<Value>, LlmError> {
        let kind = data
            .get("type")
            .and_then(Value::as_str)
            .or(name)
            .unwrap_or("");
        if kind == "error" || data.get("error").is_some_and(|e| !e.is_null()) {
            let delivered = if self.id.is_some() {
                Delivery::MidStream
            } else {
                Delivery::In200Body
            };
            return Err(LlmError::from_error_object(WIRE, delivered, data));
        }
        let idx = data.get("index").and_then(Value::as_u64).unwrap_or(0);
        Ok(match kind {
            "message_start" => {
                let m = &data["message"];
                self.id = m.get("id").and_then(Value::as_str).map(String::from);
                let u = m.get("usage").cloned().unwrap_or(json!({}));
                self.usage = Usage::from_anthropic(&u);
                self.usage.output_tokens = 0;
                self.usage.served_model = m.get("model").and_then(Value::as_str).map(String::from);
                let mut c = self.chunk(run, json!(""));
                c["usage_metadata"] = usage_metadata(&u, false);
                c["response_metadata"] = json!({
                    "model_provider": "anthropic", "id": m.get("id"),
                    "model": m.get("model"), "model_name": m.get("model")
                });
                vec![c]
            }
            "content_block_start" => {
                let b = &data["content_block"];
                let ty = b
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                self.kinds.insert(idx, ty.clone());
                let mut block = b.clone();
                if let Some(o) = block.as_object_mut() {
                    o.insert("index".into(), json!(idx));
                }
                let tool = (ty == "tool_use").then(|| {
                    json!({"name": b["name"], "args": "", "id": b["id"], "index": idx, "type": "tool_call_chunk"})
                });
                if ty == "tool_use" {
                    block["input"] = json!({});
                }
                vec![self.block_chunk(run, block, tool)]
            }
            "content_block_delta" => {
                let d = &data["delta"];
                let (block, tool) = match d.get("type").and_then(Value::as_str) {
                    Some("text_delta") => (
                        json!({"type": "text", "text": d["text"], "index": idx}),
                        None,
                    ),
                    Some("thinking_delta") => (
                        json!({"type": "thinking", "thinking": d["thinking"], "index": idx}),
                        None,
                    ),
                    Some("signature_delta") => (
                        json!({"type": "thinking", "signature": d["signature"], "index": idx}),
                        None,
                    ),
                    Some("citations_delta") => (
                        json!({"type": "text", "citations": [d["citation"]], "index": idx}),
                        None,
                    ),
                    Some("input_json_delta") => {
                        let ty = self
                            .kinds
                            .get(&idx)
                            .map_or("tool_use", String::as_str)
                            .to_string();
                        let tool = (ty == "tool_use").then(|| {
                            let args = &d["partial_json"];
                            json!({"name": null, "args": args, "id": null, "index": idx, "type": "tool_call_chunk"})
                        });
                        (
                            json!({"type": ty, "partial_json": d["partial_json"], "index": idx}),
                            tool,
                        )
                    }
                    _ => return Ok(Vec::new()),
                };
                vec![self.block_chunk(run, block, tool)]
            }
            "message_delta" => {
                let u = data.get("usage").cloned().unwrap_or(json!({}));
                if let Some(o) = u.get("output_tokens").and_then(Value::as_u64) {
                    self.usage.output_tokens = o;
                }
                // a gateway that translates another provider's stream to Messages reports the
                // input tokens (and the price, when asked) here, with `message_start` at zero
                let reported = Usage::from_anthropic(&u);
                let mut extra_input = 0;
                if reported.input_tokens > self.usage.input_tokens {
                    extra_input = reported.input_tokens - self.usage.input_tokens;
                    self.usage.input_tokens = reported.input_tokens;
                    self.usage.cache_read_tokens = reported.cache_read_tokens;
                    self.usage.cache_write_tokens = reported.cache_write_tokens;
                }
                if reported.cost.is_some() {
                    self.usage.cost = reported.cost;
                }
                let mut c = self.chunk(run, json!(""));
                let out = u.get("output_tokens").and_then(Value::as_i64).unwrap_or(0);
                c["usage_metadata"] = json!({"input_tokens": extra_input, "output_tokens": out,
                    "total_tokens": extra_input as i64 + out});
                c["response_metadata"] = json!({
                    "stop_reason": data.pointer("/delta/stop_reason"),
                    "stop_sequence": data.pointer("/delta/stop_sequence")
                });
                vec![c]
            }
            "message_stop" => {
                self.ended = true;
                Vec::new()
            }
            "message" if data.get("content").is_some() => {
                self.whole = Some(data.clone());
                Vec::new()
            }
            _ => Vec::new(),
        })
    }

    /// The stream ended: the finished message, or why there is none.
    pub fn finish(&self, merged: Option<Value>, run: &str) -> Result<Value, LlmError> {
        if let Some(raw) = &self.whole {
            return Ok(message_from_reply(raw, run));
        }
        // a stream cut before `message_stop` holds a thinking block without its signature at best
        let Some(mut msg) = merged.filter(|_| self.ended) else {
            return Err(LlmError::interrupted(
                WIRE,
                "the stream ended before message_stop",
            ));
        };
        finish_tool_blocks(&mut msg["content"]);
        if let Some(o) = msg.as_object_mut() {
            o.remove("tool_call_chunks");
            o.remove("chunk_position");
            o.insert("type".into(), json!("ai"));
        }
        let rm: &mut Map<String, Value> = match msg["response_metadata"].as_object_mut() {
            Some(m) => m,
            None => return Err(LlmError::interrupted(WIRE, "the stream carried no message")),
        };
        rm.entry("model_provider").or_insert(json!("anthropic"));
        Ok(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::add_chunks;

    fn run(events: &[Value]) -> (StreamState, Result<Value, LlmError>, usize) {
        let mut st = StreamState::default();
        let mut acc: Option<Value> = None;
        let mut n = 0;
        for e in events {
            for c in st.event(None, e, "lc_run--r").unwrap() {
                n += 1;
                acc = Some(match acc {
                    None => c,
                    Some(a) => add_chunks(a, &c).unwrap(),
                });
            }
        }
        let out = st.finish(acc, "lc_run--r");
        (st, out, n)
    }

    fn start(usage: Value) -> Value {
        json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-x", "usage": usage}})
    }

    fn block(index: u64, b: Value) -> Value {
        json!({"type": "content_block_start", "index": index, "content_block": b})
    }

    fn delta(index: u64, d: Value) -> Value {
        json!({"type": "content_block_delta", "index": index, "delta": d})
    }

    fn thinking() -> Value {
        block(
            0,
            json!({"type": "thinking", "thinking": "", "signature": ""}),
        )
    }

    #[test]
    fn thinking_text_and_a_tool_call_merge_into_the_message() {
        let (st, out, _) = run(&[
            start(json!({"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 1})),
            thinking(),
            delta(0, json!({"type": "thinking_delta", "thinking": "Let me "})),
            delta(0, json!({"type": "thinking_delta", "thinking": "think."})),
            delta(0, json!({"type": "signature_delta", "signature": "sig=="})),
            json!({"type": "content_block_stop", "index": 0}),
            block(1, json!({"type": "text", "text": ""})),
            delta(1, json!({"type": "text_delta", "text": "Checking"})),
            delta(1, json!({"type": "text_delta", "text": "."})),
            json!({"type": "content_block_stop", "index": 1}),
            block(
                2,
                json!({"type": "tool_use", "id": "toolu_1", "name": "add", "input": {}}),
            ),
            delta(
                2,
                json!({"type": "input_json_delta", "partial_json": "{\"a\": 1,"}),
            ),
            delta(
                2,
                json!({"type": "input_json_delta", "partial_json": " \"b\": 2}"}),
            ),
            json!({"type": "content_block_stop", "index": 2}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null},
                "usage": {"output_tokens": 42}}),
            json!({"type": "message_stop"}),
        ]);
        let m = out.unwrap();
        assert_eq!(m["type"], "ai");
        assert_eq!(m["id"], "msg_1");
        let c = m["content"].as_array().unwrap();
        assert_eq!(
            (c[0]["thinking"].as_str(), c[0]["signature"].as_str()),
            (Some("Let me think."), Some("sig=="))
        );
        assert_eq!(c[1]["text"], "Checking.");
        assert_eq!(c[2]["input"], json!({"a": 1, "b": 2}));
        assert!(c[2].get("partial_json").is_none());
        assert_eq!(
            m["tool_calls"],
            json!([{"name": "add", "args": {"a": 1, "b": 2}, "id": "toolu_1", "type": "tool_call"}])
        );
        assert_eq!(m["usage_metadata"]["input_tokens"], 100);
        assert_eq!(
            (
                m["usage_metadata"]["output_tokens"].clone(),
                m["usage_metadata"]["total_tokens"].clone()
            ),
            (json!(42), json!(142))
        );
        assert_eq!(
            m["usage_metadata"]["input_token_details"],
            json!({"cache_read": 90, "cache_creation": 0})
        );
        assert_eq!(m["response_metadata"]["stop_reason"], "tool_use");
        assert_eq!(m["response_metadata"]["model_provider"], "anthropic");
        assert_eq!(m["response_metadata"]["model_name"], "claude-x");
        assert_eq!(
            (
                st.usage.input_tokens,
                st.usage.output_tokens,
                st.usage.cache_read_tokens
            ),
            (100, 42, 90)
        );
    }

    #[test]
    fn a_stream_cut_before_message_stop_is_interrupted() {
        let (_, out, _) = run(&[
            start(json!({})),
            thinking(),
            delta(0, json!({"type": "thinking_delta", "thinking": "half"})),
        ]);
        let e = out.unwrap_err();
        assert_eq!(
            (e.class, e.delivered),
            (crate::model::ErrorClass::Interrupted, Delivery::MidStream)
        );
    }

    #[test]
    fn an_error_event_mid_stream_is_a_server_error_after_the_stream_began() {
        let mut st = StreamState::default();
        st.event(
            None,
            &json!({"type": "message_start", "message": {"id": "m", "usage": {}}}),
            "r",
        )
        .unwrap();
        let overloaded = json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}});
        let e = st.event(Some("error"), &overloaded, "r").unwrap_err();
        assert_eq!(
            (e.kind(), e.message.as_str(), e.delivered),
            (
                "AnthropicStreamServerError",
                "Overloaded",
                Delivery::MidStream
            )
        );
        let first = StreamState::default()
            .event(
                None,
                &json!({"error": {"message": "no", "type": "authentication_error"}}),
                "r",
            )
            .unwrap_err();
        assert_eq!(
            (first.kind(), first.delivered),
            ("AnthropicAuthenticationError", Delivery::In200Body)
        );
    }

    #[test]
    fn a_whole_reply_makes_the_message_a_single_text_becomes_a_string() {
        let raw = json!({
            "id": "msg_9", "type": "message", "model": "m", "role": "assistant",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2}
        });
        let m = message_from_reply(&raw, "r");
        assert_eq!(
            (m["content"].clone(), m["id"].clone()),
            (json!("hi"), json!("msg_9"))
        );
        assert_eq!(m["usage_metadata"]["total_tokens"], 5);
        let tool = json!({
            "id": "m", "usage": {},
            "content": [{"type": "text", "text": "x"}, {"type": "tool_use", "id": "t", "name": "f", "input": {"k": 1}}]
        });
        let m = message_from_reply(&tool, "r");
        assert!(m["content"].is_array());
        assert_eq!(m["tool_calls"][0]["args"], json!({"k": 1}));
    }
}
