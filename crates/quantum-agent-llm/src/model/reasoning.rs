//! Reasoning that goes back to the model with the conversation, and the recovery when the
//! service refuses it.
//!
//! Each wire has its own reasoning payload and all of them verify only for the model that wrote
//! them: Messages thinking blocks carry a signature, Responses reasoning items carry
//! `encrypted_content`, and Claude through Chat Completions carries `thinking_blocks` with the
//! same signatures. They are kept verbatim and resent. When the model changed in between (a
//! fallback to another deployment, a different alias) the service answers 400 with a message that
//! names the reasoning, the signature or `invalid_encrypted_content`; the recovery is to resend
//! the conversation without reasoning, once (FreeHand `agent.py` strip and retry,
//! `providers.strip_reasoning`).

use serde_json::Value;

use quantum_agent::errors::Fail;

/// Content block types that are reasoning.
const REASONING_BLOCKS: [&str; 3] = ["thinking", "redacted_thinking", "reasoning"];

/// The message `type` is an AI message.
fn is_ai(m: &Value) -> bool {
    matches!(
        m.get("type").and_then(Value::as_str),
        Some("ai" | "AIMessageChunk")
    )
}

/// The conversation with every AI message's reasoning removed: thinking, redacted thinking and
/// reasoning content blocks, and the `thinking_blocks` and `reasoning_content` of a Chat reply.
/// `None` when there was none to remove, so a retry would send the same request.
pub fn strip_reasoning(messages: &[Value]) -> Option<Vec<Value>> {
    let mut removed = false;
    let out = messages
        .iter()
        .map(|m| {
            if !is_ai(m) {
                return m.clone();
            }
            let mut m = m.clone();
            if let Some(Value::Array(blocks)) = m.get("content") {
                let kept: Vec<Value> = blocks
                    .iter()
                    .filter(|b| {
                        !b.get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|t| REASONING_BLOCKS.contains(&t))
                    })
                    .cloned()
                    .collect();
                if kept.len() != blocks.len() {
                    removed = true;
                    m["content"] = if kept.is_empty() {
                        Value::String(String::new())
                    } else {
                        Value::Array(kept)
                    };
                }
            }
            if let Some(ak) = m
                .get_mut("additional_kwargs")
                .and_then(Value::as_object_mut)
            {
                for key in ["thinking_blocks", "reasoning_content"] {
                    removed |= ak.shift_remove(key).is_some();
                }
            }
            m
        })
        .collect();
    removed.then_some(out)
}

/// The service refused the conversation's reasoning: a 400 whose message names the reasoning, an
/// encrypted item, a thinking block, a signature or a thought (FreeHand's test on the 400 body).
/// A context overflow is not one, whatever it mentions.
pub fn rejects_reasoning(e: &Fail) -> bool {
    let Fail::Py(kind, message) = e else {
        return false;
    };
    if !kind.ends_with("InvalidRequestError") {
        return false;
    }
    let low = message.to_lowercase();
    ["reasoning", "encrypted", "thinking", "signature", "thought"]
        .iter()
        .any(|w| low.contains(w))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::model::{LlmError, Wire};

    #[test]
    fn reasoning_comes_off_ai_messages_only_and_nothing_else_changes() {
        let msgs = vec![
            json!({"type": "human", "content": [{"type": "thinking", "thinking": "mine"}]}),
            json!({"type": "ai", "content": [
                {"type": "thinking", "thinking": "hm", "signature": "sig"},
                {"type": "redacted_thinking", "data": "x"},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []},
                {"type": "text", "text": "answer"},
                {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {}}],
                "additional_kwargs": {"thinking_blocks": [{"type": "thinking"}], "reasoning_content": "hm", "keep": 1},
                "tool_calls": [{"name": "add", "args": {}, "id": "toolu_1", "type": "tool_call"}]}),
            json!({"type": "ai", "content": [{"type": "thinking", "thinking": "only"}], "additional_kwargs": {}}),
        ];
        let out = strip_reasoning(&msgs).unwrap();
        assert_eq!(out[0], msgs[0], "a human message is left alone");
        assert_eq!(
            out[1]["content"],
            json!([{"type": "text", "text": "answer"}, {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {}}])
        );
        assert_eq!(out[1]["additional_kwargs"], json!({"keep": 1}));
        assert_eq!(out[1]["tool_calls"], msgs[1]["tool_calls"]);
        assert_eq!(out[2]["content"], json!(""));
        assert_eq!(strip_reasoning(&out), None, "nothing left to strip");
        assert_eq!(
            strip_reasoning(&[json!({"type": "ai", "content": "x"})]),
            None
        );
    }

    #[test]
    fn only_a_400_that_names_reasoning_is_a_rejection() {
        let bad = |wire, body: &str| Fail::from(LlmError::from_status(wire, 400, None, body));
        for (wire, msg) in [
            (
                Wire::AnthropicMessages,
                "messages.1.content.0: Invalid `signature` in `thinking` block",
            ),
            (
                Wire::Responses,
                "Invalid 'input[2].encrypted_content': could not be verified",
            ),
            (
                Wire::Responses,
                "invalid_encrypted_content: The encrypted content could not be decrypted",
            ),
            (
                Wire::ChatCompletions,
                "litellm.BadRequestError: thinking_blocks must be a list",
            ),
        ] {
            let e = bad(wire, &json!({"error": {"message": msg}}).to_string());
            assert!(rejects_reasoning(&e), "{msg}");
        }
        assert!(!rejects_reasoning(&bad(
            Wire::ChatCompletions,
            r#"{"error":{"message":"bad temperature"}}"#
        )));
        let overflow = bad(
            Wire::ChatCompletions,
            r#"{"error":{"message":"prompt is too long: 9 tokens including reasoning"}}"#,
        );
        assert!(!rejects_reasoning(&overflow));
        let rate = Fail::from(LlmError::from_status(
            Wire::Responses,
            429,
            None,
            r#"{"error":{"message":"reasoning rate"}}"#,
        ));
        assert!(!rejects_reasoning(&rate));
    }
}
