//! The harness reads provider failures by their error kind: summarization recovers from a
//! context overflow and the model retry skips errors that cannot succeed on a second try. The
//! kinds of `LlmError` must keep doing that for every wire.

use quantum_agent_harness::middleware::summarization::{default_retry_on, is_context_overflow};
use quantum_agent_harness::quantum_agent::errors::Fail;
use quantum_agent_harness::quantum_agent_llm::model::{LlmError, Wire};

fn status(wire: Wire, code: u16, body: &str) -> Fail {
    LlmError::from_status(wire, code, None, body).into()
}

#[test]
fn a_context_overflow_is_recognised_on_every_wire() {
    for wire in [
        Wire::ChatCompletions,
        Wire::Responses,
        Wire::AnthropicMessages,
    ] {
        let e = status(
            wire,
            400,
            r#"{"error":{"message":"prompt is too long: 300000 tokens > 200000 maximum"}}"#,
        );
        assert!(is_context_overflow(&e), "{wire:?} {e:?}");
        assert!(!default_retry_on(&e), "{wire:?}");
    }
    assert!(!is_context_overflow(&status(
        Wire::AnthropicMessages,
        400,
        r#"{"error":{"message":"bad field"}}"#
    )));
}

#[test]
fn only_errors_a_retry_cannot_fix_are_not_retried() {
    for wire in [Wire::ChatCompletions, Wire::AnthropicMessages] {
        for (code, retried) in [
            (401, false),
            (403, false),
            (404, false),
            (400, false),
            (429, true),
            (500, true),
            (529, true),
        ] {
            assert_eq!(
                default_retry_on(&status(wire, code, "{}")),
                retried,
                "{wire:?} {code}"
            );
        }
        assert!(default_retry_on(&LlmError::timeout(wire).into()));
        assert!(default_retry_on(&LlmError::connection(wire, None).into()));
    }
}
