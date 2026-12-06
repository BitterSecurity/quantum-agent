//! The small default middleware: `PatchToolCallsMiddleware` (dangling tool calls),
//! and the pass-through model-call wrappers deepagents always installs
//! (`AnthropicPromptCachingMiddleware`, `UnsupportedContentMiddleware`,
//! `ModelRefusalMiddleware`): for an OpenAI-compatible text model they leave the request as is.

use quantum_agent::prelude::*;
use quantum_agent_llm::messages;
use serde_json::{Map, Value};

use crate::agents::messages::{msg_list, tool_message};
use crate::agents::{Fut, HookOut, Middleware, ModelCall, ModelResult, Next};

pub struct PatchToolCallsMiddleware;

impl Middleware for PatchToolCallsMiddleware {
    fn name(&self) -> String {
        "PatchToolCallsMiddleware".into()
    }
    fn has_before_agent(&self) -> bool {
        true
    }
    fn before_agent<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            let msgs = msg_list(state.get("messages"));
            if msgs.is_empty() {
                return Ok(None);
            }
            let answered: std::collections::HashSet<String> = msgs
                .iter()
                .filter(|m| messages::is_tool(m))
                .filter_map(|m| {
                    m.get("tool_call_id")
                        .and_then(Value::as_str)
                        .map(String::from)
                })
                .collect();
            let all_calls = |m: &Value| -> Vec<(Option<String>, String, bool)> {
                let mut v = Vec::new();
                for (key, invalid) in [("tool_calls", false), ("invalid_tool_calls", true)] {
                    for c in m.get(key).and_then(Value::as_array).into_iter().flatten() {
                        v.push((
                            c.get("id").and_then(Value::as_str).map(String::from),
                            c.get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            invalid,
                        ));
                    }
                }
                v
            };
            let dangling = msgs
                .iter()
                .filter(|m| messages::is_ai(m))
                .flat_map(all_calls)
                .any(|(id, _, _)| id.is_some_and(|i| !answered.contains(&i)));
            if !dangling {
                return Ok(None);
            }
            let mut out = vec![messages::remove(REMOVE_ALL_MESSAGES)];
            for m in &msgs {
                out.push(m.clone());
                if !messages::is_ai(m) {
                    continue;
                }
                for (id, name, invalid) in all_calls(m) {
                    let Some(id) = id else { continue };
                    if answered.contains(&id) {
                        continue;
                    }
                    let name = if name.is_empty() {
                        "unknown".to_string()
                    } else {
                        name
                    };
                    let content = if invalid {
                        format!(
                            "Tool call {name} with id {id} could not be executed - arguments were malformed or truncated."
                        )
                    } else {
                        format!(
                            "Tool call {name} with id {id} did not complete - no result was recorded. It may have been cancelled or interrupted."
                        )
                    };
                    out.push(tool_message(content, &id, Some(&name), "error"));
                }
            }
            Ok(Some(vec![("messages".into(), Value::Array(out))]))
        })
    }
}

/// `_ParentNotifierMiddleware` lives with the async sub-agent code it shares.
pub use crate::middleware::async_subagents::ParentNotifierMiddleware;
use quantum_agent::errors::fail;
use quantum_agent::graph::message::REMOVE_ALL_MESSAGES;

/// A model-call wrapper that passes the request through unchanged.
pub struct PassThrough(pub &'static str);

impl Middleware for PassThrough {
    fn name(&self) -> String {
        self.0.into()
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        next.run(req)
    }
}

/// `ModelRefusalMiddleware`: a `refusal` content block fails the call.
pub struct ModelRefusalMiddleware;

impl Middleware for ModelRefusalMiddleware {
    fn name(&self) -> String {
        "ModelRefusalMiddleware".into()
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        Box::pin(async move {
            let r = next.run(req).await?;
            for m in &r.messages {
                if let Some(Value::Array(blocks)) = m.get("content")
                    && blocks
                        .iter()
                        .any(|b| b.get("type").and_then(Value::as_str) == Some("refusal"))
                {
                    return Err(fail("ModelRefusalError", "model refused"));
                }
            }
            Ok(r)
        })
    }
}
