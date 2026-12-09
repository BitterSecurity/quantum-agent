//! `ModelCallLimitMiddleware` (`langchain/agents/middleware/model_call_limit.py`): count model
//! calls per thread (checkpointed) and per run (`UntrackedValue`), and stop the agent (or raise)
//! once a limit is reached.

use quantum_agent::prelude::*;
use quantum_agent_llm::messages as lc_messages;
use serde_json::{Map, Value, json};

use super::{Fut, HookOut, Middleware};
use quantum_agent::errors::fail;

/// `exit_behavior=`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitBehavior {
    /// Jump to the end with an AI message naming the exceeded limit.
    End,
    /// Raise `ModelCallLimitExceededError`.
    Error,
}

pub struct ModelCallLimitMiddleware {
    pub thread_limit: Option<i64>,
    pub run_limit: Option<i64>,
    pub exit_behavior: ExitBehavior,
}

impl ModelCallLimitMiddleware {
    pub fn new(
        thread_limit: Option<i64>,
        run_limit: Option<i64>,
        exit_behavior: ExitBehavior,
    ) -> Result<Self, Fail> {
        if thread_limit.is_none() && run_limit.is_none() {
            return Err(fail(
                "ValueError",
                "At least one limit must be specified (thread_limit or run_limit)",
            ));
        }
        Ok(ModelCallLimitMiddleware {
            thread_limit,
            run_limit,
            exit_behavior,
        })
    }
}

/// `_build_limit_exceeded_message`.
fn limit_message(thread: i64, run: i64, tl: Option<i64>, rl: Option<i64>) -> String {
    let mut ex = Vec::new();
    if let Some(t) = tl
        && thread >= t
    {
        ex.push(format!("thread limit ({thread}/{t})"));
    }
    if let Some(r) = rl
        && run >= r
    {
        ex.push(format!("run limit ({run}/{r})"));
    }
    format!("Model call limits exceeded: {}", ex.join(", "))
}

fn count(state: &Map<String, Value>, k: &str) -> i64 {
    state.get(k).and_then(Value::as_i64).unwrap_or(0)
}

impl Middleware for ModelCallLimitMiddleware {
    fn name(&self) -> String {
        "ModelCallLimitMiddleware".into()
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![
            ("thread_model_call_count".into(), Channel::LastValue.into()),
            (
                "run_model_call_count".into(),
                Channel::Untracked { guard: true }.into(),
            ),
        ]
    }
    fn private_keys(&self) -> Vec<String> {
        vec![
            "thread_model_call_count".into(),
            "run_model_call_count".into(),
        ]
    }
    fn has_before_model(&self) -> bool {
        true
    }
    fn before_model<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            let (t, r) = (
                count(state, "thread_model_call_count"),
                count(state, "run_model_call_count"),
            );
            let over =
                self.thread_limit.is_some_and(|l| t >= l) || self.run_limit.is_some_and(|l| r >= l);
            if !over {
                return Ok(None);
            }
            let msg = limit_message(t, r, self.thread_limit, self.run_limit);
            match self.exit_behavior {
                ExitBehavior::Error => Err(fail("ModelCallLimitExceededError", msg)),
                ExitBehavior::End => Ok(Some(vec![
                    ("jump_to".into(), json!("end")),
                    ("messages".into(), json!([lc_messages::ai(msg, None, &[])])),
                ])),
            }
        })
    }
    fn can_jump_to(&self, hook: &str) -> Vec<&'static str> {
        if hook == "before_model" {
            vec!["end"]
        } else {
            Vec::new()
        }
    }
    fn has_after_model(&self) -> bool {
        true
    }
    fn after_model<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            Ok(Some(vec![
                (
                    "thread_model_call_count".into(),
                    json!(count(state, "thread_model_call_count") + 1),
                ),
                (
                    "run_model_call_count".into(),
                    json!(count(state, "run_model_call_count") + 1),
                ),
            ]))
        })
    }
}
