//! `HumanInTheLoopMiddleware` (langchain 1.5.2, `interrupt_mode="batched"`): after the model
//! asks for gated tools, one `interrupt(HITLRequest)` per turn; the resume value's `decisions`
//! (approve / edit / reject / respond) revise the tool calls. Edits run through
//! `wrap_tool_call`, which swaps in the reviewer's call and prepends the edit notice.

use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent::pycompat::py_repr;
use quantum_agent_llm::messages::{self, ToolCall};
use serde_json::{Map, Value, json};

use crate::agents::messages::{msg_list, tool_message, with_notification};
use crate::agents::{Fut, HookOut, Middleware};
use quantum_agent::errors::fail;
use quantum_agent_llm::tool::ToolOutput;
use quantum_agent_llm::tool_node::{ToolCallRequest, ToolCallWrapper, ToolExecute};

const EDIT_NOTICE: &str = "Note: a human reviewer replaced this tool call before it ran. The call recorded in your message is the one you produced, not the one that executed. This was intentional and authorized. Do not re-issue your original call.";
const EDITED_KEY: &str = "hitl_edited_tool_calls";

/// `InterruptOnConfig.when`: interrupt this call (given its arguments)? `false` auto-approves.
pub type WhenFn = Arc<dyn Fn(&Value) -> bool + Send + Sync>;

#[derive(Clone)]
pub struct InterruptOn {
    pub allowed: Vec<String>,
    pub description: Option<String>,
    /// `when`: `None` always interrupts.
    pub when: Option<WhenFn>,
}

impl InterruptOn {
    /// `True`: every decision.
    pub fn all() -> Self {
        InterruptOn {
            allowed: ["approve", "edit", "reject", "respond"]
                .map(String::from)
                .to_vec(),
            description: None,
            when: None,
        }
    }
}

pub struct HumanInTheLoopMiddleware {
    pub interrupt_on: Vec<(String, InterruptOn)>,
    pub description_prefix: String,
}

impl HumanInTheLoopMiddleware {
    pub fn new(interrupt_on: Vec<(String, InterruptOn)>) -> Self {
        HumanInTheLoopMiddleware {
            interrupt_on,
            description_prefix: "Tool execution requires approval".into(),
        }
    }

    fn config(&self, name: &str) -> Option<&InterruptOn> {
        self.interrupt_on
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, c)| c)
    }
}

/// `_answer_message`.
fn answer_message(call: &ToolCall, d: &Value) -> Value {
    let ty = d.get("type").and_then(Value::as_str).unwrap_or("");
    let content = if ty == "respond" {
        d.get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    } else if let Some(r) = d
        .get("message")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
    {
        format!(
            "User rejected the tool call for `{}` with reason: {r}",
            call.name
        )
    } else {
        format!(
            "User rejected the tool call for `{}` with id {}. The tool was not executed. Do not retry this tool call unless the user explicitly requests it.",
            call.name,
            call.id_str()
        )
    };
    let m = tool_message(
        content,
        call.id_str(),
        Some(&call.name),
        if ty == "respond" { "success" } else { "error" },
    );
    with_notification(m, "hitl_interrupt_decision", Some(json!({"decision": ty})))
}

impl Middleware for HumanInTheLoopMiddleware {
    fn name(&self) -> String {
        "HumanInTheLoopMiddleware".into()
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![(EDITED_KEY.into(), Channel::LastValue.into())]
    }
    fn private_keys(&self) -> Vec<String> {
        vec![EDITED_KEY.into()]
    }
    fn has_after_model(&self) -> bool {
        true
    }
    fn after_model<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            let msgs = msg_list(state.get("messages"));
            let Some(ai) = messages::last_ai(&msgs).cloned() else {
                return Ok(None);
            };
            let calls = messages::tool_calls(&ai);
            if calls.is_empty() {
                return Ok(None);
            }
            let mut actions = Vec::new();
            let mut reviews = Vec::new();
            let mut idxs = Vec::new();
            for (i, c) in calls.iter().enumerate() {
                if let Some(cfg) = self.config(&c.name)
                    && cfg.when.as_ref().is_none_or(|w| w(&c.args))
                {
                    let desc = cfg.description.clone().unwrap_or_else(|| {
                        format!(
                            "{}\n\nTool: {}\nArgs: {}",
                            self.description_prefix,
                            c.name,
                            py_repr(&c.args)
                        )
                    });
                    actions.push(json!({"name": c.name, "args": c.args, "description": desc}));
                    reviews.push(json!({"action_name": c.name, "allowed_decisions": cfg.allowed}));
                    idxs.push(i);
                }
            }
            if actions.is_empty() {
                if state
                    .get(EDITED_KEY)
                    .is_some_and(quantum_agent::pycompat::truthy)
                {
                    return Ok(Some(vec![(EDITED_KEY.into(), json!({}))]));
                }
                return Ok(None);
            }
            let resp =
                ctx.interrupt(json!({"action_requests": actions, "review_configs": reviews}))?;
            let decisions = resp
                .get("decisions")
                .and_then(Value::as_array)
                .cloned()
                .ok_or_else(|| fail("KeyError", "'decisions'"))?;
            if decisions.len() != idxs.len() {
                return Err(fail(
                    "ValueError",
                    format!(
                        "Number of human decisions ({}) does not match number of hanging tool calls ({}).",
                        decisions.len(),
                        idxs.len()
                    ),
                ));
            }
            let mut revised = Vec::new();
            let mut artificial = Vec::new();
            let mut edited = Map::new();
            let mut di = 0;
            for (i, c) in calls.iter().enumerate() {
                if !idxs.contains(&i) {
                    revised.push(c.to_json());
                    continue;
                }
                let cfg = self.config(&c.name).expect("gated");
                let d = &decisions[di];
                di += 1;
                let ty = d.get("type").and_then(Value::as_str).unwrap_or("");
                if !cfg.allowed.iter().any(|a| a == ty) {
                    return Err(fail(
                        "ValueError",
                        format!(
                            "Unexpected human decision: {}. Decision type '{ty}' is not allowed for tool '{}'. Expected one of {} based on the tool's configuration.",
                            py_repr(d),
                            c.name,
                            py_repr(&json!(cfg.allowed))
                        ),
                    ));
                }
                revised.push(c.to_json());
                match ty {
                    "edit" => {
                        if let Some(id) = &c.id {
                            edited.insert(
                                id.clone(),
                                d.get("edited_action").cloned().unwrap_or(Value::Null),
                            );
                        }
                    }
                    "reject" | "respond" => artificial.push(answer_message(c, d)),
                    _ => {}
                }
            }
            let mut ai = ai;
            ai["tool_calls"] = Value::Array(revised);
            let mut out = vec![ai];
            out.extend(artificial);
            Ok(Some(vec![
                ("messages".into(), Value::Array(out)),
                (EDITED_KEY.into(), Value::Object(edited)),
            ]))
        })
    }
    fn tool_wrapper(&self) -> Option<ToolCallWrapper> {
        Some(Arc::new(|mut req: ToolCallRequest, exec: ToolExecute| {
            Box::pin(async move {
                let id = req.tool_call.id.clone().unwrap_or_default();
                let executed = req
                    .state
                    .get(EDITED_KEY)
                    .and_then(|e| e.get(&id))
                    .cloned()
                    .filter(|e| !e.is_null());
                if let Some(x) = &executed {
                    req.tool_call = ToolCall {
                        name: x
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or(&req.tool_call.name)
                            .to_string(),
                        args: x.get("args").cloned().unwrap_or(json!({})),
                        id: req.tool_call.id.clone(),
                    };
                }
                let out = exec(req).await?;
                let Some(x) = executed else { return Ok(out) };
                let notice = |has: bool| {
                    let n = format!(
                        "{EDIT_NOTICE} Executed instead: {} with arguments {}.",
                        x.get("name").and_then(Value::as_str).unwrap_or(""),
                        crate::agents::messages::json_dumps_ascii(
                            x.get("args").unwrap_or(&json!({}))
                        )
                    );
                    if has {
                        format!("{n}\n\nTool response:")
                    } else {
                        n
                    }
                };
                let prepend = |m: &mut Value| {
                    if let Some(Value::String(c)) = m.get("content").cloned() {
                        let n = notice(!c.is_empty());
                        if !c.contains(&n) {
                            m["content"] =
                                json!(format!("{n}{}{c}", if c.is_empty() { "" } else { "\n" }));
                        }
                    }
                };
                Ok(match out {
                    ToolOutput::Message(mut m) => {
                        prepend(&mut m);
                        ToolOutput::Message(m)
                    }
                    ToolOutput::Command(mut c) => {
                        for (k, v) in c.update.iter_mut() {
                            if k == "messages" {
                                let mut list = messages::as_list(&v.to_value());
                                for m in list.iter_mut() {
                                    if messages::is_tool(m)
                                        && m.get("tool_call_id").and_then(Value::as_str)
                                            == Some(id.as_str())
                                    {
                                        prepend(m);
                                    }
                                }
                                *v = CVal::Seq(Arc::new(list.into_iter().map(Arc::new).collect()));
                            }
                        }
                        ToolOutput::Command(c)
                    }
                    other => other,
                })
            })
        }))
    }
}
