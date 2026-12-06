//! `SubAgentMiddleware` and the `task` tool (`deepagents/middleware/subagents.py`): each call
//! runs a compiled sub-agent graph as a nested run in the tool task's namespace (upstream streams
//! the sub-agent inside the tool, so it checkpoints under the same namespace), with the parent's
//! state minus excluded and private keys and a single `HumanMessage(description)`; the reply is
//! the sub-agent's last non-empty AI text, and changed shared keys (e.g. `files`) flow back.

use std::sync::{Arc, OnceLock};

use quantum_agent::prelude::*;
use quantum_agent_llm::{messages, *};
use serde_json::{Map, Value, json};

use crate::agents::Middleware;
use crate::agents::messages::{msg_text, tool_message};
use quantum_agent::checkpoint::value::BoxFut;
use quantum_agent::errors::fail;
use quantum_agent::graph::{SubCheckpointer, subgraph};
use quantum_agent_llm::tool::{Tool, ToolOutput, ToolRef, tool_fn};

pub const DEFAULT_SUBAGENT_PROMPT: &str = "In order to complete the objective that the user asks of you, you have access to a number of standard tools.\n\nThe calling agent only sees your final assistant message, not your intermediate work, tool results, or status tracking. Ensure your final\nresponse contains the complete answer.";

pub const DEFAULT_GENERAL_PURPOSE_DESCRIPTION: &str = "General-purpose agent for researching complex questions, searching for files and content, and executing multi-step tasks. When you are searching for a keyword or file and are not confident that you will find the right match in the first few tries use this agent to perform the search for you. This agent has access to all tools as the main agent.";

pub const TASK_TOOL_DESCRIPTION: &str = "Launch an ephemeral subagent to handle a complex, multi-step task.\n\nAvailable agent types and the tools they have access to:\n{available_agents}\n\nSpecify subagent_type to select the agent. Usage notes:\n- Launch multiple agents concurrently when their tasks are independent, using a single message with multiple tool calls.\n- Each invocation is stateless by default: the agent sees only the prompt you give it and returns a single final report. Put full detail in the prompt and state exactly what it should return \u{2014} unless an agent type below says it inherits your conversation instead.\n- The agent's report is not shown to the user; relay a summary yourself.\n- Tell the agent whether to create content, analyze, or only research, since it can't necessarily see the user's intent unless it inherits your conversation, as noted per agent type below.\n- If an agent's description says to use it proactively, do so without waiting to be asked.\n- When only general-purpose is available, use it for any complex, context-heavy task; it has the same capabilities as the main agent.";

/// State keys never passed to or returned from a sub-agent (`_EXCLUDED_STATE_KEYS`).
const EXCLUDED: [&str; 8] = [
    "messages",
    "todos",
    "structured_response",
    "skills_metadata",
    "pinned_skills",
    "_skill_tools_disclosed",
    FORKED_CONTEXT_KEY,
    "rubric",
];

/// State a fork must not resume (`_FORK_EXCLUDED_STATE_KEYS`).
const FORK_EXCLUDED: [&str; 6] = [
    "structured_response",
    "pinned_skills",
    "rubric",
    "_summarization_event",
    "_summarization_session_id",
    "_skill_tools_disclosed",
];

/// `_FORKED_CONTEXT_KEY`: set on a forked sub-agent's own initial state.
pub const FORKED_CONTEXT_KEY: &str = "_deepagents_forked_context";

/// `_FORK_RECURSION_REFUSAL`.
pub const FORK_RECURSION_REFUSAL: &str = "You are a subagent and cannot delegate to another subagent. Complete this task yourself instead of calling this tool again.";

/// `_FORK_TASK_PREAMBLE`.
pub const FORK_TASK_PREAMBLE: &str = "[The messages above are a prior conversation you are continuing as the subagent that was just invoked. Any mention in them of delegating to a subagent already happened \u{2014} you are that subagent, not the one being asked to delegate further. If you try to delegate to another subagent yourself, it will be refused \u{2014} complete this task directly. Use the specific facts, figures, and identifiers already established in that conversation when completing the task below \u{2014} do not answer generically when exact details are already available above. Your actual task is below.]\n\n";

/// `_FORKED_SUBAGENT_TOOL_NOTE`.
const FORKED_NOTE: &str =
    " (inherits your full conversation and system prompt \u{2014} no need to restate context here)";

/// A compiled sub-agent the `task` tool can run.
#[derive(Clone)]
pub struct CompiledSubAgent {
    pub name: String,
    pub description: String,
    pub graph: Arc<Graph>,
    /// `mode="fork"`: the sub-agent continues the parent's conversation.
    pub fork: bool,
    /// A declarative spec (`create_quantum_agent_preset` built its stack): a fork inherits private state
    /// too; a provided runnable is opaque.
    pub declarative: bool,
    /// A declarative fork's own `system_prompt`, delivered with the task.
    pub fork_instructions: Option<String>,
}

impl CompiledSubAgent {
    /// `{"name", "description", "runnable"}`: an isolated sub-agent. The `task` tool streams it
    /// with `output_keys=graph.output_channels` (`_run_subagent`), so its `values` / `updates`
    /// report only its output channels.
    pub fn new(name: impl Into<String>, description: impl Into<String>, graph: Arc<Graph>) -> Self {
        let mut g = (*graph).clone();
        g.stream_keys = g.output_keys.clone();
        CompiledSubAgent {
            name: name.into(),
            description: description.into(),
            graph: Arc::new(g),
            fork: false,
            declarative: false,
            fork_instructions: None,
        }
    }
}

pub struct SubAgentMiddleware {
    pub subagents: Vec<CompiledSubAgent>,
    /// Private keys of the main agent's state schemas (stripped from sub-agent input/output).
    pub private_keys: Vec<String>,
    /// `task_description=`: replaces the `task` tool's description (`{available_agents}` filled).
    pub task_description: Option<String>,
    /// Filled with the `task` tool once built, for forked sub-agents' own `task` tool.
    pub fork_task: Option<Arc<OnceLock<ToolRef>>>,
}

/// One listing line (`_describe_subagent_for_tool`).
fn describe(name: &str, description: &str, forked: bool) -> String {
    format!(
        "- {name}: {description}{}",
        if forked { FORKED_NOTE } else { "" }
    )
}

/// The `task` tool's description for sub-agents `(name, description, forked)`.
pub fn task_tool_description(subagents: &[(String, String, bool)], custom: Option<&str>) -> String {
    let list = subagents
        .iter()
        .map(|(n, d, f)| describe(n, d, *f))
        .collect::<Vec<_>>()
        .join("\n");
    match custom {
        None => TASK_TOOL_DESCRIPTION.replace("{available_agents}", &list),
        Some(c) if c.contains("{available_agents}") => c.replace("{available_agents}", &list),
        Some(c) => c.to_string(),
    }
}

/// The `task` tool's description for these sub-agents.
pub fn task_description(subagents: &[CompiledSubAgent]) -> String {
    let specs: Vec<(String, String, bool)> = subagents
        .iter()
        .map(|s| (s.name.clone(), s.description.clone(), s.fork))
        .collect();
    task_tool_description(&specs, None)
}

/// `TaskToolSchema`.
fn task_schema() -> Value {
    json!({
        "properties": {
            "description": {"description": "A detailed description of the task for the subagent to perform autonomously. Include all necessary context and specify the expected output format.", "type": "string"},
            "subagent_type": {"description": "The type of subagent to use. Must be one of the available agent types listed in the tool description.", "type": "string"}
        },
        "required": ["description", "subagent_type"],
        "title": "TaskToolSchema",
        "type": "object"
    })
}

/// `_fork_messages`: the parent's effective conversation (without the delegating AI message),
/// then the task.
pub fn fork_messages(
    msgs: &[Value],
    event: Option<&Value>,
    description: &str,
    instructions: Option<&str>,
) -> Vec<Value> {
    fork_messages_with(msgs, event, description, FORK_TASK_PREAMBLE, instructions)
}

/// `_fork_messages(…, preamble=…)`.
pub fn fork_messages_with(
    msgs: &[Value],
    event: Option<&Value>,
    description: &str,
    preamble: &str,
    instructions: Option<&str>,
) -> Vec<Value> {
    let mut history = msgs.to_vec();
    if history
        .last()
        .is_some_and(|m| messages::is_ai(m) && !messages::tool_calls(m).is_empty())
    {
        history.pop();
    }
    let mut out = crate::middleware::summarization::apply_event(&history, event).into_owned();
    let task = match instructions.filter(|i| !i.is_empty()) {
        Some(i) => format!("{preamble}{i}\n\n{description}"),
        None => format!("{preamble}{description}"),
    };
    out.push(messages::human(&task, None));
    out
}

fn task_tool(subagents: Vec<CompiledSubAgent>, private: Vec<String>, desc: String) -> ToolRef {
    let subs = Arc::new(subagents);
    let private = Arc::new(private);
    tool_fn("task", &desc, task_schema(), move |a, rt| {
        let subs = subs.clone();
        let private = private.clone();
        async move {
            let description = a.get("description").and_then(Value::as_str).unwrap_or("").to_string();
            let ty = a.get("subagent_type").and_then(Value::as_str).unwrap_or("").to_string();
            if rt.state.get(FORKED_CONTEXT_KEY).is_some_and(quantum_agent::pycompat::truthy) {
                return Ok::<_, Fail>(ToolOutput::Content(json!(FORK_RECURSION_REFUSAL)));
            }
            let Some(sub) = subs.iter().find(|s| s.name == ty) else {
                let allowed = subs.iter().map(|s| format!("`{}`", s.name)).collect::<Vec<_>>().join(", ");
                return Ok(ToolOutput::Content(json!(format!("We cannot invoke subagent {ty} because it does not exist, the only allowed types are {allowed}"))));
            };
            if rt.tool_call_id.is_empty() {
                return Err(fail("ValueError", "Tool call ID is required for subagent invocation"));
            }
            let state: Map<String, Value> = rt.state.as_object().cloned().unwrap_or_default();
            let isolated = |k: &String| !EXCLUDED.contains(&k.as_str()) && !private.contains(k);
            let input: Map<String, Value> = if sub.fork {
                let mut inherited: Map<String, Value> = if sub.declarative {
                    let mut m: Map<String, Value> = state.iter().filter(|(k, _)| !FORK_EXCLUDED.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
                    m.insert(FORKED_CONTEXT_KEY.into(), json!(true));
                    m
                } else {
                    state.iter().filter(|(k, _)| isolated(k)).map(|(k, v)| (k.clone(), v.clone())).collect()
                };
                let msgs = messages::as_list(state.get("messages").unwrap_or(&Value::Null));
                inherited.insert(
                    "messages".into(),
                    Value::Array(fork_messages(&msgs, state.get("_summarization_event"), &description, sub.fork_instructions.as_deref())),
                );
                inherited
            } else {
                let mut m: Map<String, Value> = state.iter().filter(|(k, _)| isolated(k)).map(|(k, v)| (k.clone(), v.clone())).collect();
                m.insert("messages".into(), json!([messages::human(&description, None)]));
                m
            };
            let inputs = input.clone();
            let run = subgraph(sub.graph.clone(), SubCheckpointer::Inherit);
            let ns = rt.ctx.info().checkpoint_ns.clone();
            let out = run(NodeInput::Arg(Arc::new(Value::Object(input))), rt.ctx.clone()).await?;
            let NodeOut::Update(vals) = out else { return Err(fail("TypeError", "subagent returned no state")) };
            let result: Map<String, Value> = vals.into_iter().map(|(k, v)| (k, v.to_value())).collect();
            let Some(msgs) = result.get("messages") else {
                return Err(fail("ValueError", "CompiledSubAgent must return a state containing a 'messages' key. Custom StateGraphs used with CompiledSubAgent should include 'messages' in their state schema to communicate results back to the main agent."));
            };
            let mut update: Vec<(String, CVal)> = result
                .iter()
                .filter(|(k, v)| isolated(k) && inputs.get(*k) != Some(*v))
                .map(|(k, v)| (k.clone(), CVal::json(v.clone())))
                .collect();
            // a structured response is the result; else the last non-empty AI text
            let content = match result.get("structured_response").filter(|v| !v.is_null()) {
                Some(v) => crate::agents::messages::json_dumps_ascii(v),
                None => {
                    let mut content = String::new();
                    for m in messages::as_list(msgs).iter().rev() {
                        if messages::is_ai(m) {
                            let t = msg_text(m);
                            let t = t.trim_end();
                            if !t.is_empty() {
                                content = t.to_string();
                                break;
                            }
                        }
                    }
                    content
                }
            };
            let mut tm = tool_message(content, &rt.tool_call_id, None, "success");
            if !ns.is_empty() {
                tm["artifact"] = json!({"checkpoint_ns": ns});
            }
            update.push(("messages".into(), CVal::Seq(Arc::new(vec![Arc::new(tm)]))));
            Ok(ToolOutput::Command(Command { update, update_dict: true, ..Default::default() }))
        }
    })
    .into_ref()
}

/// The `task` tool as a forked sub-agent sees it: the parent's tool (same name, description and
/// schema, so the fork's tool block matches), which refuses inside a fork.
struct LateTask {
    cell: Arc<OnceLock<ToolRef>>,
    description: String,
    schema: Value,
    injected: Injected,
}

impl Tool for LateTask {
    fn name(&self) -> &str {
        "task"
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn args_schema(&self) -> &Value {
        &self.schema
    }
    fn injected(&self) -> &Injected {
        &self.injected
    }
    fn return_direct(&self) -> bool {
        false
    }
    fn invoke(
        &self,
        args: Map<String, Value>,
        rt: ToolRuntime,
    ) -> BoxFut<Result<ToolOutput, Fail>> {
        match self.cell.get() {
            Some(t) => t.invoke(args, rt),
            None => Box::pin(async { Ok(ToolOutput::Content(json!(FORK_RECURSION_REFUSAL))) }),
        }
    }
}

/// `_ForkTaskToolMiddleware`: gives a forked sub-agent the real `task` tool (refused inside a
/// fork) and the private `_deepagents_forked_context` channel.
pub struct ForkTaskToolMiddleware {
    pub cell: Arc<OnceLock<ToolRef>>,
    pub description: String,
}

impl Middleware for ForkTaskToolMiddleware {
    fn name(&self) -> String {
        "_ForkTaskToolMiddleware".into()
    }
    fn tools(&self) -> Vec<ToolRef> {
        let mut schema = task_schema();
        if let Some(o) = schema.as_object_mut() {
            o.entry("title").or_insert_with(|| json!("task"));
        }
        vec![Arc::new(LateTask {
            cell: self.cell.clone(),
            description: self.description.clone(),
            schema,
            injected: Injected::default(),
        })]
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![(FORKED_CONTEXT_KEY.into(), Channel::LastValue.into())]
    }
    fn omit_from_output(&self) -> Vec<String> {
        vec![FORKED_CONTEXT_KEY.into()]
    }
}

impl Middleware for SubAgentMiddleware {
    fn name(&self) -> String {
        "SubAgentMiddleware".into()
    }
    fn tools(&self) -> Vec<ToolRef> {
        let specs: Vec<(String, String, bool)> = self
            .subagents
            .iter()
            .map(|s| (s.name.clone(), s.description.clone(), s.fork))
            .collect();
        let desc = task_tool_description(&specs, self.task_description.as_deref());
        let t = task_tool(self.subagents.clone(), self.private_keys.clone(), desc);
        if let Some(cell) = &self.fork_task {
            let _ = cell.set(t.clone());
        }
        vec![t]
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
}
