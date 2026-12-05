//! Live tests require `LG_LIVE_LLM=1`, `LG_LLM_BASE_URL`, `LG_LLM_MODEL`, and
//! `LG_LLM_KEY_FILE`. The key is read from the file and never printed.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use quantum_agent::errors::fail;
use quantum_agent::pregel::{get_state, get_state_history};
use quantum_agent::prelude::*;
use quantum_agent::stream::StreamCfg;
use quantum_agent_llm::ToolNode;
use quantum_agent_llm::chat_model::ChatModel;
use quantum_agent_llm::openai::{ChatOpenAi, OpenAiConfig};
use quantum_agent_llm::tool::{ToolRef, tool_fn};
use serde_json::{Value, json};

#[path = "../react_graph/mod.rs"]
mod react_graph;
pub use react_graph::react_graph;

pub const SYSTEM: &str = "You are a careful calculator agent. Use the tools for every arithmetic step and every price \
lookup; never compute in your head. Call tools one step at a time when a result is needed \
for the next step. When done, answer with the final number.";

/// (question, expected number, tools that must be called)
pub const QUESTIONS: [(&str, i64, &[&str]); 3] = [
    ("What is (17 + 25) * 3?", 126, &["add", "multiply"]),
    ("What is the price of 4 cherries plus the price of 9 bananas? Use lookup for unit prices.", 75, &["lookup", "multiply", "add"]),
    ("Compute (123 + 877) * (6 + 7).", 13000, &["add", "multiply"]),
];

pub fn price(item: &str) -> Option<i64> {
    let key = item.to_lowercase();
    let key = key.trim_end_matches('s').replace("cherrie", "cherry");
    match key.as_str() {
        "apple" => Some(7),
        "banana" => Some(3),
        "cherry" => Some(12),
        "durian" => Some(41),
        _ => None,
    }
}

pub fn config() -> OpenAiConfig {
    let base = std::env::var("LG_LLM_BASE_URL").expect("set LG_LLM_BASE_URL for live tests");
    let model = std::env::var("LG_LLM_MODEL").expect("set LG_LLM_MODEL for live tests");
    let key = std::env::var("LG_LLM_KEY_FILE").expect("set LG_LLM_KEY_FILE for live tests");
    OpenAiConfig::new(base, model)
        .api_key_file(key)
        .temperature(0.0)
        // usage on streamed calls (ChatOpenAI turns it on only for the default OpenAI base URL)
        .stream_usage(true)
        .timeout(Duration::from_secs(90))
}

pub fn model() -> ChatOpenAi {
    ChatOpenAi::new(config()).expect("model")
}

fn int_arg(a: &serde_json::Map<String, Value>, k: &str) -> Result<i64, Fail> {
    a.get(k).and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).ok_or_else(|| fail("ValueError", format!("{k} must be an integer")))
}

fn two_ints() -> Value {
    json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]})
}

pub fn tools() -> Vec<ToolRef> {
    vec![
        tool_fn("add", "Add two integers.", two_ints(), |a, _rt| async move { Ok::<_, Fail>(json!(int_arg(&a, "a")? + int_arg(&a, "b")?)) }).into_ref(),
        tool_fn("multiply", "Multiply two integers.", two_ints(), |a, _rt| async move { Ok::<_, Fail>(json!(int_arg(&a, "a")? * int_arg(&a, "b")?)) }).into_ref(),
        tool_fn(
            "lookup",
            "Look up the unit price of an item (apple, banana, cherry, durian).",
            json!({"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}),
            |a, _rt| async move {
                let item = a.get("item").and_then(Value::as_str).unwrap_or("").to_string();
                price(&item).map(|p| json!(p)).ok_or_else(|| fail("KeyError", format!("'{item}'")))
            },
        )
        .into_ref(),
    ]
}

/// A tool that asks a human (`interrupt`) before it "transfers" money.
pub fn transfer_tool() -> ToolRef {
    tool_fn(
        "transfer",
        "Transfer an amount of dollars to a recipient. Requires human approval.",
        json!({"type": "object", "properties": {"to": {"type": "string"}, "amount": {"type": "integer"}}, "required": ["to", "amount"]}),
        |a, rt| async move {
            let answer = rt.ctx.interrupt(json!({"question": "approve transfer?", "args": a}))?;
            let ok = answer.as_str() == Some("approve");
            Ok::<_, Fail>(json!(if ok {
                format!("transfer of {} to {} completed, confirmation code TX-{}", a["amount"], a["to"].as_str().unwrap_or(""), 4242)
            } else {
                "transfer rejected by the human reviewer".to_string()
            }))
        },
    )
    .into_ref()
}

pub fn agent(model: Arc<dyn ChatModel>, tools: Vec<ToolRef>, system: Option<&str>, compile: CompileOpts) -> Arc<Graph> {
    react_graph(model, ToolNode::new(tools), Some(system.unwrap_or(SYSTEM)), compile)
}

pub fn values(s: &[(String, CVal)]) -> Value {
    Value::Object(s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
}

pub fn messages_of(state: &Value) -> Vec<Value> {
    state.get("messages").and_then(Value::as_array).cloned().unwrap_or_default()
}

/// Numbers in a text (commas between digits dropped).
pub fn numbers(text: &str) -> Vec<i64> {
    let cleaned: String = text.chars().filter(|c| *c != ',').collect();
    cleaned
        .split(|c: char| !c.is_ascii_digit() && c != '-')
        .filter_map(|t| t.trim_matches('-').parse().ok())
        .collect()
}

/// Invariants of one finished agent run over `msgs` (all messages of the thread from `from`).
pub struct Check {
    pub items: Vec<(&'static str, bool, String)>,
}

impl Check {
    pub fn ok(&self, name: &str) -> bool {
        self.items.iter().any(|(n, ok, _)| *n == name && *ok)
    }
    pub fn all(&self) -> bool {
        self.items.iter().all(|(_, ok, _)| *ok)
    }
    pub fn failures(&self) -> Vec<String> {
        self.items.iter().filter(|(_, ok, _)| !ok).map(|(n, _, d)| format!("{n}: {d}")).collect()
    }
}

/// Recompute a tool result from its call.
fn expected_tool_result(name: &str, args: &Value) -> Option<String> {
    let i = |k: &str| args.get(k).and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())));
    match name {
        "add" => Some((i("a")? + i("b")?).to_string()),
        "multiply" => Some((i("a")? * i("b")?).to_string()),
        "lookup" => price(args.get("item")?.as_str()?).map(|p| p.to_string()),
        _ => None,
    }
}

pub fn check_run(msgs: &[Value], expected: i64, required: &[&str], max_ai: usize) -> Check {
    let mut items = Vec::new();
    let ai: Vec<&Value> = msgs.iter().filter(|m| m["type"] == "ai").collect();
    let tool_msgs: Vec<&Value> = msgs.iter().filter(|m| m["type"] == "tool").collect();
    let calls: Vec<&Value> = ai.iter().flat_map(|m| m["tool_calls"].as_array().into_iter().flatten()).collect();
    // every tool call answered by exactly one ToolMessage with its id and name, after it
    let mut by_id: HashMap<&str, Vec<&Value>> = HashMap::new();
    for t in &tool_msgs {
        by_id.entry(t["tool_call_id"].as_str().unwrap_or("")).or_default().push(t);
    }
    let mut pair_err = String::new();
    for c in &calls {
        let id = c["id"].as_str().unwrap_or("");
        match by_id.get(id).map(Vec::as_slice) {
            Some([t]) if t["name"] == c["name"] => {}
            other => pair_err.push_str(&format!("call {id} {} -> {:?}; ", c["name"], other.map(|v| v.len()))),
        }
    }
    if tool_msgs.len() != calls.len() {
        pair_err.push_str(&format!("{} tool messages for {} calls", tool_msgs.len(), calls.len()));
    }
    items.push(("tool_messages_paired", pair_err.is_empty(), pair_err));
    // ids unique and non-empty
    let ids: Vec<&str> = calls.iter().map(|c| c["id"].as_str().unwrap_or("")).collect();
    let unique = ids.iter().all(|i| !i.is_empty()) && ids.iter().collect::<HashSet<_>>().len() == ids.len();
    items.push(("tool_call_ids_unique", unique, format!("{ids:?}")));
    // each tool result is what the call's args give (args well-formed, tool ran correctly)
    let mut arg_err = String::new();
    for c in &calls {
        let id = c["id"].as_str().unwrap_or("");
        let got = by_id.get(id).and_then(|v| v.first()).map(|t| messages_content(t));
        let want = expected_tool_result(c["name"].as_str().unwrap_or(""), &c["args"]);
        if want.is_none() || got != want {
            arg_err.push_str(&format!("{}({}) -> {:?} want {:?}; ", c["name"], c["args"], got, want));
        }
    }
    items.push(("tool_args_valid", arg_err.is_empty(), arg_err));
    let called: HashSet<&str> = calls.iter().filter_map(|c| c["name"].as_str()).collect();
    let missing: Vec<&&str> = required.iter().filter(|r| !called.contains(**r)).collect();
    items.push(("required_tools_called", missing.is_empty(), format!("missing {missing:?}, called {called:?}")));
    let last = msgs.last();
    let final_text = last.filter(|m| m["type"] == "ai" && m["tool_calls"].as_array().is_none_or(Vec::is_empty)).map(messages_content);
    let correct = final_text.as_deref().is_some_and(|t| numbers(t).contains(&expected));
    items.push(("final_answer_correct", correct, format!("{final_text:?} want {expected}")));
    let sorry = msgs.iter().any(|m| messages_content(m).contains("need more steps"));
    items.push(("steps_within_limit", ai.len() <= max_ai && !sorry, format!("{} AI messages (limit {max_ai})", ai.len())));
    // shape of AI messages (langchain-openai conformance)
    let mut shape_err = String::new();
    for m in &ai {
        for k in ["content", "id", "tool_calls", "invalid_tool_calls", "usage_metadata", "response_metadata"] {
            if m.get(k).is_none() {
                shape_err.push_str(&format!("{} lacks {k}; ", m["id"]));
            }
        }
        if !m["id"].as_str().is_some_and(|i| i.starts_with("lc_run--")) {
            shape_err.push_str(&format!("id {}; ", m["id"]));
        }
        let u = &m["usage_metadata"];
        if !(u["input_tokens"].is_i64() && u["output_tokens"].is_i64() && u["total_tokens"].is_i64()) {
            shape_err.push_str(&format!("usage {u}; "));
        }
    }
    items.push(("message_shape", shape_err.is_empty(), shape_err));
    Check { items }
}

pub fn messages_content(m: &Value) -> String {
    match &m["content"] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Checkpoint invariants: history newest first with steps strictly decreasing, each parent the
/// next older one, and the newest entry's values equal to `final_state` and to `get_state`.
pub async fn check_history(g: &Arc<Graph>, saver: &Saver, thread: &str, final_state: &Value) -> (bool, String) {
    let hist = get_state_history(g, saver, thread, None, None, None).await.unwrap();
    let mut err = String::new();
    let steps: Vec<i64> = hist.iter().map(|s| s.metadata.as_ref().and_then(|m| m["step"].as_i64()).unwrap_or(i64::MIN)).collect();
    if !steps.windows(2).all(|w| w[0] > w[1]) {
        err.push_str(&format!("steps not decreasing {steps:?}; "));
    }
    for w in hist.windows(2) {
        if w[0].parent_checkpoint_id != w[1].checkpoint_id {
            err.push_str("parent chain broken; ");
            break;
        }
    }
    let newest = hist.first().map(|s| values(&s.values)).unwrap_or(Value::Null);
    if &newest != final_state {
        err.push_str("newest checkpoint != final state; ");
    }
    let now = get_state(g, saver, thread, None, false).await.unwrap();
    if values(&now.values) != newest || now.checkpoint_id != hist.first().and_then(|s| s.checkpoint_id.clone()) {
        err.push_str("get_state != newest checkpoint; ");
    }
    if !now.next.is_empty() {
        err.push_str(&format!("run not finished, next={:?}; ", now.next));
    }
    (err.is_empty(), format!("{} checkpoints {}", hist.len(), err))
}

/// Run one invocation; returns the last `values` state and the stream events.
pub async fn run(g: &Arc<Graph>, saver: &Saver, thread: &str, input: Input, stream: StreamCfg) -> Result<(Value, Vec<Event>), Fail> {
    let mut events = Vec::new();
    let opts = RunOpts { stream, recursion_limit: 25, ..Default::default() };
    invoke(g, saver, thread, input, &opts, &mut |e| events.push(e)).await?;
    let state = get_state(g, saver, thread, None, false).await?;
    Ok((values(&state.values), events))
}

pub fn human(text: &str) -> Value {
    json!({"messages": [{"type": "human", "content": text}]})
}
