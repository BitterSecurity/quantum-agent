//! The Quantum Agent server under test: W1 registered as a generated server registers graphs.
//!
//! W1 is the twin of `python/agents.py`: the graph Python's `create_react_agent` builds with a
//! system prompt, two tools and no other options, so a run makes three model calls (`lookup`,
//! `calculate`, the answer). The model is the mock at `$BENCH_MODEL_URL`.

use std::sync::Arc;
use std::time::Duration;

use quantum_agent::graph::{PathMap, StateView};
use quantum_agent::managed::Managed;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::{ChatModelRef, ModelRequest, ToolSpec};
use quantum_agent_llm::messages;
use quantum_agent_llm::openai::{ChatOpenAi, OpenAiConfig};
use quantum_agent_llm::tool::{ToolRef, tool_fn};
use quantum_agent_llm::tool_node::{ToolNode, tool_call_with_context};
use serde_json::{Map, Value, json};

const W1_PROMPT: &str = "[w1] You are a support assistant. Look facts up with `lookup` and compute with `calculate`, then answer briefly.";

const FACTS: &[(&str, &str)] = &[
    ("billing", "Invoices are issued on the first business day of each month."),
    ("refund", "Refunds are processed within 5 business days."),
    ("plan", "The team plan includes 12 seats."),
];

const SORRY: &str = "Sorry, need more steps to process this request.";

fn main() {
    quantum_agent_api::launch::main_with(|s| {
        s.graph("w1", w1)?;
        Ok(())
    })
}

fn model() -> Result<ChatOpenAi, Fail> {
    let base = std::env::var("BENCH_MODEL_URL").unwrap_or_else(|_| "http://127.0.0.1:2690/v1".into());
    ChatOpenAi::new(OpenAiConfig::new(base, "scripted").temperature(0.0).timeout(Duration::from_secs(300)))
}

fn arg(a: &Map<String, Value>, k: &str) -> String {
    a.get(k).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn lookup() -> ToolRef {
    tool_fn(
        "lookup",
        "Look up a support fact (billing, refund, plan).",
        json!({"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}),
        |a, _rt| async move {
            let t = arg(&a, "topic").to_lowercase();
            Ok::<_, Fail>(json!(FACTS.iter().find(|(k, _)| t.contains(k)).map(|(_, v)| *v).unwrap_or("No fact recorded for that topic.")))
        },
    )
    .into_ref()
}

fn calculate() -> ToolRef {
    tool_fn(
        "calculate",
        "Multiply two integers written as `a*b`.",
        json!({"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}),
        |a, _rt| async move {
            let e = arg(&a, "expression");
            let (x, y) = e.split_once('*').unwrap_or((&e, ""));
            Ok::<_, Fail>(json!(match (x.trim().parse::<i64>(), y.trim().parse::<i64>()) {
                (Ok(x), Ok(y)) => (x * y).to_string(),
                _ => "Error: expected a*b".to_string(),
            }))
        },
    )
    .into_ref()
}

/// The agent node of `create_react_agent`: the system prompt before the history, the model
/// reply appended, and the remaining-steps guard.
async fn call_model(model: &ChatModelRef, tools: &[ToolSpec], input: NodeInput, ctx: NodeCtx) -> Result<NodeOut, Fail> {
    let msgs = input.get("messages").map(|m| messages::as_list(&m.value())).unwrap_or_default();
    let remaining = input.get("remaining_steps").and_then(|r| r.value().as_i64());
    let req = ModelRequest::new(std::iter::once(messages::system(W1_PROMPT)).chain(msgs).collect(), tools.to_vec()).with_stream(&ctx);
    let mut reply = model.invoke(req.clone()).await?;
    req.emit_final(&mut reply);
    if let Some(o) = reply.as_object_mut() {
        o.remove("name");
    }
    let calls = messages::tool_calls(&reply);
    let out_of_steps = match remaining {
        Some(r) if r < 1 => messages::is_ai(&reply) && calls.is_empty(),
        Some(r) if r < 2 => !calls.is_empty(),
        _ => false,
    };
    if out_of_steps {
        reply = messages::ai(SORRY, reply.get("id").and_then(Value::as_str), &[]);
    }
    Ok(NodeOut::Update(vec![("messages".into(), CVal::Seq(Arc::new(vec![Arc::new(reply)])))]))
}

fn send_state(s: &StateView) -> Result<Value, Fail> {
    let mut m = Map::new();
    for (k, v) in s.own() {
        let internal = k.starts_with("branch:") || k.starts_with("join:") || k.starts_with("__");
        if !internal && !m.contains_key(k) {
            m.insert(k.clone(), v.to_value());
        }
    }
    for k in ["messages", "remaining_steps"] {
        if let Some(v) = s.get(k)? {
            m.insert(k.into(), v.to_value());
        }
    }
    Ok(Value::Object(m))
}

/// `tools_condition` with one `Send` per tool call, as `create_react_agent` routes.
fn should_continue(s: &StateView) -> Result<Vec<Goto>, Fail> {
    let last = match s.get("messages")? {
        Some(CVal::Seq(xs)) => xs.last().map(|m| (**m).clone()),
        Some(CVal::One(v)) => messages::as_list(&v).last().cloned(),
        None => None,
    };
    let last = last.ok_or_else(|| quantum_agent::errors::fail("IndexError", "list index out of range"))?;
    let calls = messages::tool_calls(&last);
    if calls.is_empty() {
        return Ok(vec![Goto::End]);
    }
    let state = send_state(s)?;
    Ok(calls.iter().map(|c| Goto::Send { node: "tools".into(), arg: tool_call_with_context(c, state.clone()) }).collect())
}

fn w1() -> Result<Graph, Fail> {
    let model: ChatModelRef = Arc::new(model()?);
    let tools = vec![lookup(), calculate()];
    let specs: Arc<Vec<ToolSpec>> = Arc::new(tools.iter().map(|t| t.spec()).collect());
    model.bind_tools(&specs)?;
    let mut g = StateGraph::new([("messages", StateKey::from(Channel::messages())), ("remaining_steps", Managed::RemainingSteps.into())]);
    g.add_node(
        "agent",
        node_fn(move |input, ctx| {
            let (model, specs) = (model.clone(), specs.clone());
            async move { call_model(&model, &specs, input, ctx).await }
        }),
    )?;
    ToolNode::new(tools).add_to(&mut g, "tools")?;
    g.set_entry_point("agent")?;
    g.add_conditional_edges("agent", "should_continue", path_fn(should_continue), PathMap::List(vec!["tools".into(), END.into()]))?;
    g.add_edge("tools", "agent")?;
    g.compile(CompileOpts::default())
}
