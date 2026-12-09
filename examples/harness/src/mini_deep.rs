use std::sync::Arc;

use quantum_agent_harness::prelude::*;
use serde_json::{Value, json};

pub const TASK: &str = "Write a haiku about Rust's borrow checker to /haiku.md. Then have a general-purpose subagent review it; the subagent writes its verdict to /review.md. Plan the work with write_todos first and mark the items completed at the end.";

const PROMPT: &str = "Plan multi-step work with write_todos and keep the list current. Keep work products in files. Delegate self-contained jobs with the task tool; the subagent shares your files. Finish with a one-sentence summary.";

pub fn agent(model: Arc<dyn ChatModel>) -> Result<Arc<Graph>, Fail> {
    Ok(Arc::new(create_quantum_agent_preset(
        model,
        QuantumAgentOpts {
            system_prompt: Some(PROMPT.into()),
            middleware: vec![Arc::new(TodoListMiddleware)],
            ..Default::default()
        },
    )?))
}

const HAIKU: &str = "Borrowed, not taken\nthe checker guards every ref\nno race in the night";

pub fn recorded() -> GenericFakeChatModel {
    let plan = |a: &str, b: &str| json!({"todos": [{"content": "Write the haiku to /haiku.md", "status": a}, {"content": "Get a review into /review.md", "status": b}]});
    let call = |id: &str, name: &str, args: Value| {
        messages::ai("", None, &[ToolCall::new(name, args, id)])
    };
    GenericFakeChatModel::new([
        call("m1", "write_todos", plan("in_progress", "pending")),
        call(
            "m2",
            "write_file",
            json!({"file_path": "/haiku.md", "content": HAIKU}),
        ),
        call(
            "m3",
            "task",
            json!({"description": "Review the haiku in /haiku.md for a 5-7-5 syllable pattern and write a one-line verdict to /review.md.", "subagent_type": "general-purpose"}),
        ),
        call("s1", "ls", json!({"path": "/"})),
        call("s2", "read_file", json!({"file_path": "/haiku.md"})),
        call(
            "s3",
            "write_file",
            json!({"file_path": "/review.md", "content": "Verdict: line 2 has 7 syllables but says ref; prefer reference."}),
        ),
        json!("Wrote the verdict to /review.md: line 2 should say reference."),
        call(
            "m4",
            "edit_file",
            json!({"file_path": "/haiku.md", "old_string": "every ref", "new_string": "each reference"}),
        ),
        call("m5", "write_todos", plan("completed", "completed")),
        json!("Wrote /haiku.md, had it reviewed into /review.md, and applied the review."),
    ])
}

pub async fn run(model: Arc<dyn ChatModel>) -> Result<Vec<String>, Fail> {
    let agent = agent(model)?;
    let saver = Saver::memory();
    let opts = RunOpts {
        stream: StreamCfg::new(&[StreamMode::Updates]).with_subgraphs(true),
        ..run_opts()
    };
    let input = json!({"messages": [{"role": "user", "content": TASK}]});
    let mut out = Vec::new();
    invoke(
        &agent,
        &saver,
        "deep",
        Input::Value(input),
        &opts,
        &mut |event| {
            let (who, event) = match &event {
                Event::Sub { event, .. } => ("subagent", &**event),
                e => ("main", e),
            };
            let Some(update) = event.updates_json() else {
                return;
            };
            let written = update
                .as_object()
                .into_iter()
                .flat_map(|nodes| nodes.values());
            for m in written.flat_map(|w| w["messages"].as_array().cloned().unwrap_or_default()) {
                for c in messages::tool_calls(&m) {
                    out.push(format!("{who} -> {}({})", c.name, c.args));
                }
                if messages::is_tool(&m) {
                    let name = m["name"].as_str().unwrap_or("?");
                    out.push(format!("{who} <- {name}: {:?}", messages::content_text(&m)));
                }
            }
        },
    )
    .await?;
    let state = get_state(&agent, &saver, "deep", None, false)
        .await?
        .values_json();
    for t in state["todos"].as_array().into_iter().flatten() {
        out.push(format!(
            "todo [{}] {}",
            t["status"].as_str().unwrap_or("?"),
            t["content"].as_str().unwrap_or("?")
        ));
    }
    for (path, file) in state["files"].as_object().into_iter().flatten() {
        out.push(format!(
            "file {path}: {:?}",
            file["content"].as_str().unwrap_or_default()
        ));
    }
    let answer = state["messages"]
        .as_array()
        .and_then(|m| messages::last_ai(m))
        .map(messages::content_text)
        .unwrap_or_default();
    out.push(format!("answer: {answer}"));
    Ok(out)
}
