//! Model settings come from the environment (see `live_common`); the API key is read from a file.
#![cfg(feature = "openai")]

mod live_common;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use live_common as lc;
use quantum_agent::pregel::get_state;
use quantum_agent::prelude::*;
use quantum_agent::stream::StreamCfg;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::openai::{ChatOpenAi, Streaming, StructuredMethod};
use serde_json::{Value, json};

fn live() -> bool {
    std::env::var("LG_LIVE_LLM").is_ok_and(|v| v == "1")
}

fn runs() -> usize {
    std::env::var("LG_LIVE_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3)
}

fn ms(d: &[Duration]) -> String {
    if d.is_empty() {
        return "-".into();
    }
    let mut v: Vec<u128> = d.iter().map(Duration::as_millis).collect();
    v.sort();
    format!("p50 {}ms max {}ms n={}", v[v.len() / 2], v[v.len() - 1], v.len())
}

fn report(name: &str, m: &ChatOpenAi, wall: Duration) {
    let u = m.usage();
    println!(
        "LIVE-USAGE {name}: calls {} (failed {}), tokens in {} out {}, cost {:.6}, latency {}, first chunk {}, wall {:.1}s",
        u.calls,
        u.failed_calls,
        u.input_tokens,
        u.output_tokens,
        u.cost,
        ms(&u.latencies),
        ms(&u.first_chunk),
        wall.as_secs_f64()
    );
}

/// Pass counts per invariant.
#[derive(Default)]
struct Tally(Vec<(String, usize, usize)>);

impl Tally {
    fn add(&mut self, name: &str, ok: bool) {
        match self.0.iter_mut().find(|(n, _, _)| n == name) {
            Some(e) => {
                e.1 += ok as usize;
                e.2 += 1;
            }
            None => self.0.push((name.to_string(), ok as usize, 1)),
        }
    }
    fn print(&self, label: &str) {
        for (n, ok, all) in &self.0 {
            println!("LIVE-RATE {label} {n}: {ok}/{all}");
        }
    }
    fn rate(&self, name: &str) -> (usize, usize) {
        self.0.iter().find(|(n, _, _)| n == name).map(|e| (e.1, e.2)).unwrap_or((0, 0))
    }
}

/// Paused before the tools node (one entry per pending `Send` task).
fn only_tools(next: &[String]) -> bool {
    !next.is_empty() && next.iter().all(|n| n == "tools")
}

const STRUCTURAL: [&str; 4] = ["tool_messages_paired", "tool_call_ids_unique", "message_shape", "checkpoints_consistent"];

fn assert_structural(t: &Tally) {
    for s in STRUCTURAL {
        let (ok, all) = t.rate(s);
        assert_eq!(ok, all, "structural invariant {s} failed in {} of {all} runs", all - ok);
    }
}

#[tokio::test]
async fn live_plain_chat() {
    if !live() {
        return;
    }
    let t0 = Instant::now();
    let m = lc::model();
    let mut tally = Tally::default();
    for i in 0..runs() {
        for streaming in [Streaming::Never, Streaming::Always] {
            let m2 = ChatOpenAi::new(lc::config().streaming(streaming)).unwrap();
            let model: &ChatOpenAi = if streaming == Streaming::Never { &m } else { &m2 };
            let req = ModelRequest::new(vec![json!({"type": "human", "content": "Say hello in exactly five words."})], vec![]);
            let r = model.invoke(req).await.expect("call");
            let text = lc::messages_content(&r);
            let label = format!("{streaming:?}");
            tally.add(&format!("{label} non_empty"), !text.trim().is_empty());
            tally.add(&format!("{label} usage"), r["usage_metadata"]["total_tokens"].as_i64().is_some_and(|t| t > 0));
            tally.add(&format!("{label} id"), r["id"].as_str().is_some_and(|i| i.starts_with("lc_run--")));
            tally.add(&format!("{label} type_ai"), r["type"] == "ai");
            println!("LIVE plain run {i} {label}: {:?} finish={}", text, r["response_metadata"]["finish_reason"]);
            if streaming == Streaming::Always {
                report("plain/stream", &m2, t0.elapsed());
            }
        }
    }
    tally.print("plain");
    report("plain", &m, t0.elapsed());
    for (n, ok, all) in &tally.0 {
        assert_eq!(ok, all, "{n}");
    }
}

#[tokio::test]
async fn live_react_questions() {
    if !live() {
        return;
    }
    let t0 = Instant::now();
    let m = Arc::new(lc::model());
    let g = lc::agent(m.clone(), lc::tools(), None, CompileOpts::default());
    let mut tally = Tally::default();
    for (qi, (q, want, required)) in lc::QUESTIONS.iter().enumerate() {
        for i in 0..runs() {
            let saver = Saver::memory();
            let thread = format!("q{qi}-{i}");
            let started = Instant::now();
            let (state, _) = lc::run(&g, &saver, &thread, Input::Value(lc::human(q)), StreamCfg::default()).await.expect("run");
            let msgs = lc::messages_of(&state);
            let c = lc::check_run(&msgs, *want, required, 10);
            for (n, ok, _) in &c.items {
                tally.add(n, *ok);
            }
            let (hist_ok, hist) = lc::check_history(&g, &saver, &thread, &state).await;
            tally.add("checkpoints_consistent", hist_ok);
            let calls: Vec<String> = msgs
                .iter()
                .flat_map(|m| m["tool_calls"].as_array().cloned().unwrap_or_default())
                .map(|c| format!("{}({})", c["name"].as_str().unwrap_or(""), c["args"]))
                .collect();
            println!(
                "LIVE react q{qi} run {i}: {} in {:.1}s, {} msgs, calls [{}], answer {:?} | {hist} | fails {:?}",
                if c.all() && hist_ok { "PASS" } else { "FAIL" },
                started.elapsed().as_secs_f64(),
                msgs.len(),
                calls.join(", "),
                msgs.last().map(lc::messages_content),
                c.failures()
            );
        }
    }
    tally.print("react");
    report("react", &m, t0.elapsed());
    assert_structural(&tally);
    let (ok, all) = tally.rate("final_answer_correct");
    assert!(ok * 3 >= all * 2, "final answers correct in only {ok}/{all} runs");
}

#[tokio::test]
async fn live_interrupt_before_tools() {
    if !live() {
        return;
    }
    let t0 = Instant::now();
    let m = Arc::new(lc::model());
    let compile = CompileOpts { interrupt_before: vec!["tools".into()], ..Default::default() };
    let g = lc::agent(m.clone(), lc::tools(), None, compile);
    let mut tally = Tally::default();
    let (q, want, required) = lc::QUESTIONS[0];
    for i in 0..runs() {
        let saver = Saver::memory();
        let thread = format!("ib-{i}");
        let mut input = Input::Value(lc::human(q));
        let mut pauses = 0;
        let mut pause_ok = true;
        let state = loop {
            let (state, _) = lc::run(&g, &saver, &thread, input, StreamCfg::default()).await.expect("run");
            let snap = get_state(&g, &saver, &thread, None, false).await.unwrap();
            if snap.next.is_empty() {
                break state;
            }
            pauses += 1;
            // paused before tools: the last message is an AI message whose calls are unanswered
            let msgs = lc::messages_of(&state);
            let last = msgs.last().cloned().unwrap_or(Value::Null);
            let unanswered = last["type"] == "ai" && last["tool_calls"].as_array().is_some_and(|c| !c.is_empty());
            pause_ok &= only_tools(&snap.next) && unanswered;
            assert!(pauses < 12, "too many pauses");
            input = Input::None;
        };
        let msgs = lc::messages_of(&state);
        let c = lc::check_run(&msgs, want, required, 10);
        for (n, ok, _) in &c.items {
            tally.add(n, *ok);
        }
        tally.add("paused_before_each_tool_step", pause_ok && pauses >= 1);
        let (hist_ok, hist) = lc::check_history(&g, &saver, &thread, &state).await;
        tally.add("checkpoints_consistent", hist_ok);
        println!("LIVE interrupt-before run {i}: {pauses} pauses, answer {:?} | {hist} | fails {:?}", msgs.last().map(lc::messages_content), c.failures());
    }
    tally.print("interrupt_before");
    report("interrupt_before", &m, t0.elapsed());
    assert_structural(&tally);
    let (ok, all) = tally.rate("paused_before_each_tool_step");
    assert_eq!(ok, all);
}

#[tokio::test]
async fn live_interrupt_in_tool() {
    if !live() {
        return;
    }
    let t0 = Instant::now();
    let m = Arc::new(lc::model());
    let mut tools = lc::tools();
    tools.push(lc::transfer_tool());
    let system = "You are a banking assistant. Use the transfer tool for transfers and report the tool's result, including any confirmation code, verbatim.";
    let g = lc::agent(m.clone(), tools, Some(system), CompileOpts::default());
    let mut tally = Tally::default();
    for i in 0..runs() {
        for (answer, expect) in [("approve", "TX-4242"), ("reject", "reject")] {
            let saver = Saver::memory();
            let thread = format!("it-{i}-{answer}");
            let (_, events) = lc::run(&g, &saver, &thread, Input::Value(lc::human("Please transfer 25 dollars to alice.")), StreamCfg::default()).await.expect("run");
            let snap = get_state(&g, &saver, &thread, None, false).await.unwrap();
            let interrupted = events.iter().any(|e| matches!(e, Event::Interrupt(_)));
            let iv = snap.interrupts.first().map(|v| (**v).clone()).unwrap_or(Value::Null);
            let args_ok = iv.to_string().contains("alice") && iv.to_string().contains("25");
            tally.add("interrupted_in_tool", interrupted && only_tools(&snap.next) && args_ok);
            let (state, _) = lc::run(&g, &saver, &thread, Input::Resume(json!(answer)), StreamCfg::default()).await.expect("resume");
            let msgs = lc::messages_of(&state);
            let tool_out: Vec<String> = msgs.iter().filter(|m| m["type"] == "tool").map(lc::messages_content).collect();
            tally.add("tool_saw_resume_value", tool_out.iter().any(|t| t.contains(expect)));
            let last = msgs.last().map(lc::messages_content).unwrap_or_default();
            tally.add("final_mentions_outcome", last.to_lowercase().contains(&expect.to_lowercase()));
            let c = lc::check_run(&msgs, 0, &["transfer"], 10);
            for n in ["tool_messages_paired", "tool_call_ids_unique", "message_shape", "required_tools_called"] {
                tally.add(n, c.ok(n));
            }
            let (hist_ok, hist) = lc::check_history(&g, &saver, &thread, &state).await;
            tally.add("checkpoints_consistent", hist_ok);
            println!("LIVE interrupt-in-tool run {i} {answer}: interrupt {iv} | tool {tool_out:?} | answer {last:?} | {hist}");
        }
    }
    tally.print("interrupt_in_tool");
    report("interrupt_in_tool", &m, t0.elapsed());
    assert_structural(&tally);
    for n in ["interrupted_in_tool", "tool_saw_resume_value"] {
        let (ok, all) = tally.rate(n);
        assert_eq!(ok, all, "{n}");
    }
}

#[tokio::test]
async fn live_messages_stream() {
    if !live() {
        return;
    }
    let t0 = Instant::now();
    let m = Arc::new(lc::model());
    let g = lc::agent(m.clone(), lc::tools(), None, CompileOpts::default());
    let mut tally = Tally::default();
    let (q, want, required) = lc::QUESTIONS[0];
    for i in 0..runs() {
        let saver = Saver::memory();
        let thread = format!("ms-{i}");
        let (state, events) = lc::run(&g, &saver, &thread, Input::Value(lc::human(q)), StreamCfg::new(&[StreamMode::Messages])).await.expect("run");
        let items: Vec<(Value, Value)> = events
            .iter()
            .filter_map(|e| match e {
                Event::Messages(m) => Some((m.message.clone(), m.metadata.clone())),
                _ => None,
            })
            .collect();
        let msgs = lc::messages_of(&state);
        let ai: Vec<&Value> = msgs.iter().filter(|m| m["type"] == "ai").collect();
        // chunks grouped by id
        let mut by_id: HashMap<String, Vec<&Value>> = HashMap::new();
        for (m, _) in &items {
            if m["type"] == "AIMessageChunk" {
                by_id.entry(m["id"].as_str().unwrap_or("").to_string()).or_default().push(m);
            }
        }
        let mut concat_ok = true;
        let mut detail = String::new();
        for a in &ai {
            let id = a["id"].as_str().unwrap_or("");
            let chunks = by_id.get(id).cloned().unwrap_or_default();
            let text: String = chunks.iter().map(|c| c["content"].as_str().unwrap_or("")).collect();
            // tool call args: concatenation of the chunks' arg fragments, by index
            let mut args: Vec<(i64, String, String, String)> = Vec::new();
            for c in &chunks {
                for t in c["tool_call_chunks"].as_array().into_iter().flatten() {
                    let idx = t["index"].as_i64().unwrap_or(0);
                    if !args.iter().any(|x| x.0 == idx) {
                        args.push((idx, String::new(), String::new(), String::new()));
                    }
                    let e = args.iter_mut().find(|x| x.0 == idx).unwrap();
                    e.1.push_str(t["name"].as_str().unwrap_or(""));
                    e.2.push_str(t["args"].as_str().unwrap_or(""));
                    e.3.push_str(t["id"].as_str().unwrap_or(""));
                }
            }
            let from_chunks: Vec<Value> = args
                .iter()
                .map(|(_, n, a, id)| json!({"name": n, "args": serde_json::from_str::<Value>(if a.is_empty() { "{}" } else { a }).unwrap_or(Value::Null), "id": id}))
                .collect();
            let final_calls: Vec<Value> = a["tool_calls"].as_array().into_iter().flatten().map(|c| json!({"name": c["name"], "args": c["args"], "id": c["id"]})).collect();
            let ok = !chunks.is_empty() && text == lc::messages_content(a) && from_chunks == final_calls;
            if !ok {
                detail.push_str(&format!("{id}: {} chunks, text {:?} vs {:?}, calls {from_chunks:?} vs {final_calls:?}; ", chunks.len(), text, a["content"]));
            }
            concat_ok &= ok;
        }
        tally.add("chunks_concat_to_final", concat_ok && !ai.is_empty());
        // the final AI message itself is not re-emitted (its id was streamed); tool messages are
        let full_ai = items.iter().filter(|(m, _)| m["type"] == "ai").count();
        tally.add("final_not_reemitted", full_ai == 0);
        let tool_items = items.iter().filter(|(m, _)| m["type"] == "tool").count();
        let tool_msgs = msgs.iter().filter(|m| m["type"] == "tool").count();
        tally.add("tool_messages_streamed", tool_items == tool_msgs);
        // one closing chunk per model call
        let last_chunks = items.iter().filter(|(m, _)| m["chunk_position"] == "last").count();
        tally.add("closing_chunk_per_call", last_chunks == ai.len());
        // metadata fields
        let keys = ["thread_id", "langgraph_step", "langgraph_node", "langgraph_triggers", "langgraph_path", "langgraph_checkpoint_ns", "checkpoint_ns", "ls_integration"];
        let meta_ok = items.iter().filter(|(m, _)| m["type"] == "AIMessageChunk").all(|(_, md)| keys.iter().all(|k| md.get(*k).is_some()) && md["langgraph_node"] == "agent")
            && items.iter().filter(|(m, _)| m["type"] == "tool").all(|(_, md)| md["langgraph_node"] == "tools" && md["langgraph_step"].is_i64());
        tally.add("metadata_fields", meta_ok);
        let usage_ok = ai.iter().all(|a| a["usage_metadata"]["total_tokens"].as_i64().is_some_and(|t| t > 0));
        tally.add("usage_on_final_message", usage_ok);
        let c = lc::check_run(&msgs, want, required, 10);
        for n in ["tool_messages_paired", "tool_call_ids_unique", "message_shape", "final_answer_correct"] {
            tally.add(n, c.ok(n));
        }
        let (hist_ok, _) = lc::check_history(&g, &saver, &thread, &state).await;
        tally.add("checkpoints_consistent", hist_ok);
        let n_chunks: usize = by_id.values().map(Vec::len).sum();
        println!("LIVE messages run {i}: {} items ({n_chunks} chunks) for {} AI messages; {detail}", items.len(), ai.len());
        if i == 0
            && let Some((m, md)) = items.iter().find(|(m, _)| m["type"] == "AIMessageChunk" && m["tool_call_chunks"].as_array().is_some_and(|t| !t.is_empty()))
        {
            println!("LIVE messages sample chunk {m}\nLIVE messages sample metadata {md}");
        }
    }
    tally.print("messages");
    report("messages", &m, t0.elapsed());
    assert_structural(&tally);
    for n in ["chunks_concat_to_final", "final_not_reemitted", "tool_messages_streamed", "closing_chunk_per_call", "metadata_fields", "usage_on_final_message"] {
        let (ok, all) = tally.rate(n);
        assert_eq!(ok, all, "{n}");
    }
}

#[tokio::test]
async fn live_structured_output() {
    if !live() {
        return;
    }
    let t0 = Instant::now();
    let mut tally = Tally::default();
    let schema = json!({"title": "CityInfo", "description": "A city and its population.", "type": "object",
        "properties": {"city": {"type": "string"}, "population_millions": {"type": "number"}}, "required": ["city", "population_millions"]});
    for i in 0..runs() {
        for method in [StructuredMethod::JsonSchema, StructuredMethod::FunctionCalling, StructuredMethod::JsonMode] {
            let m = ChatOpenAi::new(lc::config().structured_method(method)).unwrap();
            let mut q = "Name the capital of France and its population in millions.".to_string();
            if method == StructuredMethod::JsonMode {
                q.push_str(" Reply in JSON with keys city and population_millions.");
            }
            let r = m.invoke_structured(vec![json!({"type": "human", "content": q})], schema.clone()).await;
            let ok = r.as_ref().is_ok_and(|v| v["city"].as_str().is_some_and(|c| c.contains("Paris")) && v["population_millions"].is_number());
            tally.add(&format!("{method:?}"), ok);
            println!("LIVE structured run {i} {method:?}: {r:?}");
        }
    }
    tally.print("structured");
    println!("LIVE structured wall {:.1}s", t0.elapsed().as_secs_f64());
    let (ok, all) = tally.rate("JsonSchema");
    assert!(ok > 0 && ok * 3 >= all * 2, "json_schema structured output {ok}/{all}");
}

// ------------------------------------------------------------------------------ durability

/// The parent spawns this test binary twice (fresh processes) on one SQLite file: the first
/// starts the agent and stops before tools, the second resumes it to the end.
#[tokio::test]
async fn live_durability_sqlite() {
    if !live() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("lg-live-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("agent.sqlite");
    let exe = std::env::current_exe().unwrap();
    let mut tally = Tally::default();
    for i in 0..runs() {
        let thread = format!("dur-{i}");
        let mut outs = Vec::new();
        for stage in ["start", "resume"] {
            let out = std::process::Command::new(&exe)
                .args(["--exact", "durability_child", "--nocapture", "--test-threads", "1"])
                .env("LG_LIVE_CHILD", stage)
                .env("LG_LIVE_DB", &db)
                .env("LG_LIVE_THREAD", &thread)
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout).to_string();
            let line = text.lines().find_map(|l| l.split_once("CHILD_RESULT ").map(|x| x.1.to_string())).unwrap_or_default();
            println!("LIVE durability run {i} {stage} (pid-separate, exit {}): {line}", out.status);
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                println!("LIVE durability child stderr: {}", err.chars().rev().take(1500).collect::<String>().chars().rev().collect::<String>());
            }
            outs.push(serde_json::from_str::<Value>(&line).unwrap_or(Value::Null));
        }
        let next: Vec<String> = serde_json::from_value(outs[0]["next"].clone()).unwrap_or_default();
        tally.add("paused_in_first_process", only_tools(&next));
        tally.add("resumed_in_second_process", outs[1]["next"] == json!([]) && outs[1]["resumed_from"] == outs[0]["checkpoint_id"]);
        tally.add("final_answer_correct", outs[1]["final_answer_correct"] == json!(true));
        tally.add("tool_messages_paired", outs[1]["paired"] == json!(true));
        tally.add("checkpoints_consistent", outs[1]["history_ok"] == json!(true));
    }
    let _ = std::fs::remove_dir_all(&dir);
    tally.print("durability");
    for n in ["paused_in_first_process", "resumed_in_second_process", "tool_messages_paired", "checkpoints_consistent"] {
        let (ok, all) = tally.rate(n);
        assert_eq!(ok, all, "{n}");
    }
}

#[tokio::test]
async fn durability_child() {
    let Ok(stage) = std::env::var("LG_LIVE_CHILD") else { return };
    let db = std::env::var("LG_LIVE_DB").unwrap();
    let thread = std::env::var("LG_LIVE_THREAD").unwrap();
    let saver = Saver::new(quantum_agent_checkpoint_sqlite::SqliteSaver::open(&db).unwrap());
    let m = Arc::new(lc::model());
    let (q, want, required) = lc::QUESTIONS[0];
    if stage == "start" {
        let compile = CompileOpts { interrupt_before: vec!["tools".into()], ..Default::default() };
        let g = lc::agent(m.clone(), lc::tools(), None, compile);
        lc::run(&g, &saver, &thread, Input::Value(lc::human(q)), StreamCfg::default()).await.unwrap();
        let s = get_state(&g, &saver, &thread, None, false).await.unwrap();
        println!("CHILD_RESULT {}", json!({"next": s.next, "checkpoint_id": s.checkpoint_id}));
    } else {
        let g = lc::agent(m.clone(), lc::tools(), None, CompileOpts::default());
        let before = get_state(&g, &saver, &thread, None, false).await.unwrap();
        let (state, _) = lc::run(&g, &saver, &thread, Input::None, StreamCfg::default()).await.unwrap();
        let s = get_state(&g, &saver, &thread, None, false).await.unwrap();
        let c = lc::check_run(&lc::messages_of(&state), want, required, 10);
        let (hist_ok, hist) = lc::check_history(&g, &saver, &thread, &state).await;
        println!(
            "CHILD_RESULT {}",
            json!({"next": s.next, "resumed_from": before.checkpoint_id, "final_answer_correct": c.ok("final_answer_correct"),
                   "paired": c.ok("tool_messages_paired"), "history_ok": hist_ok, "history": hist,
                   "answer": lc::messages_content(lc::messages_of(&state).last().unwrap_or(&Value::Null))})
        );
    }
}
