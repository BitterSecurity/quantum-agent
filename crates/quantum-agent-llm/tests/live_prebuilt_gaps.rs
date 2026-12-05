//! Real-LLM checks of the prebuilt gap fixes (`LG_LIVE_LLM=1`, feature `openai`).
#![cfg(feature = "openai")]

mod live_common;

use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent::stream::stream_events;
use quantum_agent_llm::chat_model::ChatModelRef;
use quantum_agent_llm::init_model::{init_chat_model, register_chat_model_provider};
use quantum_agent_llm::messages;
use quantum_agent_llm::openai::{ChatOpenAi, Streaming};
use serde_json::{Value, json};

fn live() -> bool {
    std::env::var("LG_LIVE_LLM").is_ok_and(|v| v == "1")
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap()
}

fn question() -> Input {
    Input::Value(json!({"messages": [{"type": "human", "content": "What is 17 + 25? Use the add tool.", "id": "h0"}]}))
}

/// `invoke`: the last `values` state.
async fn invoke_graph(g: &Arc<Graph>, saver: &Saver, thread: &str, input: Input, opts: &RunOpts) -> Result<Vec<(String, CVal)>, Fail> {
    let mut last = Vec::new();
    invoke(g, saver, thread, input, opts, &mut |e| {
        if let Event::Values { state, .. } = e {
            last = state.to_vec();
        }
    })
    .await?;
    Ok(last)
}

fn last_text(out: &[(String, CVal)]) -> String {
    let msgs = out.iter().find(|(k, _)| k == "messages").map(|(_, v)| v.to_value()).unwrap_or(Value::Null);
    msgs.as_array().and_then(|a| a.last()).map(messages::content_text).unwrap_or_default()
}

#[test]
fn live_model_string() {
    if !live() {
        return;
    }
    // `init_chat_model("openai:<model>")` reads the client config from the environment
    let cfg = live_common::config();
    unsafe {
        std::env::set_var("OPENAI_BASE_URL", &cfg.base_url);
        std::env::set_var("OPENAI_API_KEY", std::fs::read_to_string(std::env::var("LG_LLM_KEY_FILE").expect("set LG_LLM_KEY_FILE for live tests")).unwrap().trim());
    }
    let m = init_chat_model(&format!("openai:{}", cfg.model), None).expect("openai provider");
    let _ = m;
    // a registered provider (the same endpoint with thinking off) behind a model string
    register_chat_model_provider("test-provider", Arc::new(|model: &str| {
        let mut c = live_common::config();
        c.model = model.to_string();
        Ok(Arc::new(ChatOpenAi::new(c)?) as ChatModelRef)
    }));
    let rt = rt();
    let model = init_chat_model(&format!("test-provider:{}", cfg.model), None).expect("test provider");
    let g = live_common::agent(model, live_common::tools(), None, CompileOpts::default());
    let saver = Saver::memory();
    let out = rt.block_on(invoke_graph(&g, &saver, "t1", question(), &RunOpts::default())).expect("run");
    assert!(last_text(&out).contains("42"), "model-string graph answered {:?}", last_text(&out));
}

#[test]
fn live_v3_messages_projection() {
    if !live() {
        return;
    }
    let rt = rt();
    let model = Arc::new(ChatOpenAi::new(live_common::config().streaming(Streaming::Always)).expect("model"));
    let g = live_common::agent(model, live_common::tools(), None, CompileOpts::default());
    let saver = Saver::memory();
    rt.block_on(async {
        let run = stream_events(&g, &saver, "t3", question(), RunOpts::default(), Vec::new());
        let out = run.output().await.expect("run").expect("state");
        let streams = run.messages().collect().await;
        // one stream per model call (tool messages stay on the state)
        assert!(streams.len() >= 2, "{} chat-model streams", streams.len());
        let last = streams.last().unwrap();
        assert!(last.done());
        let assembled = last.output_message().expect("assembled");
        let text = last.text().final_value.and_then(|v| v.as_str().map(String::from)).unwrap_or_default();
        assert!(text.contains("42"), "streamed text {text:?}");
        // the state holds the assembled message (content blocks, `output_version` v1)
        let msgs = out["messages"].as_array().cloned().unwrap_or_default();
        let final_ai = msgs.iter().rev().find(|m| m["type"] == "ai").expect("ai");
        assert_eq!(final_ai["id"], assembled["id"]);
        assert_eq!(final_ai["response_metadata"]["output_version"], "v1");
        assert!(final_ai["content"].is_array());
        // the first call asked for a tool: its stream finished with a tool call
        let first = streams.first().unwrap();
        assert!(!first.tool_calls().final_value.and_then(|v| v.as_array().cloned()).unwrap_or_default().is_empty());
        eprintln!("v3 live: {} streams, {} events in the last, text {:?}", streams.len(), last.events().len(), text);
    });
}
