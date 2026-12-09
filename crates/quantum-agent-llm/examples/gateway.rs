//! Call one model through the gateway the environment describes, and print how the call was
//! routed and what it reported.
//!
//! ```text
//! export QUANTUM_AGENT_GATEWAY_URL=http://127.0.0.1:4000
//! export QUANTUM_AGENT_GATEWAY_KEY_FILE=$HOME/.litellm-key          # the key stays in the file
//! cargo run -p quantum-agent-llm --example gateway --features gateway -- gw-gpt "Say ok."
//! cargo run -p quantum-agent-llm --example gateway --features gateway -- gw-claude --stream --tool
//! ```
//!
//! `litellm-config.yaml` next to this file is a proxy configuration with one alias per wire.
//! Options: `--stream`, `--tool` (binds an `add` tool), `--wire chat|responses|messages` (pin
//! the model to a wire), `--session <id>` (the conversation id the gateway groups requests by),
//! `--no-catalog` (route by the model name only), `--max-tokens <n>` and
//! `--extra-body <json>` (fields merged into the request, e.g. a provider's own switches).

use quantum_agent_llm::anthropic::ChatAnthropic;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest, ToolSpec};
use quantum_agent_llm::gateway::Gateway;
use quantum_agent_llm::model::{Streaming, Wire};
use quantum_agent_llm::openai::ChatOpenAi;
use serde_json::{Value, json};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or("usage: gateway <model> [prompt] [--stream] [--tool] [--wire w] [--session id]")?;
    let (mut prompt, mut stream, mut tool, mut wire, mut session) =
        (None, false, false, None, None);
    let (mut catalog, mut max_tokens, mut extra) = (true, None::<u32>, None::<Value>);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--stream" => stream = true,
            "--tool" => tool = true,
            "--wire" => {
                wire = Some(
                    args.next()
                        .and_then(|w| Wire::parse(&w))
                        .ok_or("--wire chat|responses|messages")?,
                )
            }
            "--session" => session = args.next(),
            "--no-catalog" => catalog = false,
            "--max-tokens" => max_tokens = args.next().and_then(|n| n.parse().ok()),
            "--extra-body" => extra = args.next().and_then(|j| serde_json::from_str(&j).ok()),
            _ => prompt = Some(a),
        }
    }
    let mut gw =
        Gateway::from_env()?.ok_or("set QUANTUM_AGENT_GATEWAY_URL (and a key file or variable)")?;
    if let Some(w) = wire {
        gw = gw.wire_override(&model, w);
    }
    let loaded = if catalog {
        gw.load_catalog().await
    } else {
        Err(quantum_agent::errors::fail("ValueError", "--no-catalog"))
    };
    match loaded {
        Ok(l) => println!(
            "catalog: {} models, {} described, /model/info: {}",
            l.models,
            l.described,
            l.info_unavailable.as_deref().unwrap_or("ok")
        ),
        Err(e) => println!("catalog: not loaded ({e}); the name rule routes"),
    }
    let route = gw.route(&model);
    println!(
        "route: wire={} wanted={} basis={:?} base={} upstream={:?}",
        route.wire.as_str(),
        route.wanted.as_str(),
        route.basis,
        route.base_url,
        route.upstream
    );

    let tools = if tool {
        vec![ToolSpec {
            name: "add".into(),
            description: "Add two integers.".into(),
            parameters: json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}),
        }]
    } else {
        Vec::new()
    };
    let text = prompt.unwrap_or_else(|| {
        if tool {
            "Use the add tool for 2 + 3.".into()
        } else {
            "Say ok.".into()
        }
    });
    let mut request = ModelRequest::new(vec![json!({"type": "human", "content": text})], tools);
    if let Some(s) = session {
        request = request.with_session(s);
    }
    let policy = if stream {
        Streaming::Always
    } else {
        Streaming::Never
    };

    // the concrete clients keep the usage of their calls, which the trait object does not show
    let (out, usage) = match route.wire {
        Wire::AnthropicMessages => {
            let mut cfg = gw.anthropic_config(&route).streaming(policy);
            cfg.max_tokens = max_tokens.or(cfg.max_tokens);
            if let Some(Value::Object(x)) = extra.clone() {
                cfg.extra_body.extend(x);
            }
            let m = ChatAnthropic::new(cfg)?;
            (m.invoke(request).await?, m.usage())
        }
        Wire::ChatCompletions | Wire::Responses => {
            let mut cfg = gw.openai_config(&route).streaming(policy);
            cfg.max_tokens = max_tokens.or(cfg.max_tokens);
            if let Some(x) = extra.clone() {
                cfg = cfg.extra_body(x);
            }
            let m = ChatOpenAi::new(cfg)?;
            (m.invoke(request).await?, m.usage())
        }
    };
    let content = match &out["content"] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    println!("content: {content}");
    println!("tool_calls: {}", out["tool_calls"]);
    println!(
        "model_provider: {}",
        out["response_metadata"]["model_provider"]
    );
    println!("gateway: {}", out["response_metadata"]["gateway"]);
    if let Some(u) = usage.last {
        println!(
            "usage: in={} out={} cache_read={} reasoning={}",
            u.input_tokens, u.output_tokens, u.cache_read_tokens, u.reasoning_tokens
        );
        println!("served_model: {:?} routed={}", u.served_model, u.routed);
        match u.cost {
            Some(c) => println!("cost: {} {} (reported by {:?})", c.amount, c.unit, c.source),
            None => println!("cost: unknown"),
        }
    }
    Ok(())
}
