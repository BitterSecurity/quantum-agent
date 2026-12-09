//! Opt-in browser tool. The application supplies and controls the browser session.

use std::sync::Arc;

use quantum_agent::errors::Fail;
use quantum_agent_llm::tool::{ToolOutput, ToolRef, tool_fn};
use serde_json::{Map, Value, json};

use crate::agents::Fut;
use crate::agents::messages::tool_message;

const MAX_RESULT_CHARS: usize = 16_384;
const TRUNCATION_NOTE: &str = "\n[Browser result truncated. Narrow the next request.]";

/// A browser action requested by the model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BrowserCommand {
    Navigate { url: String },
    Snapshot,
    Click { selector: String },
    TypeText { selector: String, text: String },
}

/// An application-owned browser session. Implement access control, redaction, and
/// ordering for concurrent calls to the same session here.
pub trait BrowserTransport: Send + Sync {
    fn run(&self, command: BrowserCommand) -> Fut<'_, Result<String, String>>;
}

fn required<'a>(args: &'a Map<String, Value>, key: &str) -> Result<&'a str, String> {
    match args.get(key).and_then(Value::as_str) {
        Some(value) if !value.trim().is_empty() => Ok(value),
        _ => Err(format!("Browser argument '{key}' is missing or empty.")),
    }
}

fn command(args: &Map<String, Value>) -> Result<BrowserCommand, String> {
    match required(args, "action")? {
        "navigate" => Ok(BrowserCommand::Navigate {
            url: required(args, "url")?.to_owned(),
        }),
        "snapshot" => Ok(BrowserCommand::Snapshot),
        "click" => Ok(BrowserCommand::Click {
            selector: required(args, "selector")?.to_owned(),
        }),
        "type_text" => Ok(BrowserCommand::TypeText {
            selector: required(args, "selector")?.to_owned(),
            text: args
                .get("text")
                .and_then(Value::as_str)
                .ok_or("Browser argument 'text' is missing.")?
                .to_owned(),
        }),
        _ => Err("Unknown browser action.".into()),
    }
}

fn bounded_result(result: &str) -> String {
    let mut chars = result.chars();
    let mut prefix: String = chars.by_ref().take(MAX_RESULT_CHARS).collect();
    if chars.next().is_some() {
        for _ in TRUNCATION_NOTE.chars() {
            let _ = prefix.pop();
        }
        prefix.push_str(TRUNCATION_NOTE);
    }
    prefix
}

/// Build one model-visible browser tool for an application-owned session.
///
/// Pass the returned tool in [`crate::AgentOpts::tools`]. The transport must enforce
/// URL policy, credentials, session isolation, and any required user approval.
pub fn browser_tool(transport: Arc<dyn BrowserTransport>) -> ToolRef {
    tool_fn(
        "browser",
        "Use the application browser session. Actions: navigate to a URL, snapshot the current page, click a selector, or type text into a selector. Request a new snapshot after changing the page.",
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["navigate", "snapshot", "click", "type_text"]},
                "url": {"type": "string", "description": "URL for navigate."},
                "selector": {"type": "string", "description": "Element selector for click or type_text."},
                "text": {"type": "string", "description": "Text for type_text."}
            },
            "required": ["action"]
        }),
        move |args, runtime| {
            let transport = transport.clone();
            async move {
                let result = match command(&args) {
                    Ok(command) => transport.run(command).await,
                    Err(error) => Err(error),
                };
                let (content, status) = match result {
                    Ok(content) => (bounded_result(&content), "success"),
                    Err(error) => (bounded_result(&format!("Error: {error}")), "error"),
                };
                Ok::<_, Fail>(ToolOutput::Message(tool_message(
                    content,
                    &runtime.tool_call_id,
                    Some("browser"),
                    status,
                )))
            }
        },
    )
    .into_ref()
}
