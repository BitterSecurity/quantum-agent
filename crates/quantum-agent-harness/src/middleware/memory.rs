//! `MemoryMiddleware` (`deepagents/middleware/memory.py`): load `AGENTS.md`-style memory files
//! from the backend once per thread (`before_agent`, into the private `memory_contents` key) and
//! append them to the system prompt on every model call.

use std::sync::Arc;

use quantum_agent::prelude::*;
use serde_json::{Map, Value, json};

use crate::agents::{Fut, HookOut, Middleware, ModelCall, ModelResult, Next, append_to_system};
use crate::backends::{BackendCx, BackendRef};
use quantum_agent::errors::fail;

/// `MEMORY_SYSTEM_PROMPT` (with its `{agent_memory}` slot).
pub const MEMORY_SYSTEM_PROMPT: &str = include_str!("../prompts/memory_system_prompt.txt");

pub struct MemoryMiddleware {
    pub backend: BackendRef,
    pub sources: Vec<String>,
    /// `None`: the system prompt is left unchanged.
    pub system_prompt: Option<String>,
}

impl MemoryMiddleware {
    pub fn new(backend: BackendRef, sources: Vec<String>) -> Self {
        MemoryMiddleware {
            backend,
            sources,
            system_prompt: Some(MEMORY_SYSTEM_PROMPT.into()),
        }
    }

    /// `_format_agent_memory`.
    fn format(&self, contents: &Map<String, Value>, template: &str) -> String {
        let fill = |m: &str| template.replace("{agent_memory}", m);
        let mut sections = Vec::new();
        for p in &self.sources {
            let Some(raw) = contents
                .get(p)
                .and_then(Value::as_str)
                .filter(|r| !r.is_empty())
            else {
                continue;
            };
            let stripped = strip_html_comments(raw);
            let stripped = stripped.trim_end();
            if stripped.is_empty() {
                continue;
            }
            sections.push(format!("{p}\n\n{stripped}"));
        }
        if sections.is_empty() {
            fill("(No memory loaded)")
        } else {
            fill(&sections.join("\n\n"))
        }
    }
}

/// `_HTML_COMMENT_RE.sub("", text)` (`<!--.*?-->`, dot-all).
fn strip_html_comments(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("<!--") {
        match rest[i + 4..].find("-->") {
            Some(j) => {
                out.push_str(&rest[..i]);
                rest = &rest[i + 4 + j + 3..];
            }
            None => break,
        }
    }
    out.push_str(rest);
    out
}

impl Middleware for MemoryMiddleware {
    fn name(&self) -> String {
        "MemoryMiddleware".into()
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![("memory_contents".into(), Channel::LastValue.into())]
    }
    fn private_keys(&self) -> Vec<String> {
        vec!["memory_contents".into()]
    }
    fn has_before_agent(&self) -> bool {
        true
    }
    fn before_agent<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            if state.contains_key("memory_contents") {
                return Ok(None);
            }
            let mut cx = BackendCx::new(
                &Value::Object(state.clone()),
                ctx.store(),
                ctx.context().cloned(),
            );
            let res = self.backend.download_files(&mut cx, &self.sources).await;
            let mut contents = Map::new();
            for (p, r) in self.sources.iter().zip(res) {
                if let Some(e) = r.error {
                    if e == "file_not_found" {
                        continue;
                    }
                    return Err(fail("ValueError", format!("Failed to download {p}: {e}")));
                }
                if let Some(c) = r.content {
                    contents.insert(p.clone(), json!(String::from_utf8_lossy(&c)));
                }
            }
            Ok(Some(vec![(
                "memory_contents".into(),
                Value::Object(contents),
            )]))
        })
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        mut req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        if let Some(t) = &self.system_prompt {
            let contents = req
                .state
                .get("memory_contents")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            req.system = Some(append_to_system(
                req.system.as_ref(),
                &self.format(&contents, t),
            ));
        }
        next.run(req)
    }
}

pub type MemoryRef = Arc<MemoryMiddleware>;
