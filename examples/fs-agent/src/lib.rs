//! fs-agent: a read-only agent that answers questions about a local directory, built with
//! `create_quantum_agent_preset` the way `python/fs_agent.py` builds its twin with deepagents 0.7.41's
//! `create_deep_agent`: the same system prompt, `FilesystemBackend(virtual_mode=True)`, the same
//! harness profile (the file tools `ls`, `read_file`, `glob`, `grep`; no `write_file`,
//! `edit_file`, `delete`, `execute`, `task` or general-purpose sub-agent), `TodoListMiddleware`
//! (`write_todos`) and the same model settings, so both send the same requests for the same
//! model responses.

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use quantum_agent_checkpoint_sqlite::SqliteSaver;
use quantum_agent_harness::agents::{Fut, ModelCall, ModelResult, Next};
use quantum_agent_harness::prelude::*;
use quantum_agent_harness::quantum_agent::errors::fail;
use quantum_agent_harness::quantum_agent::graph::StateKey;
use quantum_agent_harness::quantum_agent::managed::Managed;
use quantum_agent_harness::{
    GeneralPurposeSubagentProfile, HarnessProfile, Middleware, register_harness_profile,
};
use serde_json::{Value, json};

/// The shared task file: the system prompt both twins use.
const TASKS: &str = include_str!("../tasks/tasks.json");

/// The tools the twin's harness profile hides.
const EXCLUDED_TOOLS: [&str; 5] = ["write_file", "edit_file", "delete", "execute", "task"];

/// `register_harness_profile("openai", HarnessProfile(excluded_tools=…,
/// general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)))`. Registering again
/// merges the same values, so every agent registers it.
fn register_profile() -> Result<(), Fail> {
    register_harness_profile(
        "openai",
        HarnessProfile {
            excluded_tools: EXCLUDED_TOOLS.iter().map(|t| t.to_string()).collect(),
            general_purpose_subagent: Some(GeneralPurposeSubagentProfile {
                enabled: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        },
    )
}

/// `create_react_agent`'s step guard: with too few steps left to run the tools the model asked
/// for and reach the model again (or, without tool calls, to finish), the reply becomes "Sorry,
/// need more steps to process this request." instead of a call the graph cannot complete. The
/// step counts come from the compiled graph, whose middleware hooks are nodes of the loop.
#[derive(Default)]
struct RemainingStepsGuard {
    steps: OnceLock<Steps>,
}

/// Steps a model call needs left: to finish (the hooks after it, and the run may not end on its
/// last step), and to run its tools, call the model again and still finish.
struct Steps {
    turn: i64,
    finish: i64,
}

impl Steps {
    fn of(graph: &Graph) -> Self {
        let hooks =
            |suffix: &str| graph.nodes.keys().filter(|n| n.ends_with(suffix)).count() as i64;
        let (before, after) = (hooks(".before_model"), hooks(".after_model"));
        let finish = after + hooks(".after_agent") + 1;
        Steps {
            turn: after + 1 + before + 1 + finish,
            finish,
        }
    }
}

impl Middleware for RemainingStepsGuard {
    fn name(&self) -> String {
        "RemainingStepsGuard".into()
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![("remaining_steps".into(), Managed::RemainingSteps.into())]
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        Box::pin(async move {
            let remaining = req.state.get("remaining_steps").and_then(Value::as_i64);
            let mut out = next.run(req).await?;
            let (Some(reply), Some(r), Some(steps)) =
                (out.messages.last_mut(), remaining, self.steps.get())
            else {
                return Ok(out);
            };
            let need = if messages::tool_calls(reply).is_empty() {
                steps.finish
            } else {
                steps.turn
            };
            if r < need {
                *reply = messages::ai(
                    "Sorry, need more steps to process this request.",
                    reply["id"].as_str(),
                    &[],
                );
            }
            Ok(out)
        })
    }
}

/// The agent over the directory `root`.
pub fn agent(
    model: Arc<dyn ChatModel>,
    info: ModelInfo,
    root: PathBuf,
) -> Result<Arc<Graph>, Fail> {
    agent_on(model, info, Arc::new(FilesystemBackend::new(root, true)))
}

/// The agent over any backend (the golden test turns ripgrep off).
pub fn agent_on(
    model: Arc<dyn ChatModel>,
    info: ModelInfo,
    backend: BackendRef,
) -> Result<Arc<Graph>, Fail> {
    register_profile()?;
    let prompt =
        serde_json::from_str::<Value>(TASKS).expect("tasks.json is valid")["system_prompt"]
            .as_str()
            .unwrap_or_default()
            .to_string();
    let guard = Arc::new(RemainingStepsGuard::default());
    let graph = create_quantum_agent_preset(
        model,
        QuantumAgentOpts {
            system_prompt: Some(prompt),
            backend: Some(backend),
            middleware: vec![Arc::new(TodoListMiddleware), guard.clone()],
            model_info: info,
            ..Default::default()
        },
    )?;
    let _ = guard.steps.set(Steps::of(&graph));
    Ok(Arc::new(graph))
}

/// `ChatOpenAI(model, base_url, api_key, temperature=0, extra_body=…, use_responses_api=False,
/// timeout=120)`.
pub fn model(
    base_url: &str,
    model: &str,
    key_file: &str,
) -> Result<(Arc<dyn ChatModel>, ModelInfo), Fail> {
    let cfg = OpenAiConfig::new(base_url, model)
        .api_key_file(key_file)
        .temperature(0.0)
        .extra_body(json!({"chat_template_kwargs": {"enable_thinking": false}}))
        .use_responses_api(false)
        .timeout(Duration::from_secs(120));
    let m = ChatOpenAi::new(cfg)?;
    let info = ModelInfo::openai(&m, None);
    Ok((Arc::new(m), info))
}

/// The model from `FS_AGENT_BASE_URL`, `FS_AGENT_MODEL` and `FS_AGENT_KEY_FILE`.
pub fn model_from_env() -> Result<(Arc<dyn ChatModel>, ModelInfo), Fail> {
    let keys = ["FS_AGENT_BASE_URL", "FS_AGENT_MODEL", "FS_AGENT_KEY_FILE"];
    let vals: Vec<Option<String>> = keys
        .iter()
        .map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()))
        .collect();
    let missing: Vec<&str> = keys
        .iter()
        .zip(&vals)
        .filter(|(_, v)| v.is_none())
        .map(|(k, _)| *k)
        .collect();
    if !missing.is_empty() {
        return Err(fail("SystemExit", format!("set {}", missing.join(", "))));
    }
    let v: Vec<String> = vals.into_iter().flatten().collect();
    model(&v[0], &v[1], &v[2])
}

/// One question.
pub struct Ask {
    pub root: PathBuf,
    /// Continue this conversation; `None` starts a new one.
    pub thread: Option<String>,
    /// The SQLite checkpoint database.
    pub db: PathBuf,
    pub question: String,
}

/// Answer `ask`: `thread <id>` and `-> <tool>` lines go to `err`, the answer streams to `out`.
/// `model` is built after the thread line, as the twin builds its model.
pub async fn run(
    model: impl FnOnce() -> Result<(Arc<dyn ChatModel>, ModelInfo), Fail>,
    ask: &Ask,
    out: &mut (dyn Write + Send),
    err: &mut (dyn Write + Send),
) -> Result<(), Fail> {
    if !ask.root.is_dir() {
        return Err(fail(
            "SystemExit",
            format!("--root {}: not a directory", ask.root.display()),
        ));
    }
    if let Some(dir) = ask.db.parent() {
        std::fs::create_dir_all(dir).map_err(|e| fail("OSError", e.to_string()))?;
    }
    let thread = ask
        .thread
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string());
    let _ = writeln!(err, "thread {thread}");
    let saver = Saver::new(SqliteSaver::from_conn_string(&ask.db.to_string_lossy())?);
    let (model, info) = model()?;
    let agent = agent(model, info, ask.root.clone())?;
    let opts = RunOpts {
        stream: StreamCfg::new(&[StreamMode::Messages]),
        ..run_opts()
    };
    let input = json!({"messages": [{"role": "user", "content": ask.question}]});
    invoke(
        &agent,
        &saver,
        &thread,
        Input::Value(input),
        &opts,
        &mut |event| {
            let Event::Messages(m) = &event else { return };
            if m.metadata["langgraph_node"] != "model" || m.message["type"] != "AIMessageChunk" {
                return;
            }
            let text = messages::content_text(&m.message);
            if !text.is_empty() {
                let _ = write!(out, "{text}");
                let _ = out.flush();
            }
            for c in m.message["tool_call_chunks"]
                .as_array()
                .into_iter()
                .flatten()
            {
                if let Some(name) = c["name"].as_str().filter(|n| !n.is_empty()) {
                    let _ = writeln!(err, "\n-> {name}");
                    let _ = err.flush();
                }
            }
        },
    )
    .await?;
    let _ = writeln!(out);
    Ok(())
}
