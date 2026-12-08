use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quantum_agent_harness::prelude::*;
use quantum_agent_harness::quantum_agent::checkpoint::value::BoxFut;
use quantum_agent_harness::quantum_agent::errors::fail;
use quantum_agent_harness::quantum_agent_llm::chat_model::ModelRequest;
use serde_json::{Map, Value, json};

/// `QAH_LLM_ENV` names a file of `KEY=VALUE` lines: `QAH_LLM_BASE_URL`, `QAH_LLM_MODEL`,
/// `QAH_LLM_KEY_FILE` (a file holding the API key).
pub fn live() -> Result<(Arc<ChatOpenAi>, ModelInfo), Fail> {
    let env = std::env::var("QAH_LLM_ENV")
        .map_err(|_| fail("KeyError", "set QAH_LLM_ENV to the model's env file"))?;
    let text = std::fs::read_to_string(&env).map_err(|e| fail("OSError", format!("{env}: {e}")))?;
    let vars: Map<String, Value> = text
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_string(), json!(v.trim())))
        .collect();
    let get = |k: &str| {
        vars.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| fail("KeyError", format!("{k} is not in {env}")))
    };
    let cfg = OpenAiConfig::new(get("QAH_LLM_BASE_URL")?, get("QAH_LLM_MODEL")?)
        .api_key_file(get("QAH_LLM_KEY_FILE")?)
        .extra_body(json!({"chat_template_kwargs": {"enable_thinking": false}}))
        .temperature(0.0)
        .timeout(Duration::from_secs(120));
    let model = Arc::new(ChatOpenAi::new(cfg)?);
    let info = ModelInfo::openai(&model, None);
    Ok((model, info))
}

fn info_json(info: &ModelInfo) -> Value {
    json!({"name": info.name, "provider": info.provider, "profile": info.profile, "openai_compatible": info.openai_compatible, "max_output_tokens": info.max_output_tokens})
}

fn info_of(v: &Value) -> ModelInfo {
    ModelInfo {
        name: v["name"].as_str().map(str::to_string),
        provider: v["provider"].as_str().map(str::to_string),
        profile: v["profile"].as_object().cloned(),
        openai_compatible: v["openai_compatible"].as_bool().unwrap_or(false),
        max_output_tokens: v["max_output_tokens"].as_i64(),
    }
}

fn comparable_request(req: &ModelRequest) -> Value {
    let messages: Vec<Value> = req
        .messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if let Some(o) = m.as_object_mut() {
                o.remove("id");
            }
            m
        })
        .collect();
    let tools: Vec<Value> = req
        .tools
        .iter()
        .map(|t| json!({"name": t.name, "description": t.description, "parameters": t.parameters}))
        .collect();
    json!({"messages": messages, "tools": tools, "bind_kwargs": req.bind_kwargs})
}

pub struct Recording {
    inner: Arc<dyn ChatModel>,
    calls: Arc<Mutex<Vec<Value>>>,
}

impl Recording {
    pub fn new(inner: Arc<dyn ChatModel>) -> Self {
        Recording {
            inner,
            calls: Arc::default(),
        }
    }

    pub fn save(&self, info: &ModelInfo, path: &Path) -> Result<(), Fail> {
        let calls = self.calls.lock().unwrap().clone();
        let doc = json!({"model_info": info_json(info), "calls": calls});
        std::fs::write(path, serde_json::to_string_pretty(&doc).unwrap() + "\n")
            .map_err(|e| fail("OSError", e.to_string()))
    }
}

impl ChatModel for Recording {
    fn invoke(&self, req: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let request = comparable_request(&req);
        let (inner, calls) = (self.inner.clone(), self.calls.clone());
        Box::pin(async move {
            let reply = inner.invoke(req).await?;
            calls
                .lock()
                .unwrap()
                .push(json!({"request": request, "reply": reply}));
            Ok(reply)
        })
    }

    fn profile(&self) -> Option<Map<String, Value>> {
        self.inner.profile()
    }
}

pub struct Replay {
    calls: Vec<Value>,
    next: Mutex<usize>,
}

impl Replay {
    pub fn load(path: &Path) -> Result<(Self, ModelInfo), Fail> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| fail("OSError", format!("{}: {e}", path.display())))?;
        let doc: Value =
            serde_json::from_str(&text).map_err(|e| fail("ValueError", e.to_string()))?;
        let calls = doc["calls"].as_array().cloned().unwrap_or_default();
        Ok((
            Replay {
                calls,
                next: Mutex::new(0),
            },
            info_of(&doc["model_info"]),
        ))
    }

    pub fn finished(&self) -> bool {
        *self.next.lock().unwrap() == self.calls.len()
    }
}

impl ChatModel for Replay {
    fn invoke(&self, req: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let mut next = self.next.lock().unwrap();
        let i = *next;
        *next += 1;
        let result = match self.calls.get(i) {
            None => Err(fail(
                "ReplayError",
                format!("call {i}: the recording has {} calls", self.calls.len()),
            )),
            Some(call) if call["request"] != comparable_request(&req) => Err(fail(
                "ReplayError",
                format!(
                    "call {i}: the request differs from the recording\nrecorded: {}\nsent:     {}",
                    call["request"],
                    comparable_request(&req)
                ),
            )),
            Some(call) => Ok(call["reply"].clone()),
        };
        Box::pin(async move { result })
    }
}
