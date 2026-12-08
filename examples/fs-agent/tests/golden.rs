//! The agent's tools against deepagents 0.7.41's: every case in `golden.json` (written by
//! `python/golden.py` from the real tools) runs through the agent as one model-requested tool
//! call, and the tool message (or the exception) must be what deepagents produced.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine;
use quantum_agent_harness::prelude::*;
use serde_json::{Value, json};

fn app() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The tree `golden.py` searched, rebuilt from its spec.
fn build_tree(base: &Path, tree: &[Value]) {
    for e in tree {
        let p = base.join(e["path"].as_str().unwrap());
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        if e["dir"] == true {
            std::fs::create_dir_all(&p).unwrap();
        } else if let Some(target) = e["symlink"].as_str() {
            std::os::unix::fs::symlink(target, &p).unwrap();
        } else if let Some(b) = e["b64"].as_str() {
            std::fs::write(
                &p,
                base64::engine::general_purpose::STANDARD.decode(b).unwrap(),
            )
            .unwrap();
        } else {
            let text = e["text"]
                .as_str()
                .unwrap()
                .repeat(e["repeat"].as_u64().unwrap_or(1) as usize);
            std::fs::write(&p, text).unwrap();
        }
    }
}

/// What one tool call produced: the tool message and the final state, or the exception.
async fn observe(backend: &BackendRef, tool: &str, args: &Value) -> Result<(Value, Value), Fail> {
    let model = GenericFakeChatModel::new([
        messages::ai("", None, &[ToolCall::new(tool, args.clone(), "golden")]),
        json!("done"),
    ]);
    let info = ModelInfo {
        name: Some("glm-5.3-flash".into()),
        provider: Some("openai".into()),
        openai_compatible: true,
        ..Default::default()
    };
    let agent = fs_agent::agent_on(Arc::new(model), info, backend.clone())?;
    let input = json!({"messages": [{"role": "user", "content": "go"}]});
    let out = invoke_v2(
        &agent,
        &Saver::memory(),
        "golden",
        Input::Value(input),
        &RunOpts::default(),
    )
    .await?;
    let msg = out.value["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| messages::is_tool(m))
        .cloned()
        .unwrap();
    Ok((msg, out.value))
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_answer_as_upstream_does() {
    assert!(
        std::process::Command::new("rg")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success()),
        "rg must be on PATH: the golden cases with engine rg are ripgrep searches"
    );
    let doc: Value =
        serde_json::from_str(&std::fs::read_to_string(app().join("tests/golden.json")).unwrap())
            .unwrap();
    let base = std::env::temp_dir().join(format!("fs-agent-golden-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let base = base.canonicalize().unwrap();
    build_tree(&base, doc["tree"].as_array().unwrap());
    let fixture = app().join("tasks/fixture").canonicalize().unwrap();
    let names = [
        (base.to_string_lossy().into_owned(), "<BASE>"),
        (fixture.to_string_lossy().into_owned(), "<FIXTURE>"),
    ];
    let clean = |s: &str| {
        names.iter().fold(s.to_string(), |s, (real, name)| {
            s.replace(real.as_str(), name)
        })
    };
    let backend_for = |root: &str, engine: &str| -> BackendRef {
        let dir = if root == "fixture" {
            fixture.clone()
        } else {
            base.join("root")
        };
        let mut backend = FilesystemBackend::new(dir, true);
        if engine == "python" {
            backend.ripgrep = None;
        }
        Arc::new(backend)
    };

    let mut failures = Vec::new();
    let cases = doc["cases"].as_array().unwrap();
    for case in cases {
        let (tool, expect) = (case["tool"].as_str().unwrap(), &case["expect"]);
        let backend = backend_for(
            case["root"].as_str().unwrap(),
            case["engine"].as_str().unwrap(),
        );
        let got = observe(&backend, tool, &case["args"]).await;
        let ok = match (expect.get("raises").and_then(Value::as_str), &got) {
            // a direct call raises the pydantic error; in an agent the tool node reports it
            (Some("ValidationError"), Ok((msg, _))) => msg["status"] == "error",
            (Some(kind), Err(Fail::Py(k, m))) => *k == kind && clean(m) == expect["message"],
            (None, Ok((msg, state))) => {
                let content = match &msg["content"] {
                    Value::String(s) => json!(clean(s)),
                    other => other.clone(),
                };
                content == expect["content"]
                    && msg["status"] == expect["status"]
                    && expect
                        .get("additional_kwargs")
                        .is_none_or(|kw| msg["additional_kwargs"] == *kw)
                    && expect
                        .get("update")
                        .is_none_or(|u| state["todos"] == u["todos"])
            }
            _ => false,
        };
        if !ok {
            let got = match &got {
                Ok((msg, _)) => json!({"content": msg["content"], "status": msg["status"]}),
                Err(e) => json!({"raises": e.to_string()}),
            };
            failures.push(format!(
                "case {} {tool} {}:\n  expected {}\n  got      {}",
                case["id"],
                case["args"],
                trim(expect),
                trim(&got)
            ));
        }
    }
    let _ = std::fs::remove_dir_all(&base);
    println!(
        "golden: {}/{} cases match",
        cases.len() - failures.len(),
        cases.len()
    );
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

fn trim(v: &Value) -> String {
    let s = v.to_string();
    if s.chars().count() > 600 {
        format!("{}…", s.chars().take(600).collect::<String>())
    } else {
        s
    }
}
