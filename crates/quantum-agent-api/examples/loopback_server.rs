//! An example graph that calls its own server with `get_client()` without a URL,
//! using the in-process transport. Set `LOOPBACK_AUTH=1` to enable custom authentication.
//!
//!     loopback_server [--host H] [--port P]

use quantum_agent::errors::{Fail, fail};
use quantum_agent::graph::CompileOpts;
use quantum_agent::runtime::NodeCtx;
use quantum_agent::typed::{State, TypedGraph};
use quantum_agent_api::launch::{LaunchOptions, Setup};
use quantum_agent_api::{Auth, AuthError, AuthUser, Handled};
use quantum_agent_sdk::ApiKey;
use quantum_agent_sdk::assistants::AssistantSearch;
use quantum_agent_sdk::threads::{ThreadCreate, ThreadGet, ThreadGetState};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct S {
    pub found: Value,
    pub thread: Value,
    pub state: Value,
}

fn sdk(e: quantum_agent_sdk::Error) -> Fail {
    fail("RuntimeError", e.to_string())
}

async fn call(_s: S, _ctx: NodeCtx) -> Result<SUpdate, Fail> {
    let client = quantum_agent_sdk::get_client(None, ApiKey::default(), None, None).map_err(sdk)?;
    let found = client.assistants.search(AssistantSearch { graph_id: Some("selfcall".into()), ..Default::default() }).await.map_err(sdk)?;
    let ids: Vec<Value> = found.assistants().iter().map(|a| serde_json::to_value(a).unwrap_or(Value::Null)["graph_id"].clone()).collect();
    let t = client.threads.create(ThreadCreate { metadata: Some(json!({"by": "selfcall"})), ..Default::default() }).await.map_err(sdk)?;
    let tid = serde_json::to_value(&t).unwrap_or(Value::Null)["thread_id"].as_str().unwrap_or_default().to_string();
    let got = serde_json::to_value(client.threads.get(&tid, ThreadGet::default()).await.map_err(sdk)?).unwrap_or(Value::Null);
    let st = serde_json::to_value(client.threads.get_state(&tid, ThreadGetState::default()).await.map_err(sdk)?).unwrap_or(Value::Null);
    Ok(SUpdate {
        found: Some(Value::Array(ids)),
        thread: Some(json!({"metadata": got["metadata"], "status": got["status"]})),
        state: Some(json!({"values": st["values"], "next": st["next"]})),
    })
}

fn stamp_owner(v: &mut Value, who: &str) {
    if let Value::Object(m) = v {
        let md = m.entry("metadata").or_insert_with(|| json!({}));
        if !md.is_object() {
            *md = json!({});
        }
        md["owner"] = json!(who);
    }
}

/// Authentication handlers used by this example's in-process requests.
fn auth() -> Auth {
    Auth::new()
        .authenticate(|req| async move {
            let unauthorized = |d: &str| AuthError::new(quantum_agent_api::axum::http::StatusCode::UNAUTHORIZED, Some(d.into()));
            let Some(h) = req.authorization.clone() else { return Err(unauthorized("Missing token")) };
            let (scheme, token) = h.split_once(' ').unwrap_or((h.as_str(), ""));
            let perms: Vec<&str> = match token {
                "user-a" | "user-b" => vec![],
                "admin" => vec!["admin"],
                _ => return Err(unauthorized("Invalid token")),
            };
            if scheme != "Bearer" {
                return Err(unauthorized("Invalid token"));
            }
            Ok(AuthUser::new(token).permissions(perms).field("role", json!("tester")))
        })
        .on("threads", "create", |ctx, mut v| async move {
            stamp_owner(&mut v, &ctx.user.identity);
            Ok(Handled::allow(v))
        })
        .on("threads", "create_run", |ctx, mut v| async move {
            stamp_owner(&mut v, &ctx.user.identity);
            let f = json!({"owner": ctx.user.identity});
            Ok(Handled::filter(v, f))
        })
        .on("threads", "*", |ctx, v| async move {
            let f = json!({"owner": ctx.user.identity});
            Ok(Handled::filter(v, f))
        })
        .on("assistants", "create", |ctx, mut v| async move {
            stamp_owner(&mut v, &ctx.user.identity);
            Ok(Handled::allow(v))
        })
        .on("assistants", "*", |ctx, v| async move { Ok(Handled::filter(v, json!({"$or": [{"owner": ctx.user.identity}, {"created_by": "system"}]}))) })
}

#[tokio::main]
async fn main() {
    let o = LaunchOptions::parse(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let r = quantum_agent_api::launch::run_with(
        |s: &mut Setup| {
            s.graph("selfcall", || {
                let mut g = TypedGraph::<S>::new();
                g.add_node("call", call)?;
                g.add_edge(quantum_agent::constants::START, "call")?;
                g.compile(CompileOpts::default())
            })?;
            if std::env::var("LOOPBACK_AUTH").is_ok() {
                s.auth(auth());
            }
            Ok(())
        },
        o,
    )
    .await;
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
