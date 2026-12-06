//! A copy of a busy thread is not busy: its source's runs are not its own. Upstream sets a copy's
//! status after inserting it (`UPDATE thread SET status = CASE WHEN EXISTS(active run of the copy)
//! … WHEN status = 'busy' THEN 'idle' …`), so the copy of a thread a run is busy on is what the
//! thread's last run left: error, interrupted, else idle (upstream production image).

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent::channels::Channel;
use quantum_agent::errors::fail;
use quantum_agent::prelude::*;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

/// `slow`: a node that sleeps 2 s then copies `inp` to `seen` (a factory, so a run can set
/// `interrupt_before`); `boom`: a node that fails.
fn graphs() -> GraphRegistry {
    let mut g = GraphRegistry::new();
    let slow: GraphFactory = std::sync::Arc::new(|ov: &CompileOverrides| {
        let mut sg = StateGraph::new([("inp", Channel::LastValue), ("seen", Channel::LastValue)]);
        sg.add_node("node", node_fn(|s: NodeInput, _: NodeCtx| async move {
            tokio::time::sleep(std::time::Duration::from_millis(2000)).await;
            Ok(vec![("seen".to_string(), CVal::json(s.get("inp").map(|v| v.value()).unwrap_or(Value::Null)))])
        }))
        .unwrap();
        sg.add_edge(START, "node").unwrap();
        sg.add_edge("node", END).unwrap();
        sg.compile(CompileOpts {
            interrupt_before: ov.interrupt_before.clone().unwrap_or_default(),
            ..Default::default()
        })
    });
    g.register_factory("slow", slow).unwrap();
    let mut sg = StateGraph::new([("inp", Channel::LastValue), ("seen", Channel::LastValue)]);
    sg.add_node("node", node_fn(|_: NodeInput, _: NodeCtx| async { Err::<Vec<(String, CVal)>, _>(fail("ValueError", "boom")) }))
        .unwrap();
    sg.add_edge(START, "node").unwrap();
    sg.add_edge("node", END).unwrap();
    g.register("boom", std::sync::Arc::new(sg.compile(CompileOpts::default()).unwrap()));
    g
}

async fn call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let res = r.clone().oneshot(req).await.unwrap();
    let s = res.status();
    let b = res.into_body().collect().await.unwrap().to_bytes();
    (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn ok(r: &Router, method: &str, uri: &str, body: Value) -> Value {
    let (s, b) = call(r, method, uri, Some(body)).await;
    assert!(s.is_success(), "{method} {uri}: {s} {b}");
    b
}

async fn postgres() -> Option<Router> {
    let Ok(admin_uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return None;
    };
    let name = format!("lgs_copyst_{}", uuid::Uuid::new_v4().simple());
    let (c, conn) = tokio_postgres::connect(&admin_uri, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    c.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
    let mut u = url::Url::parse(&admin_uri).unwrap();
    u.set_path(&name);
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    Some(quantum_agent_api::app(ServerConfig::postgres(graphs(), u.as_str(), 8).await.unwrap()).await)
}

#[derive(Debug, PartialEq)]
struct Statuses {
    copy: Value,
    copy_after_the_run: Value,
    source_after_the_run: Value,
}

fn statuses(copy: &str, copy_after_the_run: &str, source_after_the_run: &str) -> Statuses {
    Statuses { copy: json!(copy), copy_after_the_run: json!(copy_after_the_run), source_after_the_run: json!(source_after_the_run) }
}

async fn copy_while_busy(r: &Router, before: &[(&str, Value)]) -> Statuses {
    let t = ok(r, "POST", "/threads", json!({})).await["thread_id"].as_str().unwrap().to_string();
    for (path, body) in before {
        call(r, "POST", &format!("/threads/{t}/{path}"), Some(body.clone())).await;
    }
    let run = ok(r, "POST", &format!("/threads/{t}/runs"), json!({"assistant_id": "slow", "input": {"inp": "x"}})).await;
    assert_eq!(ok(r, "GET", &format!("/threads/{t}"), Value::Null).await["status"], "busy");
    let copy = ok(r, "POST", &format!("/threads/{t}/copy"), Value::Null).await;
    let cid = copy["thread_id"].as_str().unwrap();
    call(r, "GET", &format!("/threads/{t}/runs/{}/join", run["run_id"].as_str().unwrap()), None).await;
    let later = ok(r, "GET", &format!("/threads/{cid}"), Value::Null).await;
    let source = ok(r, "GET", &format!("/threads/{t}"), Value::Null).await;
    Statuses { copy: copy["status"].clone(), copy_after_the_run: later["status"].clone(), source_after_the_run: source["status"].clone() }
}

async fn copies_of_busy_threads(r: Router) {
    let interrupted = json!({"assistant_id": "slow", "input": {"inp": "i"}, "interrupt_before": ["node"]});
    let failed = json!({"assistant_id": "boom", "input": {"inp": "e"}});
    let update = json!({"values": {"inp": "fixed"}, "as_node": "node"});
    type Case = (&'static str, Vec<(&'static str, Value)>, Statuses);
    let cases: [Case; 4] = [
        ("the thread's first run", vec![], statuses("idle", "idle", "idle")),
        ("a run resuming an interrupt", vec![("runs/wait", interrupted)], statuses("interrupted", "interrupted", "idle")),
        ("a run after a failed one", vec![("runs/wait", failed.clone())], statuses("error", "error", "idle")),
        ("a run after a failed one and a state update", vec![("runs/wait", failed), ("state", update)], statuses("idle", "idle", "idle")),
    ];
    for (case, before, expected) in cases {
        assert_eq!(copy_while_busy(&r, &before).await, expected, "{case}");
    }
}

async fn copy_after_a_cancelled_pending_run(r: &Router, before: Value) -> Value {
    let t = ok(r, "POST", "/threads", json!({})).await["thread_id"].as_str().unwrap().to_string();
    call(r, "POST", &format!("/threads/{t}/runs/wait"), Some(before)).await;
    let run = ok(r, "POST", &format!("/threads/{t}/runs"), json!({"assistant_id": "slow", "input": {"inp": "p"}, "after_seconds": 3600})).await;
    let rid = run["run_id"].as_str().unwrap();
    call(r, "POST", &format!("/threads/{t}/runs/{rid}/cancel?wait=1"), None).await;
    ok(r, "POST", &format!("/threads/{t}/copy"), Value::Null).await["status"].clone()
}

async fn copies_after_cancelled_pending_runs(r: Router) {
    let interrupted = json!({"assistant_id": "slow", "input": {"inp": "i"}, "interrupt_before": ["node"]});
    assert_eq!(copy_after_a_cancelled_pending_run(&r, interrupted).await, json!("interrupted"));
    assert_eq!(copy_after_a_cancelled_pending_run(&r, json!({"assistant_id": "boom", "input": {"inp": "e"}})).await, json!("error"));
}

async fn an_update_clears_the_error(r: Router) {
    let t = ok(&r, "POST", "/threads", json!({})).await["thread_id"].as_str().unwrap().to_string();
    call(&r, "POST", &format!("/threads/{t}/runs/wait"), Some(json!({"assistant_id": "boom", "input": {"inp": "e"}}))).await;
    let failed = ok(&r, "GET", &format!("/threads/{t}"), Value::Null).await;
    assert_eq!((&failed["status"], &failed["error"]["error"]), (&json!("error"), &json!("ValueError")));
    ok(&r, "POST", &format!("/threads/{t}/state"), json!({"values": {"inp": "fixed"}, "as_node": "node"})).await;
    let updated = ok(&r, "GET", &format!("/threads/{t}"), Value::Null).await;
    assert_eq!((&updated["status"], &updated["error"]), (&json!("idle"), &Value::Null));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_of_a_busy_thread_is_what_its_last_run_left_on_postgres() {
    let Some(r) = postgres().await else { return };
    copies_of_busy_threads(r).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_of_a_busy_thread_is_what_its_last_run_left_in_memory() {
    copies_of_busy_threads(quantum_agent_api::app(ServerConfig::in_memory(graphs())).await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_state_update_clears_a_failed_runs_error_on_postgres() {
    let Some(r) = postgres().await else { return };
    an_update_clears_the_error(r).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_state_update_clears_a_failed_runs_error_in_memory() {
    an_update_clears_the_error(quantum_agent_api::app(ServerConfig::in_memory(graphs())).await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_after_a_cancelled_pending_run_takes_the_threads_facts_on_postgres() {
    let Some(r) = postgres().await else { return };
    copies_after_cancelled_pending_runs(r).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_after_a_cancelled_pending_run_takes_the_threads_facts_in_memory() {
    copies_after_cancelled_pending_runs(quantum_agent_api::app(ServerConfig::in_memory(graphs())).await).await;
}
