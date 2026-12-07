//! On Postgres a thread's state is read with its latest run's graph, as upstream's Postgres
//! runtime reads it (`SELECT kwargs->'config'->'configurable'->>'graph_id' FROM run WHERE
//! thread_id = $1 ORDER BY run_id DESC LIMIT 1` beside the thread, on every state read), not
//! with the `graph_id` in the thread's metadata, which a client can change (upstream production
//! image).

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent::channels::Channel;
use quantum_agent::prelude::*;
use quantum_agent_api::{CompileOverrides, GraphFactory, GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

fn copy(node: &'static str, to: &'static str, sleep_ms: u64) -> GraphFactory {
    Arc::new(move |ov: &CompileOverrides| {
        let mut sg = StateGraph::new([("inp", Channel::LastValue), (to, Channel::LastValue)]);
        sg.add_node(
            node,
            node_fn(move |s: NodeInput, _: NodeCtx| async move {
                if sleep_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
                }
                Ok(vec![(
                    to.to_string(),
                    CVal::json(s.get("inp").map(|v| v.value()).unwrap_or(Value::Null)),
                )])
            }),
        )?;
        sg.add_edge(START, node)?;
        sg.add_edge(node, END)?;
        sg.compile(CompileOpts {
            interrupt_before: ov.interrupt_before.clone().unwrap_or_default(),
            interrupt_after: ov.interrupt_after.clone().unwrap_or_default(),
            ..Default::default()
        })
    })
}

fn graphs() -> GraphRegistry {
    let mut g = GraphRegistry::new();
    g.register_factory("plain", copy("node", "seen", 0))
        .unwrap();
    g.register_factory("other", copy("onode", "o", 0)).unwrap();
    g
}

async fn call(r: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(
            body.map(|b| Body::from(b.to_string()))
                .unwrap_or_else(Body::empty),
        )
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
    let name = format!("lgs_stgraph_{}", uuid::Uuid::new_v4().simple());
    let (c, conn) = tokio_postgres::connect(&admin_uri, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    c.batch_execute(&format!("CREATE DATABASE {name}"))
        .await
        .unwrap();
    let mut u = url::Url::parse(&admin_uri).unwrap();
    u.set_path(&name);
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    Some(
        quantum_agent_api::app(
            ServerConfig::postgres(graphs(), u.as_str(), 8)
                .await
                .unwrap(),
        )
        .await,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_patched_graph_id_does_not_change_the_graph_a_state_is_read_with() {
    let Some(r) = postgres().await else { return };
    let t = ok(&r, "POST", "/threads", json!({})).await["thread_id"]
        .as_str()
        .unwrap()
        .to_string();
    ok(
        &r,
        "POST",
        &format!("/threads/{t}/runs/wait"),
        json!({"assistant_id": "plain", "input": {"inp": "one"}}),
    )
    .await;
    ok(
        &r,
        "PATCH",
        &format!("/threads/{t}"),
        json!({"metadata": {"graph_id": "other"}}),
    )
    .await;
    let ran = json!({"inp": "one", "seen": "one"});
    let state = ok(&r, "GET", &format!("/threads/{t}/state"), Value::Null).await;
    assert_eq!((&state["values"], &state["next"]), (&ran, &json!([])));
    let cid = state["checkpoint"]["checkpoint_id"].as_str().unwrap();
    assert_eq!(
        ok(&r, "GET", &format!("/threads/{t}/state/{cid}"), Value::Null).await["values"],
        ran
    );
    assert_eq!(
        ok(
            &r,
            "POST",
            &format!("/threads/{t}/state/checkpoint"),
            json!({"checkpoint": {"checkpoint_id": cid}})
        )
        .await["values"],
        ran
    );
    assert_eq!(
        ok(
            &r,
            "POST",
            &format!("/threads/{t}/history"),
            json!({"limit": 1})
        )
        .await[0]["values"],
        ran
    );
    assert_eq!(
        ok(
            &r,
            "GET",
            &format!("/threads/{t}/history?limit=1"),
            Value::Null
        )
        .await[0]["values"],
        ran
    );
    ok(
        &r,
        "POST",
        &format!("/threads/{t}/state"),
        json!({"values": {"inp": "u"}}),
    )
    .await;
    let state = ok(&r, "GET", &format!("/threads/{t}/state"), Value::Null).await;
    assert_eq!(
        (
            &state["values"],
            &state["next"],
            &state["metadata"]["graph_id"]
        ),
        (
            &json!({"inp": "u", "seen": "one"}),
            &json!([]),
            &json!("plain")
        )
    );
    assert_eq!(
        ok(&r, "GET", &format!("/threads/{t}"), Value::Null).await["status"],
        "idle"
    );
}
