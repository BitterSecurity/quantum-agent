//! A cron references its assistant and its thread, as upstream's do (`cron_assistant_id_fkey`,
//! `cron_thread_id_fkey`, `ON DELETE CASCADE`): on Postgres the cron's insert checks they exist,
//! without reading them first (404 `assistant or thread not found`), and deleting either deletes
//! the cron; upstream's in-memory runtime deletes them with it too (upstream production image).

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

async fn postgres() -> Option<(Router, tokio_postgres::Client)> {
    let Ok(admin_uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return None;
    };
    let name = format!("lgs_cronref_{}", uuid::Uuid::new_v4().simple());
    let connect = |uri: String| async move {
        let (c, conn) = tokio_postgres::connect(&uri, tokio_postgres::NoTls)
            .await
            .unwrap();
        tokio::spawn(conn);
        c
    };
    connect(admin_uri.clone())
        .await
        .batch_execute(&format!("CREATE DATABASE {name}"))
        .await
        .unwrap();
    let mut u = url::Url::parse(&admin_uri).unwrap();
    u.set_path(&name);
    unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
    let r = quantum_agent_api::app(
        ServerConfig::postgres(graphs(), u.as_str(), 8)
            .await
            .unwrap(),
    )
    .await;
    Some((r, connect(u.to_string()).await))
}

fn cron(assistant_id: &str) -> Value {
    json!({"assistant_id": assistant_id, "schedule": "0 0 1 1 *", "input": {}})
}

async fn crons_go_with_what_they_reference(r: &Router) {
    let a = ok(r, "POST", "/assistants", json!({"graph_id": "plain"})).await["assistant_id"]
        .as_str()
        .unwrap()
        .to_string();
    let t = ok(r, "POST", "/threads", json!({})).await["thread_id"]
        .as_str()
        .unwrap()
        .to_string();
    let of_assistant = ok(r, "POST", "/runs/crons", cron(&a)).await["cron_id"]
        .as_str()
        .unwrap()
        .to_string();
    let of_both = ok(r, "POST", &format!("/threads/{t}/runs/crons"), cron(&a)).await["cron_id"]
        .as_str()
        .unwrap()
        .to_string();
    let of_thread = ok(
        r,
        "POST",
        &format!("/threads/{t}/runs/crons"),
        cron("plain"),
    )
    .await["cron_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        call(r, "DELETE", &format!("/assistants/{a}"), None).await.0,
        StatusCode::NO_CONTENT
    );
    let status =
        |c: String| async move { call(r, "GET", &format!("/runs/crons/{c}"), None).await.0 };
    assert_eq!(status(of_assistant).await, StatusCode::NOT_FOUND);
    assert_eq!(status(of_both).await, StatusCode::NOT_FOUND);
    assert_eq!(status(of_thread.clone()).await, StatusCode::OK);
    assert_eq!(
        call(r, "DELETE", &format!("/threads/{t}"), None).await.0,
        StatusCode::NO_CONTENT
    );
    assert_eq!(status(of_thread).await, StatusCode::NOT_FOUND);
    assert_eq!(
        ok(r, "POST", "/runs/crons/count", json!({})).await,
        json!(0)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deleting_an_assistant_or_a_thread_deletes_its_crons_on_postgres() {
    let Some((r, _)) = postgres().await else {
        return;
    };
    crons_go_with_what_they_reference(&r).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deleting_an_assistant_or_a_thread_deletes_its_crons_in_memory() {
    crons_go_with_what_they_reference(
        &quantum_agent_api::app(ServerConfig::in_memory(graphs())).await,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cron_for_a_missing_assistant_or_thread_is_upstreams_not_found_on_postgres() {
    let Some((r, _)) = postgres().await else {
        return;
    };
    let t = ok(&r, "POST", "/threads", json!({})).await["thread_id"]
        .as_str()
        .unwrap()
        .to_string();
    let gone = uuid::Uuid::new_v4().to_string();
    let not_found = (
        StatusCode::NOT_FOUND,
        json!({"detail": "assistant or thread not found"}),
    );
    assert_eq!(
        call(&r, "POST", "/runs/crons", Some(cron(&gone))).await,
        not_found
    );
    assert_eq!(
        call(
            &r,
            "POST",
            &format!("/threads/{t}/runs/crons"),
            Some(cron(&gone))
        )
        .await,
        not_found
    );
    assert_eq!(
        call(
            &r,
            "POST",
            &format!("/threads/{gone}/runs/crons"),
            Some(cron("plain"))
        )
        .await,
        not_found
    );
    assert_eq!(
        ok(&r, "POST", "/runs/crons/count", json!({})).await,
        json!(0)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_assistant_id_neither_a_graph_nor_a_uuid_is_not_found_before_the_timezone_and_schedule()
{
    let r = quantum_agent_api::app(ServerConfig::in_memory(graphs())).await;
    let no_graph = (
        StatusCode::NOT_FOUND,
        json!({"detail": "Assistant 'nograph' not found"}),
    );
    assert_eq!(
        call(&r, "POST", "/runs/crons", Some(cron("nograph"))).await,
        no_graph
    );
    assert_eq!(
        call(
            &r,
            "POST",
            "/runs/crons",
            Some(json!({"assistant_id": "nograph", "schedule": "bad", "timezone": "No/Where"}))
        )
        .await,
        no_graph
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cron_is_stored_without_reading_its_assistant_or_thread_on_postgres() {
    let Some((r, db)) = postgres().await else {
        return;
    };
    let t = ok(&r, "POST", "/threads", json!({})).await["thread_id"]
        .as_str()
        .unwrap()
        .to_string();
    // the tables renamed away: every statement naming them fails, their foreign keys still hold
    db.batch_execute("ALTER TABLE lgs_assistant RENAME TO lgs_assistant__gone; ALTER TABLE lgs_assistant_version RENAME TO lgs_assistant_version__gone; ALTER TABLE lgs_thread RENAME TO lgs_thread__gone")
        .await
        .unwrap();
    let (s1, c1) = call(&r, "POST", "/runs/crons", Some(cron("plain"))).await;
    let (s2, c2) = call(
        &r,
        "POST",
        &format!("/threads/{t}/runs/crons"),
        Some(cron("plain")),
    )
    .await;
    let (s3, c3) = call(
        &r,
        "POST",
        &format!("/threads/{}/runs/crons", uuid::Uuid::new_v4()),
        Some(cron("plain")),
    )
    .await;
    db.batch_execute("ALTER TABLE lgs_assistant__gone RENAME TO lgs_assistant; ALTER TABLE lgs_assistant_version__gone RENAME TO lgs_assistant_version; ALTER TABLE lgs_thread__gone RENAME TO lgs_thread")
        .await
        .unwrap();
    assert_eq!(
        (s1, s2, s3),
        (StatusCode::OK, StatusCode::OK, StatusCode::NOT_FOUND),
        "{c1} {c2} {c3}"
    );
    assert_eq!(c2["thread_id"], json!(t));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cron_without_an_assistant_id_is_a_client_error() {
    let r = quantum_agent_api::app(ServerConfig::in_memory(graphs())).await;
    for aid in [json!(""), Value::Null, json!(5)] {
        let body = json!({"assistant_id": aid, "schedule": "0 0 1 1 *", "input": {}});
        assert_eq!(
            call(&r, "POST", "/runs/crons", Some(body)).await.0,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{aid}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_empty_assistant_id_is_not_looked_at_before_the_timezone() {
    let r = quantum_agent_api::app(ServerConfig::in_memory(graphs())).await;
    let (s, e) = call(
        &r,
        "POST",
        "/runs/crons",
        Some(json!({"assistant_id": "", "schedule": "0 0 1 1 *", "timezone": "No/Where"})),
    )
    .await;
    assert_eq!(
        (
            s,
            e["detail"]
                .as_str()
                .unwrap()
                .starts_with("Invalid timezone")
        ),
        (StatusCode::UNPROCESSABLE_ENTITY, true),
        "{e}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cron_stores_any_spelling_of_its_assistant_and_thread_uuids_canonically_on_postgres() {
    let Some((r, _)) = postgres().await else {
        return;
    };
    let a = ok(&r, "POST", "/assistants", json!({"graph_id": "plain"})).await["assistant_id"]
        .as_str()
        .unwrap()
        .to_string();
    let t = ok(&r, "POST", "/threads", json!({})).await["thread_id"]
        .as_str()
        .unwrap()
        .to_string();
    let c = ok(
        &r,
        "POST",
        &format!("/threads/{}/runs/crons", t.to_uppercase()),
        cron(&a.to_uppercase().replace('-', "")),
    )
    .await;
    assert_eq!(
        (&c["assistant_id"], &c["thread_id"]),
        (&json!(a), &json!(t))
    );
}

#[tokio::test]
async fn a_cron_keeps_an_existing_exact_assistant_id() {
    let r = quantum_agent_api::app(ServerConfig::in_memory(graphs())).await;
    let canonical = "c0ffee00-1234-4567-89ab-cdef01234567";
    let legacy = canonical.to_uppercase();
    for id in [canonical, legacy.as_str()] {
        let assistant = ok(
            &r,
            "POST",
            "/assistants",
            json!({"assistant_id": id, "graph_id": "plain"}),
        )
        .await;
        assert_eq!(assistant["assistant_id"], id);
    }
    let created = ok(&r, "POST", "/runs/crons", cron(&legacy)).await;
    assert_eq!(created["assistant_id"], legacy);
}
