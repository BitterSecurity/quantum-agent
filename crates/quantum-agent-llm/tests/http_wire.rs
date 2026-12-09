//! The shared HTTP layer against a local fake server: retries, `retry-after`, and the loopback
//! exemption from system proxies.
#![cfg(feature = "openai")]

mod common;

use std::time::{Duration, Instant};

use common::{FakeServer, Reply};
use quantum_agent_llm::http::{Failure, build_client, post_with_retry};

fn client(base: &str) -> reqwest::Client {
    build_client(base, Duration::from_secs(5), Duration::from_secs(5)).unwrap()
}

#[tokio::test]
async fn a_429_with_retry_after_is_retried_after_that_delay() {
    let srv = FakeServer::start(vec![
        Reply::json(429, r#"{"error":{"message":"slow down"}}"#).header("retry-after", "0.3"),
        Reply::json(200, r#"{"ok":true}"#),
    ]);
    let started = Instant::now();
    let (resp, retries) = post_with_retry(
        &client(&srv.base),
        &format!("{}/x", srv.base),
        b"{}",
        2,
        |a| vec![("x-attempt".into(), a.to_string())],
    )
    .await
    .map_err(|_| "failed")
    .unwrap();
    assert_eq!((resp.status().as_u16(), retries), (200, 1));
    assert!(
        started.elapsed() >= Duration::from_millis(300),
        "waited {:?}",
        started.elapsed()
    );
    let seen = srv.requests();
    assert_eq!(
        seen.iter()
            .map(|r| r.header("x-attempt").unwrap())
            .collect::<Vec<_>>(),
        ["0", "1"]
    );
}

#[tokio::test]
async fn retries_run_out_and_the_last_status_comes_back() {
    let srv = FakeServer::start(vec![
        Reply::json(503, r#"{"error":{"message":"down"}}"#).header("retry-after-ms", "10"),
    ]);
    let Err(Failure::Status(resp)) = post_with_retry(
        &client(&srv.base),
        &format!("{}/x", srv.base),
        b"{}",
        2,
        |_| vec![],
    )
    .await
    else {
        panic!("expected a status failure")
    };
    assert_eq!(resp.status().as_u16(), 503);
    assert_eq!(srv.requests().len(), 3);
}

#[tokio::test]
async fn a_status_the_policy_does_not_retry_returns_at_once() {
    let srv = FakeServer::start(vec![Reply::json(400, "{}")]);
    let Err(Failure::Status(resp)) = post_with_retry(
        &client(&srv.base),
        &format!("{}/x", srv.base),
        b"{}",
        2,
        |_| vec![],
    )
    .await
    else {
        panic!("expected a status failure")
    };
    assert_eq!(resp.status().as_u16(), 400);
    assert_eq!(srv.requests().len(), 1);
}

#[tokio::test]
async fn a_refused_connection_is_a_transport_failure() {
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let Err(Failure::Transport { timeout }) =
        post_with_retry(&client(&dead), &format!("{dead}/x"), b"{}", 0, |_| vec![]).await
    else {
        panic!("expected a transport failure")
    };
    assert!(!timeout);
}

#[tokio::test]
async fn a_proxys_prefixed_retry_after_is_honoured() {
    // LiteLLM passes a provider's retry-after on as `llm_provider-retry-after`
    let srv = FakeServer::start(vec![
        Reply::json(429, r#"{"error":{"message":"slow down"}}"#)
            .header("llm_provider-retry-after", "0.3"),
        Reply::json(200, r#"{"ok":true}"#),
    ]);
    let started = Instant::now();
    let (resp, retries) = post_with_retry(
        &client(&srv.base),
        &format!("{}/x", srv.base),
        b"{}",
        2,
        |_| vec![],
    )
    .await
    .map_err(|_| "failed")
    .unwrap();
    assert_eq!((resp.status().as_u16(), retries), (200, 1));
    assert!(
        started.elapsed() >= Duration::from_millis(300),
        "waited {:?}",
        started.elapsed()
    );
}
