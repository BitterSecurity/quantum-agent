//! The window a thread stream resumes in on upstream's production server (probe 2026-11-28,
//! `RESUMABLE_STREAM_TTL_SECONDS=5`): non-resumable runs after a resumable one do not extend it.
//! Its own test binary: the TTL is read from the environment by every server it builds.
mod common;

use std::time::Duration;

use axum::Router;
use common::*;
use http_body_util::BodyExt;
use serde_json::json;

const TTL_SECONDS: u64 = 2;

async fn non_resumable_runs_do_not_extend_the_window(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let uri = format!("/threads/{tid}/stream?stream_modes=run_modes&stream_modes=lifecycle&stream_modes=state_update");
    let stream = send(&r, "GET", &uri, None).await;
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["values"], "stream_resumable": true});
    send(&r, "POST", &format!("/threads/{tid}/runs/stream"), Some(body)).await.into_body().collect().await.unwrap();
    let live = frames_until(stream.into_body(), |f| f.data["status"] == "run_done").await;
    let first = live.iter().find_map(|f| f.id.clone()).expect("the resumable run's first id");

    let until = tokio::time::Instant::now() + Duration::from_secs(TTL_SECONDS * 2);
    while tokio::time::Instant::now() < until {
        json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let resumed = resume(&r, &uri, &first).await;
    json_call(&r, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": 7}}))).await;
    let replayed = frames_until(resumed.into_body(), |f| f.event == "state_update").await;
    assert_eq!(replayed.iter().map(|f| f.event.as_str()).collect::<Vec<_>>(), ["state_update"], "{replayed:?}");
}

fn short_ttl() {
    unsafe { std::env::set_var("RESUMABLE_STREAM_TTL_SECONDS", TTL_SECONDS.to_string()) };
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn resume_window_in_memory() {
    short_ttl();
    non_resumable_runs_do_not_extend_the_window(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn resume_window_on_the_production_stack() {
    short_ttl();
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    non_resumable_runs_do_not_extend_the_window(r).await;
}
