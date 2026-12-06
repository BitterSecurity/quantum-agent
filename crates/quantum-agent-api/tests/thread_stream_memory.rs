//! A thread stream leaves nothing behind once its client went away, also for a thread that does
//! not exist (its stream opens and waits, as upstream's): 3000 streams of random thread ids,
//! each closed at once, keep the server's memory flat. Its own test binary, so no other test
//! moves the process's RSS.
mod common;

use axum::Router;
use axum::http::StatusCode;
use common::*;

fn rss_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    status.lines().find_map(|l| l.strip_prefix("VmRSS:")).and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok()).unwrap()
}

async fn closed_streams_of_missing_threads_keep_memory_flat(r: Router) {
    let open_and_close = |n: usize| {
        let r = r.clone();
        async move {
            for _ in 0..n {
                let res = send(&r, "GET", &format!("/threads/{}/stream", uuid::Uuid::new_v4()), None).await;
                assert_eq!(res.status(), StatusCode::OK);
            }
        }
    };
    open_and_close(100).await;
    let before = rss_kb();
    open_and_close(3000).await;
    let grown = rss_kb().saturating_sub(before);
    assert!(grown < 20_000, "3000 closed streams of missing threads grew the RSS by {grown} kB");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn closed_thread_streams_keep_memory_flat() {
    closed_streams_of_missing_threads_keep_memory_flat(in_memory().await).await;
    if let Some(r) = production_stack().await {
        closed_streams_of_missing_threads_keep_memory_flat(r).await;
    }
}
