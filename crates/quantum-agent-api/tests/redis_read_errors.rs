mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use axum::Router;
use axum::http::StatusCode;
use common::*;
use serde_json::json;

struct Redis {
    name: String,
}

impl Redis {
    fn start() -> Option<Redis> {
        let image = std::env::var("LGS_TEST_REDIS_IMAGE").ok()?;
        std::env::var("LG_PG_URI").ok()?;
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let name = format!("lgs-test-redis-{}", uuid::Uuid::new_v4().simple());
        let ok = Command::new("docker")
            .args(["run", "-d", "--name", &name, "-p", &format!("127.0.0.1:{port}:6379"), &image, "redis-server", "--save", "", "--appendonly", "no"])
            .status()
            .is_ok_and(|s| s.success());
        assert!(ok, "docker run {image}");
        let redis = Redis { name };
        let deadline = Instant::now() + Duration::from_secs(30);
        while !redis.cli(&["PING"]).contains("PONG") {
            assert!(Instant::now() < deadline, "redis did not start");
            std::thread::sleep(Duration::from_millis(100));
        }
        unsafe { std::env::set_var("LG_REDIS_URI", format!("redis://127.0.0.1:{port}/0")) };
        Some(redis)
    }
    fn docker(&self, cmd: &str) {
        assert!(Command::new("docker").args([cmd, &self.name]).status().is_ok_and(|s| s.success()), "docker {cmd}");
    }
    fn cli(&self, args: &[&str]) -> String {
        let out = Command::new("docker").args(["exec", &self.name, "redis-cli"]).args(args).output().unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned()
    }
}

impl Drop for Redis {
    fn drop(&mut self) {
        let _ = Command::new("docker").args(["rm", "-f", &self.name]).output();
    }
}

fn seen(fs: &[Frame]) -> Vec<(String, Option<String>, serde_json::Value)> {
    fs.iter().map(|f| (f.event.clone(), f.id.clone(), f.data.clone())).collect()
}

/// A finished resumable run on `holder`: its thread and its events (with ids).
async fn finished_run(holder: &Router) -> (String, String, Vec<Frame>) {
    let tid = json_call(holder, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["values", "updates"], "stream_resumable": true});
    let res = send(holder, "POST", &format!("/threads/{tid}/runs/stream"), Some(body)).await;
    let run_url = res.headers()["content-location"].to_str().unwrap().to_string();
    let live: Vec<Frame> = frames_to_end(res.into_body()).await.into_iter().filter(|f| f.event != "metadata").collect();
    assert!(live.len() > 2 && live.iter().all(|f| f.id.is_some()), "{live:?}");
    (tid, run_url, live)
}

/// `uri` resumed after `last_event_id` on `r` while Redis stays paused for `stall`.
async fn resumed_during_stall(redis: &Redis, r: &Router, uri: &str, last_event_id: &str, stall: Duration) -> (Vec<Frame>, Duration) {
    redis.docker("pause");
    let started = Instant::now();
    let resumed = async {
        let res = resume(r, uri, last_event_id).await;
        assert_eq!(res.status(), StatusCode::OK);
        (frames_within(res.into_body(), usize::MAX, Duration::from_secs(120)).await, started.elapsed())
    };
    let unpause = async {
        tokio::time::sleep(stall).await;
        redis.docker("unpause");
    };
    tokio::join!(resumed, unpause).0
}

async fn run_replay_waits_out_a_stall(redis: &Redis, holder: &Router, other: &Router) -> Option<String> {
    let (_, run_url, live) = finished_run(holder).await;
    let (replayed, took) = resumed_during_stall(redis, other, &format!("{run_url}/stream"), live[0].id.as_deref().unwrap(), Duration::from_secs(30)).await;
    eprintln!("run replay during a 30 s stall: {} of {} events, ended after {took:?}", replayed.len(), live.len() - 1);
    (seen(&replayed) != seen(&live[1..])).then(|| format!("the run replay across the stall showed {} of {} events and ended after {took:?}", replayed.len(), live.len() - 1))
}

async fn thread_resume_shows_the_log_or_an_error(redis: &Redis, holder: &Router, other: &Router) -> Option<String> {
    let (tid, _, _) = finished_run(holder).await;
    let uri = format!("/threads/{tid}/stream?stream_modes=run_modes");
    let log = frames_within(resume(other, &uri, "-").await.into_body(), usize::MAX, Duration::from_secs(2)).await;
    assert!(log.len() > 2, "{log:?}");
    let (resumed, took) = resumed_during_stall(redis, other, &uri, "-", Duration::from_secs(40)).await;
    let resumed = &resumed[..resumed.len().min(log.len())];
    eprintln!("thread resume during a 40 s stall, after {took:?}: {resumed:?}");
    (seen(resumed) != seen(&log) && !matches!(resumed, [f] if f.event == "error"))
        .then(|| format!("the thread resume during the stall showed {} of {} events and no error", resumed.len(), log.len()))
}

async fn thread_stream_catches_up_after_a_failed_read(redis: &Redis, holder: &Router, other: &Router) -> Option<String> {
    let tid = json_call(holder, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    json_call(holder, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let stream = send(other, "GET", &format!("/threads/{tid}/stream?stream_modes=state_update"), None).await;
    assert_eq!(stream.status(), StatusCode::OK);
    let killed = redis.cli(&["CLIENT", "KILL", "TYPE", "normal"]);
    eprintln!("connections dropped: {}", killed.trim());
    json_call(holder, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": 7}}))).await;
    let shown = frames_within(stream.into_body(), 1, Duration::from_secs(30)).await;
    eprintln!("thread stream after a dropped connection: {shown:?}");
    (!matches!(&shown[..], [f] if f.event == "state_update")).then(|| format!("the thread stream on the other instance showed {shown:?}, not the state update"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn read_errors_do_not_look_like_the_end_of_the_log() {
    let Some(redis) = Redis::start() else { return eprintln!("LG_PG_URI / LGS_TEST_REDIS_IMAGE not set: skipped") };
    let (holder, other) = (production_stack().await.unwrap(), production_stack().await.unwrap());
    let failed: Vec<String> = [
        run_replay_waits_out_a_stall(&redis, &holder, &other).await,
        thread_resume_shows_the_log_or_an_error(&redis, &holder, &other).await,
        thread_stream_catches_up_after_a_failed_read(&redis, &holder, &other).await,
    ]
    .into_iter()
    .flatten()
    .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}
