//! Record field order and shape as observed in reference responses: in memory as
//! `quantum-agent dev`, on the production stack (`LG_PG_URI` + `LG_REDIS_URI`;
//! skipped without them) as its production image on Postgres.
mod common;

use axum::Router;
use common::*;
use serde_json::json;

async fn datetimes_print_as_isoformat(r: Router, postgres: bool) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let body = json!({"assistant_id": "chain", "schedule": "0 0 1 1 *", "end_time": "2099-01-01T09:00:00.25+09:00"});
    let cron = json_call(&r, "POST", &format!("/threads/{tid}/runs/crons"), Some(body)).await;
    let next = cron["next_run_date"].as_str().unwrap();
    assert!(next.ends_with("-01-01T00:00:00+00:00"), "{next}");
    let end = if postgres { "2099-01-01T00:00:00.250000+00:00" } else { "2099-01-01T09:00:00.250000+09:00" };
    assert_eq!(cron["end_time"], end);
    assert_eq!(cron["payload"]["end_time"], "2099-01-01T09:00:00.25+09:00");
    let got = json_call(&r, "GET", &format!("/runs/crons/{}", cron["cron_id"].as_str().unwrap()), None).await;
    assert_eq!((&got["next_run_date"], &got["end_time"]), (&cron["next_run_date"], &cron["end_time"]));
    // on Postgres: to the millisecond, and a time without an offset (or a bare date) is UTC
    if postgres {
        for (sent, stored) in [("2099-01-01T00:00:00.123456+00:00", "2099-01-01T00:00:00.123000+00:00"), ("2099-01-01", "2099-01-01T00:00:00+00:00"),
            ("2099-01-01T00:00:00", "2099-01-01T00:00:00+00:00"), ("2099-01-01T09:00:00+0900", "2099-01-01T00:00:00+00:00")] {
            let body = json!({"assistant_id": "chain", "schedule": "0 0 1 1 *", "end_time": sent});
            assert_eq!(json_call(&r, "POST", &format!("/threads/{tid}/runs/crons"), Some(body)).await["end_time"], stored, "{sent}");
        }
    }
}

#[tokio::test]
async fn datetimes_in_memory() {
    datetimes_print_as_isoformat(in_memory().await, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn datetimes_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    datetimes_print_as_isoformat(r, true).await;
}

async fn run_and_thread_fields(r: Router, postgres: bool) {
    let thread = json_call(&r, "POST", "/threads", Some(json!({}))).await;
    assert_eq!(thread.get("error").is_some() && thread.get("interrupts").is_some(), postgres, "{thread}");
    if postgres {
        assert_eq!((&thread["error"], &thread["interrupts"]), (&json!(null), &json!({})));
    }
    let tid = thread["thread_id"].as_str().unwrap().to_string();
    let runs = format!("/threads/{tid}/runs");
    let input = json!({"assistant_id": "chain", "input": {"count": 0}});
    json_call(&r, "POST", &format!("{runs}/wait"), Some(input.clone())).await;
    let ck = json_call(&r, "GET", &format!("/threads/{tid}/state"), None).await["checkpoint"]["checkpoint_id"].as_str().unwrap().to_string();
    let with = |extra: serde_json::Value| {
        let mut b = input.clone();
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    };
    for (extra, during) in [(json!({"durability": "exit"}), json!(true)), (json!({"checkpoint_during": false}), json!(false)), (json!({"checkpoint_during": false, "durability": "sync"}), json!(false))] {
        let run = json_call(&r, "POST", &runs, Some(with(extra.clone()))).await;
        assert_eq!(run["kwargs"]["checkpoint_during"], during, "{extra}");
        json_call(&r, "GET", &format!("{runs}/{}/join", run["run_id"].as_str().unwrap()), None).await;
    }
    let upper = ck.to_uppercase();
    for (extra, stored, ns) in [
        (json!({"checkpoint_id": ck}), json!(ck), None),
        (json!({"checkpoint_id": upper}), json!(ck), None),
        (json!({"checkpoint": {"checkpoint_id": ck, "checkpoint_ns": ""}}), json!(ck), Some(json!(""))),
        (json!({"checkpoint": {"checkpoint_id": upper}}), json!(upper), None),
    ] {
        let run = json_call(&r, "POST", &runs, Some(with(extra.clone()))).await;
        assert!(run["kwargs"].get("checkpoint_id").is_none(), "{run}");
        let configurable = &run["kwargs"]["config"]["configurable"];
        assert_eq!((&configurable["checkpoint_id"], configurable.get("checkpoint_ns").cloned()), (&stored, ns), "{extra}");
        let run_id = run["run_id"].as_str().unwrap();
        json_call(&r, "GET", &format!("{runs}/{run_id}/join"), None).await;
        let history = json_call(&r, "POST", &format!("/threads/{tid}/history"), Some(json!({"limit": 100}))).await;
        let first = history.as_array().unwrap().iter().filter(|s| s["metadata"]["run_id"] == run_id).min_by_key(|s| s["metadata"]["step"].as_i64()).unwrap();
        assert_eq!(first["parent_checkpoint"]["checkpoint_id"], ck, "{extra}");
    }
    let empty = json_call(&r, "POST", &runs, Some(with(json!({"checkpoint_id": ""})))).await;
    assert!(empty["kwargs"]["config"]["configurable"].get("checkpoint_id").is_none(), "{empty}");
    json_call(&r, "GET", &format!("{runs}/{}/join", empty["run_id"].as_str().unwrap()), None).await;
    let bogus = send(&r, "POST", &runs, Some(with(json!({"checkpoint_id": "bogus"})))).await;
    assert_eq!(bogus.status(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
    if postgres {
        let delayed = json_call(&r, "POST", &runs, Some(with(json!({"after_seconds": 600, "multitask_strategy": "enqueue"})))).await;
        let run_id = delayed["run_id"].as_str().unwrap();
        assert_eq!(send(&r, "POST", &format!("{runs}/{run_id}/cancel"), None).await.status(), axum::http::StatusCode::ACCEPTED);
        let got = json_call(&r, "GET", &format!("{runs}/{run_id}"), None).await;
        assert!(got.get("cancel_action").is_none(), "{got}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_and_thread_fields_in_memory() {
    run_and_thread_fields(in_memory().await, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_and_thread_fields_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    run_and_thread_fields(r, true).await;
}
