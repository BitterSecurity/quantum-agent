//! Behaviour observed on upstream's production server (the `langchain/langgraph-api:0.18.3`
//! image on Postgres + Redis), in memory and on
//! the production stack (`LG_PG_URI` + `LG_REDIS_URI`; skipped without them).
mod common;

use std::time::Duration;

use axum::Router;
use axum::http::StatusCode;
use common::*;
use http_body_util::BodyExt;
use serde_json::json;

async fn thread_stream_ids_only_on_resumable_events(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let stream = send(&r, "GET", &format!("/threads/{tid}/stream?stream_modes=run_modes&stream_modes=state_update"), None).await;
    assert_eq!(stream.status(), StatusCode::OK);
    let plain = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{}/join", plain["run_id"].as_str().unwrap()), None).await;
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["values"], "stream_resumable": true});
    send(&r, "POST", &format!("/threads/{tid}/runs/stream"), Some(body)).await.into_body().collect().await.unwrap();
    json_call(&r, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": 7}}))).await;
    let frames = frames_until(stream.into_body(), |f| f.event == "state_update").await;

    let done = |f: &Frame| f.data["status"] == "run_done";
    let first_done = frames.iter().position(done).expect("the first run's completion");
    let (plain_run, rest) = frames.split_at(first_done + 1);
    let second_done = rest.iter().position(done).expect("the resumable run's completion");
    let (resumable_run, after) = rest.split_at(second_done + 1);
    assert!(plain_run.len() > 2 && resumable_run.len() > 2, "{frames:?}");
    assert!(plain_run.iter().all(|f| f.id.is_none()), "a non-resumable run's events have no id: {plain_run:?}");
    assert!(resumable_run.iter().all(|f| f.id.is_some()), "a resumable run's events have ids: {resumable_run:?}");
    assert!(matches!(after, [f] if f.event == "state_update" && f.id.is_some()), "{after:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thread_stream_ids_in_memory() {
    thread_stream_ids_only_on_resumable_events(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thread_stream_ids_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    thread_stream_ids_only_on_resumable_events(r).await;
}

async fn run_metadata_is_the_requests_with_the_assistant_id(r: Router) {
    let aid = json_call(&r, "POST", "/assistants", Some(json!({"graph_id": "chain", "metadata": {"a": "assistant"}}))).await["assistant_id"].as_str().unwrap().to_string();
    let tid = json_call(&r, "POST", "/threads", Some(json!({"metadata": {"t": "thread"}}))).await["thread_id"].as_str().unwrap().to_string();
    let body = |tag: &str| json!({"assistant_id": aid, "input": {"count": 0}, "metadata": {"r": tag}});
    send(&r, "POST", &format!("/threads/{tid}/runs/stream"), Some(body("stream"))).await.into_body().collect().await.unwrap();
    json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(body("wait"))).await;
    let bg = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(body("background"))).await;
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{}/join", bg["run_id"].as_str().unwrap()), None).await;
    let mut stateless = body("stateless");
    stateless["on_completion"] = json!("keep");
    let sl = json_call(&r, "POST", "/runs", Some(stateless)).await;
    let (sl_tid, sl_rid) = (sl["thread_id"].as_str().unwrap(), sl["run_id"].as_str().unwrap());
    json_call(&r, "GET", &format!("/threads/{sl_tid}/runs/{sl_rid}/join"), None).await;

    let mut runs = json_call(&r, "GET", &format!("/threads/{tid}/runs"), None).await.as_array().unwrap().clone();
    runs.push(json_call(&r, "GET", &format!("/threads/{sl_tid}/runs/{sl_rid}"), None).await);
    let mut seen: Vec<&str> = Vec::new();
    for run in &runs {
        let tag = run["metadata"]["r"].as_str().unwrap();
        seen.push(tag);
        assert_eq!(run["metadata"], json!({"assistant_id": aid, "r": tag}), "{tag}: the request's metadata and the assistant id only");
        let config_md = &run["kwargs"]["config"]["metadata"];
        assert_eq!((&config_md["a"], &config_md["r"], &config_md["assistant_id"]), (&json!("assistant"), &json!(tag), &json!(aid)), "{tag}: {config_md}");
    }
    seen.sort();
    assert_eq!(seen, ["background", "stateless", "stream", "wait"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_metadata_in_memory() {
    run_metadata_is_the_requests_with_the_assistant_id(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_metadata_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    run_metadata_is_the_requests_with_the_assistant_id(r).await;
}

/// A run's `kwargs.config.metadata` merges the assistant's metadata, the thread's as it was before
/// this run (a thread the run creates: its new metadata), the request's config metadata and the
/// request's metadata, then the assistant id in reference production responses.
async fn config_metadata_merges_the_thread_before_the_run(r: Router) {
    let aid = json_call(&r, "POST", "/assistants", Some(json!({"graph_id": "chain", "metadata": {"a": "assistant"}}))).await["assistant_id"].as_str().unwrap().to_string();
    let tid = json_call(&r, "POST", "/threads", Some(json!({"metadata": {"t": "thread"}}))).await["thread_id"].as_str().unwrap().to_string();
    let config_md = |run: &serde_json::Value| run["kwargs"]["config"]["metadata"].clone();
    let run = |thread: String, body: serde_json::Value| {
        let r = r.clone();
        async move {
            let uri = if thread.is_empty() { "/runs".to_string() } else { format!("/threads/{thread}/runs") };
            let created = json_call(&r, "POST", &uri, Some(body)).await;
            let (t, id) = (created["thread_id"].as_str().unwrap().to_string(), created["run_id"].as_str().unwrap().to_string());
            json_call(&r, "GET", &format!("/threads/{t}/runs/{id}/join"), None).await;
            json_call(&r, "GET", &format!("/threads/{t}/runs/{id}"), None).await
        }
    };
    let body = |tag: &str| json!({"assistant_id": aid, "input": {"count": 0}, "metadata": {"r": tag}});

    // the thread had no graph yet: the first run's config metadata has none
    let first = run(tid.clone(), body("first")).await;
    assert_eq!(config_md(&first), json!({"a": "assistant", "t": "thread", "r": "first", "assistant_id": aid}));
    let second = run(tid.clone(), body("second")).await;
    assert_eq!(config_md(&second), json!({"a": "assistant", "t": "thread", "graph_id": "chain", "r": "second", "assistant_id": aid}));
    // a thread the run creates carries the graph from the start
    let mut stateless = body("stateless");
    stateless["on_completion"] = json!("keep");
    let stateless = run(String::new(), stateless).await;
    assert_eq!(config_md(&stateless), json!({"a": "assistant", "graph_id": "chain", "r": "stateless", "assistant_id": aid}));
    let mut create = body("create");
    create["if_not_exists"] = json!("create");
    let created = run(uuid::Uuid::new_v4().to_string(), create).await;
    assert_eq!(config_md(&created), json!({"a": "assistant", "graph_id": "chain", "r": "create", "assistant_id": aid}));
    // the request's config metadata is merged under the run's metadata
    let mut colliding = json!({"assistant_id": aid, "input": {"count": 0}, "metadata": {"r": "collisions", "graph_id": "from-request"}});
    colliding["config"] = json!({"configurable": {"k": "from-configurable"}, "metadata": {"k": "from-config-metadata", "cm": "config"}});
    let colliding = run(tid.clone(), colliding).await;
    assert_eq!(
        config_md(&colliding),
        json!({"a": "assistant", "t": "thread", "graph_id": "from-request", "k": "from-config-metadata", "cm": "config", "r": "collisions", "assistant_id": aid})
    );
    // its checkpoints take the configurable's values over the config metadata's
    let history = json_call(&r, "POST", &format!("/threads/{tid}/history"), Some(json!({"limit": 100}))).await;
    let ckpt = history.as_array().unwrap().iter().find(|h| h["metadata"]["run_id"] == colliding["run_id"]).expect("a checkpoint of the run");
    assert_eq!((&ckpt["metadata"]["graph_id"], &ckpt["metadata"]["k"], &ckpt["metadata"]["cm"]), (&json!("chain"), &json!("from-configurable"), &json!("config")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_metadata_in_memory() {
    config_metadata_merges_the_thread_before_the_run(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_metadata_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    config_metadata_merges_the_thread_before_the_run(r).await;
}

/// The config metadata a run executes with (its tasks' metadata) adds to the stored one the run's
/// `graph_id` when that has none, `run_attempt` and the server's keys.
async fn tasks_report_the_config_metadata_the_run_executes_with(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({"metadata": {"t": "thread"}}))).await["thread_id"].as_str().unwrap().to_string();
    let first_task = |tag: &'static str, md: serde_json::Value| {
        let (r, tid) = (r.clone(), tid.clone());
        async move {
            let body = json!({"assistant_id": "chain", "input": {"count": 0}, "metadata": md, "stream_mode": ["tasks"]});
            let resp = send(&r, "POST", &format!("/threads/{tid}/runs/stream"), Some(body)).await;
            let frames = frames_until(resp.into_body(), |f| f.event == "end").await;
            frames.into_iter().find(|f| f.event == "tasks" && f.data.get("input").is_some()).unwrap_or_else(|| panic!("{tag}: no task event"))
        }
    };
    let first = first_task("first", json!({"r": "first"})).await.data["metadata"].clone();
    assert_eq!((&first["graph_id"], &first["t"], &first["r"]), (&json!("chain"), &json!("thread"), &json!("first")), "{first}");
    assert_eq!(
        (&first["run_attempt"], &first["langgraph_api_version"], &first["langgraph_plan"], &first["langgraph_host"], first.get("langgraph_api_url")),
        (&json!(1), &json!("0.18.3"), &json!("developer"), &json!("self-hosted"), Some(&json!(null))),
        "{first}"
    );
    // a `graph_id` the run's config metadata has is kept
    let own = first_task("own", json!({"r": "own", "graph_id": "from-request"})).await.data["metadata"].clone();
    assert_eq!(own["graph_id"], json!("from-request"), "{own}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn task_metadata_in_memory() {
    tasks_report_the_config_metadata_the_run_executes_with(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn task_metadata_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    tasks_report_the_config_metadata_the_run_executes_with(r).await;
}

/// A run's checkpoints carry the server's own keys (`langgraph_api_version`, `langgraph_plan`,
/// `langgraph_host`, `langgraph_api_url`: as observed without `LANGGRAPH_API_URL`, a license or a
/// LangSmith host project) and never the request-scoped ones (`langgraph_request_id`,
/// `langgraph_auth_*`).
async fn checkpoint_metadata_has_the_servers_keys_only(r: Router) {
    let created = json_call(&r, "POST", "/runs", Some(json!({"assistant_id": "chain", "input": {"count": 0}, "on_completion": "keep"}))).await;
    let tid = created["thread_id"].as_str().unwrap().to_string();
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{}/join", created["run_id"].as_str().unwrap()), None).await;
    let history = json_call(&r, "POST", &format!("/threads/{tid}/history"), Some(json!({"limit": 100}))).await;
    let checkpoints = history.as_array().unwrap();
    assert!(!checkpoints.is_empty());
    for h in checkpoints {
        let md = &h["metadata"];
        assert_eq!(
            (&md["langgraph_api_version"], &md["langgraph_plan"], &md["langgraph_host"], md.get("langgraph_api_url")),
            (&json!("0.18.3"), &json!("developer"), &json!("self-hosted"), Some(&json!(null))),
            "{md}"
        );
        for k in ["langgraph_request_id", "langgraph_auth_user", "langgraph_auth_user_id", "langgraph_auth_permissions"] {
            assert!(md.get(k).is_none(), "{k} in {md}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checkpoint_metadata_in_memory() {
    checkpoint_metadata_has_the_servers_keys_only(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checkpoint_metadata_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    checkpoint_metadata_has_the_servers_keys_only(r).await;
}

async fn thread_stream_resumes_with_every_event_after_its_id(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let uri = format!("/threads/{tid}/stream?stream_modes=run_modes&stream_modes=lifecycle&stream_modes=state_update");
    let stream = send(&r, "GET", &uri, None).await;
    let plain = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{}/join", plain["run_id"].as_str().unwrap()), None).await;
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["values"], "stream_resumable": true});
    send(&r, "POST", &format!("/threads/{tid}/runs/stream"), Some(body)).await.into_body().collect().await.unwrap();
    json_call(&r, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": 7}}))).await;
    let live = frames_until(stream.into_body(), |f| f.event == "state_update").await;
    let with_id: Vec<&Frame> = live.iter().filter(|f| f.id.is_some()).collect();
    let run_done = with_id.iter().position(|f| f.data["status"] == "run_done").expect("the resumable run's completion");

    let seen = |fs: &[&Frame]| fs.iter().map(|f| (f.event.clone(), f.id.clone(), f.data.clone())).collect::<Vec<_>>();
    for from in [0, run_done] {
        let resumed = resume(&r, &uri, with_id[from].id.as_deref().unwrap()).await;
        assert_eq!(resumed.status(), StatusCode::OK);
        let replayed = frames_until(resumed.into_body(), |f| f.event == "state_update").await;
        assert_eq!(seen(&replayed.iter().collect::<Vec<_>>()), seen(&with_id[from + 1..]), "resumed after event {from} of {with_id:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thread_stream_resume_in_memory() {
    thread_stream_resumes_with_every_event_after_its_id(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thread_stream_resume_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    thread_stream_resumes_with_every_event_after_its_id(r).await;
}

/// Two instances write one thread's log: one executes the thread's runs (the split mode's
/// worker), the other takes a state update after each run (those sent while it runs are
/// refused) and serves the thread stream. A resume after any id the stream framed replays
/// exactly the events framed after it, as on
/// upstream's production server, whose shared log gives each event its id where it appends it
/// (a script per event: `XADD thread:{id}:cache *`, then `PUBLISH` with that id) and whose thread
/// streams follow that log (observed on 2026-11-28, split mode: reference server 0 of 11
/// resumes missed an event; rs-prod, each instance stamping its own ids and showing its own
/// events before the other's, 6 of 31 resumes missed 842 events).
async fn thread_stream_resumes_across_instances(api: Router, worker: Router) {
    let tid = json_call(&api, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    // a thread takes state updates once a run gave it its graph
    json_call(&worker, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let uri = format!("/threads/{tid}/stream?stream_modes=run_modes&stream_modes=lifecycle&stream_modes=state_update");
    let stream = send(&api, "GET", &uri, None).await;
    for _ in 0..3 {
        let body = json!({"assistant_id": "long", "input": {"count": 0}, "stream_resumable": true, "stream_mode": ["values", "updates", "debug"], "durability": "exit"});
        let run = json_call(&worker, "POST", &format!("/threads/{tid}/runs"), Some(body)).await;
        let updates = {
            let (api, tid) = (api.clone(), tid.clone());
            tokio::spawn(async move {
                for i in 0..10 {
                    // status unchecked: upstream answers 409 while the thread is busy
                    send(&api, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": i}}))).await;
                }
            })
        };
        json_call(&worker, "GET", &format!("/threads/{tid}/runs/{}/join", run["run_id"].as_str().unwrap()), None).await;
        updates.await.unwrap();
        json_call(&api, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": 100}}))).await;
    }
    // the thread's log, from its start
    let log = frames_within(resume(&api, &uri, "-").await.into_body(), usize::MAX, Duration::from_secs(2)).await;
    assert!(log.len() > 300 && log.iter().all(|f| f.id.is_some()), "{} events, all with an id", log.len());
    let live = frames_within(stream.into_body(), log.len(), Duration::from_secs(30)).await;
    let seen = |fs: &[Frame]| fs.iter().map(|f| (f.event.clone(), f.id.clone(), f.data.clone())).collect::<Vec<_>>();
    // where an id out of the log's order skips events
    let next_from_other_instance = |i: usize| live.get(i + 1).is_some_and(|next| (next.event == "state_update") != (live[i].event == "state_update"));
    let mut wrong = Vec::new();
    let mut resumes = 0;
    for (i, f) in live.iter().enumerate().filter(|(i, _)| next_from_other_instance(*i)) {
        resumes += 1;
        let after = f.id.as_deref().unwrap();
        let expected = &live[i + 1..];
        let replayed = frames_within(resume(&api, &uri, after).await.into_body(), expected.len().max(1), Duration::from_millis(500)).await;
        if seen(&replayed) != seen(expected) {
            let missing = expected.iter().filter(|e| !replayed.iter().any(|r| r.id == e.id)).count();
            wrong.push(format!("after {after} ({}): {} expected, {} replayed, {missing} missing", f.event, expected.len(), replayed.len()));
        }
    }
    assert!(resumes > 2, "state updates between the run's events: {resumes} boundaries");
    assert!(wrong.is_empty(), "{} of {resumes} resumes do not replay what followed: {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
    assert!(seen(&live) == seen(&log), "the live stream shows the log, in its order");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn thread_stream_resume_across_instances_on_the_production_stack() {
    let (Some(api), Some(worker)) = (production_stack().await, production_stack().await) else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    thread_stream_resumes_across_instances(api, worker).await;
}

async fn ended(res: axum::response::Response) -> Vec<Frame> {
    assert_eq!(res.status(), StatusCode::OK);
    frames_to_end(res.into_body()).await
}

/// Unusual `Last-Event-ID` headers, as upstream's production server answers them
/// (observed on 2026-11-28, reference server split mode). A thread stream refuses one that
/// is not a Redis Streams id (`validate_stream_id`: 422), reads a negative number as `-`, and
/// ends with an `error` event for one out of a Redis id's range. A run's stream ends with an
/// `error` event for anything its core cannot read, whether the run is resumable or not; `(`
/// before an id resumes after it.
async fn unusual_last_event_ids(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["values"], "stream_resumable": true});
    let run = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(body)).await;
    let run_uri = format!("/threads/{tid}/runs/{}/stream", run["run_id"].as_str().unwrap());
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{}/join", run["run_id"].as_str().unwrap()), None).await;
    let plain = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let plain_uri = format!("/threads/{tid}/runs/{}/stream", plain["run_id"].as_str().unwrap());
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{}/join", plain["run_id"].as_str().unwrap()), None).await;
    let thread_uri = format!("/threads/{tid}/stream?stream_modes=run_modes");
    let events = ended(resume(&r, &run_uri, "-").await).await;
    assert!(events.len() > 2 && events.iter().all(|f| f.id.is_some()), "{events:?}");
    let first = events[0].id.clone().unwrap();
    let ms = first.split('-').next().unwrap().to_string();

    for bad in ["garbage", "1-2-3", "-0", "123-", &format!("({first}")] {
        let res = resume(&r, &thread_uri, bad).await;
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY, "thread stream, Last-Event-ID {bad}");
        let detail = serde_json::from_slice::<serde_json::Value>(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(detail, json!({"detail": "Invalid last-event-id: must be a valid Redis stream ID"}));
    }
    let stream_error = vec![("error".to_string(), json!({"error": "HTTPException", "message": "500: stream error"}), None)];
    let seen = |fs: Vec<Frame>| fs.into_iter().map(|f| (f.event, f.data, f.id)).collect::<Vec<_>>();
    let too_long = format!("{}{first}", "0".repeat(130));
    for out_of_range in ["99999999999999999999", "18446744073709551616", &format!("{ms}-99999999999999999999"), &too_long] {
        assert_eq!(seen(ended(resume(&r, &thread_uri, out_of_range).await).await), stream_error, "thread stream, Last-Event-ID {out_of_range}");
    }
    let all = frames_within(resume(&r, &thread_uri, "-99999999999999999999").await.into_body(), usize::MAX, Duration::from_millis(500)).await;
    assert_eq!(all.len(), events.len() + 1, "a negative number replays the thread from its start (the run's events and its end)");

    let replay_failed = vec![("error".to_string(), json!({"error": "HTTPException", "message": "500: failed to replay cached events"}), None)];
    for bad in ["garbage", "1-2-3", "123-", "(-", "99999999999999999999", "-99999999999999999999", &format!("{ms}-99999999999999999999"), &too_long] {
        assert_eq!(seen(ended(resume(&r, &run_uri, bad).await).await), replay_failed, "run stream, Last-Event-ID {bad}");
        assert_eq!(seen(ended(resume(&r, &plain_uri, bad).await).await), replay_failed, "non-resumable run's stream, Last-Event-ID {bad}");
    }
    // as Redis reads a stream id's parts (`string2ull`)
    let seq = first.split('-').nth(1).unwrap();
    for after_first in [format!("({first}"), format!("+{first}"), format!("{ms}-+{seq}"), format!("{ms}- {seq}"), format!("00{first}")] {
        assert_eq!(seen(ended(resume(&r, &run_uri, &after_first).await).await), seen(events[1..].to_vec()), "run stream, Last-Event-ID {after_first}");
    }
    assert_eq!(ended(resume(&r, &run_uri, "+").await).await.len(), 0, "+ is after every event");
    for all_of_it in ["-0", "0", "123", &ms, &format!("{ms}-*"), &format!("+{ms}"), &format!("{}1", "0".repeat(130))] {
        assert_eq!(ended(resume(&r, &run_uri, all_of_it).await).await.len(), events.len(), "run stream, Last-Event-ID {all_of_it}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unusual_last_event_ids_in_memory() {
    unusual_last_event_ids(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unusual_last_event_ids_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    unusual_last_event_ids(r).await;
}

async fn detail(res: axum::response::Response) -> (StatusCode, serde_json::Value) {
    let status = res.status();
    (status, serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap())
}

/// A state update on a thread with a pending or running run is refused, as upstream's production
/// server refuses it (observed on 2026-11-28, single and split mode: 409 for
/// every update while a run was running or delayed, the run's result kept).
async fn state_updates_wait_for_the_threads_runs(r: Router) {
    let busy = (StatusCode::CONFLICT, json!({"detail": "Thread is busy with a running job. Cannot update state."}));
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let state_uri = format!("/threads/{tid}/state");
    let update = || send(&r, "POST", &state_uri, Some(json!({"values": {"count": 100}})));

    let run = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "slow", "input": {"count": 0}}))).await;
    let run_uri = format!("/threads/{tid}/runs/{}", run["run_id"].as_str().unwrap());
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while json_call(&r, "GET", &run_uri, None).await["status"] != "running" {
        assert!(tokio::time::Instant::now() < deadline, "the run starts");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(detail(update().await).await, busy, "while the run runs");
    let out = json_call(&r, "GET", &format!("{run_uri}/join"), None).await;
    assert_eq!(out["count"], 1, "the run's result stands");
    assert_eq!(update().await.status(), StatusCode::OK, "after the run");

    let delayed = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}, "after_seconds": 30}))).await;
    assert_eq!(detail(update().await).await, busy, "while a run waits for its start");
    let cancel = send(&r, "POST", &format!("/threads/{tid}/runs/{}/cancel?wait=1", delayed["run_id"].as_str().unwrap()), None).await;
    assert!(cancel.status().is_success(), "{}", cancel.status());
    assert_eq!(update().await.status(), StatusCode::OK, "after the delayed run was cancelled");
    assert_eq!(json_call(&r, "GET", &format!("/threads/{tid}/state"), None).await["values"]["count"], 100);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn busy_thread_state_update_in_memory() {
    state_updates_wait_for_the_threads_runs(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn busy_thread_state_update_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    state_updates_wait_for_the_threads_runs(r).await;
}

/// `cancel?wait=1` returns once the run stopped, also on an instance that does not hold the run
/// (another API instance, the split mode's API), so a state update right after it goes through,
/// as observed on the reference production server (2026-11-28, split mode: the
/// update after `cancel?wait=1` of a delayed run answered 200).
async fn cancel_and_wait_from_another_instance(holder: Router, other: Router) {
    let tid = json_call(&other, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    json_call(&other, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    let delayed = json_call(&holder, "POST", &format!("/threads/{tid}/runs"), Some(json!({"assistant_id": "chain", "input": {"count": 0}, "after_seconds": 30}))).await;
    let run_uri = format!("/threads/{tid}/runs/{}", delayed["run_id"].as_str().unwrap());
    let cancel = send(&other, "POST", &format!("{run_uri}/cancel?wait=1"), None).await;
    assert_eq!(cancel.status(), StatusCode::OK, "cancel?wait=1 answers once the run stopped");
    assert_eq!(json_call(&other, "GET", &run_uri, None).await["status"], "interrupted");
    assert_eq!(send(&other, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": 100}}))).await.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_and_wait_from_another_instance_on_the_production_stack() {
    let (Some(holder), Some(other)) = (production_stack().await, production_stack().await) else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    cancel_and_wait_from_another_instance(holder, other).await;
}

/// Streams of a thread or run that does not exist, as upstream's production server answers them
/// (observed on 2026-11-28, single and split mode). A thread stream opens
/// (200) and waits for the thread's events; a run's stream ends with one `error` event, also for
/// a run of another thread, unless its `Last-Event-ID` cannot be read. An id that is not a UUID
/// is a 422, the thread id checked before the run id.
async fn streams_of_missing_threads_and_runs(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let run = json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    assert_eq!(run["count"], 2);
    let rid = json_call(&r, "GET", &format!("/threads/{tid}/runs"), None).await[0]["run_id"].as_str().unwrap().to_string();
    let other = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let (gone, gone_run) = ("00000000-0000-4000-8000-0000000000a1", "00000000-0000-4000-8000-0000000000a2");

    for uri in [format!("/threads/{gone}/stream"), format!("/threads/{gone}/stream?stream_modes=lifecycle")] {
        for last in [None, Some("-"), Some("0-0")] {
            let res = match last {
                Some(l) => resume(&r, &uri, l).await,
                None => send(&r, "GET", &uri, None).await,
            };
            assert_eq!(res.status(), StatusCode::OK, "{uri}, Last-Event-ID {last:?}");
            assert!(frames_within(res.into_body(), 1, Duration::from_millis(300)).await.is_empty(), "{uri}: open, no events");
        }
    }

    let not_found = |id: &str| {
        let message = format!("404: Run with ID '{id}' not found. Please verify the ID is correct and the run hasn't been deleted or expired.");
        vec![("error".to_string(), json!({"error": "HTTPException", "message": message}), None)]
    };
    let seen = |fs: Vec<Frame>| fs.into_iter().map(|f| (f.event, f.data, f.id)).collect::<Vec<_>>();
    let cases = [
        (format!("/threads/{tid}/runs/{gone_run}/stream"), gone_run),
        (format!("/threads/{gone}/runs/{gone_run}/stream"), gone_run),
        (format!("/threads/{other}/runs/{rid}/stream"), rid.as_str()),
        (format!("/threads/{gone}/runs/{rid}/stream?stream_mode=values"), rid.as_str()),
        (format!("/threads/{tid}/runs/{gone_run}/stream?cancel_on_disconnect=true"), gone_run),
    ];
    for (uri, id) in &cases {
        let res = send(&r, "GET", uri, None).await;
        assert_eq!(res.headers().get("content-location").and_then(|v| v.to_str().ok()), Some(uri.split("/stream").next().unwrap()), "{uri}");
        assert_eq!(seen(ended(res).await), not_found(id), "{uri}");
        for last in ["-", "0-0"] {
            assert_eq!(seen(ended(resume(&r, uri, last).await).await), not_found(id), "{uri}, Last-Event-ID {last}");
        }
        let replay_failed = vec![("error".to_string(), json!({"error": "HTTPException", "message": "500: failed to replay cached events"}), None)];
        assert_eq!(seen(ended(resume(&r, uri, "garbage").await).await), replay_failed, "{uri}, Last-Event-ID garbage");
    }

    let invalid = |what: &str| (StatusCode::UNPROCESSABLE_ENTITY, json!({"detail": format!("Invalid {what} ID: must be a UUID")}));
    for (uri, what) in [
        ("/threads/not-a-uuid/stream".to_string(), "thread"),
        (format!("/threads/{tid}/runs/not-a-uuid/stream"), "run"),
        (format!("/threads/not-a-uuid/runs/{gone_run}/stream"), "thread"),
        ("/threads/not-a-uuid/runs/not-a-uuid/stream".to_string(), "thread"),
    ] {
        assert_eq!(detail(send(&r, "GET", &uri, None).await).await, invalid(what), "{uri}");
        assert_eq!(detail(resume(&r, &uri, "garbage").await).await, invalid(what), "{uri}, Last-Event-ID garbage");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_streams_in_memory() {
    streams_of_missing_threads_and_runs(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_streams_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    streams_of_missing_threads_and_runs(r).await;
}

/// `stream_mode` on a run's stream, as upstream's production server reads it
/// (observed on 2026-11-28, single and split mode): each value is a mode,
/// or a JSON list of modes when it starts with `[`; values that are not a `StreamMode` are
/// dropped, and with none left every event passes.
async fn run_stream_modes_drop_unknown_values(r: Router) {
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["values", "updates"], "stream_resumable": true});
    let run = json_call(&r, "POST", &format!("/threads/{tid}/runs"), Some(body)).await;
    let rid = run["run_id"].as_str().unwrap();
    json_call(&r, "GET", &format!("/threads/{tid}/runs/{rid}/join"), None).await;
    let events = |query: &str| {
        let uri = format!("/threads/{tid}/runs/{rid}/stream{query}");
        let r = r.clone();
        async move { ended(resume(&r, &uri, "-").await).await.into_iter().map(|f| f.event).collect::<Vec<_>>() }
    };
    let all = events("").await;
    assert!(all[0] == "metadata" && all.contains(&"values".into()) && all.contains(&"updates".into()), "{all:?}");
    let enc = |v: &str| url::form_urlencoded::byte_serialize(v.as_bytes()).collect::<String>();
    for unknown in ["bogus", "values,updates", "values,bogus", "VALUES", " values", "values|x", "metadata", "run_modes", "state_update", "error", "control", "[\"bogus\"]", "[1]", "{}", "[values"] {
        assert_eq!(events(&format!("?stream_mode={}", enc(unknown))).await, all, "stream_mode={unknown}");
    }
    let values: Vec<String> = all.iter().filter(|e| *e == "values").cloned().collect();
    for only_values in ["?stream_mode=values&stream_mode=bogus", "?stream_mode=bogus&stream_mode=values", &format!("?stream_mode={}", enc("[\"values\",\"bogus\"]")), &format!("?stream_mode={}", enc("[\"values\",1]"))] {
        assert_eq!(events(only_values).await, values, "{only_values}");
    }
    for none in ["debug", "messages", "messages-tuple", "tasks", "checkpoints", "custom", "events", "tools", "lifecycle"] {
        assert!(events(&format!("?stream_mode={none}")).await.is_empty(), "stream_mode={none}: a mode the run did not stream");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_stream_modes_in_memory() {
    run_stream_modes_drop_unknown_values(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_stream_modes_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    run_stream_modes_drop_unknown_values(r).await;
}

/// Upstream's production server sends `Location` and `Content-Location` on every run stream,
/// also on the split mode's API, where the run's events come from the shared log
/// (observed on 2026-11-28).
async fn run_stream_locations_from_another_instance(holder: Router, other: Router) {
    let tid = json_call(&holder, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    for resumable in [true, false] {
        let body = json!({"assistant_id": "chain", "input": {"count": 0}, "stream_mode": ["values"], "stream_resumable": resumable});
        let rid = json_call(&holder, "POST", &format!("/threads/{tid}/runs"), Some(body)).await["run_id"].as_str().unwrap().to_string();
        json_call(&holder, "GET", &format!("/threads/{tid}/runs/{rid}/join"), None).await;
        let uri = format!("/threads/{tid}/runs/{rid}/stream?stream_mode=values");
        let res = if resumable { resume(&other, &uri, "-").await } else { send(&other, "GET", &uri, None).await };
        let header = |k: &str| res.headers().get(k).and_then(|v| v.to_str().ok()).map(String::from);
        assert_eq!(header("location").as_deref(), Some(uri.as_str()), "resumable {resumable}");
        assert_eq!(header("content-location"), Some(format!("/threads/{tid}/runs/{rid}")), "resumable {resumable}");
        let bare = send(&other, "GET", &format!("/threads/{tid}/runs/{rid}/stream?"), None).await;
        assert_eq!(bare.headers().get("location").and_then(|v| v.to_str().ok()), Some(format!("/threads/{tid}/runs/{rid}/stream").as_str()), "an empty query adds no `?`");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn run_stream_locations_on_the_production_stack() {
    let (Some(holder), Some(other)) = (production_stack().await, production_stack().await) else {
        return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped");
    };
    run_stream_locations_from_another_instance(holder, other).await;
}
