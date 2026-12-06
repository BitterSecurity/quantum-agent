//! NUL characters in what the server stores, and the metadata of a thread's supersteps, as
//! observed in reference responses.

mod common;
use axum::Router;
use common::*;
use serde_json::{Value, json};

fn nul_metadata() -> Value {
    json!({"u": "a\u{0}b", "nested": {"k": "c\u{0}d"}, "lit": "\\u0000", "k\u{0}ey": "v"})
}

async fn nul_run_checkpoint_metadata(r: &Router) -> Vec<Value> {
    let tid = json_call(r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    let out = json_call(r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}, "metadata": nul_metadata()}))).await;
    assert_eq!(out, json!({"count": 2}));
    let history = json_call(r, "POST", &format!("/threads/{tid}/history"), Some(json!({"limit": 10}))).await;
    history.as_array().unwrap().iter().map(|s| s["metadata"].clone()).collect()
}

// The reference Postgres runtime writes checkpoints with `json_dumpb`, which turns NUL into U+FFFD
// and the text `\u0000` into `\ufffd`; `jsonb` rejects NUL.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nul_in_a_checkpoint_reads_back_as_the_replacement_character_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    let tid = json_call(&r, "POST", "/threads", Some(json!({}))).await["thread_id"].as_str().unwrap().to_string();
    json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}}))).await;
    json_call(&r, "POST", &format!("/threads/{tid}/state"), Some(json!({"values": {"count": "x\u{0}y\\u0000"}, "as_node": "n1"}))).await;
    let state = json_call(&r, "GET", &format!("/threads/{tid}/state"), None).await;
    assert_eq!(state["values"]["count"], "x\u{fffd}y\\ufffd");
}

// The reference Postgres runtime writes its records with `json_dumpb`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nul_in_run_thread_and_assistant_metadata_reads_back_as_the_replacement_character_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    let tid = json_call(&r, "POST", "/threads", Some(json!({"metadata": {"t": "x\u{0}y"}}))).await["thread_id"].as_str().unwrap().to_string();
    assert_eq!(json_call(&r, "GET", &format!("/threads/{tid}"), None).await["metadata"]["t"], "x\u{fffd}y");
    let out = json_call(&r, "POST", &format!("/threads/{tid}/runs/wait"), Some(json!({"assistant_id": "chain", "input": {"count": 0}, "metadata": nul_metadata()}))).await;
    assert_eq!(out, json!({"count": 2}));
    let run = &json_call(&r, "GET", &format!("/threads/{tid}/runs"), None).await[0];
    assert_eq!(run["status"], "success");
    let m = &run["metadata"];
    assert_eq!((&m["u"], &m["nested"], &m["lit"], &m["k\u{fffd}ey"]), (&json!("a\u{fffd}b"), &json!({"k": "c\u{fffd}d"}), &json!("\\ufffd"), &json!("v")), "{m}");
    let aid = json_call(&r, "POST", "/assistants", Some(json!({"graph_id": "chain", "metadata": {"a": "x\u{0}y"}}))).await["assistant_id"].as_str().unwrap().to_string();
    assert_eq!(json_call(&r, "GET", &format!("/assistants/{aid}"), None).await["metadata"]["a"], "x\u{fffd}y");
}

// The reference in-memory saver removes NUL from the checkpoint
// metadata's top-level string values.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nul_is_removed_from_checkpoint_metadata_strings_in_memory() {
    let checkpoints = nul_run_checkpoint_metadata(&in_memory().await).await;
    assert!(!checkpoints.is_empty());
    for m in &checkpoints {
        assert_eq!(m["u"], "ab", "{m}");
    }
}

async fn body_text(res: axum::response::Response) -> String {
    use http_body_util::BodyExt;
    String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap()
}

// Reference responses and SSE events encode `\u0000` as `\ufffd`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nul_is_written_as_the_replacement_character_in_memory() {
    let r = in_memory().await;
    let tid = json_call(&r, "POST", "/threads", Some(json!({"metadata": {"t": "x\u{0}y"}}))).await["thread_id"].as_str().unwrap().to_string();
    let thread = body_text(send(&r, "GET", &format!("/threads/{tid}"), None).await).await;
    assert!(thread.contains(r#""t":"x\ufffdy""#), "{thread}");
    let body = json!({"assistant_id": "chain", "input": {"count": 0}, "metadata": nul_metadata(), "stream_mode": ["debug"]});
    let sse = body_text(send(&r, "POST", &format!("/threads/{tid}/runs/stream"), Some(body)).await).await;
    assert!(!sse.contains(r"\u0000"), "{sse}");
    assert!(sse.contains(r#""u":"a\ufffdb""#) && sse.contains(r#""lit":"\\ufffd""#), "{sse}");
}

// The first superstep runs with the request's config, the later ones with the config the
// previous `put` returned (upstream's `bulk_update_state`): its thread and checkpoint ids.
async fn superstep_metadata(r: Router) {
    let update = |as_node: &str, count: i64| json!({"updates": [{"values": {"count": count}, "as_node": as_node}]});
    let body = json!({"metadata": {"t": "m"}, "graph_id": "chain", "supersteps": [update("n0", 1), update("n1", 2), update("n0", 3)]});
    let tid = json_call(&r, "POST", "/threads", Some(body)).await["thread_id"].as_str().unwrap().to_string();
    let history = json_call(&r, "POST", &format!("/threads/{tid}/history"), Some(json!({"limit": 10}))).await;
    let mut steps: Vec<(Value, Value)> = history.as_array().unwrap().iter().map(|s| (s["metadata"].clone(), s["checkpoint"]["checkpoint_id"].clone())).collect();
    steps.reverse();
    let keys = |m: &Value| m.as_object().unwrap().keys().cloned().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(steps.len(), 3);
    assert_eq!((&steps[0].0["graph_id"], &steps[0].0["thread_id"]), (&json!("chain"), &json!(tid)));
    for i in 1..3 {
        let m = &steps[i].0;
        assert_eq!(keys(m), ["checkpoint_id", "parents", "source", "step", "thread_id"].map(String::from).into(), "{m}");
        assert_eq!((&m["thread_id"], &m["checkpoint_id"]), (&json!(tid), &steps[i - 1].1));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn superstep_metadata_in_memory() {
    superstep_metadata(in_memory().await).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn superstep_metadata_on_the_production_stack() {
    let Some(r) = production_stack().await else { return eprintln!("LG_PG_URI / LG_REDIS_URI not set: skipped") };
    superstep_metadata(r).await;
}
