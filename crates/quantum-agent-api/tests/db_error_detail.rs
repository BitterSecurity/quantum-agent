//! A database operation that fails answers what upstream's Postgres runtime (langgraph-api 0.18.3)
//! answers for it: its core's error for the operation as the 500's `detail`, and Starlette's
//! plain-text 500 for a checkpointer or store failure (no handler takes those). The expected
//! answers are from the reference production server, with ids
//! replaced by their role.

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use quantum_agent::channels::Channel;
use quantum_agent::prelude::{CVal, CompileOpts, END, NodeCtx, NodeInput, START, StateGraph, node_fn};
use quantum_agent_api::{GraphRegistry, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

fn graphs() -> GraphRegistry {
    let mut g = StateGraph::new([("inp", Channel::LastValue), ("seen", Channel::LastValue)]);
    g.add_node("node", node_fn(|s: NodeInput, _: NodeCtx| std::future::ready(Ok(vec![("seen".to_string(), CVal::json(s.get("inp").map(|v| v.value()).unwrap_or(Value::Null)))]))))
        .unwrap();
    g.add_edge(START, "node").unwrap();
    g.add_edge("node", END).unwrap();
    let mut r = GraphRegistry::new();
    r.register("plain", std::sync::Arc::new(g.compile(CompileOpts::default()).unwrap()));
    r
}

async fn connect(uri: &str) -> tokio_postgres::Client {
    let (c, conn) = tokio_postgres::connect(uri, tokio_postgres::NoTls).await.unwrap();
    tokio::spawn(conn);
    c
}

struct Stack {
    r: Router,
    db: tokio_postgres::Client,
}

impl Stack {
    async fn new() -> Option<Stack> {
        let Ok(admin_uri) = std::env::var("LG_PG_URI") else {
            eprintln!("LG_PG_URI not set: skipped");
            return None;
        };
        let name = format!("lgs_errd_{}", uuid::Uuid::new_v4().simple());
        connect(&admin_uri).await.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
        let mut u = url::Url::parse(&admin_uri).unwrap();
        u.set_path(&name);
        unsafe { std::env::set_var("QUANTUM_AGENT_ALLOW_PG_CHANNEL", "true") };
        let r = quantum_agent_api::app(ServerConfig::postgres(graphs(), u.as_str(), 8).await.unwrap()).await;
        let db = connect(u.as_str()).await;
        db.batch_execute("CREATE FUNCTION errd_fail() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'errd injected on % of %', TG_OP, TG_TABLE_NAME; END $$")
            .await
            .unwrap();
        Some(Stack { r, db })
    }

    async fn call(&self, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, String) {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
            .unwrap();
        let res = self.r.clone().oneshot(req).await.unwrap();
        let s = res.status();
        (s, String::from_utf8_lossy(&res.into_body().collect().await.unwrap().to_bytes()).into_owned())
    }

    async fn ok(&self, method: &str, uri: &str, body: Value) -> Value {
        let (s, b) = self.call(method, uri, Some(body)).await;
        assert!(s.is_success(), "{method} {uri}: {s} {b}");
        serde_json::from_str(&b).unwrap()
    }

    async fn break_table(&self, f: Fail) {
        match f {
            Fail::Writes(t) => self.db.batch_execute(&format!("CREATE TRIGGER errd_fail BEFORE INSERT OR UPDATE OR DELETE ON {t} FOR EACH ROW EXECUTE FUNCTION errd_fail()")).await,
            Fail::Statements(t) => self.db.batch_execute(&format!("ALTER TABLE {t} RENAME TO {t}__errd")).await,
        }
        .unwrap();
    }

    async fn mend_table(&self, f: Fail) {
        match f {
            Fail::Writes(t) => self.db.batch_execute(&format!("DROP TRIGGER errd_fail ON {t}")).await,
            Fail::Statements(t) => self.db.batch_execute(&format!("ALTER TABLE {t}__errd RENAME TO {t}")).await,
        }
        .unwrap();
    }
}

/// A table failing (the probe's `w:` and `r:` cases).
#[derive(Clone, Copy, Debug)]
enum Fail {
    /// Every row written to it: a trigger raising.
    Writes(&'static str),
    /// Every statement on it: the table renamed away.
    Statements(&'static str),
}
use Fail::{Statements as R, Writes as W};

/// The call (fixture roles in the path and body), the table failing, upstream's status and body.
type Case = (&'static str, &'static str, Value, Fail, u16, &'static str);

/// The records a case acts on, each id with its role.
struct Fx {
    ids: Vec<(String, &'static str)>,
}

impl Fx {
    async fn new(s: &Stack) -> Fx {
        let mut ids = Vec::new();
        let t = s.ok("POST", "/threads", json!({})).await["thread_id"].as_str().unwrap().to_string();
        s.ok("POST", &format!("/threads/{t}/runs/wait"), json!({"assistant_id": "plain", "input": {"inp": "one"}})).await;
        let runs = s.ok("GET", &format!("/threads/{t}/runs"), Value::Null).await;
        ids.push((runs[0]["run_id"].as_str().unwrap().to_string(), "<run>"));
        ids.push((t, "<thread>"));
        let a = s.ok("POST", "/assistants", json!({"graph_id": "plain"})).await;
        ids.push((a["assistant_id"].as_str().unwrap().to_string(), "<assistant>"));
        let c = s.ok("POST", "/runs/crons", json!({"assistant_id": "plain", "schedule": "0 0 1 1 *", "input": {}})).await;
        ids.push((c["cron_id"].as_str().unwrap().to_string(), "<cron>"));
        let idle = s.ok("POST", "/threads", json!({})).await["thread_id"].as_str().unwrap().to_string();
        let pending = s.ok("POST", &format!("/threads/{idle}/runs"), json!({"assistant_id": "plain", "input": {"inp": "p"}, "after_seconds": 3600})).await;
        ids.push((pending["run_id"].as_str().unwrap().to_string(), "<pending_run>"));
        ids.push((idle, "<idle_thread>"));
        Fx { ids }
    }

    fn id(&self, role: &str) -> &str {
        &self.ids.iter().find(|(_, r)| *r == role).unwrap().0
    }

    /// `body` with the fixture ids as their roles and any other id as `<id>`.
    fn roles(&self, body: &str) -> String {
        let mut b = body.to_string();
        for (id, role) in &self.ids {
            b = b.replace(id.as_str(), role);
        }
        let mut out = String::new();
        let mut rest = b.as_str();
        while let Some(i) = rest.char_indices().map(|(i, _)| i).find(|&i| rest.get(i..i + 36).is_some_and(|s| uuid::Uuid::try_parse(s).is_ok())) {
            out.push_str(&rest[..i]);
            out.push_str("<id>");
            rest = &rest[i + 36..];
        }
        out + rest
    }
}

const UNCOMPARED_SUCCESS: &str = "<ok>";

fn stream_errors(body: &str) -> String {
    if !body.starts_with("event: ") {
        return body.to_string();
    }
    body.find("event: error").map_or_else(|| "<ok stream>".to_string(), |i| body[i..].to_string())
}

async fn check(s: &Stack, cases: &[Case]) {
    let mut wrong = Vec::new();
    for (method, path, body, fail, status, expected) in cases {
        let f = Fx::new(s).await;
        let fill = |x: &str| ["<idle_thread>", "<pending_run>", "<thread>", "<run>", "<assistant>", "<cron>"].iter().fold(x.to_string(), |x, r| x.replace(r, f.id(r)));
        let body = (!body.is_null()).then(|| serde_json::from_str(&fill(&body.to_string())).unwrap());
        s.break_table(*fail).await;
        let (got, b) = s.call(method, &fill(path), body).await;
        s.mend_table(*fail).await;
        let body_roles = f.roles(&b);
        let expected_roles = if *expected == UNCOMPARED_SUCCESS && got.is_success() { expected.to_string() } else { stream_errors(&body_roles) };
        let got = (got.as_u16(), expected_roles);

        if got != (*status, expected.to_string()) {
            wrong.push(format!("{method} {path} | {fail:?}: {got:?}, upstream ({status}, {expected:?})"));
        }
    }
    assert!(wrong.is_empty(), "answers unlike upstream's:\n{}", wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_thread_operation_answers_upstreams_error_for_it() {
    let Some(s) = Stack::new().await else { return };
    let n = Value::Null;
    check(
        &s,
        &[
            (
                "POST",
                "/threads",
                json!({"metadata": {"k": 1}}),
                W("lgs_thread"),
                500,
                r#"{"detail":"failed to insert thread <id>"}"#,
            ),
            (
                "GET",
                "/threads/<thread>",
                n.clone(),
                R("lgs_thread"),
                500,
                r#"{"detail":"failed to get thread <thread> from database"}"#,
            ),
            (
                "PATCH",
                "/threads/<thread>",
                json!({"metadata": {"x": 1}}),
                W("lgs_thread"),
                500,
                r#"{"detail":"failed to patch thread <thread>"}"#,
            ),
            (
                "PATCH",
                "/threads/<thread>",
                json!({"metadata": {"x": 1}}),
                R("lgs_thread"),
                500,
                r#"{"detail":"failed to patch thread <thread>"}"#,
            ),
            (
                "DELETE",
                "/threads/<thread>",
                n.clone(),
                W("lgs_thread"),
                500,
                r#"{"detail":"failed to delete thread <thread>"}"#,
            ),
            (
                "DELETE",
                "/threads/<thread>",
                n.clone(),
                R("lgs_thread"),
                500,
                r#"{"detail":"failed to delete thread <thread>"}"#,
            ),
            (
                "DELETE",
                "/threads/<thread>",
                n.clone(),
                W("lgs_run"),
                500,
                r#"{"detail":"failed to delete runs for thread <thread>"}"#,
            ),
            (
                "DELETE",
                "/threads/<thread>",
                n.clone(),
                R("lgs_run"),
                500,
                r#"{"detail":"failed to delete runs for thread <thread>"}"#,
            ),
            (
                "DELETE",
                "/threads/<thread>",
                n.clone(),
                W("checkpoint_writes"),
                500,
                r#"{"detail":"failed to delete checkpoints for thread <thread>"}"#,
            ),
            (
                "DELETE",
                "/threads/<thread>",
                n.clone(),
                R("checkpoints"),
                500,
                r#"{"detail":"failed to delete checkpoints for thread <thread>"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/copy",
                n.clone(),
                W("lgs_thread"),
                500,
                r#"{"detail":"failed to copy thread <thread>"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/copy",
                n.clone(),
                R("lgs_thread"),
                500,
                r#"{"detail":"failed to copy thread <thread>"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/copy",
                n.clone(),
                W("checkpoint_blobs"),
                500,
                r#"{"detail":"failed to copy checkpoint data for thread <thread>"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/copy",
                n.clone(),
                R("checkpoints"),
                500,
                r#"{"detail":"failed to copy checkpoint data for thread <thread>"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/copy",
                n.clone(),
                R("lgs_run"),
                500,
                r#"{"detail":"failed to set status of copied thread <thread>"}"#,
            ),
            (
                "POST",
                "/threads/search",
                json!({}),
                R("lgs_thread"),
                500,
                r#"{"detail":"failed to search threads"}"#,
            ),
            (
                "POST",
                "/threads/count",
                json!({}),
                R("lgs_thread"),
                500,
                r#"{"detail":"failed to count threads"}"#,
            ),
            (
                "POST",
                "/threads/prune",
                json!({"thread_ids": ["<thread>"], "strategy": "delete"}),
                R("lgs_thread"),
                200,
                r#"{"pruned_count":0}"#,
            ),
            (
                "POST",
                "/threads/prune",
                json!({"thread_ids": ["<thread>"], "strategy": "keep_latest"}),
                R("lgs_thread"),
                200,
                r#"{"pruned_count":1}"#,
            ),
            (
                "GET",
                "/threads/<thread>/state",
                n.clone(),
                R("lgs_thread"),
                500,
                r#"{"detail":"failed to get thread <thread> from database"}"#,
            ),
            (
                "GET",
                "/threads/<thread>/state",
                n.clone(),
                R("lgs_run"),
                500,
                r#"{"detail":"failed to get graph_id"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/history",
                json!({"limit": 10}),
                R("lgs_run"),
                500,
                r#"{"detail":"failed to get graph_id"}"#,
            ),
            (
                "GET",
                "/threads/<thread>/history",
                n.clone(),
                R("lgs_run"),
                500,
                r#"{"detail":"failed to get graph_id"}"#,
            ),
            (
                "GET",
                "/threads/<thread>/state",
                n.clone(),
                R("checkpoints"),
                500,
                "Internal Server Error",
            ),
            (
                "POST",
                "/threads/<thread>/history",
                json!({"limit": 10}),
                R("checkpoint_blobs"),
                500,
                "Internal Server Error",
            ),
            (
                "POST",
                "/threads/<thread>/state",
                json!({"values": {"inp": "upd"}, "as_node": "node"}),
                W("lgs_thread"),
                500,
                r#"{"detail":"failed to update thread <thread> status"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/state",
                json!({"values": {"inp": "upd"}, "as_node": "node"}),
                R("lgs_run"),
                500,
                r#"{"detail":"failed to count runs"}"#,
            ),
            (
                "POST",
                "/threads/<thread>/state",
                json!({"values": {"inp": "upd"}, "as_node": "node"}),
                W("checkpoints"),
                500,
                "Internal Server Error",
            ),
        ],
    )
    .await;
}

/// Upstream's join stream when it cannot read the run's record.
const STATUS_CHECK_FAILED: &str = "event: error\r\ndata: {\"error\":\"HTTPException\",\"message\":\"500: status check failed\"}\r\n\r\n";
/// A run's checkpointer failing on upstream's Postgres runtime.
const CHECKPOINTER_FAILED: &str = "event: error\r\ndata: {\"error\":\"AioRpcError\",\"message\":\"An internal error occurred\"}\r\n\r\n";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_run_operation_answers_upstreams_error_for_it() {
    let Some(s) = Stack::new().await else { return };
    let n = Value::Null;
    let run = json!({"assistant_id": "plain", "input": {"inp": "x"}});
    check(
        &s,
        &[
            ("POST", "/threads/<thread>/runs/wait", run.clone(), W("lgs_thread"), 500, r#"{"detail":"failed to patch thread <thread>"}"#),
            ("POST", "/threads/<thread>/runs", run.clone(), W("lgs_run"), 500, r#"{"detail":"cannot create run: failed to execute run creation"}"#),
            ("POST", "/threads/<thread>/runs/stream", run.clone(), R("lgs_run"), 500, r#"{"detail":"cannot create run: failed to execute run creation"}"#),
            ("POST", "/threads/<thread>/runs", run.clone(), R("lgs_assistant"), 500, r#"{"detail":"failed to get assistant <id> from database"}"#),
            ("POST", "/threads/<idle_thread>/runs", json!({"assistant_id": "plain", "input": {}, "multitask_strategy": "reject"}), R("lgs_run"), 500, r#"{"detail":"failed to get in-flight runs for thread <idle_thread>"}"#),
            ("POST", "/runs/wait", run.clone(), W("lgs_thread"), 500, r#"{"detail":"failed to insert thread <id>"}"#),
            ("POST", "/runs", run.clone(), R("lgs_assistant"), 500, r#"{"detail":"failed to get assistant <id> from database"}"#),
            ("POST", "/runs", run.clone(), W("lgs_run"), 500, r#"{"detail":"cannot create run: failed to execute run creation"}"#),
            ("GET", "/threads/<thread>/runs", n.clone(), R("lgs_run"), 500, r#"{"detail":"failed to search runs"}"#),
            ("GET", "/threads/<thread>/runs/<run>", n.clone(), R("lgs_run"), 500, r#"{"detail":"failed to get run <run> from database"}"#),
            ("GET", "/threads/<thread>/runs/<run>/join", n.clone(), R("lgs_run"), 500, r#"{"detail":"failed to get run <run> from database"}"#),
            ("GET", "/threads/<thread>/runs/<run>/join", n.clone(), R("lgs_thread"), 500, r#"{"detail":"failed to get run <run> from database"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), W("lgs_run"), 500, r#"{"detail":"failed to delete run <run> from database"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), R("lgs_run"), 500, r#"{"detail":"failed to get run <run> from database"}"#),
            ("POST", "/threads/<thread>/runs/<run>/cancel", n.clone(), R("lgs_run"), 500, r#"{"detail":"failed to get run and thread IDs when canceling runs"}"#),
            ("GET", "/threads/<thread>/runs", n.clone(), R("lgs_thread"), 500, r#"{"detail":"failed to search runs"}"#),
            ("GET", "/threads/<thread>/runs/<run>", n.clone(), R("lgs_thread"), 500, r#"{"detail":"failed to get run <run> from database"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), R("lgs_thread"), 500, r#"{"detail":"failed to get run <run> from database"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), W("checkpoints"), 500, r#"{"detail":"failed to delete checkpoint data for run <run>"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), W("checkpoint_writes"), 500, r#"{"detail":"failed to delete checkpoint data for run <run>"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), R("checkpoints"), 500, r#"{"detail":"failed to delete checkpoint data for run <run>"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), R("checkpoint_writes"), 500, r#"{"detail":"failed to delete checkpoint data for run <run>"}"#),
            ("DELETE", "/threads/<thread>/runs/<run>", n.clone(), W("checkpoint_blobs"), 204, ""),
            ("GET", "/threads/<thread>/runs/<run>/stream", n.clone(), R("lgs_run"), 200, STATUS_CHECK_FAILED),
            ("GET", "/threads/<thread>/runs/<run>/stream", n.clone(), R("lgs_thread"), 200, STATUS_CHECK_FAILED),
            ("POST", "/threads/<thread>/runs/stream", json!({"assistant_id": "plain", "input": {"inp": "x"}, "stream_mode": "values"}), W("checkpoints"), 200, CHECKPOINTER_FAILED),
            ("POST", "/threads/<thread>/runs/stream", json!({"assistant_id": "plain", "input": {"inp": "x"}, "stream_mode": "values"}), R("checkpoint_blobs"), 200, CHECKPOINTER_FAILED),
            ("POST", "/runs/cancel", json!({"thread_id": "<thread>", "run_ids": ["<run>"]}), R("lgs_run"), 500, r#"{"detail":"failed to get run and thread IDs when canceling runs"}"#),
        ],
    )
    .await;
}

/// A cancel writes its runs (and their threads) in the request, so a write that fails answers
/// 500 (upstream's probe rows B2); `/runs/cancel` without `run_ids` is invalid before any
/// read (upstream's schema: `thread only`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_cancel_write_answers_upstreams_error_for_it() {
    let Some(s) = Stack::new().await else { return };
    let n = Value::Null;
    let one = "/threads/<idle_thread>/runs/<pending_run>/cancel";
    let bulk = json!({"thread_id": "<idle_thread>", "run_ids": ["<pending_run>"]});
    let failed = r#"{"detail":"failed to cancel runs (action: interrupt)"}"#;
    let failed_rollback = r#"{"detail":"failed to cancel runs (action: rollback)"}"#;
    let lookup = r#"{"detail":"failed to get run and thread IDs when canceling runs"}"#;
    check(
        &s,
        &[
            ("POST", one, n.clone(), W("lgs_run"), 500, failed),
            ("POST", one, n.clone(), W("lgs_thread"), 500, failed),
            ("POST", one, n.clone(), R("lgs_thread"), 500, lookup),
            ("POST", "/threads/<idle_thread>/runs/<pending_run>/cancel?action=rollback", n.clone(), W("lgs_run"), 500, failed_rollback),
            ("POST", "/threads/<idle_thread>/runs/<pending_run>/cancel?action=rollback", n.clone(), W("lgs_thread"), 500, failed_rollback),
            ("POST", "/runs/cancel", bulk.clone(), W("lgs_run"), 500, failed),
            ("POST", "/runs/cancel", bulk.clone(), W("lgs_thread"), 500, failed),
            ("POST", "/runs/cancel", bulk.clone(), R("lgs_thread"), 500, lookup),
            ("POST", "/runs/cancel?action=rollback", bulk.clone(), W("lgs_run"), 500, failed_rollback),
            ("POST", "/runs/cancel", json!({"status": "pending"}), W("lgs_run"), 500, failed),
            ("POST", "/runs/cancel", json!({"status": "all"}), W("lgs_thread"), 500, failed),
            ("POST", "/runs/cancel", json!({"status": "pending"}), R("lgs_thread"), 500, lookup),
            ("POST", "/runs/cancel", json!({"thread_id": "<idle_thread>"}), W("lgs_run"), 422, r#"{"detail":"{\"thread_id\":\"<idle_thread>\"} is not valid under any of the schemas listed in the 'oneOf' keyword\n\nFailed validating \"oneOf\" in schema\n\nOn instance:\n    {\"thread_id\":\"<idle_thread>\"}"}"#),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_assistant_cron_or_store_operation_answers_upstreams_error_for_it() {
    let Some(s) = Stack::new().await else { return };
    let n = Value::Null;
    let cron = json!({"assistant_id": "plain", "schedule": "0 0 1 1 *", "input": {}});
    check(
        &s,
        &[
            ("POST", "/assistants", json!({"graph_id": "plain"}), W("lgs_assistant"), 500, r#"{"detail":"failed to insert assistant into database: <id>"}"#),
            ("POST", "/assistants", json!({"graph_id": "plain"}), W("lgs_assistant_version"), 500, r#"{"detail":"failed to insert assistant version into database: <id>"}"#),
            ("POST", "/assistants", json!({"graph_id": "plain"}), R("lgs_assistant"), 500, r#"{"detail":"failed to get assistant <id> from database"}"#),
            ("GET", "/assistants/<assistant>", n.clone(), R("lgs_assistant"), 500, r#"{"detail":"failed to get assistant <assistant> from database"}"#),
            ("GET", "/a2a/<assistant>/.well-known/agent-card.json", n.clone(), R("lgs_assistant"), 400, r#"{"error":{"code":-32602,"message":"Failed to get assistant '<assistant>': failed to get assistant <assistant> from database"}}"#),
            ("PATCH", "/assistants/<assistant>", json!({"metadata": {"x": 1}}), W("lgs_assistant"), 500, r#"{"detail":"failed to update assistant <assistant>"}"#),
            ("PATCH", "/assistants/<assistant>", json!({"metadata": {"x": 1}}), W("lgs_assistant_version"), 500, r#"{"detail":"failed to insert assistant <assistant> version"}"#),
            ("PATCH", "/assistants/<assistant>", json!({"metadata": {"x": 1}}), R("lgs_assistant"), 500, r#"{"detail":"failed to get assistant <assistant>"}"#),
            ("DELETE", "/assistants/<assistant>", n.clone(), W("lgs_assistant"), 500, r#"{"detail":"failed to delete assistant <assistant>"}"#),
            ("DELETE", "/assistants/<assistant>", n.clone(), R("lgs_assistant"), 500, r#"{"detail":"failed to delete assistant <assistant>"}"#),
            ("DELETE", "/assistants/<assistant>", n.clone(), R("lgs_run"), 500, r#"{"detail":"failed to cancel in-flight runs for assistant"}"#),
            ("DELETE", "/assistants/<assistant>?delete_threads=true", n.clone(), R("lgs_thread"), 500, r#"{"detail":"failed to cancel in-flight runs for assistant"}"#),
            ("POST", "/assistants/search", json!({}), R("lgs_assistant"), 500, r#"{"detail":"failed to search assistants"}"#),
            ("POST", "/assistants/count", json!({}), R("lgs_assistant"), 500, r#"{"detail":"failed to count assistants"}"#),
            ("POST", "/assistants/<assistant>/versions", json!({}), R("lgs_assistant_version"), 500, r#"{"detail":"failed to get assistant <assistant> versions"}"#),
            ("POST", "/assistants/<assistant>/latest", json!({"version": 1}), W("lgs_assistant"), 500, r#"{"detail":"failed to update assistant <assistant> when setting latest version"}"#),
            ("POST", "/assistants/<assistant>/latest", json!({"version": 1}), R("lgs_assistant"), 500, r#"{"detail":"failed to get current version for assistant <assistant>"}"#),
            ("POST", "/runs/crons", cron.clone(), W("lgs_cron"), 500, r#"{"detail":"failed to insert cron into database: <id>"}"#),
            ("POST", "/runs/crons/search", json!({"limit": 1}), R("lgs_cron"), 500, r#"{"detail":"failed to search crons from database"}"#),
            ("POST", "/runs/crons/count", json!({}), R("lgs_cron"), 500, r#"{"detail":"failed to count crons from database"}"#),
            ("PATCH", "/runs/crons/<cron>", json!({"schedule": "0 0 2 1 *"}), W("lgs_cron"), 500, r#"{"detail":"failed to patch cron in database: <cron>"}"#),
            ("DELETE", "/runs/crons/<cron>", n.clone(), W("lgs_cron"), 500, r#"{"detail":"failed to delete cron from database: <cron>"}"#),
            ("DELETE", "/runs/crons/<cron>", n.clone(), R("lgs_cron"), 500, r#"{"detail":"failed to delete cron from database: <cron>"}"#),
            ("GET", "/runs/crons/<cron>", n.clone(), R("lgs_cron"), 500, r#"{"detail":"failed to get cron <cron> from database"}"#),
            ("PUT", "/store/items", json!({"namespace": ["errd"], "key": "k", "value": {"v": 1}}), W("store"), 500, "Internal Server Error"),
            ("POST", "/store/items/search", json!({"namespace_prefix": ["errd"]}), R("store"), 500, "Internal Server Error"),
        ],
    )
    .await;
}

/// Only the operations on versions (create, update, list, set latest) touch an assistant's
/// versions: reading or deleting an assistant, and creating runs and crons of it, work with its
/// versions table failing, as upstream's do.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_version_operations_touch_assistant_versions() {
    let Some(s) = Stack::new().await else { return };
    let n = Value::Null;
    let v = "lgs_assistant_version";
    let run = json!({"assistant_id": "plain", "input": {"inp": "x"}});
    let cron = json!({"assistant_id": "plain", "schedule": "0 0 1 1 *", "input": {}});
    let busy = r#"{"detail":"Thread is already running a task. Wait for it to finish or choose a different multitask strategy."}"#;
    check(
        &s,
        &[
            ("POST", "/threads/<thread>/runs", run.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("POST", "/threads/<thread>/runs/wait", run.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("POST", "/threads/<thread>/runs/stream", run.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("POST", "/runs", run.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("POST", "/runs/wait", run.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("POST", "/threads/<idle_thread>/runs", json!({"assistant_id": "plain", "input": {"inp": "x"}, "multitask_strategy": "reject"}), R(v), 409, busy),
            ("POST", "/runs/crons", cron.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("POST", "/threads/<thread>/runs/crons", cron.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("GET", "/assistants/<assistant>", n.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("GET", "/assistants/<assistant>/schemas", n.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("GET", "/assistants/<assistant>/graph", n.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("GET", "/a2a/<assistant>/.well-known/agent-card.json", n.clone(), R(v), 200, UNCOMPARED_SUCCESS),
            ("DELETE", "/assistants/<assistant>", n.clone(), R(v), 204, ""),
            ("DELETE", "/assistants/<assistant>?delete_threads=true", n.clone(), R(v), 204, ""),
            ("DELETE", "/assistants/<assistant>", n.clone(), W(v), 500, r#"{"detail":"failed to delete assistant <assistant>"}"#),
            ("POST", "/assistants/<assistant>/latest", json!({"version": 1}), W(v), 200, UNCOMPARED_SUCCESS),
            ("POST", "/assistants/<assistant>/latest", json!({"version": 1}), R(v), 500, r#"{"detail":"failed to get current version for assistant <assistant>"}"#),
            ("POST", "/assistants", json!({"graph_id": "plain"}), R(v), 500, r#"{"detail":"failed to insert assistant version into database: <id>"}"#),
            ("PATCH", "/assistants/<assistant>", json!({"metadata": {"x": 1}}), R(v), 500, r#"{"detail":"failed to get max version for assistant <assistant>"}"#),
            ("POST", "/assistants/<assistant>/versions", json!({}), R("lgs_assistant"), 500, r#"{"detail":"failed to get assistant <assistant> versions"}"#),
        ],
    )
    .await;
}

/// The thread table failing answers upstream's error for the read that hits it. Upstream reads a
/// new thread before writing it, and a run's assistant before its thread, so an unknown
/// assistant is still 404. Its cron search joins thread.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_thread_read_answers_upstreams_error_for_that_read() {
    let Some(s) = Stack::new().await else { return };
    let t = R("lgs_thread");
    let run = json!({"assistant_id": "plain", "input": {"inp": "x"}});
    let get_thread = r#"{"detail":"failed to get thread <thread> from database"}"#;
    let get_new_thread = r#"{"detail":"failed to get thread <id> from database"}"#;
    let get_assistant = r#"{"detail":"failed to get assistant <id> from database"}"#;
    check(
        &s,
        &[
            (
                "POST",
                "/threads",
                json!({"metadata": {"k": 1}}),
                t,
                500,
                get_new_thread,
            ),
            (
                "POST",
                "/threads",
                json!({"thread_id": "8d2b5f3e-6f0a-4a43-9d77-6a1f0f3c2b11"}),
                t,
                500,
                get_new_thread,
            ),
            (
                "POST",
                "/threads/<thread>/runs",
                run.clone(),
                t,
                500,
                get_thread,
            ),
            (
                "POST",
                "/threads/<thread>/runs/wait",
                run.clone(),
                t,
                500,
                get_thread,
            ),
            (
                "POST",
                "/threads/<thread>/runs/stream",
                run.clone(),
                t,
                500,
                get_thread,
            ),
            (
                "POST",
                "/threads/<idle_thread>/runs",
                json!({"assistant_id": "plain", "input": {}, "multitask_strategy": "reject"}),
                t,
                500,
                r#"{"detail":"failed to get thread <idle_thread> from database"}"#,
            ),
            (
                "POST",
                "/threads/2f1c9a7e-4b3d-4c1e-8f2a-9d0b7e6c5a43/runs",
                json!({"assistant_id": "plain", "input": {}, "if_not_exists": "create"}),
                t,
                500,
                get_new_thread,
            ),
            (
                "POST",
                "/threads/<thread>/runs",
                json!({"assistant_id": "6c0e1f2a-3b4c-4d5e-8f60-718293a4b5c6", "input": {}}),
                t,
                404,
                r#"{"detail":"assistant <id> not found"}"#,
            ),
            ("POST", "/runs", run.clone(), t, 500, get_new_thread),
            ("POST", "/runs/wait", run.clone(), t, 500, get_new_thread),
            (
                "POST",
                "/runs/crons/search",
                json!({"thread_id": "<thread>"}),
                t,
                500,
                r#"{"detail":"failed to search crons from database"}"#,
            ),
            (
                "POST",
                "/runs/crons/search",
                json!({}),
                t,
                500,
                r#"{"detail":"failed to search crons from database"}"#,
            ),
            (
                "POST",
                "/runs/crons/count",
                json!({"thread_id": "<thread>"}),
                t,
                500,
                r#"{"detail":"failed to count crons from database"}"#,
            ),
            (
                "POST",
                "/runs/crons/count",
                json!({}),
                t,
                500,
                r#"{"detail":"failed to count crons from database"}"#,
            ),
        ],
    )
    .await;
    let f = Fx::new(&s).await;
    for path in [
        format!("/threads/{}/runs", f.id("<thread>")),
        "/runs".to_string(),
    ] {
        s.break_table(t).await;
        s.break_table(R("lgs_assistant")).await;
        let (st, b) = s.call("POST", &path, Some(run.clone())).await;
        s.mend_table(R("lgs_assistant")).await;
        s.mend_table(t).await;
        assert_eq!(
            (st.as_u16(), f.roles(&b)),
            (500, get_assistant.to_string()),
            "POST {path}"
        );
    }
}

/// Deleting an assistant cancels its in-flight runs, found as upstream finds them: the runs of the
/// assistant joined with their threads, so the delete fails when the threads cannot be read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deleting_an_assistant_reads_its_in_flight_runs_with_their_threads() {
    let Some(s) = Stack::new().await else { return };
    check(&s, &[("DELETE", "/assistants/<assistant>", Value::Null, R("lgs_thread"), 500, r#"{"detail":"failed to cancel in-flight runs for assistant"}"#)]).await;
}

async fn checkpoints_by_run(s: &Stack, thread: &str) -> Vec<(String, i64)> {
    let rows = s.db.query("SELECT metadata->>'run_id', count(*) FROM checkpoints WHERE thread_id = $1 GROUP BY 1 ORDER BY 1", &[&thread]).await.unwrap();
    rows.iter().map(|r| (r.get(0), r.get(1))).collect()
}

/// As upstream's `Runs.delete`: a deleted run's checkpoints (and their writes) go with it, also
/// those a copy of its thread holds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deleting_a_run_deletes_the_checkpoints_it_wrote() {
    let Some(s) = Stack::new().await else { return };
    let t = s.ok("POST", "/threads", json!({})).await["thread_id"].as_str().unwrap().to_string();
    for inp in ["one", "two"] {
        s.ok("POST", &format!("/threads/{t}/runs/wait"), json!({"assistant_id": "plain", "input": {"inp": inp}})).await;
    }
    let runs = s.ok("GET", &format!("/threads/{t}/runs"), Value::Null).await;
    let (latest, first) = (runs[0]["run_id"].as_str().unwrap().to_string(), runs[1]["run_id"].as_str().unwrap().to_string());
    assert_eq!(checkpoints_by_run(&s, &t).await.len(), 2);
    let copy = s.ok("POST", &format!("/threads/{t}/copy"), Value::Null).await["thread_id"].as_str().unwrap().to_string();
    let (st, b) = s.call("DELETE", &format!("/threads/{t}/runs/{latest}"), None).await;
    assert_eq!(st, StatusCode::NO_CONTENT, "{b}");
    let in_copy = checkpoints_by_run(&s, &copy).await;
    assert_eq!(in_copy.iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), [first.as_str()], "{in_copy:?}");
    let left = checkpoints_by_run(&s, &t).await;
    assert_eq!(left.iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), [first.as_str()], "{left:?}");
    let orphans = s
        .db
        .query_one("SELECT count(*) FROM checkpoint_writes w WHERE w.thread_id = $1 AND NOT EXISTS (SELECT 1 FROM checkpoints c WHERE c.thread_id = w.thread_id AND c.checkpoint_ns = w.checkpoint_ns AND c.checkpoint_id = w.checkpoint_id)", &[&t])
        .await
        .unwrap()
        .get::<_, i64>(0);
    assert_eq!(orphans, 0);
    let state = s.ok("GET", &format!("/threads/{t}/state"), Value::Null).await;
    assert_eq!(state["values"], json!({"inp": "one", "seen": "one"}));
}

/// Upstream lists a thread's runs only when the thread exists (`Threads.get` beside the search).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn listing_the_runs_of_a_missing_thread_is_not_found() {
    let Some(s) = Stack::new().await else { return };
    let t = uuid::Uuid::new_v4();
    let (st, b) = s.call("GET", &format!("/threads/{t}/runs"), None).await;
    assert_eq!((st, b), (StatusCode::NOT_FOUND, format!(r#"{{"detail":"thread {t} not found"}}"#)));
}
