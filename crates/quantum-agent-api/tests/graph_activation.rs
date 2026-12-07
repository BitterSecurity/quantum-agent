//! Runtime activation keeps optional graphs and their system assistants in sync.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use axum::{
    Extension, Json, Router,
    body::Body,
    extract::Path,
    http::{Request, StatusCode},
    routing::post,
};
use http_body_util::BodyExt;
use quantum_agent::errors::{Fail, fail};
use quantum_agent::graph::Graph;
use quantum_agent_api::{
    App, AppState, CompileOverrides, GraphFactory, ServerConfig, api, launch::Setup,
    state::default_assistant_id,
};
use serde_json::{Value, json};
use tower::ServiceExt;

#[path = "../src/testing.rs"]
mod testing;

async fn request(
    router: &Router,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(
            body.map(|value| Body::from(value.to_string()))
                .unwrap_or_else(Body::empty),
        )
        .unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or_else(|_| json!(String::from_utf8_lossy(&bytes)))
    };
    (status, value)
}

async fn toggle(
    Extension(app): Extension<App>,
    Path((graph, state)): Path<(String, String)>,
) -> Result<Json<Value>, StatusCode> {
    let active = match state.as_str() {
        "enable" => true,
        "disable" => false,
        _ => return Err(StatusCode::BAD_REQUEST),
    };
    let changed = app
        .set_graph_active(&graph, active)
        .await
        .map_err(|error| error.status)?;
    Ok(Json(
        json!({"graph": graph, "active": active, "changed": changed}),
    ))
}

#[tokio::test]
async fn dormant_graph_toggle_controls_search_and_runs_without_erasing_assistant() {
    let builds = Arc::new(AtomicUsize::new(0));
    let mut setup = Setup::default();
    let core = testing::counter(&["core"], 0);
    setup
        .graph("core", move || core(&CompileOverrides::default()))
        .unwrap();
    let plugin = testing::counter(&["plugin"], 0);
    let plugin_builds = builds.clone();
    setup
        .dormant_graph("plugin", move || {
            plugin_builds.fetch_add(1, Ordering::SeqCst);
            plugin(&CompileOverrides::default())
        })
        .unwrap();
    let app = AppState::new(ServerConfig::in_memory(setup.graphs)).await;
    let routes = Router::new().route("/control/{graph}/{state}", post(toggle));
    let router = api::router(app.clone(), Some(routes));

    assert_eq!(builds.load(Ordering::SeqCst), 0);
    assert_eq!(app.graphs.ids(), vec!["core".to_string()]);
    let (status, found) = request(
        &router,
        "POST",
        "/assistants/search",
        Some(json!({"graph_id":"plugin"})),
    )
    .await;
    assert_eq!((status, found), (StatusCode::OK, json!([])));
    let (status, _) = request(
        &router,
        "POST",
        "/runs/wait",
        Some(json!({"assistant_id":"plugin", "input":{"count":0}})),
    )
    .await;
    assert_ne!(status, StatusCode::OK);

    let (status, result) = request(&router, "POST", "/control/plugin/enable", None).await;
    assert_eq!(
        (status, result["changed"].as_bool()),
        (StatusCode::OK, Some(true))
    );
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    let (_, found) = request(
        &router,
        "POST",
        "/assistants/search",
        Some(json!({"graph_id":"plugin"})),
    )
    .await;
    assert_eq!(found.as_array().unwrap().len(), 1);
    let id = default_assistant_id("plugin");
    assert_eq!(found[0]["assistant_id"].as_str(), Some(id.as_str()));
    let version = found[0]["version"].clone();
    let (status, custom) = request(
        &router,
        "POST",
        "/assistants",
        Some(json!({"graph_id":"plugin", "name":"custom"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let custom_id = custom["assistant_id"].as_str().unwrap().to_string();
    let (status, output) = request(
        &router,
        "POST",
        "/runs/wait",
        Some(json!({"assistant_id":"plugin", "input":{"count":0}})),
    )
    .await;
    assert_eq!(
        (status, output["count"].as_i64()),
        (StatusCode::OK, Some(1))
    );

    let (_, result) = request(&router, "POST", "/control/plugin/enable", None).await;
    assert_eq!(result["changed"], false);
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    let (_, result) = request(&router, "POST", "/control/plugin/disable", None).await;
    assert_eq!(result["changed"], true);
    let (_, found) = request(
        &router,
        "POST",
        "/assistants/search",
        Some(json!({"graph_id":"plugin"})),
    )
    .await;
    assert_eq!(found.as_array().unwrap().len(), 1);
    assert_eq!(found[0]["assistant_id"].as_str(), Some(custom_id.as_str()));
    let (status, count) = request(
        &router,
        "POST",
        "/assistants/count",
        Some(json!({"graph_id":"plugin"})),
    )
    .await;
    assert_eq!((status, count), (StatusCode::OK, json!(1)));
    let (status, found) = request(
        &router,
        "POST",
        "/assistants/search",
        Some(json!({"graph_id":"plugin", "limit":1, "offset":0})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(found.as_array().unwrap().len(), 1);
    assert_eq!(found[0]["assistant_id"].as_str(), Some(custom_id.as_str()));
    assert!(app.meta.assistant_get(&id).await.unwrap().is_some());
    let (status, _) = request(&router, "GET", &format!("/assistants/{id}"), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    for (method, suffix, body) in [
        ("PATCH", "", json!({"name":"changed"})),
        ("POST", "/versions", json!({})),
        ("POST", "/latest", json!({"version":1})),
    ] {
        let (status, _) = request(
            &router,
            method,
            &format!("/assistants/{id}{suffix}"),
            Some(body),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "{method} /assistants/{{id}}{suffix}"
        );
    }
    let (status, _) = request(
        &router,
        "POST",
        "/assistants",
        Some(json!({"assistant_id":id, "graph_id":"core", "if_exists":"do_nothing"})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (status, _) = request(&router, "GET", &format!("/assistants/{custom_id}"), None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = request(
        &router,
        "POST",
        "/runs/wait",
        Some(json!({"assistant_id":"plugin", "input":{"count":0}})),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    let (status, _) = request(
        &router,
        "POST",
        "/runs/wait",
        Some(json!({"assistant_id":custom_id, "input":{"count":0}})),
    )
    .await;
    assert_ne!(status, StatusCode::OK);
    let (_, result) = request(&router, "POST", "/control/plugin/disable", None).await;
    assert_eq!(result["changed"], false);

    let (_, result) = request(&router, "POST", "/control/plugin/enable", None).await;
    assert_eq!(result["changed"], true);
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    let (_, found) = request(
        &router,
        "POST",
        "/assistants/search",
        Some(json!({"graph_id":"plugin"})),
    )
    .await;
    let default = found
        .as_array()
        .unwrap()
        .iter()
        .find(|assistant| assistant["assistant_id"].as_str() == Some(id.as_str()))
        .unwrap();
    assert_eq!(&default["version"], &version);
}

#[tokio::test]
async fn failed_first_activation_keeps_graph_hidden_and_leaves_no_default_assistant() {
    let mut setup = Setup::default();
    setup
        .dormant_graph("broken", || -> Result<Graph, Fail> {
            Err(fail("ValueError", "graph setup failed"))
        })
        .unwrap();
    let app = AppState::new(ServerConfig::in_memory(setup.graphs)).await;
    assert!(app.set_graph_active("broken", true).await.is_err());
    assert!(!app.graphs.is_active("broken"));
    assert!(
        app.meta
            .assistant_get(&default_assistant_id("broken"))
            .await
            .unwrap()
            .is_none()
    );
    assert!(!app.set_graph_active("broken", false).await.unwrap());
}

#[tokio::test]
async fn batch_activation_failure_does_not_partly_enable_graphs() {
    let mut setup = Setup::default();
    let ready = testing::counter(&["ready"], 0);
    setup
        .dormant_graph("ready", move || ready(&CompileOverrides::default()))
        .unwrap();
    let other = testing::counter(&["other"], 0);
    setup
        .dormant_graph("other", move || other(&CompileOverrides::default()))
        .unwrap();
    setup
        .dormant_graph("broken", || -> Result<Graph, Fail> {
            Err(fail("ValueError", "graph setup failed"))
        })
        .unwrap();
    let app = AppState::new(ServerConfig::in_memory(setup.graphs)).await;

    assert!(
        app.set_graphs_active(&["ready", "broken"], true)
            .await
            .is_err()
    );
    assert!(!app.graphs.is_active("ready"));
    assert!(!app.graphs.is_active("broken"));
    assert!(app.assistant("ready").await.unwrap().is_none());
    assert_eq!(
        app.set_graphs_active(&["ready", "other"], true).await.unwrap(),
        vec![true, true]
    );
    assert!(app.graphs.is_active("ready"));
    assert!(app.graphs.is_active("other"));
    assert_eq!(
        app.set_graphs_active(&["ready"], true).await.unwrap(),
        vec![false]
    );

    assert!(
        app.set_graphs_active(&["ready", "missing"], false)
            .await
            .is_err()
    );
    assert!(app.graphs.is_active("ready"));
    assert!(
        app.set_graphs_active(&["ready", "ready"], false)
            .await
            .is_err()
    );
    assert!(app.graphs.is_active("ready"));
}

#[tokio::test]
async fn initially_enabled_graph_is_registered_with_its_default_assistant() {
    let mut setup = Setup::default();
    let graph = testing::counter(&["ready"], 0);
    setup
        .dormant_graph("ready", move || graph(&CompileOverrides::default()))
        .unwrap();
    setup.initially_enable("ready").unwrap();
    let app = AppState::new(ServerConfig::in_memory(setup.graphs)).await;
    assert!(app.graphs.is_active("ready"));
    assert!(app.assistant("ready").await.unwrap().is_some());
}
