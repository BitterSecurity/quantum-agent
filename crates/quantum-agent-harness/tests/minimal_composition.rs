use std::sync::{Arc, Mutex};

use quantum_agent_harness::Middleware;
use quantum_agent_harness::agents::Fut;
use quantum_agent_harness::prelude::*;
use serde_json::json;

#[derive(Default)]
struct RecordedBrowser {
    commands: Mutex<Vec<BrowserCommand>>,
}

impl BrowserTransport for RecordedBrowser {
    fn run(&self, command: BrowserCommand) -> Fut<'_, Result<String, String>> {
        self.commands.lock().unwrap().push(command);
        Box::pin(async { Ok("x".repeat(20_000)) })
    }
}

#[tokio::test]
async fn an_agent_starts_without_tools() -> Result<(), Fail> {
    let model = GenericFakeChatModel::new([json!("No tools are configured.")]);
    let agent = Arc::new(create_quantum_agent(Arc::new(model), AgentOpts::default())?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "Hello"}]}))
        .await?;
    let messages = out.value["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(
        messages::content_text(messages.last().unwrap()),
        "No tools are configured."
    );
    Ok(())
}

#[tokio::test]
async fn core_files_expose_only_three_tools_and_read_a_file() -> Result<(), Fail> {
    let dir = std::env::temp_dir().join(format!("qah-core-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("notes.txt"), "launch on Friday\n").unwrap();
    let backend: BackendRef = Arc::new(FilesystemBackend::new(&dir, true));
    let filesystem = FilesystemMiddleware::core(backend.clone());
    let names: Vec<_> = filesystem
        .tools()
        .iter()
        .map(|tool| tool.name().to_owned())
        .collect();
    assert_eq!(names, ["read_file", "write_file", "edit_file"]);
    assert!(shell_tool(backend).is_err());

    let model = GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "read_file",
                json!({"file_path": "/notes.txt"}),
                "call_1",
            )],
        ),
        json!("The launch is on Friday."),
    ]);
    let agent = Arc::new(create_quantum_agent(
        Arc::new(model),
        AgentOpts {
            middleware: vec![Arc::new(filesystem)],
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "When?"}]}))
        .await?;
    let history = out.value["messages"].as_array().unwrap();
    let read = history
        .iter()
        .find(|message| messages::msg_type(message) == "tool")
        .unwrap();
    assert!(messages::content_text(read).contains("launch on Friday"));
    std::fs::remove_dir_all(dir).unwrap();
    Ok(())
}

#[tokio::test]
async fn core_file_truncation_does_not_recommend_shell() -> Result<(), Fail> {
    let dir = std::env::temp_dir().join(format!("qah-core-truncation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("long_rows.txt"),
        format!("{}\n", "y".repeat(1000)).repeat(100),
    )
    .unwrap();
    let backend: BackendRef = Arc::new(FilesystemBackend::new(&dir, true));
    let mut filesystem = FilesystemMiddleware::core(backend);
    filesystem.tool_token_limit_before_evict = None;
    let model = GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "read_file",
                json!({"file_path": "/long_rows.txt"}),
                "call_1",
            )],
        ),
        json!("Done"),
    ]);
    let agent = Arc::new(create_quantum_agent(
        Arc::new(model),
        AgentOpts {
            middleware: vec![Arc::new(filesystem)],
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "Read the file"}]}))
        .await?;
    let history = out.value["messages"].as_array().unwrap();
    let read = history
        .iter()
        .find(|message| messages::msg_type(message) == "tool")
        .unwrap();
    let content = messages::content_text(read);
    assert!(content.contains("Read a smaller section with offset and limit"));
    assert!(!content.contains("execute(command"));
    std::fs::remove_dir_all(dir).unwrap();
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn shell_requires_explicit_registration() -> Result<(), Fail> {
    let dir = std::env::temp_dir().join(format!("qah-shell-opt-in-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let backend: BackendRef = Arc::new(LocalShellBackend::new(&dir, true));
    let files = FilesystemMiddleware::core(backend.clone()).with_permissions(vec![
        FilesystemPermission::new(&["read"], &["/**"], "allow")?,
    ])?;
    let model = GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "execute",
                json!({"command": "printf hello"}),
                "call_1",
            )],
        ),
        json!("Done"),
    ]);
    let agent = Arc::new(create_quantum_agent(
        Arc::new(model),
        AgentOpts {
            tools: vec![shell_tool(backend)?],
            middleware: vec![Arc::new(files)],
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "Run printf"}]}))
        .await?;
    let history = out.value["messages"].as_array().unwrap();
    let reply = history
        .iter()
        .find(|message| messages::msg_type(message) == "tool")
        .unwrap();
    assert!(messages::content_text(reply).contains("hello"));
    std::fs::remove_dir_all(dir).unwrap();
    Ok(())
}

#[tokio::test]
async fn browser_is_opted_in_and_bounds_its_result() -> Result<(), Fail> {
    let browser = Arc::new(RecordedBrowser::default());
    let model = GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "browser",
                json!({"action": "snapshot"}),
                "call_1",
            )],
        ),
        json!("Done"),
    ]);
    let agent = Arc::new(create_quantum_agent(
        Arc::new(model),
        AgentOpts {
            tools: vec![browser_tool(browser.clone())],
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "Read the page"}]}))
        .await?;
    let history = out.value["messages"].as_array().unwrap();
    let reply = history
        .iter()
        .find(|message| messages::msg_type(message) == "tool")
        .unwrap();
    let content = messages::content_text(reply);
    assert_eq!(content.chars().count(), 16_384);
    assert!(content.contains("[Browser result truncated."));
    assert_eq!(
        *browser.commands.lock().unwrap(),
        [BrowserCommand::Snapshot]
    );
    Ok(())
}

#[tokio::test]
async fn invalid_browser_action_never_reaches_the_transport() -> Result<(), Fail> {
    let browser = Arc::new(RecordedBrowser::default());
    let model = GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "browser",
                json!({"action": "click"}),
                "call_1",
            )],
        ),
        json!("Done"),
    ]);
    let agent = Arc::new(create_quantum_agent(
        Arc::new(model),
        AgentOpts {
            tools: vec![browser_tool(browser.clone())],
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "Click"}]}))
        .await?;
    let history = out.value["messages"].as_array().unwrap();
    let reply = history
        .iter()
        .find(|message| messages::msg_type(message) == "tool")
        .unwrap();
    assert!(messages::content_text(reply).contains("Browser argument 'selector'"));
    assert!(browser.commands.lock().unwrap().is_empty());
    Ok(())
}

#[tokio::test]
async fn a_custom_graph_can_run_as_a_subagent() -> Result<(), Fail> {
    let mut builder = StateGraph::new(vec![(
        String::from("messages"),
        StateKey::from(Channel::messages()),
    )]);
    builder.add_node(
        "answer",
        node_fn(|_, _| async {
            Ok(NodeOut::Update(vec![(
                "messages".into(),
                CVal::Seq(Arc::new(vec![Arc::new(messages::ai(
                    "Custom graph answered.",
                    None,
                    &[],
                ))])),
            )]))
        }),
    )?;
    builder.add_edge(START, "answer")?;
    builder.add_edge("answer", END)?;
    let custom_graph = Arc::new(builder.compile(CompileOpts::default())?);

    let model = GenericFakeChatModel::new([
        messages::ai(
            "",
            None,
            &[ToolCall::new(
                "task",
                json!({"subagent_type": "custom", "description": "Answer the question"}),
                "call_1",
            )],
        ),
        json!("Done"),
    ]);
    let agent = Arc::new(create_quantum_agent_preset(
        Arc::new(model),
        QuantumAgentOpts {
            subagents: vec![SubAgent {
                name: "custom".into(),
                description: "Runs a custom graph".into(),
                runnable: Some(custom_graph),
                ..Default::default()
            }],
            ..Default::default()
        },
    )?);
    let out = agent
        .invoke(json!({"messages": [{"role": "user", "content": "Delegate this"}]}))
        .await?;
    let history = out.value["messages"].as_array().unwrap();
    let reply = history
        .iter()
        .find(|message| messages::msg_type(message) == "tool")
        .unwrap();
    assert!(messages::content_text(reply).contains("Custom graph answered."));
    Ok(())
}
