//! Every Rust path docs/harness/UPSTREAM.md names.

use std::any::type_name;

#[test]
fn documented_paths_exist() {
    use quantum_agent_harness as h;
    let types = [
        type_name::<h::QuantumAgentOpts>(),
        type_name::<h::AsyncSubAgent>(),
        type_name::<h::AsyncSubAgentMiddleware>(),
        type_name::<h::CompiledSubAgent>(),
        type_name::<h::SubAgent>(),
        type_name::<h::SubAgentMiddleware>(),
        type_name::<h::FilesystemMiddleware>(),
        type_name::<h::FilesystemPermission>(),
        type_name::<h::MemoryMiddleware>(),
        type_name::<h::RubricMiddleware>(),
        type_name::<h::GeneralPurposeSubagentProfile>(),
        type_name::<h::HarnessProfile>(),
        type_name::<h::ModelInfo>(),
        type_name::<dyn h::backends::Backend>(),
        type_name::<dyn h::backends::protocol::Backend>(),
        type_name::<h::backends::protocol::FileInfo>(),
        type_name::<h::backends::protocol::LsResult>(),
        type_name::<h::backends::protocol::ReadResult>(),
        type_name::<h::backends::protocol::WriteResult>(),
        type_name::<h::backends::protocol::EditResult>(),
        type_name::<h::backends::protocol::GrepResult>(),
        type_name::<h::backends::protocol::GlobResult>(),
        type_name::<h::backends::protocol::ExecuteResponse>(),
        type_name::<h::backends::StateBackend>(),
        type_name::<h::backends::StoreBackend>(),
        type_name::<h::backends::FilesystemBackend>(),
        type_name::<h::backends::CompositeBackend>(),
        type_name::<h::backends::LocalShellBackend>(),
        type_name::<h::backends::store::NamespaceFn>(),
        type_name::<h::middleware::FilesystemMiddleware>(),
        type_name::<h::middleware::SubAgentMiddleware>(),
        type_name::<h::middleware::AsyncSubAgentMiddleware>(),
        type_name::<h::middleware::SummarizationMiddleware>(),
        type_name::<h::middleware::SummarizationToolMiddleware>(),
        type_name::<h::middleware::MemoryMiddleware>(),
        type_name::<h::middleware::SkillsMiddleware>(),
        type_name::<h::middleware::SkillToolResolver>(),
        type_name::<h::middleware::RubricMiddleware>(),
        type_name::<h::middleware::patch_tool_calls::PatchToolCallsMiddleware>(),
        type_name::<h::middleware::patch_tool_calls::PassThrough>(),
        type_name::<h::agents::AgentOpts>(),
        type_name::<dyn h::agents::Middleware>(),
        type_name::<h::agents::todo::TodoListMiddleware>(),
        type_name::<h::agents::hitl::HumanInTheLoopMiddleware>(),
        type_name::<h::agents::hitl::InterruptOn>(),
        type_name::<h::agents::limits::ModelCallLimitMiddleware>(),
    ];
    assert!(types.iter().all(|t| !t.is_empty()));
    let _ = (
        h::create_quantum_agent_preset,
        h::run_opts,
        h::register_harness_profile,
        h::agents::create_quantum_agent,
        h::middleware::default_summary_prompt,
        h::backends::DEFAULT_EXECUTE_TIMEOUT,
        h::middleware::GRADER_SYSTEM_PROMPT,
        h::middleware::RUBRIC_GRADER_MESSAGE_SOURCE,
    );
}
