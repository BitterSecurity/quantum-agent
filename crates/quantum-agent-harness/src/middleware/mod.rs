//! `deepagents.middleware`: filesystem tools, sub-agents (`task`), async sub-agents,
//! summarization, memory, skills, permissions, rubric grading, dangling tool-call repair, and the
//! pass-through defaults.

pub mod async_subagents;
pub mod filesystem;
pub mod memory;
pub mod patch_tool_calls;
pub mod permissions;
pub mod rubric;
pub mod skills;
pub mod subagents;
pub mod summarization;

pub use crate::graph::SubAgent;
pub use async_subagents::{AsyncSubAgent, AsyncSubAgentMiddleware};
pub use filesystem::{FilesystemMiddleware, shell_tool};
pub use memory::MemoryMiddleware;
pub use patch_tool_calls::PatchToolCallsMiddleware;
pub use permissions::FilesystemPermission;
pub use rubric::{GRADER_SYSTEM_PROMPT, RUBRIC_GRADER_MESSAGE_SOURCE, RubricMiddleware};
pub use skills::{SkillToolResolver, SkillsMiddleware};
pub use subagents::{CompiledSubAgent, SubAgentMiddleware};
pub use summarization::{
    SummarizationMiddleware, SummarizationObserver, SummarizationStage,
    SummarizationToolMiddleware, default_summary_prompt,
};
