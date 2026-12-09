//! The preassembled agent. `create_quantum_agent_preset` installs file tools, a general-purpose
//! sub-agent, and summarization. The caller may replace the backend and add middleware.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use quantum_agent::prelude::*;
use serde_json::json;

use crate::agents::hitl::{HumanInTheLoopMiddleware, InterruptOn};
use crate::agents::structured::ResponseFormat;
use crate::agents::{AgentOpts, MiddlewareRef, ModelInfo, create_quantum_agent, system_message};
use crate::backends::BackendRef;
use crate::backends::state::StateBackend;
use crate::middleware::async_subagents::{AsyncSubAgent, AsyncSubAgentMiddleware};
use crate::middleware::filesystem::FilesystemMiddleware;
use crate::middleware::patch_tool_calls::{
    ModelRefusalMiddleware, ParentNotifierMiddleware, PassThrough, PatchToolCallsMiddleware,
};
use crate::middleware::permissions::{
    FilesystemPermission, build_interrupt_on_from_permissions, merge_fs_interrupt_on,
};
use crate::middleware::skills::SkillsMiddleware;
use crate::middleware::subagents::{
    CompiledSubAgent, DEFAULT_GENERAL_PURPOSE_DESCRIPTION, DEFAULT_SUBAGENT_PROMPT,
    ForkTaskToolMiddleware, SubAgentMiddleware, task_tool_description,
};
use crate::middleware::summarization::SummarizationMiddleware;
use crate::profiles::{
    ToolExclusionMiddleware, apply_excluded_middleware, apply_profile_prompt,
    apply_tool_description_overrides, harness_profile_for_model,
    validate_excluded_middleware_config, verify_excluded_middleware_coverage,
};
use quantum_agent::errors::fail;
use quantum_agent_llm::chat_model::ChatModel;
use quantum_agent_llm::tool::ToolRef;

/// A declarative `SubAgent` spec.
#[derive(Clone, Default)]
pub struct SubAgent {
    pub name: String,
    pub description: String,
    pub system_prompt: String,
    /// `None`: the main agent's tools.
    pub tools: Option<Vec<ToolRef>>,
    /// `None`: inherit the main agent's `interrupt_on`.
    pub interrupt_on: Option<Vec<(String, InterruptOn)>>,
    /// `skills`: the sub-agent's own skill sources.
    pub skills: Option<Vec<String>>,
    /// `response_format`.
    pub response_format: Option<ResponseFormat>,
    /// `middleware`: replaces a default by name, else goes after the core stack.
    pub middleware: Vec<MiddlewareRef>,
    /// `mode`: `"isolated"` (default) or `"fork"` (continues the parent's conversation with the
    /// parent's system prompt; `system_prompt` is delivered with the task).
    pub mode: Option<String>,
    /// `runnable`: a pre-built graph (`CompiledSubAgent`); the other stack fields are unused.
    pub runnable: Option<Arc<Graph>>,
    /// `permissions`: replaces the parent's rules (`None`: inherit them).
    pub permissions: Option<Vec<FilesystemPermission>>,
    /// An `AsyncSubAgent` spec (upstream: a spec with `graph_id`): routed to
    /// `AsyncSubAgentMiddleware`; the other fields are unused.
    pub remote: Option<AsyncSubAgent>,
}

impl From<AsyncSubAgent> for SubAgent {
    fn from(a: AsyncSubAgent) -> Self {
        SubAgent {
            name: a.name.clone(),
            description: a.description.clone(),
            remote: Some(a),
            ..Default::default()
        }
    }
}

/// `create_quantum_agent_preset` keyword arguments.
#[derive(Clone, Default)]
pub struct QuantumAgentOpts {
    pub system_prompt: Option<String>,
    pub tools: Vec<ToolRef>,
    pub subagents: Vec<SubAgent>,
    /// `middleware=`: new entries go after the core stack; one named like a default replaces it.
    pub middleware: Vec<MiddlewareRef>,
    pub interrupt_on: Option<Vec<(String, InterruptOn)>>,
    pub name: Option<String>,
    /// `backend=` (default `StateBackend()`).
    pub backend: Option<BackendRef>,
    /// `memory=`: memory file paths (`AGENTS.md`) loaded into the system prompt.
    pub memory: Option<Vec<String>>,
    /// `skills=`: skill source paths.
    pub skills: Option<Vec<String>>,
    /// `response_format=`.
    pub response_format: Option<ResponseFormat>,
    /// The model's name, provider and profile (see [`ModelInfo`]).
    pub model_info: ModelInfo,
    /// `permissions=`: filesystem rules for the main agent (inherited by sub-agents).
    pub permissions: Option<Vec<FilesystemPermission>>,
}

fn prompt_caching() -> MiddlewareRef {
    Arc::new(PassThrough("AnthropicPromptCachingMiddleware"))
}

/// `_apply_custom_middleware`: replace by name in place, else insert after the last core entry.
fn apply_custom(
    base: Vec<MiddlewareRef>,
    custom: &[MiddlewareRef],
    core: Option<&[String]>,
) -> Vec<MiddlewareRef> {
    let mut result = base;
    let mut append = Vec::new();
    for m in custom {
        if let Some(slot) = result.iter_mut().find(|b| b.name() == m.name()) {
            *slot = m.clone();
        } else {
            append.push(m.clone());
        }
    }
    match core {
        Some(core) if !append.is_empty() => {
            let pos = result
                .iter()
                .rposition(|m| core.contains(&m.name()))
                .map(|i| i + 1)
                .unwrap_or(result.len());
            result.splice(pos..pos, append);
        }
        _ => result.extend(append),
    }
    result
}

/// `create_sub_agent`: HITL (if any) and `UnsupportedContentMiddleware` appended, named graph.
#[allow(clippy::too_many_arguments)] // mirrors `create_sub_agent`'s spec fields
fn sub_agent(
    model: Arc<dyn ChatModel>,
    name: &str,
    system_prompt: &str,
    tools: Vec<ToolRef>,
    mut mw: Vec<MiddlewareRef>,
    interrupt_on: Option<Vec<(String, InterruptOn)>>,
    model_info: &ModelInfo,
    response_format: Option<ResponseFormat>,
) -> Result<Graph, Fail> {
    if let Some(io) = interrupt_on.filter(|v| !v.is_empty()) {
        mw.push(Arc::new(HumanInTheLoopMiddleware::new(io)));
    }
    mw.push(Arc::new(PassThrough("UnsupportedContentMiddleware")));
    create_quantum_agent(
        model,
        AgentOpts {
            system: Some(system_message(json!(system_prompt))),
            tools,
            middleware: mw,
            name: Some(name.into()),
            delta_messages: false,
            output: vec![
                "messages".into(),
                "structured_response".into(),
                "files".into(),
            ],
            response_format,
            model_info: model_info.clone(),
        },
    )
}

/// Build the preassembled agent with file tools, a subagent, and summarization.
pub fn create_quantum_agent_preset(
    model: Arc<dyn ChatModel>,
    opts: QuantumAgentOpts,
) -> Result<Graph, Fail> {
    // `_passed_skills_sources`: a custom `SkillsMiddleware` takes the skills slot
    let mut opts = opts;
    // specs with `graph_id` are async sub-agents
    let (remote, inline_specs): (Vec<SubAgent>, Vec<SubAgent>) =
        std::mem::take(&mut opts.subagents)
            .into_iter()
            .partition(|s| s.remote.is_some());
    opts.subagents = inline_specs;
    let async_subagents: Vec<AsyncSubAgent> = remote.into_iter().filter_map(|s| s.remote).collect();
    if opts.skills.is_none() {
        opts.skills = opts
            .middleware
            .iter()
            .find(|m| m.name() == "SkillsMiddleware")
            .and_then(|m| m.skill_sources());
    }
    let profile = harness_profile_for_model(
        opts.model_info.provider.as_deref(),
        opts.model_info.name.as_deref(),
        None,
    );
    validate_excluded_middleware_config(&profile)?;
    let mut main_matched: BTreeSet<String> = BTreeSet::new();
    let tools = apply_tool_description_overrides(opts.tools.clone(), &profile);
    let backend: BackendRef = opts
        .backend
        .clone()
        .unwrap_or_else(|| Arc::new(StateBackend));
    let base_prompt = apply_profile_prompt(&profile, "");
    let final_system_prompt = match &opts.system_prompt {
        None => base_prompt.clone(),
        Some(s) if base_prompt.is_empty() => s.clone(),
        Some(s) => format!("{s}\n\n{base_prompt}"),
    };
    let summ_default = || -> MiddlewareRef {
        Arc::new(SummarizationMiddleware::for_model(
            backend.clone(),
            &opts.model_info,
        ))
    };
    let fsm = |rules: &Option<Vec<FilesystemPermission>>| -> Result<MiddlewareRef, Fail> {
        let mut f = FilesystemMiddleware::new(backend.clone());
        f.custom_tool_descriptions = profile.tool_description_overrides.clone();
        Ok(Arc::new(
            f.with_permissions(rules.clone().unwrap_or_default())?,
        ))
    };
    let fs_interrupts = |rules: &Option<Vec<FilesystemPermission>>| {
        build_interrupt_on_from_permissions(
            rules.as_deref().unwrap_or_default(),
            Some(backend.clone()),
        )
    };
    let skills_mw = |sources: &Vec<String>| -> MiddlewareRef {
        Arc::new(SkillsMiddleware::new(
            backend.clone(),
            sources.iter().map(|s| s.as_str().into()).collect(),
        ))
    };
    let tool_exclusion = |stack: &mut Vec<MiddlewareRef>| {
        if !profile.excluded_tools.is_empty() {
            stack.push(Arc::new(ToolExclusionMiddleware {
                excluded: profile.excluded_tools.clone(),
            }));
        }
    };
    // `_validate_unique_subagent_names` / `_validate_subagent_mode`
    for (i, spec) in opts.subagents.iter().enumerate() {
        if opts.subagents[..i].iter().any(|o| o.name == spec.name) {
            return Err(fail(
                "ValueError",
                format!(
                    "Duplicate subagent name '{}'; each subagent must have a unique name.",
                    spec.name
                ),
            ));
        }
        match spec.mode.as_deref() {
            None | Some("isolated") | Some("fork") => {}
            Some(m) => {
                return Err(fail(
                    "ValueError",
                    format!(
                        "SubAgent '{}' has invalid mode '{m}'; expected 'isolated' or 'fork'",
                        spec.name
                    ),
                ));
            }
        }
        if spec.mode.as_deref() == Some("fork")
            && spec.skills.as_ref().is_some_and(|s| !s.is_empty())
        {
            return Err(fail(
                "ValueError",
                format!(
                    "SubAgent '{}' cannot set skills under mode='fork'; the parent's skills are inherited instead.",
                    spec.name
                ),
            ));
        }
    }
    let gp_profile = profile.general_purpose_subagent.clone().unwrap_or_default();
    let add_gp = gp_profile.enabled != Some(false)
        && !opts.subagents.iter().any(|s| s.name == "general-purpose");
    let gp_description = gp_profile
        .description
        .clone()
        .unwrap_or_else(|| DEFAULT_GENERAL_PURPOSE_DESCRIPTION.into());
    // the `task` description, known before any stack is built (a fork's own `task` tool needs it)
    let mut listing: Vec<(String, String, bool)> = Vec::new();
    if add_gp {
        listing.push(("general-purpose".into(), gp_description.clone(), false));
    }
    listing.extend(opts.subagents.iter().map(|s| {
        (
            s.name.clone(),
            s.description.clone(),
            s.mode.as_deref() == Some("fork"),
        )
    }));
    let task_desc = task_tool_description(&listing, profile.tool_description("task"));
    let fork_cell: Arc<OnceLock<ToolRef>> = Arc::new(OnceLock::new());
    // declarative sub-agents first
    let mut inline: Vec<CompiledSubAgent> = Vec::new();
    for spec in &opts.subagents {
        let forked = spec.mode.as_deref() == Some("fork");
        if let Some(g) = &spec.runnable {
            let mut c = CompiledSubAgent::new(&spec.name, &spec.description, g.clone());
            c.fork = forked;
            inline.push(c);
            continue;
        }
        let sub_perms = spec
            .permissions
            .clone()
            .or_else(|| opts.permissions.clone());
        let mut base: Vec<MiddlewareRef> = vec![
            fsm(&sub_perms)?,
            summ_default(),
            Arc::new(PatchToolCallsMiddleware),
        ];
        let sub_core: Vec<String> = base.iter().map(|m| m.name()).collect();
        base.extend(profile.materialize_extra_middleware());
        let sub_skills = if forked {
            opts.skills.clone()
        } else {
            spec.skills.clone().filter(|s| !s.is_empty())
        }
        .or_else(|| {
            spec.middleware
                .iter()
                .find(|m| m.name() == "SkillsMiddleware")
                .and_then(|m| m.skill_sources())
        });
        if let Some(sk) = &sub_skills {
            base.push(skills_mw(sk));
        }
        base.push(prompt_caching());
        if forked && let Some(m) = opts.memory.clone() {
            base.push(Arc::new(crate::middleware::memory::MemoryMiddleware::new(
                backend.clone(),
                m,
            )));
        }
        base.push(Arc::new(ModelRefusalMiddleware));
        // a fork inherits the parent's custom middleware; its own replace them by name
        let mut custom: Vec<MiddlewareRef> = Vec::new();
        if forked {
            for m in opts.middleware.iter().chain(spec.middleware.iter()) {
                match custom.iter_mut().find(|x| x.name() == m.name()) {
                    Some(slot) => *slot = m.clone(),
                    None => custom.push(m.clone()),
                }
            }
        } else {
            custom = spec.middleware.clone();
        }
        let mut sub_matched: BTreeSet<String> = BTreeSet::new();
        let base = apply_excluded_middleware(base, &profile, &mut sub_matched);
        let base = apply_custom(base, &custom, Some(&sub_core));
        let mut base = apply_excluded_middleware(base, &profile, &mut sub_matched);
        verify_excluded_middleware_coverage(&profile, &sub_matched)?;
        tool_exclusion(&mut base);
        if forked {
            let at = base
                .iter()
                .position(|m| m.name() == "FilesystemMiddleware")
                .map_or(0, |i| i + 1);
            base.insert(
                at,
                Arc::new(ForkTaskToolMiddleware {
                    cell: fork_cell.clone(),
                    description: task_desc.clone(),
                }),
            );
        }
        let sub_tools = apply_tool_description_overrides(
            spec.tools.clone().unwrap_or_else(|| opts.tools.clone()),
            &profile,
        );
        let io = merge_fs_interrupt_on(
            fs_interrupts(&sub_perms),
            spec.interrupt_on
                .clone()
                .or_else(|| opts.interrupt_on.clone()),
        );
        let prompt = if forked {
            final_system_prompt.clone()
        } else {
            apply_profile_prompt(&profile, &spec.system_prompt)
        };
        let g = sub_agent(
            model.clone(),
            &spec.name,
            &prompt,
            sub_tools,
            base,
            io,
            &opts.model_info,
            spec.response_format.clone(),
        )?;
        let mut c = CompiledSubAgent::new(&spec.name, &spec.description, Arc::new(g));
        c.fork = forked;
        c.declarative = true;
        c.fork_instructions = forked
            .then(|| spec.system_prompt.clone())
            .filter(|p| !p.is_empty());
        inline.push(c);
    }
    // the general-purpose sub-agent (unless the profile disables it or one is given)
    if add_gp {
        let mut base: Vec<MiddlewareRef> = vec![
            fsm(&opts.permissions)?,
            summ_default(),
            Arc::new(PatchToolCallsMiddleware),
        ];
        base.extend(profile.materialize_extra_middleware());
        if let Some(sk) = &opts.skills {
            base.push(skills_mw(sk));
        }
        base.push(prompt_caching());
        base.push(Arc::new(ModelRefusalMiddleware));
        let names: Vec<String> = base.iter().map(|m| m.name()).collect();
        let base = apply_excluded_middleware(base, &profile, &mut main_matched);
        let inheritable: Vec<MiddlewareRef> = opts
            .middleware
            .iter()
            .filter(|m| names.contains(&m.name()))
            .cloned()
            .collect();
        let gp_mw = apply_custom(base, &inheritable, None);
        let mut gp_mw = apply_excluded_middleware(gp_mw, &profile, &mut main_matched);
        tool_exclusion(&mut gp_mw);
        let gp_prompt = match &gp_profile.system_prompt {
            Some(p) => match &profile.system_prompt_suffix {
                Some(sfx) => format!("{p}\n\n{sfx}"),
                None => p.clone(),
            },
            None => apply_profile_prompt(&profile, DEFAULT_SUBAGENT_PROMPT),
        };
        let g = sub_agent(
            model.clone(),
            "general-purpose",
            &gp_prompt,
            tools.clone(),
            gp_mw,
            merge_fs_interrupt_on(fs_interrupts(&opts.permissions), opts.interrupt_on.clone()),
            &opts.model_info,
            None,
        )?;
        inline.insert(
            0,
            CompiledSubAgent::new("general-purpose", gp_description.clone(), Arc::new(g)),
        );
    }
    // main stack (private keys are filled in once the stack is final)
    let summ: MiddlewareRef = summ_default();
    let mut main: Vec<MiddlewareRef> = vec![fsm(&opts.permissions)?];
    let has_sub = !inline.is_empty();
    if has_sub {
        main.push(Arc::new(PassThrough("SubAgentMiddleware")));
    }
    main.push(Arc::new(ParentNotifierMiddleware::default()));
    main.push(summ);
    main.push(Arc::new(PatchToolCallsMiddleware));
    if !async_subagents.is_empty() {
        main.push(Arc::new(AsyncSubAgentMiddleware::new(
            async_subagents,
            None,
        )?));
    }
    let core: Vec<String> = main.iter().map(|m| m.name()).collect();
    main.extend(profile.materialize_extra_middleware());
    if let Some(sk) = &opts.skills {
        main.push(skills_mw(sk));
    }
    main.push(prompt_caching());
    if let Some(m) = opts.memory.clone() {
        main.push(Arc::new(crate::middleware::memory::MemoryMiddleware::new(
            backend.clone(),
            m,
        )));
    }
    if let Some(io) =
        merge_fs_interrupt_on(fs_interrupts(&opts.permissions), opts.interrupt_on.clone())
    {
        main.push(Arc::new(HumanInTheLoopMiddleware::new(io)));
    }
    main.push(Arc::new(PassThrough("UnsupportedContentMiddleware")));
    main.push(Arc::new(ModelRefusalMiddleware));
    let main = apply_excluded_middleware(main, &profile, &mut main_matched);
    let main = apply_custom(main, &opts.middleware, Some(&core));
    let mut main = apply_excluded_middleware(main, &profile, &mut main_matched);
    tool_exclusion(&mut main);
    let mut private: Vec<String> = vec!["_blob_payloads".into()];
    for m in &main {
        for k in m.private_keys() {
            if !private.contains(&k) {
                private.push(k);
            }
        }
    }
    if has_sub && let Some(slot) = main.iter().position(|m| m.name() == "SubAgentMiddleware") {
        main[slot] = Arc::new(SubAgentMiddleware {
            subagents: inline,
            private_keys: private,
            task_description: profile.tool_description("task").map(String::from),
            fork_task: Some(fork_cell),
        });
    }
    verify_excluded_middleware_coverage(&profile, &main_matched)?;
    create_quantum_agent(
        model,
        AgentOpts {
            system: Some(system_message(json!(final_system_prompt))),
            tools,
            middleware: main,
            name: opts.name,
            delta_messages: true,
            output: Vec::new(),
            response_format: opts.response_format,
            model_info: opts.model_info,
        },
    )
}

/// The run options `create_deep_agent(...).with_config({"recursion_limit": 9_999})` sets.
pub fn run_opts() -> RunOpts {
    RunOpts {
        recursion_limit: 9_999,
        ..Default::default()
    }
}
