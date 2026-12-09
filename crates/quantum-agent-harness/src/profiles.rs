//! Harness profiles (`deepagents/profiles/harness/harness_profiles.py`,
//! `deepagents/_excluded_middleware.py`, `deepagents/middleware/_tool_exclusion.py`): per-model
//! runtime adjustments `create_quantum_agent_preset` applies once the model is built — prompt overlay,
//! tool description overrides, excluded tools and middleware, extra middleware, and edits to the
//! auto-added general-purpose sub-agent — kept in a registry keyed by `provider` or
//! `provider:model`.
//!
//! The registry starts empty: upstream's built-in profiles are vendor tuning for specific
//! models (Anthropic, NVIDIA, OpenAI Codex) and are not ported. Middleware has no class here, so
//! exclusions and middleware merging match by `name()` (upstream's string form); the string-form
//! "matched several classes" check therefore cannot arise.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

use quantum_agent::prelude::*;
use serde_json::Value;

use crate::agents::{Fut, Middleware, MiddlewareRef, ModelCall, ModelResult, Next};
use quantum_agent::errors::fail;
use quantum_agent::pycompat;
use quantum_agent_llm::tool::{ToolOutput, ToolRef};
use quantum_agent_llm::tool_node::{ToolCallRequest, ToolCallWrapper, ToolExecute};

/// `_REQUIRED_MIDDLEWARE_NAMES`: scaffolding that cannot be excluded.
pub const REQUIRED_MIDDLEWARE_NAMES: [&str; 2] = ["FilesystemMiddleware", "SubAgentMiddleware"];

/// A zero-argument factory for `extra_middleware` (fresh instances per stack).
pub type MiddlewareFactory = Arc<dyn Fn() -> Vec<MiddlewareRef> + Send + Sync>;

/// `GeneralPurposeSubagentProfile`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeneralPurposeSubagentProfile {
    /// `None`: inherit / default on; `Some(false)`: no auto-added sub-agent.
    pub enabled: Option<bool>,
    pub description: Option<String>,
    pub system_prompt: Option<String>,
}

/// `HarnessProfile`.
#[derive(Clone, Default)]
pub struct HarnessProfile {
    pub base_system_prompt: Option<String>,
    pub system_prompt_suffix: Option<String>,
    /// Per-tool description replacements, in insertion order.
    pub tool_description_overrides: Vec<(String, String)>,
    pub excluded_tools: BTreeSet<String>,
    /// Middleware names to strip from every stack.
    pub excluded_middleware: BTreeSet<String>,
    pub extra_middleware: Option<MiddlewareFactory>,
    pub general_purpose_subagent: Option<GeneralPurposeSubagentProfile>,
}

/// `_format_scaffolding_rejection`.
fn scaffolding_rejection(labels: &[String]) -> String {
    let mut l: Vec<String> = labels.to_vec();
    l.sort();
    l.dedup();
    format!(
        "HarnessProfile.excluded_middleware is invalid:\n  - required scaffolding cannot be excluded: {} (back filesystem tools, subagent dispatch, and permission enforcement — use excluded_tools for per-tool visibility or adjust profile settings instead of stripping scaffolding)",
        l.join(", ")
    )
}

fn py_repr_str(s: &str) -> String {
    pycompat::py_repr(&Value::String(s.to_string()))
}

impl HarnessProfile {
    /// `__post_init__`: string grammar of `excluded_middleware` and the scaffolding guard.
    pub fn validate(&self) -> Result<(), Fail> {
        let field = "excluded_middleware";
        let mut violations = Vec::new();
        for e in &self.excluded_middleware {
            if e.trim().is_empty() {
                return Err(fail(
                    "ValueError",
                    format!("`{field}` entries must be non-empty, non-whitespace strings"),
                ));
            }
            if e.contains(':') {
                return Err(fail(
                    "ValueError",
                    format!(
                        "`{field}` entries must be plain middleware names; class-path (`module:Class`) entries are not currently supported, got {}.",
                        py_repr_str(e)
                    ),
                ));
            }
            if e.starts_with('_') {
                return Err(fail(
                    "ValueError",
                    format!(
                        "`{field}` entry {} cannot start with '_' (underscore-prefixed names refer to private middleware classes not part of the public exclusion surface).",
                        py_repr_str(e)
                    ),
                ));
            }
            if REQUIRED_MIDDLEWARE_NAMES.contains(&e.as_str()) {
                violations.push(format!("{} (string)", py_repr_str(e)));
            }
        }
        if !violations.is_empty() {
            return Err(fail("ValueError", scaffolding_rejection(&violations)));
        }
        Ok(())
    }

    /// `materialize_extra_middleware`.
    pub fn materialize_extra_middleware(&self) -> Vec<MiddlewareRef> {
        self.extra_middleware
            .as_ref()
            .map(|f| f())
            .unwrap_or_default()
    }

    pub fn tool_description(&self, name: &str) -> Option<&str> {
        self.tool_description_overrides
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, d)| d.as_str())
    }
}

/// `_apply_profile_prompt`.
pub fn apply_profile_prompt(profile: &HarnessProfile, base: &str) -> String {
    let prompt = profile
        .base_system_prompt
        .clone()
        .unwrap_or_else(|| base.to_string());
    match &profile.system_prompt_suffix {
        Some(s) if !prompt.is_empty() => format!("{prompt}\n\n{s}"),
        Some(s) => s.clone(),
        None => prompt,
    }
}

/// `_merge_middleware`: by identity (here the name): an override replaces the base entry in
/// place, base duplicates after it are dropped, new entries are appended.
fn merge_middleware(
    base: Option<MiddlewareFactory>,
    over: Option<MiddlewareFactory>,
) -> Option<MiddlewareFactory> {
    match (base, over) {
        (None, o) => o,
        (b, None) => b,
        (Some(b), Some(o)) => Some(Arc::new(move || {
            let bs = b();
            let os = o();
            let mut merged: Vec<MiddlewareRef> = Vec::new();
            let mut replaced: Vec<String> = Vec::new();
            for e in bs {
                let n = e.name();
                match os.iter().rev().find(|m| m.name() == n) {
                    Some(r) => {
                        if !replaced.contains(&n) {
                            merged.push(r.clone());
                            replaced.push(n);
                        }
                    }
                    None => merged.push(e),
                }
            }
            merged.extend(os.iter().filter(|m| !replaced.contains(&m.name())).cloned());
            merged
        })),
    }
}

/// `_merge_profiles`.
pub fn merge_profiles(base: &HarnessProfile, over: &HarnessProfile) -> HarnessProfile {
    let mut tdo = base.tool_description_overrides.clone();
    for (k, v) in &over.tool_description_overrides {
        match tdo.iter_mut().find(|(n, _)| n == k) {
            Some(slot) => slot.1 = v.clone(),
            None => tdo.push((k.clone(), v.clone())),
        }
    }
    let gp = match (
        &base.general_purpose_subagent,
        &over.general_purpose_subagent,
    ) {
        (None, o) => o.clone(),
        (b, None) => b.clone(),
        (Some(b), Some(o)) => Some(GeneralPurposeSubagentProfile {
            enabled: o.enabled.or(b.enabled),
            description: o.description.clone().or_else(|| b.description.clone()),
            system_prompt: o.system_prompt.clone().or_else(|| b.system_prompt.clone()),
        }),
    };
    HarnessProfile {
        base_system_prompt: over
            .base_system_prompt
            .clone()
            .or_else(|| base.base_system_prompt.clone()),
        system_prompt_suffix: over
            .system_prompt_suffix
            .clone()
            .or_else(|| base.system_prompt_suffix.clone()),
        tool_description_overrides: tdo,
        excluded_tools: base
            .excluded_tools
            .union(&over.excluded_tools)
            .cloned()
            .collect(),
        excluded_middleware: base
            .excluded_middleware
            .union(&over.excluded_middleware)
            .cloned()
            .collect(),
        extra_middleware: merge_middleware(
            base.extra_middleware.clone(),
            over.extra_middleware.clone(),
        ),
        general_purpose_subagent: gp,
    }
}

fn registry() -> &'static Mutex<HashMap<String, HarnessProfile>> {
    static R: OnceLock<Mutex<HashMap<String, HarnessProfile>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// `validate_profile_key`.
pub fn validate_profile_key(key: &str) -> Result<(), Fail> {
    if key.is_empty() {
        return Err(fail(
            "ValueError",
            "Profile key must be a non-empty string.",
        ));
    }
    if key != key.trim() {
        return Err(fail(
            "ValueError",
            format!(
                "Profile key {} has leading or trailing whitespace; expected 'provider' or 'provider:model'.",
                py_repr_str(key)
            ),
        ));
    }
    if let Some((p, m)) = key.split_once(':') {
        if p.is_empty() || m.is_empty() {
            return Err(fail(
                "ValueError",
                format!(
                    "Profile key {} has an empty provider or model half; expected 'provider:model'.",
                    py_repr_str(key)
                ),
            ));
        }
        if p != p.trim() || m != m.trim() {
            return Err(fail(
                "ValueError",
                format!(
                    "Profile key {} has whitespace adjacent to ':'; expected 'provider:model' with no spaces around the first ':'.",
                    py_repr_str(key)
                ),
            ));
        }
    }
    Ok(())
}

/// `register_harness_profile`: re-registering merges on top of the existing entry.
pub fn register_harness_profile(key: &str, profile: HarnessProfile) -> Result<(), Fail> {
    validate_profile_key(key)?;
    profile.validate()?;
    let mut r = registry().lock().expect("profile registry"); // INFALLIBLE: never poisoned (no panics while held)
    let merged = match r.get(key) {
        Some(existing) => merge_profiles(existing, &profile),
        None => profile,
    };
    r.insert(key.to_string(), merged);
    Ok(())
}

/// Forget every registration (tests).
pub fn clear_harness_profiles() {
    registry().lock().expect("profile registry").clear(); // INFALLIBLE: see above
}

/// `_get_harness_profile`: exact key merged over its provider's, else the provider's.
pub fn get_harness_profile(spec: &str) -> Option<HarnessProfile> {
    if spec.is_empty() {
        return None;
    }
    let (provider, model) = match spec.split_once(':') {
        Some((p, m)) => {
            if p.is_empty() || m.is_empty() {
                return None;
            }
            (p, true)
        }
        None => (spec, false),
    };
    let r = registry().lock().expect("profile registry"); // INFALLIBLE: see above
    let exact = r.get(spec).cloned();
    let base = if model {
        r.get(provider).cloned()
    } else {
        None
    };
    match (exact, base) {
        (Some(e), Some(b)) => Some(merge_profiles(&b, &e)),
        (Some(e), None) => Some(e),
        (None, b) => b,
    }
}

/// `_harness_profile_for_model`: by spec when given, else by the model's provider and
/// identifier (exact `provider:identifier`, a `provider:model` identifier, then the provider).
pub fn harness_profile_for_model(
    provider: Option<&str>,
    identifier: Option<&str>,
    spec: Option<&str>,
) -> HarnessProfile {
    if let Some(s) = spec {
        return get_harness_profile(s).unwrap_or_default();
    }
    let mut candidates: Vec<String> = Vec::new();
    if let (Some(p), Some(i)) = (provider, identifier) {
        candidates.push(format!("{p}:{i}"));
    }
    if let Some(i) = identifier.filter(|i| i.contains(':')) {
        candidates.push(i.to_string());
    }
    let known: Vec<String> = candidates
        .iter()
        .filter(|c| {
            registry()
                .lock()
                .map(|r| r.contains_key(*c))
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    for c in &known {
        if let Some(p) = get_harness_profile(c) {
            return p;
        }
    }
    let fallback: Vec<String> = match provider {
        Some(p) => vec![p.to_string()],
        None => candidates,
    };
    for k in fallback {
        if let Some(p) = get_harness_profile(&k) {
            return p;
        }
    }
    HarnessProfile::default()
}

/// `_validate_excluded_middleware_config`.
pub fn validate_excluded_middleware_config(profile: &HarnessProfile) -> Result<(), Fail> {
    let labels: Vec<String> = profile
        .excluded_middleware
        .iter()
        .filter(|e| REQUIRED_MIDDLEWARE_NAMES.contains(&e.as_str()))
        .map(|e| format!("{} (string)", py_repr_str(e)))
        .collect();
    if labels.is_empty() {
        Ok(())
    } else {
        Err(fail("ValueError", scaffolding_rejection(&labels)))
    }
}

/// `_apply_excluded_middleware`: drop excluded middleware, recording what matched.
pub fn apply_excluded_middleware(
    stack: Vec<MiddlewareRef>,
    profile: &HarnessProfile,
    matched: &mut BTreeSet<String>,
) -> Vec<MiddlewareRef> {
    if profile.excluded_middleware.is_empty() {
        return stack;
    }
    stack
        .into_iter()
        .filter(|m| {
            let n = m.name();
            if profile.excluded_middleware.contains(&n) {
                matched.insert(n);
                false
            } else {
                true
            }
        })
        .collect()
}

/// `_verify_excluded_middleware_coverage`: every exclusion must have matched some stack.
pub fn verify_excluded_middleware_coverage(
    profile: &HarnessProfile,
    matched: &BTreeSet<String>,
) -> Result<(), Fail> {
    let mut labels: Vec<String> = profile
        .excluded_middleware
        .iter()
        .filter(|e| {
            !matched.contains(*e)
                && !REQUIRED_MIDDLEWARE_NAMES.contains(&e.as_str())
                && !e.starts_with('_')
        })
        .map(|e| format!("{} (string)", py_repr_str(e)))
        .collect();
    if labels.is_empty() {
        return Ok(());
    }
    labels.sort();
    Err(fail(
        "ValueError",
        format!(
            "HarnessProfile.excluded_middleware entries matched no middleware across any assembled stack: {}. Typo or stale profile — every exclusion must correspond to a middleware actually present at runtime. (Tip: use class-form exclusion when the class is available to catch typos at import time.)",
            labels.join(", ")
        ),
    ))
}

/// `_ToolExclusionMiddleware`: hide excluded tools from the model and reject calls to them.
pub struct ToolExclusionMiddleware {
    pub excluded: BTreeSet<String>,
}

impl Middleware for ToolExclusionMiddleware {
    fn name(&self) -> String {
        "_ToolExclusionMiddleware".into()
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        mut req: ModelCall,
        next: Next<'a>,
    ) -> Fut<'a, Result<ModelResult, Fail>> {
        if !self.excluded.is_empty() {
            req.tools.retain(|t| !self.excluded.contains(t.name()));
        }
        next.run(req)
    }
    fn tool_wrapper(&self) -> Option<ToolCallWrapper> {
        let excluded = self.excluded.clone();
        Some(Arc::new(move |req: ToolCallRequest, exec: ToolExecute| {
            let excluded = excluded.clone();
            Box::pin(async move {
                let name = req.tool_call.name.clone();
                if !excluded.contains(&name) {
                    return exec(req).await;
                }
                Ok(ToolOutput::Message(crate::agents::messages::tool_message(
                    format!("Error: {name} is not available."),
                    req.tool_call.id.as_deref().unwrap_or(""),
                    Some(&name),
                    "error",
                )))
            })
        }))
    }
}

/// `_apply_tool_description_overrides`: tools with a profile description replaced.
pub fn apply_tool_description_overrides(
    tools: Vec<ToolRef>,
    profile: &HarnessProfile,
) -> Vec<ToolRef> {
    if profile.tool_description_overrides.is_empty() {
        return tools;
    }
    tools
        .into_iter()
        .map(|t| match profile.tool_description(t.name()) {
            Some(d) => crate::agents::with_description(t, d.to_string()),
            None => t,
        })
        .collect()
}
