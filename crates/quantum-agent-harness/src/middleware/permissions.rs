//! Filesystem permissions (`FilesystemPermission` and its helpers in
//! `deepagents/middleware/filesystem.py`, `deepagents/middleware/_fs_interrupt.py`): ordered
//! allow / deny / interrupt rules over `read` and `write` operations and absolute path globs
//! (wcmatch `BRACE | GLOBSTAR`). The filesystem tools refuse denied calls and drop denied results;
//! interrupt rules become `interrupt_on` entries (with a `when` predicate) for
//! `HumanInTheLoopMiddleware`. Paths are also checked through their symlink-resolved target
//! (`Backend::real_path`).

use std::collections::HashMap;
use std::sync::Arc;

use quantum_agent::prelude::*;
use serde_json::Value;

use crate::agents::hitl::{InterruptOn, WhenFn};
use crate::backends::utils::{GlobMatcher, validate_path};
use crate::backends::{BackendCx, BackendRef, FileInfo, GrepMatch};
use quantum_agent::errors::fail;
use quantum_agent::pycompat;

/// One access rule (`FilesystemPermission`).
#[derive(Clone, Debug, PartialEq)]
pub struct FilesystemPermission {
    /// `"read"` / `"write"`.
    pub operations: Vec<String>,
    /// Absolute path globs.
    pub paths: Vec<String>,
    /// `"allow"` (default), `"deny"` or `"interrupt"`.
    pub mode: String,
}

impl FilesystemPermission {
    /// `__post_init__`: paths are absolute, without `..` or `~` components.
    pub fn new(operations: &[&str], paths: &[&str], mode: &str) -> Result<Self, Fail> {
        for p in paths {
            if !p.starts_with('/') {
                return Err(fail(
                    "ValueError",
                    format!(
                        "Permission path must start with '/': {}",
                        pycompat::py_repr(&Value::String((*p).into()))
                    ),
                ));
            }
            let parts: Vec<&str> = p.split(['/', '\\']).collect();
            if parts.contains(&"..") {
                return Err(fail(
                    "ValueError",
                    format!(
                        "Permission path must not contain '..': {}",
                        pycompat::py_repr(&Value::String((*p).into()))
                    ),
                ));
            }
            if parts.contains(&"~") {
                return Err(fail(
                    "NotImplementedError",
                    format!(
                        "Permission path must not contain '~': {}",
                        pycompat::py_repr(&Value::String((*p).into()))
                    ),
                ));
            }
        }
        Ok(FilesystemPermission {
            operations: operations.iter().map(|s| s.to_string()).collect(),
            paths: paths.iter().map(|s| s.to_string()).collect(),
            mode: mode.to_string(),
        })
    }
}

pub type Rules = Arc<Vec<FilesystemPermission>>;

/// `wcglob.globmatch(path, pattern, flags=BRACE | GLOBSTAR)` for absolute paths.
pub fn globmatch(path: &str, pattern: &str) -> bool {
    GlobMatcher::new(pattern)
        .map(|m| m.matches(path.trim_start_matches('/')))
        .unwrap_or(false)
}

/// `_check_fs_permission`: the first rule for the operation whose pattern matches decides.
pub fn check_fs_permission<'a>(rules: &'a [FilesystemPermission], op: &str, path: &str) -> &'a str {
    for r in rules {
        if !r.operations.iter().any(|o| o == op) {
            continue;
        }
        if r.paths.iter().any(|p| globmatch(path, p)) {
            return &r.mode;
        }
    }
    "allow"
}

/// `_GLOB_WILDCARD_CHARS`.
const WILDCARD: [char; 4] = ['*', '?', '[', '{'];

fn posix_parts(p: &str) -> Vec<String> {
    let s = p.replace('\\', "/");
    let mut parts: Vec<String> = Vec::new();
    if s.starts_with('/') {
        parts.push("/".into());
    }
    parts.extend(
        s.split('/')
            .filter(|x| !x.is_empty() && *x != ".")
            .map(String::from),
    );
    parts
}

fn join_parts(parts: &[String]) -> String {
    match parts.split_first() {
        None => ".".into(),
        Some((h, rest)) if h == "/" => format!("/{}", rest.join("/")),
        _ => parts.join("/"),
    }
}

/// `_glob_anchor`: the longest wildcard-free leading directory, `/` if none.
pub fn glob_anchor(pattern: &str) -> String {
    let parts = posix_parts(pattern);
    let safe: Vec<String> = parts
        .into_iter()
        .take_while(|p| !p.contains(WILDCARD))
        .collect();
    if safe.is_empty() {
        "/".into()
    } else {
        join_parts(&safe)
    }
}

/// `PurePosixPath(a).is_relative_to(b)`.
fn is_relative_to(a: &str, b: &str) -> bool {
    let (pa, pb) = (posix_parts(a), posix_parts(b));
    pa.len() >= pb.len() && pa[..pb.len()] == pb[..]
}

/// `_paths_overlap`: one subtree contains the other (component-wise); `/` overlaps everything.
pub fn paths_overlap(call: &str, anchor: &str) -> bool {
    posix_parts(call) == posix_parts(anchor)
        || is_relative_to(call, anchor)
        || is_relative_to(anchor, call)
}

/// `_resolve_real_path`: the path an operation would touch through symlinks.
pub fn resolve_real_path(backend: &BackendRef, path: &str) -> Result<String, String> {
    let r = backend.real_path(path)?;
    if r == path {
        return Ok(r);
    }
    validate_path(&r)
}

/// `_permission_error`.
pub fn permission_error(
    rules: &[FilesystemPermission],
    op: &str,
    backend: &BackendRef,
    path: &str,
) -> Option<String> {
    if check_fs_permission(rules, op, path) == "deny" {
        return Some(format!("Error: permission denied for {op} on {path}"));
    }
    resolved_permission_error(rules, op, backend, path)
}

/// `_resolved_permission_error`.
pub fn resolved_permission_error(
    rules: &[FilesystemPermission],
    op: &str,
    backend: &BackendRef,
    path: &str,
) -> Option<String> {
    if rules.is_empty() {
        return None;
    }
    let Ok(real) = resolve_real_path(backend, path) else {
        return Some(format!("Error: cannot resolve {path}"));
    };
    if real != path && check_fs_permission(rules, op, &real) == "deny" {
        return Some(format!(
            "Error: permission denied for {op} on {path} (resolves to {real})"
        ));
    }
    None
}

/// `_is_denied`.
fn is_denied(
    rules: &[FilesystemPermission],
    op: &str,
    path: &str,
    backend: Option<&BackendRef>,
    scope: Option<&[String]>,
) -> bool {
    if check_fs_permission(rules, op, path) == "deny" {
        return true;
    }
    let mut cands = vec![path.to_string()];
    if let Some(b) = backend {
        let Ok(real) = resolve_real_path(b, path) else {
            return true;
        };
        if path.ends_with('/') {
            cands.push(format!("{}/", real.trim_end_matches('/')));
            cands.push(real);
        } else {
            cands.push(real);
        }
    }
    if cands[1..]
        .iter()
        .any(|p| check_fs_permission(rules, op, p) == "deny")
    {
        return true;
    }
    match scope {
        None => false,
        Some(roots) => cands.iter().any(|p| {
            check_fs_permission(rules, op, p) == "interrupt"
                && !roots.iter().any(|r| is_relative_to(p, r))
        }),
    }
}

/// `_bulk_scope`: the roots a bulk call's interrupt decision covered (`None` without interrupt
/// read rules).
pub fn bulk_scope(
    rules: &[FilesystemPermission],
    backend: &BackendRef,
    path: &str,
    pattern: Option<&str>,
) -> Option<Vec<String>> {
    if !rules
        .iter()
        .any(|r| r.mode == "interrupt" && r.operations.iter().any(|o| o == "read"))
    {
        return None;
    }
    let mut scope = vec![path.to_string()];
    if let Ok(r) = resolve_real_path(backend, path) {
        scope.push(r);
    }
    if let Some(p) = pattern {
        let posix = p.replace('\\', "/");
        if posix.starts_with('/') {
            scope.push(glob_anchor(p));
        } else if posix.split('/').any(|x| x == "..") {
            scope.push("/".into());
        }
    }
    Some(scope)
}

/// `_filter_file_infos_by_permission` (memoized per path).
pub fn filter_infos(
    rules: &[FilesystemPermission],
    infos: Vec<FileInfo>,
    backend: &BackendRef,
    scope: Option<&[String]>,
) -> Vec<FileInfo> {
    if rules.is_empty() {
        return infos;
    }
    let mut cache: HashMap<String, bool> = HashMap::new();
    infos
        .into_iter()
        .filter(|f| {
            !*cache
                .entry(f.path.clone())
                .or_insert_with(|| is_denied(rules, "read", &f.path, Some(backend), scope))
        })
        .collect()
}

/// `_filter_grep_matches_by_permission`.
pub fn filter_grep(
    rules: &[FilesystemPermission],
    matches: Vec<GrepMatch>,
    backend: &BackendRef,
    scope: Option<&[String]>,
) -> Vec<GrepMatch> {
    if rules.is_empty() {
        return matches;
    }
    let mut cache: HashMap<String, bool> = HashMap::new();
    matches
        .into_iter()
        .filter(|m| {
            !*cache
                .entry(m.path.clone())
                .or_insert_with(|| is_denied(rules, "read", &m.path, Some(backend), scope))
        })
        .collect()
}

/// `_wildcard_delete_overlap`.
fn wildcard_delete_overlap(pattern: &str, anchor: &str, target: &str) -> bool {
    if anchor == "/" {
        return true;
    }
    if globmatch(target, pattern) {
        return true;
    }
    if is_relative_to(anchor, target) {
        return true;
    }
    if !is_relative_to(target, anchor) {
        return false;
    }
    let (ap, pp) = (posix_parts(anchor), posix_parts(pattern));
    let suffix = &pp[ap.len().min(pp.len())..];
    if suffix.len() != 1 || suffix[0].contains("**") {
        return true;
    }
    let tp = posix_parts(target);
    (ap.len()..tp.len()).any(|depth| globmatch(&join_parts(&tp[..depth]), pattern))
}

/// `_find_delete_deny_patterns`.
fn delete_deny_patterns(
    rules: &[FilesystemPermission],
    target: &str,
    has_descendants: bool,
) -> Vec<String> {
    if !has_descendants {
        // `_find_delete_deny_patterns_for_leaf`: first matching write rule wins
        for r in rules {
            if !r.operations.iter().any(|o| o == "write") {
                continue;
            }
            let matched: Vec<String> = r
                .paths
                .iter()
                .filter(|p| globmatch(target, p))
                .cloned()
                .collect();
            if matched.is_empty() {
                continue;
            }
            return if r.mode == "deny" {
                matched
            } else {
                Vec::new()
            };
        }
        return Vec::new();
    }
    let mut denying: Vec<String> = Vec::new();
    for r in rules {
        if r.mode != "deny" || !r.operations.iter().any(|o| o == "write") {
            continue;
        }
        for p in &r.paths {
            if denying.contains(p) {
                continue;
            }
            let anchor = glob_anchor(p);
            let overlaps = if p.contains(WILDCARD) {
                wildcard_delete_overlap(p, &anchor, target)
            } else {
                paths_overlap(target, &anchor)
            };
            if overlaps {
                denying.push(p.clone());
            }
        }
    }
    denying
}

/// `_delete_permission_error`.
pub fn delete_permission_error(
    rules: &[FilesystemPermission],
    backend: &BackendRef,
    path: &str,
    has_descendants: bool,
) -> Option<String> {
    let d = delete_deny_patterns(rules, path, has_descendants);
    if !d.is_empty() {
        return Some(format!(
            "Error: permission denied for write on {path} (matches deny rule(s): {})",
            d.join(", ")
        ));
    }
    if rules.is_empty() {
        return None;
    }
    let Ok(real) = resolve_real_path(backend, path) else {
        return Some(format!("Error: cannot resolve {path}"));
    };
    if real != path && !delete_deny_patterns(rules, &real, has_descendants).is_empty() {
        return Some(format!(
            "Error: permission denied for write on {path} (resolves to {real})"
        ));
    }
    None
}

/// `_delete_target_may_have_descendants`.
pub async fn delete_target_may_have_descendants(
    backend: &BackendRef,
    cx: &mut BackendCx,
    target: &str,
    configured: bool,
) -> Result<bool, Fail> {
    if !configured {
        return Ok(false);
    }
    let ls = backend.ls(cx, target).await?;
    if let Some(e) = &ls.error {
        return Ok(!e.contains("not_a_directory"));
    }
    if ls.entries.as_ref().is_some_and(|e| !e.is_empty()) {
        return Ok(true);
    }
    let parent = {
        let parts = posix_parts(target);
        if parts.len() <= 1 {
            join_parts(&parts)
        } else {
            join_parts(&parts[..parts.len() - 1])
        }
    };
    let p = backend.ls(cx, &parent).await?;
    // `_leaf_from_parent_listing`
    if p.error.is_some() {
        return Ok(true);
    }
    let t = target.trim_end_matches('/');
    let m: Vec<&FileInfo> = p
        .entries
        .as_deref()
        .unwrap_or_default()
        .iter()
        .filter(|e| e.path.trim_end_matches('/') == t)
        .collect();
    if m.is_empty() {
        return Ok(true);
    }
    Ok(m.iter().any(|e| e.is_dir))
}

/// `_all_paths_scoped_to_routes`: every rule path is under one of the composite's routes.
pub fn all_paths_scoped_to_routes(
    rules: &[FilesystemPermission],
    route_prefixes: &[String],
) -> bool {
    if route_prefixes.is_empty() {
        return false;
    }
    rules.iter().all(|r| {
        r.paths
            .iter()
            .all(|p| route_prefixes.iter().any(|x| p.starts_with(x.as_str())))
    })
}

/// `_FS_TOOL_PATH_ARGS`: tool -> (operation, path argument, bulk, pattern argument).
const FS_TOOL_PATH_ARGS: [(&str, &str, &str, bool, Option<&str>); 7] = [
    ("ls", "read", "path", true, None),
    ("read_file", "read", "file_path", false, None),
    ("write_file", "write", "file_path", false, None),
    ("edit_file", "write", "file_path", false, None),
    ("delete", "write", "file_path", true, None),
    ("glob", "read", "path", true, Some("pattern")),
    ("grep", "read", "path", true, None),
];

/// `_candidate_paths`.
fn candidates(backend: Option<&BackendRef>, normalized: &str) -> Vec<String> {
    match backend {
        None => vec![normalized.to_string()],
        Some(b) => match resolve_real_path(b, normalized) {
            Ok(r) => vec![normalized.to_string(), r],
            Err(_) => Vec::new(),
        },
    }
}

/// `_build_interrupt_on_from_permissions`: an `interrupt_on` entry with a `when` predicate for
/// each filesystem tool an interrupt rule can reach.
pub fn build_interrupt_on_from_permissions(
    rules: &[FilesystemPermission],
    backend: Option<BackendRef>,
) -> Vec<(String, InterruptOn)> {
    if !rules.iter().any(|r| r.mode == "interrupt") {
        return Vec::new();
    }
    let rules: Rules = Arc::new(rules.to_vec());
    let mut out = Vec::new();
    for (tool, op, arg, bulk, pattern_arg) in FS_TOOL_PATH_ARGS {
        if !rules
            .iter()
            .any(|r| r.mode == "interrupt" && r.operations.iter().any(|o| o == op))
        {
            continue;
        }
        let rules = rules.clone();
        let backend = backend.clone();
        let when: WhenFn = if !bulk {
            Arc::new(move |args: &Value| {
                let Some(raw) = args.get(arg).and_then(Value::as_str) else {
                    return false;
                };
                let Ok(n) = validate_path(raw) else {
                    return false;
                };
                let d: Vec<&str> = candidates(backend.as_ref(), &n)
                    .iter()
                    .map(|p| check_fs_permission(&rules, op, p))
                    .collect();
                d.contains(&"interrupt") && !d.contains(&"deny")
            })
        } else {
            let anchors: Vec<String> = rules
                .iter()
                .filter(|r| r.mode == "interrupt" && r.operations.iter().any(|o| o == op))
                .flat_map(|r| r.paths.iter().map(|p| glob_anchor(p)))
                .collect();
            Arc::new(move |args: &Value| {
                if anchors.is_empty() {
                    return false;
                }
                let raw = match args.get(arg) {
                    None | Some(Value::Null) => return true,
                    Some(Value::String(s)) => s.clone(),
                    Some(_) => return false,
                };
                let Ok(mut n) = validate_path(&raw) else {
                    return false;
                };
                if n == "/." {
                    n = "/".into();
                }
                if candidates(backend.as_ref(), &n)
                    .iter()
                    .any(|root| anchors.iter().any(|a| paths_overlap(root, a)))
                {
                    return true;
                }
                if let Some(pa) = pattern_arg
                    && let Some(rp) = args.get(pa).and_then(Value::as_str)
                {
                    // `_bulk_pattern_fires`
                    let posix = rp.replace('\\', "/");
                    if posix.starts_with('/') {
                        return anchors.iter().any(|a| paths_overlap(&glob_anchor(rp), a));
                    }
                    return posix.split('/').any(|x| x == "..");
                }
                false
            })
        };
        let mut io = InterruptOn::all();
        io.when = Some(when);
        out.push((tool.to_string(), io));
    }
    out
}

/// `_merge_fs_interrupt_on`: the filesystem entries, then the caller's (which win per tool).
pub fn merge_fs_interrupt_on(
    fs: Vec<(String, InterruptOn)>,
    user: Option<Vec<(String, InterruptOn)>>,
) -> Option<Vec<(String, InterruptOn)>> {
    let user = user.unwrap_or_default();
    if fs.is_empty() && user.is_empty() {
        return None;
    }
    let mut merged = fs;
    for (k, v) in user {
        match merged.iter_mut().find(|(n, _)| *n == k) {
            Some(slot) => slot.1 = v,
            None => merged.push((k, v)),
        }
    }
    Some(merged)
}
