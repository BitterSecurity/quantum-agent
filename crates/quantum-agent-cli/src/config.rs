//! `quantum-agent.json`: loading and validation (upstream `langgraph_cli/config.py`
//! `validate_config` / `get_unknown_keys`, adapted to Rust graphs).
//!
//! A graph entry is `"<crate dir>:<function>"` (e.g. `"./my-agent:build_graph"`, `".:build_graph"`,
//! `"./agents:graphs::research"`): the directory of a library crate (relative to the config file)
//! and the path of a public function in it that returns the graph.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use indexmap::IndexMap;
use serde_json::{Map, Value};

/// Keys upstream recognizes, plus `rust_version` (the builder image's Rust version) and `$schema`.
pub const KNOWN_KEYS: &[&str] = &[
    "python_version",
    "node_version",
    "api_version",
    "base_image",
    "image_distro",
    "pip_config_file",
    "pip_installer",
    "source",
    "dependencies",
    "dockerfile_lines",
    "graphs",
    "env",
    "store",
    "auth",
    "encryption",
    "priority",
    "http",
    "webhooks",
    "checkpointer",
    "ui",
    "ui_config",
    "keep_pkg_tools",
    "_INTERNAL_docker_tag",
    "project_root",
    "package",
    // Rust CLI
    "rust_version",
    // JSON Schema reference used by upstream's templates (upstream `validate` warns about it)
    "$schema",
];

pub const DEFAULT_RUST_VERSION: &str = "1";
pub const DEFAULT_IMAGE_DISTRO: &str = "debian";

/// One `graphs` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphSpec {
    /// Crate directory as written (relative to the config file, or absolute).
    pub crate_path: String,
    /// Function path inside the crate (`build_graph`, `graphs::research`).
    pub function: String,
    pub description: Option<String>,
}

/// A Rust function in a crate: `"<crate dir>:<function>"` — `auth.path` (returns a
/// `quantum_agent_api::Auth`), `encryption.path` (`quantum_agent_api::Encryption`), `http.app`
/// (`quantum_agent_api::axum::Router`), `store.index.embed` (an `impl quantum_agent::store::base::Embeddings`,
/// e.g. `quantum_agent_api::embeddings::FnEmbeddings`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeRef {
    pub crate_path: String,
    pub function: String,
}

/// `env`: inline variables or a `.env` file path.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum EnvSpec {
    #[default]
    None,
    Vars(IndexMap<String, String>),
    File(String),
}

/// A validated `quantum-agent.json`.
#[derive(Clone, Debug)]
pub struct Config {
    pub graphs: IndexMap<String, GraphSpec>,
    /// Extra local crate directories to include in Docker builds.
    pub dependencies: Vec<String>,
    pub env: EnvSpec,
    pub dockerfile_lines: Vec<String>,
    /// Runtime-stage base image (`base_image` / `--base-image`).
    pub base_image: Option<String>,
    pub rust_version: String,
    /// `webhooks` (passed to the server as `QUANTUM_AGENT_WEBHOOKS`, through `server_json`).
    #[allow(dead_code)]
    pub webhooks: Option<Value>,
    /// Settings passed to the server as JSON environment variables (`QUANTUM_AGENT_HTTP`,
    /// `QUANTUM_AGENT_STORE`, `QUANTUM_AGENT_CHECKPOINTER`, `QUANTUM_AGENT_AUTH`, `QUANTUM_AGENT_ENCRYPTION`,
    /// `QUANTUM_AGENT_UI`, `QUANTUM_AGENT_UI_CONFIG`), as upstream's `run_server` / image `ENV`s.
    pub server_json: Vec<(String, Value)>,
    /// Code the generated server registers: (role, function).
    pub code: Vec<(String, CodeRef)>,
    /// `ui`: graph id → component file (bundled by upstream's `@langchain/langgraph-ui`).
    pub ui: Option<Value>,
    /// `disable_persistence` (read by `dev`, as upstream's): dev state is not kept.
    pub disable_persistence: bool,
    /// Non-fatal findings (ignored keys), shown by every command.
    pub warnings: Vec<String>,
}

/// Python / JS deployment keys that have no meaning for a Rust project.
const PY_JS_ONLY: &[&str] = &["python_version", "node_version", "source"];
/// Keys accepted and ignored with a warning.
const IGNORED: &[(&str, &str)] = &[
    ("pip_config_file", "pip settings do not apply to Rust builds"),
    ("pip_installer", "pip settings do not apply to Rust builds"),
    ("keep_pkg_tools", "pip settings do not apply to Rust builds"),
    ("api_version", "the server is built from the QuantumAgent sources, not a versioned base image"),
    ("_INTERNAL_docker_tag", "the server is built from the QuantumAgent sources, not a versioned base image"),
    ("priority", "run priority callbacks are not supported by the Rust server"),
];

const LANG_FILE_EXTS: &[&str] = &[".py", ".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".tsx", ".jsx"];

/// Load the raw JSON only (for `validate`, which reports unknown keys next to errors).
pub fn load_raw(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read config file {}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("Invalid JSON in {}: {e}", path.display()))
}

/// Warnings for unrecognized top-level keys, with a close match when there is one
/// (`difflib.get_close_matches` cutoff 0.6).
pub fn unknown_keys(raw: &Value) -> Vec<String> {
    let Some(obj) = raw.as_object() else { return vec![] };
    let mut unknown: Vec<&String> = obj.keys().filter(|k| !KNOWN_KEYS.contains(&k.as_str())).collect();
    unknown.sort();
    unknown
        .into_iter()
        .map(|k| {
            let best = KNOWN_KEYS
                .iter()
                .map(|c| (strsim::normalized_levenshtein(k, c), *c))
                .filter(|(s, _)| *s >= 0.6)
                .max_by(|a, b| a.0.total_cmp(&b.0));
            match best {
                Some((_, c)) => format!("Unknown key '{k}' — did you mean '{c}'?"),
                None => format!("Unknown key '{k}' is not a recognized config field."),
            }
        })
        .collect()
}

/// Split `"<crate dir>:<function>"` at the first single `:` (a `::` belongs to the function path).
pub fn split_graph_path(s: &str) -> Option<(&str, &str)> {
    let b = s.as_bytes();
    (0..b.len())
        .find(|&i| b[i] == b':' && b.get(i + 1) != Some(&b':') && (i == 0 || b[i - 1] != b':'))
        .map(|i| (&s[..i], &s[i + 1..]))
}

fn is_ident(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(ch) if ch == '_' || ch.is_ascii_alphabetic()) && c.all(|ch| ch == '_' || ch.is_ascii_alphanumeric()) && s != "_"
}

fn is_function_path(s: &str) -> bool {
    !s.is_empty() && s.split("::").all(is_ident)
}

fn parse_graph(id: &str, v: &Value) -> Result<GraphSpec, String> {
    let (path, description) = match v {
        Value::String(s) => (s.as_str(), None),
        Value::Object(o) => {
            let p = o.get("path").and_then(Value::as_str).ok_or_else(|| format!("Graph '{id}': an object entry needs a string `path`, e.g. {{\"path\": \"./my-agent:build_graph\"}}"))?;
            (p, o.get("description").and_then(Value::as_str).map(String::from))
        }
        _ => return Err(format!("Graph '{id}' must be a string \"<crate dir>:<function>\" or an object with `path`")),
    };
    let example = "\"./my-agent:build_graph\"";
    let Some((crate_path, function)) = split_graph_path(path) else {
        return Err(format!("Invalid graph path for '{id}': '{path}'. Must be in format '<crate dir>:<function>', e.g. {example}"));
    };
    if LANG_FILE_EXTS.iter().any(|e| crate_path.ends_with(e)) {
        return Err(format!(
            "Graph '{id}' points to a Python/JavaScript file ('{path}'). The Rust CLI serves graphs from Rust crates: \
             use '<crate dir>:<function>', e.g. {example}"
        ));
    }
    if crate_path.trim().is_empty() {
        return Err(format!("Invalid graph path for '{id}': '{path}'. The crate directory is empty (use \".\" for the config directory)"));
    }
    if !is_function_path(function) {
        return Err(format!("Invalid graph function for '{id}': '{function}'. Must be a Rust path like `build_graph` or `graphs::build`"));
    }
    if id.is_empty() {
        return Err("Graph ids must be non-empty".into());
    }
    Ok(GraphSpec { crate_path: crate_path.to_string(), function: function.to_string(), description })
}

fn string_list(obj: &Map<String, Value>, key: &str) -> Result<Vec<String>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(vec![]),
        Some(Value::Array(a)) => a.iter().map(|v| v.as_str().map(String::from).ok_or_else(|| format!("`{key}` must be an array of strings"))).collect(),
        Some(_) => Err(format!("`{key}` must be an array of strings")),
    }
}

/// Validate a parsed config (upstream `validate_config`, Rust rules).
pub fn validate(raw: &Value) -> Result<Config, String> {
    let obj = raw.as_object().ok_or("The config file must contain a JSON object")?;
    let present = |k: &str| obj.get(k).is_some_and(|v| !v.is_null());
    let mut warnings = Vec::new();

    for k in PY_JS_ONLY {
        if present(k) {
            return Err(format!(
                "`{k}` is a Python/JavaScript deployment setting; this is the QuantumAgent CLI. Remove it \
                 (graphs are Rust crates: \"graphs\": {{\"agent\": \"./my-agent:build_graph\"}})"
            ));
        }
    }
    if present("project_root") || present("package") {
        return Err("Top-level `project_root` and `package` are no longer supported. Use `source.root` and `source.package` instead.".into());
    }
    if present("_INTERNAL_docker_tag") && present("api_version") {
        return Err("Cannot specify both _INTERNAL_docker_tag and api_version.".into());
    }
    for (k, why) in IGNORED {
        if present(k) {
            warnings.push(format!("`{k}` is ignored: {why}"));
        }
    }
    // code parts (crate functions) and the JSON settings the server reads
    let mut code: Vec<(String, CodeRef)> = Vec::new();
    let mut server_json: Vec<(String, Value)> = Vec::new();
    for (key, env) in [("auth", "QUANTUM_AGENT_AUTH"), ("encryption", "QUANTUM_AGENT_ENCRYPTION")] {
        if let Some(v) = obj.get(key).filter(|v| !v.is_null()) {
            let o = v.as_object().ok_or_else(|| format!("`{key}` must be an object"))?;
            match o.get("path").filter(|p| !p.is_null()) {
                Some(Value::String(p)) => code.push((key.to_string(), parse_code_ref(&format!("{key}.path"), p)?)),
                Some(_) => return Err(format!("`{key}.path` must be a string \"<crate dir>:<function>\"")),
                None if key == "auth" => {}
                None => return Err("`encryption.path` is required (\"<crate dir>:<function>\" returning a quantum_agent_api::Encryption)".into()),
            }
            server_json.push((env.to_string(), v.clone()));
        }
    }
    if let Some(http) = obj.get("http").filter(|v| !v.is_null()) {
        let h = http.as_object().ok_or("`http` must be an object")?;
        match h.get("app").filter(|v| !v.is_null()) {
            Some(Value::String(a)) => code.push(("http.app".into(), parse_code_ref("http.app", a)?)),
            Some(_) => return Err("`http.app` must be a string \"<crate dir>:<function>\"".into()),
            None => {}
        }
        if let Some(p) = h.get("mount_prefix").and_then(Value::as_str)
            && (!p.starts_with('/') || p == "/noauth" || p.starts_with("/noauth/"))
        {
            return Err(format!("Invalid http.mount_prefix '{p}': must start with '/' and not be /noauth"));
        }
        server_json.push(("QUANTUM_AGENT_HTTP".into(), http.clone()));
    }
    if let Some(store) = obj.get("store").filter(|v| !v.is_null()) {
        let s = store.as_object().ok_or("`store` must be an object")?;
        match s.get("path").filter(|p| !p.is_null()) {
            Some(Value::String(p)) => code.push(("store.path".into(), parse_code_ref("store.path", p)?)),
            Some(_) => return Err("`store.path` must be a string \"<crate dir>:<function>\"".into()),
            None => {}
        }
        if let Some(ix) = s.get("index").filter(|v| !v.is_null()) {
            if !ix.get("dims").and_then(Value::as_u64).is_some_and(|d| d > 0) {
                return Err("`store.index.dims` must be a positive integer".into());
            }
            match ix.get("embed").and_then(Value::as_str) {
                Some(e) if e.starts_with('.') || e.starts_with('/') => code.push(("store.index.embed".into(), parse_code_ref("store.index.embed", e)?)),
                Some(e) if LANG_FILE_EXTS.iter().any(|x| e.contains(&format!("{x}:"))) => {
                    return Err(format!("`store.index.embed` '{e}' points to a Python/JavaScript file; use \"<crate dir>:<function>\" or \"openai:<model>\""));
                }
                Some(e) if e.split_once(':').is_some() => {}
                _ => return Err("`store.index.embed` must be \"<provider>:<model>\" (e.g. \"openai:text-embedding-3-small\") or \"<crate dir>:<function>\"".into()),
            }
        }
        server_json.push(("QUANTUM_AGENT_STORE".into(), store.clone()));
    }
    if let Some(c) = obj.get("checkpointer").filter(|v| !v.is_null()) {
        let o = c.as_object().ok_or("`checkpointer` must be an object")?;
        match o.get("backend").and_then(Value::as_str) {
            None | Some("default") | Some("custom") => {}
            Some("mongo") => return Err("`checkpointer.backend` 'mongo' (the licensed runtime's MongoDB checkpointer) has no Rust implementation; serve a MongoDB checkpointer through `checkpointer.path`".into()),
            Some(b) => return Err(format!("`checkpointer.backend` must be 'default', 'custom' or 'mongo', got '{b}'")),
        }
        match o.get("path").filter(|p| !p.is_null()) {
            Some(Value::String(p)) => code.push(("checkpointer.path".into(), parse_code_ref("checkpointer.path", p)?)),
            Some(_) => return Err("`checkpointer.path` must be a string \"<crate dir>:<function>\"".into()),
            None if o.get("backend").and_then(Value::as_str) == Some("custom") => return Err("`checkpointer.backend` 'custom' requires `path`".into()),
            None => {}
        }
        // `serde` (Python object allow-lists): checked here as the server checks it; the Rust
        // serializer reads foreign objects as JSON and never pickles, so it has no other effect
        if let Some(sd) = o.get("serde").filter(|v| !v.is_null()) {
            let so = sd.as_object().ok_or("`checkpointer.serde` must be an object")?;
            for (k, v) in so {
                let ok = match k.as_str() {
                    "allowed_json_modules" | "allowed_msgpack_modules" => {
                        v.is_null() || *v == Value::Bool(true) || v.as_array().is_some_and(|a| a.iter().all(|m| m.as_array().is_some_and(|p| p.iter().all(Value::is_string))))
                    }
                    "pickle_fallback" => v.is_null() || v.is_boolean(),
                    _ => return Err(format!("`checkpointer.serde`: unknown key `{k}`")),
                };
                if !ok {
                    return Err(format!("`checkpointer.serde.{k}` has an invalid value: {v}"));
                }
            }
        }
        server_json.push(("QUANTUM_AGENT_CHECKPOINTER".into(), c.clone()));
    }
    let ui = obj.get("ui").filter(|v| !v.is_null()).cloned();
    if let Some(u) = &ui {
        if !u.as_object().is_some_and(|m| m.values().all(Value::is_string)) {
            return Err("`ui` must map graph ids to component files, e.g. {\"agent\": \"./src/ui.tsx\"}".into());
        }
        server_json.push(("QUANTUM_AGENT_UI".into(), u.clone()));
        if let Some(uc) = obj.get("ui_config").filter(|v| !v.is_null()) {
            server_json.push(("QUANTUM_AGENT_UI_CONFIG".into(), uc.clone()));
        }
    }

    // graphs
    let graphs_v = obj.get("graphs").and_then(Value::as_object).filter(|g| !g.is_empty());
    let Some(graphs_v) = graphs_v else {
        return Err("No graphs found in config. Add at least one graph, e.g.:\n  \"graphs\": {\n    \"agent\": \"./my-agent:build_graph\"\n  }".into());
    };
    let mut graphs = IndexMap::new();
    for (id, v) in graphs_v {
        graphs.insert(id.clone(), parse_graph(id, v)?);
    }

    // dependencies: local crate directories only
    let dependencies = string_list(obj, "dependencies")?;
    for d in &dependencies {
        if !(d.starts_with('.') || d.starts_with('/')) {
            return Err(format!(
                "Invalid dependency '{d}'. In the Rust CLI, `dependencies` lists local crate directories (\"./my-crate\"); \
                 add crates.io/git dependencies to your crate's Cargo.toml."
            ));
        }
    }

    let env = match obj.get("env") {
        None | Some(Value::Null) => EnvSpec::None,
        Some(Value::String(s)) => EnvSpec::File(s.clone()),
        Some(Value::Object(m)) => {
            let mut vars = IndexMap::new();
            for (k, v) in m {
                let s = match v {
                    Value::String(s) => s.clone(),
                    Value::Number(_) | Value::Bool(_) => v.to_string(),
                    _ => return Err(format!("`env.{k}` must be a string")),
                };
                vars.insert(k.clone(), s);
            }
            EnvSpec::Vars(vars)
        }
        Some(_) => return Err("`env` must be a path to a .env file or an object of variables".into()),
    };

    let dockerfile_lines = string_list(obj, "dockerfile_lines")?;

    let image_distro = match obj.get("image_distro") {
        None | Some(Value::Null) => DEFAULT_IMAGE_DISTRO.to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("`image_distro` must be a string".into()),
    };
    match image_distro.as_str() {
        "debian" | "bookworm" => {}
        "bullseye" => return Err("Bullseye images were deprecated in version 0.4.13. Please use 'bookworm' or 'debian' instead.".into()),
        "wolfi" => return Err("image_distro 'wolfi' is not supported by the Rust CLI (the binary is built on Debian bookworm). Use 'debian'.".into()),
        other => return Err(format!("Invalid image_distro: '{other}'. Must be one of: 'debian', 'bookworm'.")),
    }

    let base_image = match obj.get("base_image") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("`base_image` must be a string".into()),
    };

    let rust_version = match obj.get("rust_version") {
        None | Some(Value::Null) => DEFAULT_RUST_VERSION.to_string(),
        Some(Value::String(s)) => {
            let ok = !s.is_empty() && s.split('.').count() <= 3 && s.split('.').all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
            if !ok {
                return Err(format!("Invalid rust_version: '{s}'. Use 'major', 'major.minor' or 'major.minor.patch', e.g. \"1.85\""));
            }
            s.clone()
        }
        Some(_) => return Err("`rust_version` must be a string, e.g. \"1.85\"".into()),
    };

    let webhooks = obj.get("webhooks").filter(|v| !v.is_null()).cloned();
    if webhooks.as_ref().is_some_and(|w| !w.is_object()) {
        return Err("`webhooks` must be an object".into());
    }

    if let Some(w) = &webhooks {
        server_json.push(("QUANTUM_AGENT_WEBHOOKS".into(), w.clone()));
    }
    let disable_persistence = obj.get("disable_persistence").and_then(Value::as_bool).unwrap_or(false);
    Ok(Config { graphs, dependencies, env, dockerfile_lines, base_image, rust_version, webhooks, server_json, code, ui, disable_persistence, warnings })
}

/// `"<crate dir>:<function>"` of a code setting.
pub fn parse_code_ref(what: &str, s: &str) -> Result<CodeRef, String> {
    let example = "\"./my-crate:my_function\"";
    let Some((crate_path, function)) = split_graph_path(s) else {
        return Err(format!("Invalid {what} '{s}'. Must be in format '<crate dir>:<function>', e.g. {example}"));
    };
    if LANG_FILE_EXTS.iter().any(|e| crate_path.ends_with(e)) {
        return Err(format!("{what} '{s}' points to a Python/JavaScript file. The Rust CLI loads Rust crates: use '<crate dir>:<function>', e.g. {example}"));
    }
    if crate_path.trim().is_empty() || !is_function_path(function) {
        return Err(format!("Invalid {what} '{s}'. Must be in format '<crate dir>:<function>', e.g. {example}"));
    }
    Ok(CodeRef { crate_path: crate_path.into(), function: function.into() })
}

impl Config {
    /// Environment variables from `env` (a `.env` file is read relative to `config_dir`).
    pub fn env_vars(&self, config_dir: &Path) -> Result<Vec<(String, String)>> {
        match &self.env {
            EnvSpec::None => Ok(vec![]),
            EnvSpec::Vars(v) => Ok(v.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
            EnvSpec::File(f) => {
                let path = config_dir.join(f);
                let iter = dotenvy::from_path_iter(&path).with_context(|| format!("cannot read env file {}", path.display()))?;
                let mut out = Vec::new();
                for item in iter {
                    out.push(item.with_context(|| format!("invalid env file {}", path.display()))?);
                }
                Ok(out)
            }
        }
    }

    /// The env file path, when `env` is one.
    pub fn env_file(&self, config_dir: &Path) -> Option<PathBuf> {
        match &self.env {
            EnvSpec::File(f) => Some(config_dir.join(f)),
            _ => None,
        }
    }

    /// `(name, JSON)` environment variables the server reads its `quantum-agent.json` settings from.
    pub fn server_env(&self) -> Vec<(String, String)> {
        self.server_json.iter().map(|(k, v)| (k.clone(), v.to_string())).collect()
    }

    /// `LANGSERVE_GRAPHS`-style map of graph ids to their specs.
    pub fn graphs_json(&self) -> Value {
        Value::Object(self.graphs.iter().map(|(id, g)| (id.clone(), Value::String(format!("{}:{}", g.crate_path, g.function)))).collect())
    }
}

/// Fail on an invalid config path the way upstream's click option does.
pub fn resolve_config_path(p: &Path) -> Result<PathBuf> {
    if !p.is_file() {
        bail!("Invalid value for '--config' / '-c': Path '{}' does not exist.", p.display());
    }
    Ok(std::fs::canonicalize(p)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ok(v: Value) -> Config {
        validate(&v).unwrap()
    }
    fn err(v: Value) -> String {
        validate(&v).unwrap_err()
    }

    #[test]
    fn minimal_config() {
        let c = ok(json!({"graphs": {"agent": ".:build_graph"}}));
        assert_eq!(c.graphs["agent"], GraphSpec { crate_path: ".".into(), function: "build_graph".into(), description: None });
        assert_eq!(c.env, EnvSpec::None);
        assert_eq!(c.rust_version, "1");
        assert!(c.warnings.is_empty());
    }

    #[test]
    fn graph_paths() {
        let c = ok(json!({"graphs": {
            "a": "./my-agent:build_graph",
            "b": {"path": "./agents:graphs::research", "description": "Research"},
            "c": "/abs/crate:mod_a::mod_b::f"
        }}));
        assert_eq!(c.graphs["a"].crate_path, "./my-agent");
        assert_eq!(c.graphs["b"].function, "graphs::research");
        assert_eq!(c.graphs["b"].description.as_deref(), Some("Research"));
        assert_eq!(c.graphs["c"].crate_path, "/abs/crate");
        assert_eq!(c.graphs["c"].function, "mod_a::mod_b::f");
        assert_eq!(c.graphs_json(), json!({"a": "./my-agent:build_graph", "b": "./agents:graphs::research", "c": "/abs/crate:mod_a::mod_b::f"}));
    }

    #[test]
    fn graph_path_errors() {
        assert!(err(json!({})).starts_with("No graphs found in config"));
        assert!(err(json!({"graphs": {}})).starts_with("No graphs found in config"));
        assert!(err(json!({"graphs": {"a": "./agent.py:graph"}})).contains("Python/JavaScript file"));
        assert!(err(json!({"graphs": {"a": "./src/graph.ts:graph"}})).contains("Python/JavaScript file"));
        assert!(err(json!({"graphs": {"a": "./crate"}})).contains("'<crate dir>:<function>'"));
        assert!(err(json!({"graphs": {"a": "./crate:"}})).contains("Invalid graph function"));
        assert!(err(json!({"graphs": {"a": "./crate:build-graph"}})).contains("Invalid graph function"));
        assert!(err(json!({"graphs": {"a": "./crate:a:::b"}})).contains("Invalid graph function"));
        assert!(err(json!({"graphs": {"a": ":f"}})).contains("crate directory is empty"));
        assert!(err(json!({"graphs": {"a": 3}})).contains("must be a string"));
        assert!(err(json!({"graphs": {"a": {"description": "x"}}})).contains("needs a string `path`"));
    }

    #[test]
    fn split_at_first_single_colon() {
        assert_eq!(split_graph_path("./x:f"), Some(("./x", "f")));
        assert_eq!(split_graph_path("./x:a::b"), Some(("./x", "a::b")));
        assert_eq!(split_graph_path("a::b"), None);
        assert_eq!(split_graph_path("./x"), None);
    }

    #[test]
    fn env_dict_or_file() {
        let c = ok(json!({"graphs": {"a": ".:f"}, "env": {"A": "1", "B": 2, "C": true}}));
        let EnvSpec::Vars(v) = &c.env else { panic!() };
        assert_eq!(v["A"], "1");
        assert_eq!(v["B"], "2");
        assert_eq!(v["C"], "true");
        assert_eq!(ok(json!({"graphs": {"a": ".:f"}, "env": ".env"})).env, EnvSpec::File(".env".into()));
        assert!(err(json!({"graphs": {"a": ".:f"}, "env": [1]})).contains("`env` must be"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "env": {"A": [1]}})).contains("`env.A` must be a string"));
    }

    #[test]
    fn env_file_is_read() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join(".env"), "# comment\nA=1\nB=\"two words\"\n").unwrap();
        let c = ok(json!({"graphs": {"a": ".:f"}, "env": ".env"}));
        assert_eq!(c.env_vars(d.path()).unwrap(), vec![("A".to_string(), "1".to_string()), ("B".to_string(), "two words".to_string())]);
        let missing = ok(json!({"graphs": {"a": ".:f"}, "env": "nope.env"}));
        assert!(missing.env_vars(d.path()).is_err());
    }

    #[test]
    fn python_and_js_settings_are_rejected() {
        for k in ["python_version", "node_version"] {
            assert!(err(json!({"graphs": {"a": ".:f"}, k: "3.11"})).contains("Python/JavaScript deployment setting"));
        }
        assert!(err(json!({"graphs": {"a": ".:f"}, "source": {"kind": "uv"}})).contains("Python/JavaScript"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "project_root": ".."})).contains("no longer supported"));
    }

    #[test]
    fn code_settings() {
        assert!(err(json!({"graphs": {"a": ".:f"}, "auth": {"path": "./auth.py:auth"}})).contains("Python/JavaScript"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "encryption": {"path": "./e.py:e"}})).contains("Python/JavaScript"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "http": {"app": "./app.py:app"}})).contains("Python/JavaScript"));
        let c = ok(json!({"graphs": {"a": ".:f"}, "auth": {"path": "./sec:auth", "disable_studio_auth": true}, "encryption": {"path": ".:enc"},
                          "http": {"app": "./web:routes::app", "cors": {}}, "store": {"index": {"dims": 4, "embed": "./emb:embed"}}}));
        assert_eq!(c.code.len(), 4);
        assert_eq!(c.code[2], ("http.app".to_string(), CodeRef { crate_path: "./web".into(), function: "routes::app".into() }));
        let env: Vec<String> = c.server_env().into_iter().map(|(k, _)| k).collect();
        assert_eq!(env, ["QUANTUM_AGENT_AUTH", "QUANTUM_AGENT_ENCRYPTION", "QUANTUM_AGENT_HTTP", "QUANTUM_AGENT_STORE"]);
        assert!(c.warnings.is_empty());
        assert!(ok(json!({"graphs": {"a": ".:f"}, "store": {"index": {"dims": 4, "embed": "openai:text-embedding-3-small"}}})).code.is_empty());
        assert!(err(json!({"graphs": {"a": ".:f"}, "store": {"index": {"dims": 4, "embed": "./e.py:f"}}})).contains("Python"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "checkpointer": {"backend": "mongo"}})).contains("no Rust implementation"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "checkpointer": {"backend": "custom"}})).contains("requires `path`"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "checkpointer": {"path": "./c.py:saver"}})).contains("Python"));
        let c = ok(json!({"graphs": {"a": ".:f"}, "checkpointer": {"backend": "custom", "path": "./db:saver"}, "store": {"path": "./db:store::open"}}));
        assert_eq!(c.code, [("store.path".to_string(), CodeRef { crate_path: "./db".into(), function: "store::open".into() }),
                            ("checkpointer.path".to_string(), CodeRef { crate_path: "./db".into(), function: "saver".into() })]);
        assert!(err(json!({"graphs": {"a": ".:f"}, "http": {"mount_prefix": "api"}})).contains("mount_prefix"));
    }

    #[test]
    fn ignored_settings_warn() {
        let c = ok(json!({"graphs": {"a": ".:f"}, "api_version": "0.8", "pip_installer": "uv", "checkpointer": {"ttl": {}, "serde": {}}}));
        assert_eq!(c.warnings.len(), 2, "{:?}", c.warnings);
    }

    #[test]
    fn dependencies_are_local_dirs() {
        let c = ok(json!({"graphs": {"a": ".:f"}, "dependencies": [".", "./shared", "/abs/crate"]}));
        assert_eq!(c.dependencies.len(), 3);
        assert!(err(json!({"graphs": {"a": ".:f"}, "dependencies": ["langchain_openai"]})).contains("Cargo.toml"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "dependencies": "."})).contains("array of strings"));
    }

    #[test]
    fn distro_and_versions() {
        ok(json!({"graphs": {"a": ".:f"}, "image_distro": "bookworm"}));
        ok(json!({"graphs": {"a": ".:f"}, "image_distro": "debian"}));
        assert!(err(json!({"graphs": {"a": ".:f"}, "image_distro": "bullseye"})).contains("deprecated"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "image_distro": "wolfi"})).contains("not supported"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "image_distro": "alpine"})).contains("Invalid image_distro"));
        assert_eq!(ok(json!({"graphs": {"a": ".:f"}, "rust_version": "1.85"})).rust_version, "1.85");
        assert!(err(json!({"graphs": {"a": ".:f"}, "rust_version": "1.x"})).contains("Invalid rust_version"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "rust_version": "1.2.3.4"})).contains("Invalid rust_version"));
    }

    #[test]
    fn dockerfile_lines_and_webhooks() {
        let c = ok(json!({"graphs": {"a": ".:f"}, "dockerfile_lines": ["RUN echo hi"], "webhooks": {"url": {"disable_loopback": false}}}));
        assert_eq!(c.dockerfile_lines, ["RUN echo hi"]);
        assert!(c.webhooks.is_some());
        assert!(err(json!({"graphs": {"a": ".:f"}, "dockerfile_lines": [1]})).contains("array of strings"));
        assert!(err(json!({"graphs": {"a": ".:f"}, "webhooks": "x"})).contains("`webhooks` must be an object"));
    }

    #[test]
    fn unknown_keys_suggest_close_matches() {
        let w = unknown_keys(&json!({"graphs": {}, "graph": {}, "dependecies": [], "zzz": 1}));
        assert_eq!(
            w,
            [
                "Unknown key 'dependecies' — did you mean 'dependencies'?",
                "Unknown key 'graph' — did you mean 'graphs'?",
                "Unknown key 'zzz' is not a recognized config field."
            ]
        );
        assert!(unknown_keys(&json!({"graphs": {}, "rust_version": "1", "$schema": "https://langgra.ph/schema.json"})).is_empty());
    }
}
