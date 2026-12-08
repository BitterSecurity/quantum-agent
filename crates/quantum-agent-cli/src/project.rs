//! Resolving a `quantum-agent.json` against the crates on disk, generating the server crate that
//! serves its graphs, and staging a Docker build context.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use indexmap::IndexMap;

use crate::config::Config;
use crate::source::Source;

/// Name of the generated server package and binary.
pub const SERVER_BIN: &str = "quantum-agent-server";
/// Directory (next to `quantum-agent.json`) for generated files, as upstream's `.langgraph_api`.
pub const WORK_DIR: &str = ".quantum-agent";
/// Directory names never copied into a Docker context.
const EXCLUDED: &[&str] = &["target", ".git", WORK_DIR, "node_modules", ".venv", "__pycache__", ".idea", ".vscode"];

/// A crate's manifest facts the CLI needs.
#[derive(Clone, Debug)]
pub struct CrateInfo {
    pub package: String,
    pub has_lib: bool,
    pub path_deps: Vec<PathBuf>,
    /// Uses `workspace = true` inheritance.
    pub inherits_workspace: bool,
}

fn dep_tables(doc: &toml::Table) -> Vec<&toml::Table> {
    let mut out = Vec::new();
    for k in ["dependencies", "build-dependencies"] {
        if let Some(t) = doc.get(k).and_then(toml::Value::as_table) {
            out.push(t);
        }
    }
    if let Some(targets) = doc.get("target").and_then(toml::Value::as_table) {
        for t in targets.values().filter_map(toml::Value::as_table) {
            for k in ["dependencies", "build-dependencies"] {
                if let Some(d) = t.get(k).and_then(toml::Value::as_table) {
                    out.push(d);
                }
            }
        }
    }
    out
}

/// Read `dir/Cargo.toml`.
pub fn read_crate(dir: &Path) -> Result<CrateInfo> {
    let manifest = dir.join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest).with_context(|| format!("no Cargo.toml in {} (a graph path names a crate directory)", dir.display()))?;
    let doc: toml::Table = toml::from_str(&text).with_context(|| format!("invalid {}", manifest.display()))?;
    let pkg = doc.get("package").and_then(toml::Value::as_table).with_context(|| format!("{} has no [package] (workspace roots cannot be graph crates)", manifest.display()))?;
    let package = pkg.get("name").and_then(toml::Value::as_str).with_context(|| format!("{} has no package name", manifest.display()))?.to_string();
    let has_lib = doc.contains_key("lib") || dir.join("src/lib.rs").is_file();
    let mut path_deps = Vec::new();
    let mut inherits_workspace = pkg.values().any(|v| v.as_table().is_some_and(|t| t.get("workspace").and_then(toml::Value::as_bool) == Some(true)));
    for table in dep_tables(&doc) {
        for (key, spec) in table {
            let Some(t) = spec.as_table() else { continue };
            if t.get("workspace").and_then(toml::Value::as_bool) == Some(true) {
                inherits_workspace = true;
            }
            if let Some(p) = t.get("path").and_then(toml::Value::as_str) {
                let d = dir.join(p);
                let d = std::fs::canonicalize(&d).with_context(|| format!("{}: path dependency `{key}` not found at {}", manifest.display(), d.display()))?;
                path_deps.push(d);
            }
        }
    }
    Ok(CrateInfo { package, has_lib, path_deps, inherits_workspace })
}

/// A graph resolved to its crate.
#[derive(Clone, Debug)]
pub struct ResolvedGraph {
    pub id: String,
    /// Dependency alias of its crate in the server crate (`lg_crate_N`).
    pub alias: String,
    pub function: String,
    pub description: Option<String>,
}

/// A code setting (`auth`, `encryption`, `http.app`, `store.index.embed`) resolved to its crate.
#[derive(Clone, Debug)]
pub struct ResolvedCode {
    pub role: String,
    pub alias: String,
    pub function: String,
}

/// A config resolved against the file system.
#[derive(Clone, Debug)]
pub struct Project {
    pub config_path: PathBuf,
    pub config_dir: PathBuf,
    pub config: Config,
    /// Graph crates by canonical dir, with their aliases, in first-use order.
    pub crates: IndexMap<PathBuf, (String, CrateInfo)>,
    pub graphs: Vec<ResolvedGraph>,
    pub code: Vec<ResolvedCode>,
    pub source: Source,
    /// `dependencies` directories.
    pub extra_dirs: Vec<PathBuf>,
}

/// The crates' declared QuantumAgent source decides, since their `quantum-agent` and the server's
/// `quantum-agent-api` must be one engine. The override serves crates that declare none.
fn project_source(
    crates: &IndexMap<PathBuf, (String, CrateInfo)>,
    source_override: Option<&Source>,
) -> Result<Source> {
    let mut found: Option<(&str, Source)> = None;
    for (dir, (_, info)) in crates {
        let Some(source) = Source::of_crate(dir)? else {
            continue;
        };
        match &found {
            None => found = Some((info.package.as_str(), source)),
            Some((first, s)) if !s.same_as(&source) => bail!(
                "crates `{first}` and `{}` depend on different QuantumAgent sources ({s} and {source}); \
                 one server links one engine, so give them the same `quantum-agent` dependency",
                info.package
            ),
            Some(_) => {}
        }
    }
    match (found, source_override) {
        (Some((krate, declared)), Some(o)) if !declared.same_as(o) => bail!(
            "crate `{krate}` depends on QuantumAgent from {declared}, but --quantum-agent/--quantum-agent-rev \
             (or QUANTUM_AGENT/QUANTUM_AGENT_REV) give {o}: the crates' Cargo.toml decides the source, \
             so change their `quantum-agent` dependency or drop the override"
        ),
        (Some((_, declared)), _) => Ok(declared),
        (None, Some(o)) => Ok(o.clone()),
        (None, None) => bail!(
            "no graph crate depends on `quantum-agent`: add `quantum-agent = \"={}\"` (crates.io) or \
             `quantum-agent = {{ git = \"{}\", rev = \"<commit>\" }}` to its Cargo.toml, or pass --quantum-agent <PATH|GIT-URL>",
            env!("CARGO_PKG_VERSION"),
            crate::source::REPOSITORY
        ),
    }
}

impl Project {
    pub fn resolve(config_path: &Path, config: Config, source_override: Option<&Source>) -> Result<Project> {
        let config_dir = config_path.parent().context("config path has no parent")?.to_path_buf();
        let mut crates: IndexMap<PathBuf, (String, CrateInfo)> = IndexMap::new();
        let add_crate = |what: &str, crate_path: &str, function: &str, crates: &mut IndexMap<PathBuf, (String, CrateInfo)>| -> Result<String> {
            let raw = config_dir.join(crate_path);
            let dir = std::fs::canonicalize(&raw).with_context(|| format!("{what}: crate directory {} does not exist", raw.display()))?;
            if !crates.contains_key(&dir) {
                let info = read_crate(&dir).with_context(|| what.to_string())?;
                if !info.has_lib {
                    bail!("{what}: crate `{}` at {} has no library target (add src/lib.rs exporting `pub fn {function}()`)", info.package, dir.display());
                }
                let alias = format!("lg_crate_{}", crates.len());
                crates.insert(dir.clone(), (alias, info));
            }
            Ok(crates[&dir].0.clone())
        };
        let mut graphs = Vec::new();
        for (id, spec) in &config.graphs {
            let alias = add_crate(&format!("graph '{id}'"), &spec.crate_path, &spec.function, &mut crates)?;
            graphs.push(ResolvedGraph { id: id.clone(), alias, function: spec.function.clone(), description: spec.description.clone() });
        }
        let mut code = Vec::new();
        for (role, r) in &config.code {
            let alias = add_crate(role, &r.crate_path, &r.function, &mut crates)?;
            code.push(ResolvedCode { role: role.clone(), alias, function: r.function.clone() });
        }
        let mut extra_dirs = Vec::new();
        for d in &config.dependencies {
            let raw = config_dir.join(d);
            extra_dirs.push(std::fs::canonicalize(&raw).with_context(|| format!("dependency {} does not exist", raw.display()))?);
        }
        let source = project_source(&crates, source_override)?;
        Ok(Project {
            config_path: config_path.to_path_buf(),
            config_dir,
            config,
            crates,
            graphs,
            code,
            source,
            extra_dirs,
        })
    }

    pub fn work_dir(&self) -> PathBuf {
        self.config_dir.join(WORK_DIR)
    }

    pub fn server_dir(&self) -> PathBuf {
        self.work_dir().join("server")
    }

    /// Generated `Cargo.toml` and `main.rs` of the server crate placed at `server_dir`.
    /// `postgres`: build `quantum-agent-api` with its Postgres support (images; `dev` is in
    /// memory and leaves it out).
    pub fn server_sources(&self, server_dir: &Path, postgres: bool) -> (String, String) {
        let rel = |p: &Path| toml_str(&relative_path(server_dir, p));
        let features = if postgres {
            "\"postgres\", \"profiling\""
        } else {
            "\"profiling\""
        };
        let mut cargo = format!(
            "# Generated by the quantum-agent CLI from {} — do not edit (regenerated by `quantum-agent dev`/`build`/`up`).\n\
             [package]\nname = \"{SERVER_BIN}\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
             [[bin]]\nname = \"{SERVER_BIN}\"\npath = \"main.rs\"\n\n\
             [dependencies]\nquantum-agent-api = {}\n",
            self.config_path
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default(),
            self.source.dependency(
                "quantum-agent-api",
                server_dir,
                &format!("default-features = false, features = [{features}]")
            ),
        );
        for (dir, (alias, info)) in &self.crates {
            cargo.push_str(&format!("{alias} = {{ package = {}, path = {} }}\n", toml_str(&info.package), rel(dir)));
        }
        // its own workspace root, even when generated inside another workspace
        cargo.push_str("\n[workspace]\n");
        let mut main = String::from(
            "// Generated by the quantum-agent CLI from quantum-agent.json — do not edit.\n\
             fn main() {\n    quantum_agent_api::launch::main_with(|s| {\n",
        );
        for g in &self.graphs {
            main.push_str(&format!("        s.graph({:?}, {}::{})?;\n", g.id, g.alias, g.function));
            if let Some(d) = &g.description {
                main.push_str(&format!("        s.describe({:?}, {:?});\n", g.id, d));
            }
        }
        for c in &self.code {
            let call = match c.role.as_str() {
                "auth" => "auth",
                "encryption" => "encryption",
                "http.app" => "routes",
                "checkpointer.path" => "checkpointer",
                "store.path" => "store",
                _ => "embeddings",
            };
            main.push_str(&format!("        s.{call}({}::{}());\n", c.alias, c.function));
        }
        main.push_str("        Ok(())\n    })\n}\n");
        (cargo, main)
    }

    /// Write the server crate into `server_dir` — its own location, or a staged copy of it (the
    /// paths inside are always relative to [`Project::server_dir`]). Files are rewritten only
    /// when they change, so cargo does not rebuild needlessly.
    pub fn write_server_crate(&self, server_dir: &Path, lock_seed: Option<&Path>, postgres: bool) -> Result<()> {
        std::fs::create_dir_all(server_dir)?;
        let (cargo, main) = self.server_sources(&self.server_dir(), postgres);
        write_if_changed(&server_dir.join("Cargo.toml"), &cargo)?;
        write_if_changed(&server_dir.join("main.rs"), &main)?;
        let lock = server_dir.join("Cargo.lock");
        if !lock.exists()
            && let Some(seed) = lock_seed
                .map(Path::to_path_buf)
                .or_else(|| self.source.lock_seed())
        {
            std::fs::copy(&seed, &lock)?;
        }
        Ok(())
    }

    pub fn build_context_dirs(&self) -> Result<Vec<PathBuf>> {
        let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
        let mut todo: Vec<PathBuf> = self.crates.keys().cloned().collect();
        todo.extend(self.extra_dirs.iter().cloned());
        todo.extend(self.source.api_crate());
        while let Some(d) = todo.pop() {
            if !seen.insert(d.clone()) {
                continue;
            }
            if d.join("Cargo.toml").is_file() {
                if let Some(deps) = workspace_only_root(&d)? {
                    // a workspace root reached through inheritance: copied whole, with the
                    // path entries of its `[workspace.dependencies]`
                    todo.extend(deps);
                    continue;
                }
                let info = read_crate(&d)?;
                if info.inherits_workspace {
                    // `workspace = true`: cargo resolves it against the crate's own workspace
                    // root, so that root (and its members) is copied too
                    let root = find_workspace_root(&d).with_context(|| {
                        format!(
                            "crate `{}` ({}) inherits settings from a Cargo workspace (`workspace = true`) but no workspace root \
                             was found above it",
                            info.package,
                            d.display()
                        )
                    })?;
                    todo.push(root);
                }
                todo.extend(info.path_deps);
            }
        }
        // drop directories inside another listed directory (copied with it)
        let all: Vec<PathBuf> = seen.into_iter().collect();
        Ok(all.iter().filter(|d| !all.iter().any(|o| o != *d && d.starts_with(o))).cloned().collect())
    }

    /// Directories `dev` watches for changes.
    pub fn watch_dirs(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = self.crates.keys().cloned().collect();
        v.extend(self.extra_dirs.iter().cloned());
        v
    }
}

/// The nearest ancestor of `dir` (itself included) whose `Cargo.toml` has a `[workspace]` table.
pub fn find_workspace_root(dir: &Path) -> Option<PathBuf> {
    dir.ancestors().find(|a| {
        std::fs::read_to_string(a.join("Cargo.toml")).ok().and_then(|t| toml::from_str::<toml::Table>(&t).ok()).is_some_and(|d| d.contains_key("workspace"))
    }).map(Path::to_path_buf)
}

/// For a virtual workspace root (`[workspace]`, no `[package]`): the canonical directories of
/// the path entries of its `[workspace.dependencies]`. `None` for other manifests.
fn workspace_only_root(dir: &Path) -> Result<Option<Vec<PathBuf>>> {
    let manifest = dir.join("Cargo.toml");
    let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&manifest)?).with_context(|| format!("invalid {}", manifest.display()))?;
    let Some(ws) = doc.get("workspace").and_then(toml::Value::as_table) else { return Ok(None) };
    if doc.contains_key("package") {
        return Ok(None);
    }
    let mut out = Vec::new();
    for (key, spec) in ws.get("dependencies").and_then(toml::Value::as_table).into_iter().flatten() {
        if let Some(p) = spec.as_table().and_then(|t| t.get("path")).and_then(toml::Value::as_str) {
            let d = dir.join(p);
            out.push(std::fs::canonicalize(&d).with_context(|| format!("{}: workspace dependency `{key}` not found at {}", manifest.display(), d.display()))?);
        }
    }
    Ok(Some(out))
}

/// `p` relative to `base` (both absolute), with `/` separators.
pub fn relative_path(base: &Path, p: &Path) -> String {
    let b: Vec<Component> = base.components().collect();
    let t: Vec<Component> = p.components().collect();
    let common = b.iter().zip(&t).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = std::iter::repeat_n("..".to_string(), b.len() - common).collect();
    parts.extend(t[common..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned()));
    if parts.is_empty() { ".".into() } else { parts.join("/") }
}

/// A TOML basic string literal.
pub fn toml_str(s: &str) -> String {
    toml::Value::String(s.to_string()).to_string()
}

pub fn write_if_changed(path: &Path, content: &str) -> Result<()> {
    if std::fs::read_to_string(path).ok().as_deref() != Some(content) {
        std::fs::write(path, content).with_context(|| format!("cannot write {}", path.display()))?;
    }
    Ok(())
}

/// Whether a file name is an env file that must not be copied into images (`.env`, `.env.*`
/// except `.env.example`).
fn is_secret_env(name: &str) -> bool {
    (name == ".env" || name.starts_with(".env.")) && name != ".env.example"
}

/// Copy `src` into `dst` recursively, skipping build output, VCS and env files. Symlinked
/// directories are skipped; symlinked files are copied as files.
pub fn copy_tree(src: &Path, dst: &Path) -> Result<u64> {
    std::fs::create_dir_all(dst)?;
    let mut n = 0;
    for e in std::fs::read_dir(src).with_context(|| format!("cannot read {}", src.display()))? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        let ft = e.file_type()?;
        let from = e.path();
        let to = dst.join(&name);
        if ft.is_dir() {
            if EXCLUDED.contains(&name.as_str()) {
                continue;
            }
            n += copy_tree(&from, &to)?;
        } else if ft.is_symlink() {
            if std::fs::metadata(&from).is_ok_and(|m| m.is_file()) && !is_secret_env(&name) {
                copy_file(&from, &to)?;
                n += 1;
            }
        } else if !is_secret_env(&name) {
            copy_file(&from, &to)?;
            n += 1;
        }
    }
    Ok(n)
}

/// Copy a file keeping its modification time (cargo fingerprints path dependencies by mtime,
/// so an unchanged source is not recompiled in a cached Docker build).
fn copy_file(from: &Path, to: &Path) -> Result<()> {
    std::fs::copy(from, to).with_context(|| format!("cannot copy {}", from.display()))?;
    if let Ok(mtime) = std::fs::metadata(from).and_then(|m| m.modified()) {
        let _ = std::fs::File::options().write(true).open(to).and_then(|f| f.set_modified(mtime));
    }
    Ok(())
}

/// `/a/b` → `<root>/a/b` (the Docker context mirrors absolute paths, so path dependencies —
/// relative or absolute — resolve unchanged inside the builder).
pub fn mirrored(root: &Path, abs: &Path) -> PathBuf {
    let rel: PathBuf = abs.components().filter(|c| matches!(c, Component::Normal(_))).collect();
    root.join(rel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use crate::source::GitRef;
    use serde_json::json;

    #[test]
    fn relative_paths() {
        assert_eq!(relative_path(Path::new("/a/b/.quantum-agent/server"), Path::new("/a/b")), "../..");
        assert_eq!(relative_path(Path::new("/a/b/c"), Path::new("/a/x/y")), "../../x/y");
        assert_eq!(relative_path(Path::new("/a"), Path::new("/a")), ".");
        assert_eq!(mirrored(Path::new("/ctx/root"), Path::new("/home/u/p")), PathBuf::from("/ctx/root/home/u/p"));
    }

    #[test]
    fn env_files_are_secret() {
        assert!(is_secret_env(".env"));
        assert!(is_secret_env(".env.local"));
        assert!(!is_secret_env(".env.example"));
        assert!(!is_secret_env("env.rs"));
    }

    fn write(p: &Path, s: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, s).unwrap();
    }

    /// A fake QuantumAgent tree (manifests only) and a project with two graph crates.
    #[test]
    fn resolves_crates_and_generates_server() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        write(&root.join("lg/quantum-agent/Cargo.toml"), "[package]\nname = \"quantum-agent\"\nversion = \"0.1.0\"\n");
        write(&root.join("lg/quantum-agent/src/lib.rs"), "");
        write(&root.join("lg/quantum-agent-api/Cargo.toml"), "[package]\nname = \"quantum-agent-api\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = { path = \"../quantum-agent\" }\n");
        write(&root.join("Cargo.lock"), "# seed\n");
        write(&root.join("proj/Cargo.toml"), "[package]\nname = \"my-agent\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = { path = \"../lg/quantum-agent\" }\nserde = \"1\"\n");
        write(&root.join("proj/src/lib.rs"), "");
        write(&root.join("proj/tools/Cargo.toml"), "[package]\nname = \"tools\"\nversion = \"0.1.0\"\n[lib]\npath = \"lib.rs\"\n");
        write(&root.join("proj/.env"), "SECRET=1\n");
        write(&root.join("proj/target/debug/big"), "x");
        let cfg = config::validate(&json!({"graphs": {"agent": {"path": ".:build_graph", "description": "The \"agent\""}, "other": "./tools:graphs::make", "again": ".:second"},
                                            "auth": {"path": "./tools:security::auth"}, "http": {"app": ".:routes"},
                                            "checkpointer": {"path": "./tools:db::saver"}, "store": {"path": ".:store"}})).unwrap();
        let p = Project::resolve(&root.join("proj/quantum-agent.json"), cfg, None).unwrap();
        assert_eq!(p.source, Source::CratesDir(root.join("lg")));
        assert_eq!(p.crates.len(), 2);
        let (cargo, main) = p.server_sources(&p.server_dir(), true);
        assert!(cargo.contains("quantum-agent-api = { path = \"../../../lg/quantum-agent-api\", default-features = false, features = [\"postgres\", \"profiling\"] }"), "{cargo}");
        assert!(cargo.contains("lg_crate_0 = { package = \"my-agent\", path = \"../..\" }"), "{cargo}");
        assert!(cargo.contains("lg_crate_1 = { package = \"tools\", path = \"../../tools\" }"), "{cargo}");
        assert!(cargo.contains("\n[workspace]\n"));
        assert!(main.contains("s.graph(\"agent\", lg_crate_0::build_graph)?;"), "{main}");
        assert!(main.contains("s.graph(\"other\", lg_crate_1::graphs::make)?;"));
        assert!(main.contains("s.graph(\"again\", lg_crate_0::second)?;"));
        assert!(main.contains("s.describe(\"agent\", \"The \\\"agent\\\"\");"), "{main}");
        assert!(main.contains("s.auth(lg_crate_1::security::auth());"), "{main}");
        assert!(main.contains("s.routes(lg_crate_0::routes());"), "{main}");
        assert!(main.contains("s.checkpointer(lg_crate_1::db::saver());"), "{main}");
        assert!(main.contains("s.store(lg_crate_0::store());"), "{main}");
        // source closure: the project (tools inside it), quantum-agent-api, quantum-agent
        let dirs = p.build_context_dirs().unwrap();
        assert_eq!(dirs, vec![root.join("lg/quantum-agent"), root.join("lg/quantum-agent-api"), root.join("proj")]);
        p.write_server_crate(&p.server_dir(), None, true).unwrap();
        assert!(!p.server_sources(&p.server_dir(), false).0.contains("postgres"));
        assert_eq!(std::fs::read_to_string(p.server_dir().join("Cargo.lock")).unwrap(), "# seed\n");
        // copy skips target/, .env and the work dir
        let out = root.join("out");
        copy_tree(&root.join("proj"), &out).unwrap();
        assert!(out.join("src/lib.rs").is_file());
        assert!(out.join("tools/Cargo.toml").is_file());
        assert!(!out.join(".env").exists());
        assert!(!out.join("target").exists());
        assert!(!out.join(WORK_DIR).exists());
    }

    /// A path dependency inheriting from its own workspace stages that workspace root (whole)
    /// and the root's `[workspace.dependencies]` path entries.
    #[test]
    fn stages_workspace_of_inheriting_dependency() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        write(&root.join("lg/quantum-agent/Cargo.toml"), "[package]\nname = \"quantum-agent\"\nversion = \"0.1.0\"\n");
        write(&root.join("lg/quantum-agent/src/lib.rs"), "");
        write(&root.join("lg/quantum-agent-api/Cargo.toml"), "[package]\nname = \"quantum-agent-api\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = { path = \"../quantum-agent\" }\n");
        write(&root.join("lg/sdk/Cargo.toml"), "[package]\nname = \"sdk\"\nversion = \"0.1.0\"\n");
        write(&root.join("da/rust/Cargo.toml"), "[workspace]\nmembers = [\"da\"]\n[workspace.dependencies]\nquantum-agent = { path = \"../../lg/quantum-agent\" }\nserde = \"1\"\n");
        write(&root.join("da/rust/da/Cargo.toml"), "[package]\nname = \"da\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = { workspace = true }\nsdk = { path = \"../../../lg/sdk\" }\n");
        write(&root.join("da/rust/da/src/lib.rs"), "");
        write(&root.join("proj/Cargo.toml"), "[package]\nname = \"p\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = { path = \"../lg/quantum-agent\" }\nda = { path = \"../da/rust/da\" }\n");
        write(&root.join("proj/src/lib.rs"), "");
        let cfg = config::validate(&json!({"graphs": {"agent": ".:build_graph"}})).unwrap();
        let p = Project::resolve(&root.join("proj/quantum-agent.json"), cfg, None).unwrap();
        let dirs = p.build_context_dirs().unwrap();
        assert_eq!(dirs, vec![root.join("da/rust"), root.join("lg/quantum-agent"), root.join("lg/quantum-agent-api"), root.join("lg/sdk"), root.join("proj")]);
    }

    #[test]
    fn resolves_git_source() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        let url = "https://example.com/quantum-agent";
        write(
            &root.join("ws/Cargo.toml"),
            &format!(
                "[workspace]\nmembers = [\"agent\"]\n[workspace.dependencies]\nqa = {{ package = \"quantum-agent\", git = \"{url}\", rev = \"abc\" }}\n"
            ),
        );
        write(
            &root.join("ws/agent/Cargo.toml"),
            "[package]\nname = \"agent\"\nversion = \"0.1.0\"\n[dependencies]\nqa = { workspace = true }\n",
        );
        write(&root.join("ws/agent/src/lib.rs"), "");
        let tools = |rev: &str| {
            let deps =
                format!("[dependencies]\nquantum-agent = {{ git = \"{url}\", rev = \"{rev}\" }}\n");
            write(
                &root.join("tools/Cargo.toml"),
                &format!("[package]\nname = \"tools\"\nversion = \"0.1.0\"\n{deps}"),
            );
        };
        write(&root.join("tools/src/lib.rs"), "");
        tools("abc");
        let cfg = || {
            config::validate(&json!({"graphs": {"agent": "./ws/agent:build_graph"}, "auth": {"path": "./tools:auth"}})).unwrap()
        };
        let p = Project::resolve(&root.join("quantum-agent.json"), cfg(), None).unwrap();
        assert_eq!(
            p.source,
            Source::Git {
                url: url.into(),
                reference: GitRef::Rev("abc".into())
            }
        );
        let (cargo, _) = p.server_sources(&p.server_dir(), true);
        let api = format!(
            "quantum-agent-api = {{ git = \"{url}\", rev = \"abc\", default-features = false, features = [\"postgres\", \"profiling\"] }}\n"
        );
        assert!(cargo.contains(&api), "{cargo}");
        assert_eq!(
            p.build_context_dirs().unwrap(),
            vec![root.join("tools"), root.join("ws")]
        );
        p.write_server_crate(&p.server_dir(), None, true).unwrap();
        assert!(!p.server_dir().join("Cargo.lock").exists());
        // an override equal to the declared source keeps the crates' spelling; another one stops
        let git = |url: String, rev: &str| Source::Git {
            url,
            reference: GitRef::Rev(rev.into()),
        };
        let resolve = |o: &Source| Project::resolve(&root.join("quantum-agent.json"), cfg(), Some(o));
        assert_eq!(
            resolve(&git(format!("{url}.git"), "abc")).unwrap().source,
            git(url.into(), "abc")
        );
        let e = resolve(&git(url.into(), "v1")).unwrap_err();
        assert!(
            format!("{e:#}").contains(&format!("from {url}@abc, but --quantum-agent")),
            "{e:#}"
        );
        assert!(
            format!("{e:#}").contains(&format!("give {url}@v1")),
            "{e:#}"
        );
        write(
            &root.join("tools/Cargo.toml"),
            &format!(
                "[package]\nname = \"tools\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = {{ git = \"{url}.git/\", rev = \"abc\" }}\n"
            ),
        );
        assert_eq!(
            Project::resolve(&root.join("quantum-agent.json"), cfg(), None)
                .unwrap()
                .source,
            git(url.into(), "abc")
        );
        tools("def");
        let e = Project::resolve(&root.join("quantum-agent.json"), cfg(), None).unwrap_err();
        assert!(
            format!("{e:#}").contains("different QuantumAgent sources"),
            "{e:#}"
        );
        write(
            &root.join("tools/Cargo.toml"),
            "[package]\nname = \"tools\"\nversion = \"0.1.0\"\n",
        );
        let cfg = config::validate(&json!({"graphs": {"t": "./tools:build_graph"}})).unwrap();
        let e = Project::resolve(&root.join("quantum-agent.json"), cfg, None).unwrap_err();
        assert!(format!("{e:#}").contains("--quantum-agent"), "{e:#}");
    }

    #[test]
    fn resolves_registry_source() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        write(&root.join("proj/Cargo.toml"), "[package]\nname = \"agent\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = \"=0.0.1\"\n");
        write(&root.join("proj/src/lib.rs"), "");
        let cfg = || config::validate(&json!({"graphs": {"agent": ".:build_graph"}})).unwrap();
        let config_path = root.join("proj/quantum-agent.json");
        let p = Project::resolve(&config_path, cfg(), None).unwrap();
        let crates_io = Source::Registry { version: "=0.0.1".into() };
        assert_eq!(p.source, crates_io);
        let (cargo, _) = p.server_sources(&p.server_dir(), true);
        assert!(cargo.contains("\nquantum-agent-api = { version = \"=0.0.1\", default-features = false, features = [\"postgres\", \"profiling\"] }\n"), "{cargo}");
        // nothing of QuantumAgent is staged or seeded: cargo fetches it from crates.io
        assert_eq!(p.build_context_dirs().unwrap(), vec![root.join("proj")]);
        p.write_server_crate(&p.server_dir(), None, false).unwrap();
        assert!(!p.server_dir().join("Cargo.lock").exists());
        assert_eq!(Project::resolve(&config_path, cfg(), Some(&crates_io)).unwrap().source, crates_io);
        let git = Source::Git { url: "https://x/qa".into(), reference: GitRef::Rev("abc".into()) };
        let e = Project::resolve(&config_path, cfg(), Some(&git)).unwrap_err();
        assert!(format!("{e:#}").contains("from crates.io quantum-agent =0.0.1, but --quantum-agent"), "{e:#}");
    }

    #[test]
    fn graph_crate_errors() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        let src = Source::CratesDir(root.clone());
        write(&root.join("bin/Cargo.toml"), "[package]\nname = \"b\"\nversion = \"0.1.0\"\n");
        write(&root.join("bin/src/main.rs"), "fn main() {}");
        let cfg = config::validate(&json!({"graphs": {"a": "./bin:f"}})).unwrap();
        let e = Project::resolve(&root.join("quantum-agent.json"), cfg, Some(&src)).unwrap_err();
        assert!(format!("{e:#}").contains("no library target"), "{e:#}");
        let cfg = config::validate(&json!({"graphs": {"a": "./missing:f"}})).unwrap();
        let e = Project::resolve(&root.join("quantum-agent.json"), cfg, Some(&src)).unwrap_err();
        assert!(format!("{e:#}").contains("does not exist"), "{e:#}");
        write(&root.join("ws/Cargo.toml"), "[workspace]\nmembers = []\n");
        let cfg = config::validate(&json!({"graphs": {"a": "./ws:f"}})).unwrap();
        let e = Project::resolve(&root.join("quantum-agent.json"), cfg, Some(&src)).unwrap_err();
        assert!(format!("{e:#}").contains("no [package]"), "{e:#}");
    }
}
