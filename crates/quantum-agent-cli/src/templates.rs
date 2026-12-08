//! `quantum-agent new`: project templates. The low-level `new-project` is built in; the agent
//! templates live in quantum-agent-harness (`templates/<id>/`, listed in `templates/index.json`)
//! and are fetched from it with git.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::project::toml_str;
use crate::source::{GitRef, Source, registry_version};

pub const HARNESS_REPOSITORY: &str = "https://github.com/BitterSecurity/quantum-agent-harness";

pub struct Template {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    lib_rs: &'static str,
    extra_deps: &'static str,
    env_example: &'static str,
}

pub const TEMPLATES: &[Template] = &[Template {
    id: "new-project-rust",
    name: "New Project",
    description: "A simple, minimal graph with a typed state and a message history.",
    lib_rs: NEW_PROJECT_LIB,
    extra_deps: "serde = { version = \"1\", features = [\"derive\"] }\nserde_json = \"1\"\n",
    env_example: "# Variables for the graph go here; `quantum-agent.json` reads them from .env.\n# MY_SETTING=value\n",
}];

/// The id `--template` names: without upstream's `-python` or the `-rust` suffix.
fn short_id(id: &str) -> &str {
    let id = id.strip_suffix("-python").unwrap_or(id);
    id.strip_suffix("-rust").unwrap_or(id)
}

/// A built-in template by id (short ids and upstream's `-python` ids map to the Rust template).
pub fn find(id: &str) -> Option<&'static Template> {
    TEMPLATES.iter().find(|t| short_id(t.id) == short_id(id))
}

pub fn help() -> String {
    let mut s = String::from("The name of the template to use. Available options:\n");
    for t in TEMPLATES {
        s.push_str(t.id);
        s.push('\n');
    }
    s.push_str("or the id of an agent template of quantum-agent-harness (fetched with git; `new` on a terminal lists them)\n");
    s
}

/// Where the agent templates come from: the harness repository at a revision (default branch
/// when `None`).
pub struct HarnessRef {
    pub url: String,
    pub rev: Option<String>,
}

/// One entry of the harness's `templates/index.json`.
pub struct Listed {
    pub id: String,
    pub name: String,
    pub description: String,
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A harness checkout at one commit and its templates.
pub struct Harness {
    checkout: TempDir,
    url: String,
    /// The resolved commit, written as the generated `quantum-agent-harness` `rev`.
    rev: String,
    templates: Vec<Listed>,
}

/// Run git (the user's, so its credentials and `url.insteadOf` apply) in `cwd` and return its
/// stdout.
fn git(cwd: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .current_dir(cwd)
        .args(["-c", "advice.detachedHead=false"])
        .args(args)
        .output()
        .context("cannot run git (needed to fetch the quantum-agent-harness templates)")?;
    if !out.status.success() {
        bail!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

impl Harness {
    /// Clone the repository and check out the revision (any commit, tag or branch).
    pub fn fetch(r: &HarnessRef) -> Result<Harness> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let name = format!("quantum-agent-new-{}-{nanos}", std::process::id());
        let tmp = std::env::temp_dir();
        let checkout = TempDir(tmp.join(&name));
        let dir = checkout.0.as_path();
        let at = r.rev.as_deref().unwrap_or("HEAD");
        let what = || format!("cannot fetch the templates from {} at {at}", r.url);
        git(
            &tmp,
            &["clone", "--quiet", "--no-checkout", "--", &r.url, &name],
        )
        .with_context(what)?;
        let commit = [at.to_string(), format!("refs/remotes/origin/{at}")]
            .iter()
            .find_map(|r| {
                git(
                    dir,
                    &[
                        "rev-parse",
                        "--verify",
                        "--quiet",
                        &format!("{r}^{{commit}}"),
                    ],
                )
                .ok()
            })
            .with_context(|| format!("no commit, tag or branch named {at}"))
            .with_context(what)?;
        git(dir, &["checkout", "--quiet", "--detach", &commit, "--"]).with_context(what)?;
        let rev = git(dir, &["rev-parse", "HEAD"])?;
        let at_rev = || format!("{}@{rev}", r.url);
        let text = std::fs::read_to_string(dir.join("templates/index.json"))
            .with_context(|| format!("{}: no templates/index.json", at_rev()))?;
        let templates =
            parse_index(&text).with_context(|| format!("{}: templates/index.json", at_rev()))?;
        Ok(Harness {
            checkout,
            url: r.url.clone(),
            rev,
            templates,
        })
    }

    /// The harness crate's own `quantum-agent` dependency, which a git-form template repeats so
    /// its server links the engine the harness is built on.
    fn engine(&self) -> Result<Source> {
        let at_rev = || format!("{}@{}", self.url, self.rev);
        let engine = Source::of_crate(&self.checkout.0.join("crates/quantum-agent-harness"))
            .and_then(|s| {
                s.context("its quantum-agent-harness crate does not depend on quantum-agent")
            })
            .with_context(at_rev)?;
        if let Source::CratesDir(_) = engine {
            bail!(
                "{}: its quantum-agent-harness crate takes QuantumAgent from a path ({engine}); \
                 a template pinned to a harness commit cannot repeat a path",
                at_rev()
            );
        }
        Ok(engine)
    }

    fn find(&self, id: &str) -> Option<&Listed> {
        self.templates
            .iter()
            .find(|t| short_id(&t.id) == short_id(id))
    }

    fn source(&self) -> Source {
        Source::Git {
            url: self.url.clone(),
            reference: GitRef::Rev(self.rev.clone()),
        }
    }
}

fn parse_index(text: &str) -> Result<Vec<Listed>> {
    let v: Value = serde_json::from_str(text)?;
    let entries = v.as_array().context("not an array")?;
    entries
        .iter()
        .map(|e| {
            let field = |k: &str| {
                e.get(k)
                    .and_then(Value::as_str)
                    .map(String::from)
                    .with_context(|| format!("an entry has no string `{k}`: {e}"))
            };
            Ok(Listed {
                id: field("id")?,
                name: field("name")?,
                description: field("description")?,
            })
        })
        .collect()
}

/// The template `new` writes.
enum Choice<'a> {
    BuiltIn(&'static Template),
    Harness(&'a Harness, &'a Listed),
}

/// A Cargo package name from a directory name.
pub fn crate_name(dir: &Path) -> String {
    let base = dir
        .file_name()
        .map(|f| f.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let mut s: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    s = s.trim_matches('-').to_string();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    if s.is_empty() || !s.starts_with(|c: char| c.is_ascii_alphabetic()) {
        s = format!("agent-{s}").trim_end_matches('-').to_string();
    }
    s
}

fn prompt(msg: &str, default: &str) -> Result<String> {
    print!("{msg} [{default}]: ");
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line)?;
    let v = line.trim();
    Ok(if v.is_empty() {
        default.to_string()
    } else {
        v.to_string()
    })
}

/// Upstream's prompt: a numbered list, default 1.
fn choose_template<'a>(choices: &[Choice<'a>]) -> Result<usize> {
    println!("🌟 Please select a template:");
    for (i, c) in choices.iter().enumerate() {
        let (_, name, description) = c.label();
        println!("{}. {name} - {description}", i + 1);
    }
    loop {
        let v = prompt("Enter the number of your template choice", "1")?;
        match v.parse::<usize>() {
            Ok(n) if (1..=choices.len()).contains(&n) => return Ok(n - 1),
            _ => println!("❌ Invalid choice. Please try again."),
        }
    }
}

const CARGO_CONFIG: &str = "[env]\n\
    # rusqlite \"bundled\" compiles SQLite without HAVE_FDATASYNC, so it falls back to fsync.\n\
    LIBSQLITE3_FLAGS = \"-DHAVE_FDATASYNC=1\"\n";

pub fn render(t: &Template, project_dir: &Path, source: &Source) -> Vec<(PathBuf, String)> {
    let name = crate_name(project_dir);
    let deps = format!(
        "quantum-agent = {}\n",
        source.dependency("quantum-agent", project_dir, "")
    );
    let cargo = format!(
        "[package]\nname = {}\nversion = \"0.1.0\"\nedition = \"2024\"\npublish = false\n\n[dependencies]\n{deps}{}",
        toml_str(&name),
        t.extra_deps
    );
    let config_json =
        "{\n  \"graphs\": {\n    \"agent\": \".:build_graph\"\n  },\n  \"env\": \".env\"\n}\n";
    vec![
        ("Cargo.toml".into(), cargo),
        ("src/lib.rs".into(), t.lib_rs.to_string()),
        ("quantum-agent.json".into(), config_json.to_string()),
        (".env.example".into(), t.env_example.to_string()),
        (".env".into(), String::new()),
        (
            ".gitignore".into(),
            "/target\n/.quantum-agent\n.env\n".to_string(),
        ),
        (".cargo/config.toml".into(), CARGO_CONFIG.to_string()),
    ]
}

/// How a harness template's `Cargo.toml` takes the harness and QuantumAgent.
#[derive(Debug, PartialEq)]
enum Deps {
    /// `quantum-agent-harness = { git = … }`: pinned to the fetched commit, followed by the
    /// harness's own `quantum-agent`.
    Git { harness: Source, engine: Source },
    /// crates.io requirements for both, kept as the template writes them.
    Registry { harness: String, engine: String },
}

impl Deps {
    /// Classify the template manifest; `git` gives the harness commit and its engine, and runs
    /// only for the git form.
    fn parse(text: &str, git: impl FnOnce() -> Result<(Source, Source)>) -> Result<Deps> {
        let doc: toml::Table = toml::from_str(text)?;
        let dep = |k: &str| doc.get("dependencies").and_then(|d| d.get(k));
        let harness = dep("quantum-agent-harness").context(
            "no `quantum-agent-harness` dependency (a crates.io version or `{ git = … }`)",
        )?;
        if let Some(harness) = registry_version(harness) {
            let engine = dep("quantum-agent").and_then(registry_version).context(
                "it takes quantum-agent-harness from crates.io, so it must also declare `quantum-agent` \
                 as a crates.io version (the release that harness version is built on)",
            )?;
            return Ok(Deps::Registry {
                harness: harness.to_string(),
                engine: engine.to_string(),
            });
        }
        if !harness
            .as_table()
            .is_some_and(|t| t.keys().all(|k| k == "git"))
        {
            bail!(
                "its quantum-agent-harness dependency has keys besides `git`: the CLI pins it to the fetched commit"
            );
        }
        if dep("quantum-agent").is_some() {
            bail!("it declares quantum-agent: the CLI adds the harness's own");
        }
        let (harness, engine) = git()?;
        Ok(Deps::Git { harness, engine })
    }

    fn engine(&self) -> Source {
        match self {
            Deps::Git { engine, .. } => engine.clone(),
            Deps::Registry { engine, .. } => Source::Registry {
                version: engine.clone(),
            },
        }
    }

    fn sources(&self) -> Vec<String> {
        match self {
            Deps::Git { harness, engine } => vec![
                format!("quantum-agent-harness from {harness}"),
                format!("QuantumAgent from {engine} (the harness's)"),
            ],
            Deps::Registry { harness, engine } => vec![
                format!("quantum-agent-harness {harness} from crates.io"),
                format!("quantum-agent {engine} from crates.io"),
            ],
        }
    }
}

/// A harness template's files, unchanged, and how its manifest takes its crates.
fn read_template(h: &Harness, t: &Listed) -> Result<(Vec<(PathBuf, String)>, Deps)> {
    let root = h.checkout.0.join("templates").join(&t.id);
    let mut files = Vec::new();
    let mut todo = vec![root.clone()];
    while let Some(dir) = todo.pop() {
        for entry in std::fs::read_dir(&dir)
            .with_context(|| format!("template `{}`: cannot read {}", t.id, dir.display()))?
        {
            let path = entry?.path();
            if path.is_dir() {
                if path.file_name() != Some("target".as_ref()) {
                    todo.push(path);
                }
                continue;
            }
            let rel = path.strip_prefix(&root)?.to_path_buf();
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("template `{}`: cannot read {}", t.id, rel.display()))?;
            files.push((rel, text));
        }
    }
    let manifest = files
        .iter()
        .find(|(p, _)| p == Path::new("Cargo.toml"))
        .with_context(|| format!("template `{}` has no Cargo.toml", t.id))?;
    let deps = Deps::parse(&manifest.1, || Ok((h.source(), h.engine()?)))
        .with_context(|| format!("template `{}`: Cargo.toml", t.id))?;
    if !files.iter().any(|(p, _)| p == Path::new(".env")) {
        files.push((".env".into(), String::new()));
    }
    files.sort();
    Ok((files, deps))
}

/// Rename the package; for the git form, also pin `quantum-agent-harness` to the fetched commit
/// and add the harness's `quantum-agent` after it.
fn pin_manifest(text: &str, name: &str, deps: &Deps) -> Result<String> {
    let here = Path::new(".");
    let mut out = String::new();
    let mut section = String::new();
    for line in text.lines() {
        let key = line.split('=').next().unwrap_or("").trim();
        if line.trim_start().starts_with('[') {
            section = line.trim().to_string();
        } else if section == "[package]" && key == "name" {
            out.push_str(&format!("name = {}\n", toml_str(name)));
            continue;
        } else if let Deps::Git { harness, engine } = deps
            && section == "[dependencies]"
            && key == "quantum-agent-harness"
        {
            out.push_str(&format!(
                "quantum-agent-harness = {}\n",
                harness.dependency("quantum-agent-harness", here, "")
            ));
            out.push_str(&format!(
                "quantum-agent = {}\n",
                engine.dependency("quantum-agent", here, "")
            ));
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    let doc: toml::Table = toml::from_str(&out)?;
    let deps = doc.get("dependencies").and_then(toml::Value::as_table);
    let has = |k: &str| deps.and_then(|d| d.get(k)).is_some();
    if doc
        .get("package")
        .and_then(|p| p.get("name"))
        .and_then(toml::Value::as_str)
        != Some(name)
        || !has("quantum-agent-harness")
        || !has("quantum-agent")
    {
        bail!(
            "write `name` under [package] and the quantum-agent-harness dependency under [dependencies], one per line"
        );
    }
    Ok(out)
}

impl Choice<'_> {
    fn label(&self) -> (&str, &str, &str) {
        match self {
            Choice::BuiltIn(t) => (t.id, t.name, t.description),
            Choice::Harness(_, t) => (&t.id, &t.name, &t.description),
        }
    }
}

/// The template `new` writes, with its QuantumAgent decided before the directory is created.
enum Plan<'a> {
    BuiltIn(&'static Template, Source),
    Harness(&'a Listed, Vec<(PathBuf, String)>, Deps),
}

/// What `new` wrote and where its dependencies come from.
#[derive(Debug)]
pub struct Created {
    pub dir: PathBuf,
    pub sources: Vec<String>,
}

/// `quantum-agent new [PATH] [--template ID] [--harness-rev REV]`. `source` is the QuantumAgent
/// the flags name, if any; a harness template takes the harness's own, which `source` must match.
pub fn create_new(
    path: Option<String>,
    template: Option<String>,
    source: Option<&Source>,
    harness: &HarnessRef,
) -> Result<Created> {
    let interactive = std::io::stdin().is_terminal();
    let path = match path {
        Some(p) => p,
        None if interactive => prompt("📂 Please specify the path to create the application", ".")?,
        None => ".".to_string(),
    };
    let dir = std::path::absolute(&path)?;
    if dir.exists() && std::fs::read_dir(&dir)?.next().is_some() {
        bail!(
            "❌ The specified directory already exists and is not empty. Aborting to prevent overwriting files."
        );
    }
    let builtin = template.as_deref().and_then(find);
    let fetched = match (&template, builtin) {
        (Some(_), None) => Some(Harness::fetch(harness)?),
        (None, _) if interactive => Harness::fetch(harness)
            .inspect_err(|e| eprintln!("warning: listing the built-in templates only: {e:#}"))
            .ok(),
        _ => None,
    };
    let mut choices: Vec<Choice> = TEMPLATES.iter().map(Choice::BuiltIn).collect();
    if let Some(h) = &fetched {
        choices.extend(h.templates.iter().map(|t| Choice::Harness(h, t)));
    }
    let choice = match (&template, builtin) {
        (_, Some(t)) => Choice::BuiltIn(t),
        (Some(id), None) => match fetched
            .as_ref()
            .and_then(|h| h.find(id).map(|t| Choice::Harness(h, t)))
        {
            Some(c) => c,
            None => {
                let opts: String = choices
                    .iter()
                    .map(|c| c.label())
                    .map(|(id, _, d)| format!("- {id}: {d}\n"))
                    .collect();
                bail!(
                    "❌ Error: Template '{id}' not found.\nPlease select from the available options:\n\n{opts}"
                );
            }
        },
        (None, None) if interactive => choices.swap_remove(choose_template(&choices)?),
        (None, None) => Choice::BuiltIn(&TEMPLATES[0]),
    };
    let plan = match choice {
        Choice::BuiltIn(t) => Plan::BuiltIn(
            t,
            source
                .cloned()
                .unwrap_or_else(|| Source::built_in(crate::source::BUILD_REV)),
        ),
        Choice::Harness(h, t) => {
            let (files, deps) = read_template(h, t)?;
            let engine = deps.engine();
            if let Some(o) = source.filter(|o| !o.same_as(&engine)) {
                bail!(
                    "template `{}` pins QuantumAgent {engine} ({}); --quantum-agent/--quantum-agent-rev give {o}, \
                     and one server links one engine: drop them",
                    t.id,
                    deps.sources()[0],
                );
            }
            Plan::Harness(t, files, deps)
        }
    };
    std::fs::create_dir_all(&dir)?;
    let dir = std::fs::canonicalize(&dir)?;
    let (files, sources) = match plan {
        Plan::BuiltIn(t, source) => (
            render(t, &dir, &source),
            vec![format!("QuantumAgent from {source}")],
        ),
        Plan::Harness(t, mut files, deps) => {
            if let Some((_, manifest)) =
                files.iter_mut().find(|(p, _)| p == Path::new("Cargo.toml"))
            {
                *manifest = pin_manifest(manifest, &crate_name(&dir), &deps)
                    .with_context(|| format!("template `{}`: Cargo.toml", t.id))?;
            }
            (files, deps.sources())
        }
    };
    for (rel, content) in files {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&p, content).with_context(|| format!("cannot write {}", p.display()))?;
    }
    Ok(Created { dir, sources })
}

const NEW_PROJECT_LIB: &str = r#"//! A single-node Quantum Agent graph template.
//!
//! Returns a predefined response. Replace logic and configuration as needed.
//! `quantum-agent.json` names this crate and function: `"agent": ".:build_graph"`.

use quantum_agent::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Input state for the agent (upstream's `State` dataclass): `changeme` defaults to `"example"`.
#[derive(State, Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    pub changeme: String,
}

impl Default for State {
    fn default() -> Self {
        State { changeme: "example".into() }
    }
}

/// Process input and return output; the run context (`context={"my_configurable_param": ...}`,
/// set on assistants or runs) can alter behavior.
async fn call_model(_state: State, ctx: NodeCtx) -> Result<StateUpdate, Fail> {
    // Python's f-string of `(runtime.context or {}).get('my_configurable_param')`
    let param = match ctx.context().and_then(|c| c.get("my_configurable_param")) {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    Ok(StateUpdate { changeme: Some(format!("output from call_model. Configured with {param}")) })
}

/// The graph served under the id `agent`.
pub fn build_graph() -> Result<Compiled<State>, Fail> {
    let mut g = TypedGraph::<State>::new();
    g.add_node("call_model", call_model)?;
    g.add_edge(START, "call_model")?;
    g.compile(CompileOpts::default())
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(crate_name(Path::new("/x/My Agent")), "my-agent");
        assert_eq!(crate_name(Path::new("/x/1st")), "agent-1st");
        assert_eq!(crate_name(Path::new("/x/a__b")), "a__b");
        assert!(find("new-project").is_some());
        assert!(find("new-project-rust").is_some());
        assert!(find("new-project-python").is_some());
        assert_eq!(TEMPLATES[0].id, "new-project-rust");
        assert!(find("agent").is_none());
        assert!(find("nope").is_none());
    }

    fn file<'a>(files: &'a [(PathBuf, String)], name: &str) -> &'a str {
        &files.iter().find(|(p, _)| p == Path::new(name)).unwrap().1
    }

    #[test]
    fn scaffold_files() {
        let proj = Path::new("/work/my-app");
        let git = Source::Git {
            url: "https://x/qa".into(),
            reference: crate::source::GitRef::Rev("abc".into()),
        };
        let files = render(find("new-project").unwrap(), proj, &git);
        let cargo = file(&files, "Cargo.toml");
        assert!(cargo.contains("name = \"my-app\""), "{cargo}");
        assert!(
            cargo.contains("\nquantum-agent = { git = \"https://x/qa\", rev = \"abc\" }\n"),
            "{cargo}"
        );
        let manifest: toml::Table = toml::from_str(cargo).unwrap();
        assert_eq!(
            manifest["dependencies"]["quantum-agent"]["rev"].as_str(),
            Some("abc")
        );
        let cfg = crate::config::validate(
            &serde_json::from_str(file(&files, "quantum-agent.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(cfg.graphs["agent"].function, "build_graph");
        let cargo_config: toml::Table = toml::from_str(file(&files, ".cargo/config.toml")).unwrap();
        assert_eq!(
            cargo_config["env"]["LIBSQLITE3_FLAGS"].as_str(),
            Some("-DHAVE_FDATASYNC=1")
        );
        // a CLI installed from crates.io: the release of its own version
        let crates_io = Source::Registry {
            version: "=0.0.1".into(),
        };
        let files = render(find("new-project").unwrap(), proj, &crates_io);
        let cargo = file(&files, "Cargo.toml");
        assert!(cargo.contains("\nquantum-agent = \"=0.0.1\"\n"), "{cargo}");
        // a local checkout: path dependencies
        let files = render(
            find("new-project").unwrap(),
            proj,
            &Source::CratesDir("/lg/crates".into()),
        );
        let cargo = file(&files, "Cargo.toml");
        assert!(
            cargo.contains("\nquantum-agent = { path = \"../../lg/crates/quantum-agent\" }\n"),
            "{cargo}"
        );
    }

    fn no_harness() -> HarnessRef {
        HarnessRef {
            url: "/nonexistent/harness".into(),
            rev: None,
        }
    }

    #[test]
    fn refuses_non_empty_dir() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("x"), "").unwrap();
        let path = Some(d.path().to_string_lossy().into_owned());
        let source = Source::CratesDir(d.path().into());
        let e = create_new(path, Some("agent".into()), Some(&source), &no_harness()).unwrap_err();
        assert!(e.to_string().contains("not empty"));
    }

    /// A harness repository: a workspace pinning QuantumAgent, the harness crate inheriting it,
    /// and `templates/` with an index.
    struct Fixture {
        _dir: tempfile::TempDir,
        repo: PathBuf,
        work: PathBuf,
    }

    impl Fixture {
        fn new() -> Fixture {
            let dir = tempfile::tempdir().unwrap();
            let root = std::fs::canonicalize(dir.path()).unwrap();
            let repo = root.join("harness");
            let f = Fixture {
                _dir: dir,
                repo,
                work: root.join("work"),
            };
            std::fs::create_dir_all(&f.work).unwrap();
            f.write(
                "Cargo.toml",
                "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"templates\"]\n\n[workspace.dependencies]\n\
                 quantum-agent = { git = \"https://x/qa\", rev = \"pinned1\" }\n",
            );
            f.write(
                "crates/quantum-agent-harness/Cargo.toml",
                "[package]\nname = \"quantum-agent-harness\"\nversion = \"0.0.1\"\n\n[dependencies]\nquantum-agent = { workspace = true }\n",
            );
            f.add_template("agent", "Agent");
            f.git(&["init", "-q", "-b", "main"]);
            f.commit();
            f
        }

        fn write(&self, rel: &str, text: &str) {
            let p = self.repo.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        }

        fn add_template(&self, id: &str, name: &str) {
            self.add_template_with(
                id,
                name,
                "quantum-agent-harness = { git = \"https://x/harness\" }\n",
            );
        }

        /// A template whose `[dependencies]` start with `deps`.
        fn add_template_with(&self, id: &str, name: &str, deps: &str) {
            let index = self.repo.join("templates/index.json");
            let mut list: Vec<Value> = std::fs::read_to_string(&index)
                .map(|t| serde_json::from_str(&t).unwrap())
                .unwrap_or_default();
            list.push(serde_json::json!({"id": id, "name": name, "description": format!("The {name} fixture.")}));
            self.write(
                "templates/index.json",
                &serde_json::to_string_pretty(&list).unwrap(),
            );
            let t = |rel: &str| format!("templates/{id}/{rel}");
            self.write(
                &t("Cargo.toml"),
                &format!(
                    "[package]\nname = \"{id}\"\nversion = \"0.1.0\"\nedition = \"2024\"\npublish = false\n\n[dependencies]\n\
                     {deps}serde_json = \"1\"\n"
                ),
            );
            self.write(&t("src/lib.rs"), "pub fn build_graph() {}\n");
            self.write(
                &t("quantum-agent.json"),
                "{\"graphs\": {\"agent\": \".:build_graph\"}, \"env\": \".env\"}\n",
            );
            self.write(&t(".env.example"), "OPENAI_MODEL=m\n");
            self.write(&t(".cargo/config.toml"), CARGO_CONFIG);
            std::fs::create_dir_all(self.repo.join(t("target"))).unwrap();
            self.write(&t("target/stale"), "build output\n");
        }

        fn git(&self, args: &[&str]) -> String {
            let out = Command::new("git")
                .current_dir(&self.repo)
                .args([
                    "-c",
                    "user.name=t",
                    "-c",
                    "user.email=t@example.com",
                    "-c",
                    "commit.gpgsign=false",
                ])
                .args(args)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        }

        fn commit(&self) -> String {
            self.git(&["add", "-A"]);
            self.git(&["commit", "-q", "-m", "fixture"]);
            self.git(&["rev-parse", "HEAD"])
        }

        fn create(
            &self,
            name: &str,
            template: &str,
            source: Option<&Source>,
            rev: Option<&str>,
        ) -> Result<Created> {
            let harness = HarnessRef {
                url: self.repo.to_string_lossy().into_owned(),
                rev: rev.map(String::from),
            };
            create_new(
                Some(self.work.join(name).to_string_lossy().into_owned()),
                Some(template.into()),
                source,
                &harness,
            )
        }
    }

    fn files_under(dir: &Path) -> Vec<String> {
        let mut out = Vec::new();
        let mut todo = vec![dir.to_path_buf()];
        while let Some(d) = todo.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    todo.push(p);
                } else {
                    out.push(p.strip_prefix(dir).unwrap().to_string_lossy().into_owned());
                }
            }
        }
        out.sort();
        out
    }

    #[test]
    fn harness_template_pins_the_fetched_commit_and_its_engine() {
        let f = Fixture::new();
        let first = f.git(&["rev-parse", "HEAD"]);
        f.add_template("second", "Second");
        let head = f.commit();
        let url = f.repo.to_string_lossy().into_owned();

        let created = f.create("My App", "agent", None, None).unwrap();
        assert_eq!(
            files_under(&created.dir),
            [
                ".cargo/config.toml",
                ".env",
                ".env.example",
                "Cargo.toml",
                "quantum-agent.json",
                "src/lib.rs"
            ]
        );
        let cargo = std::fs::read_to_string(created.dir.join("Cargo.toml")).unwrap();
        assert!(
            cargo.contains(&format!(
                "\nquantum-agent-harness = {{ git = {}, rev = \"{head}\" }}\n",
                toml_str(&url)
            )),
            "{cargo}"
        );
        assert!(cargo.contains("\nquantum-agent = { git = \"https://x/qa\", rev = \"pinned1\" }\nserde_json = \"1\"\n"), "{cargo}");
        let manifest: toml::Table = toml::from_str(&cargo).unwrap();
        assert_eq!(manifest["package"]["name"].as_str(), Some("my-app"));
        let qa = Source::Git {
            url: "https://x/qa".into(),
            reference: GitRef::Rev("pinned1".into()),
        };
        assert_eq!(Source::of_crate(&created.dir).unwrap(), Some(qa.clone()));
        assert_eq!(
            created.sources,
            [
                format!("quantum-agent-harness from {url}@{head}"),
                "QuantumAgent from https://x/qa@pinned1 (the harness's)".to_string()
            ]
        );
        let cfg = crate::config::validate(
            &serde_json::from_str(
                &std::fs::read_to_string(created.dir.join("quantum-agent.json")).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(cfg.graphs["agent"].function, "build_graph");

        let created = f
            .create("old", "agent-python", Some(&qa), Some(&first))
            .unwrap();
        let cargo = std::fs::read_to_string(created.dir.join("Cargo.toml")).unwrap();
        assert!(cargo.contains(&format!("rev = \"{first}\" }}")), "{cargo}");
        let e = f
            .create("gone", "second", None, Some(&first))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Template 'second' not found")
                && e.contains("- new-project-rust: ")
                && e.contains("- agent: The Agent fixture."),
            "{e}"
        );
        assert!(!f.work.join("gone").exists());
    }

    #[test]
    fn harness_template_refuses_another_engine() {
        let f = Fixture::new();
        let other = Source::Git {
            url: "https://x/qa".into(),
            reference: GitRef::Rev("other".into()),
        };
        let e = format!(
            "{:#}",
            f.create("app", "agent", Some(&other), None).unwrap_err()
        );
        assert!(
            e.contains("pins QuantumAgent https://x/qa@pinned1")
                && e.contains("give https://x/qa@other"),
            "{e}"
        );
        assert!(!f.work.join("app").exists());
    }

    #[test]
    fn harness_rev_takes_a_branch_other_than_the_default() {
        let f = Fixture::new();
        f.git(&["checkout", "-q", "-b", "feature"]);
        f.add_template("second", "Second");
        let feature = f.commit();
        f.git(&["checkout", "-q", "main"]);
        let created = f.create("app", "second", None, Some("feature")).unwrap();
        assert_eq!(
            created.sources[0],
            format!("quantum-agent-harness from {}@{feature}", f.repo.display())
        );
    }

    #[test]
    fn harness_with_a_path_engine_is_refused() {
        let f = Fixture::new();
        f.write(
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"templates\"]\n\n[workspace.dependencies]\n\
             quantum-agent = { path = \"vendor/qa/crates/quantum-agent\" }\n",
        );
        for c in ["quantum-agent", "quantum-agent-api"] {
            f.write(
                &format!("vendor/qa/crates/{c}/Cargo.toml"),
                &format!("[package]\nname = \"{c}\"\nversion = \"0.0.1\"\n"),
            );
        }
        f.commit();
        let e = format!("{:#}", f.create("app", "agent", None, None).unwrap_err());
        assert!(e.contains("takes QuantumAgent from a path"), "{e}");
        assert!(!f.work.join("app").exists());
    }

    #[test]
    fn fetch_errors_name_the_repository() {
        let f = Fixture::new();
        let e = format!(
            "{:#}",
            f.create("app", "agent", None, Some("no-such-rev"))
                .unwrap_err()
        );
        assert!(
            e.contains("cannot fetch the templates from") && e.contains("at no-such-rev"),
            "{e}"
        );
        let source = Source::CratesDir("/lg/crates".into());
        let path = Some(f.work.join("plain").to_string_lossy().into_owned());
        let created = create_new(
            path,
            Some("new-project".into()),
            Some(&source),
            &no_harness(),
        )
        .unwrap();
        assert_eq!(created.sources, ["QuantumAgent from /lg/crates"]);
    }

    #[test]
    fn harness_manifest_shape() {
        let harness = Source::Git {
            url: "https://x/h".into(),
            reference: GitRef::Rev("abc".into()),
        };
        let qa = Source::Git {
            url: "https://x/qa".into(),
            reference: GitRef::Rev("def".into()),
        };
        let pin = |text: &str| {
            Deps::parse(text, || Ok((harness.clone(), qa.clone())))
                .and_then(|deps| pin_manifest(text, "app", &deps))
                .map_err(|e| e.to_string())
        };
        let ok = "[package]\nname = \"agent\"\n\n[dependencies]\nquantum-agent-harness = { git = \"https://x/h\" }\n";
        assert_eq!(
            pin(ok).unwrap(),
            "[package]\nname = \"app\"\n\n[dependencies]\nquantum-agent-harness = { git = \"https://x/h\", rev = \"abc\" }\n\
             quantum-agent = { git = \"https://x/qa\", rev = \"def\" }\n"
        );
        assert!(
            pin(&ok.replace("\" }", "\", rev = \"x\" }"))
                .unwrap_err()
                .contains("besides `git`")
        );
        assert!(
            pin(&format!("{ok}quantum-agent = \"1\"\n"))
                .unwrap_err()
                .contains("declares quantum-agent")
        );
        assert!(
            pin("[package]\nname = \"agent\"\n")
                .unwrap_err()
                .contains("no `quantum-agent-harness")
        );
        let table = "[package]\nname = \"agent\"\n\n[dependencies.quantum-agent-harness]\ngit = \"https://x/h\"\n";
        assert!(pin(table).unwrap_err().contains("one per line"));
        // crates.io: both requirements kept as written, only the package renamed
        let registry = "[package]\nname = \"agent\"\n\n[dependencies]\nquantum-agent-harness = { version = \"0.0.3\" }\n\
                        quantum-agent = \"=0.0.1\"\n";
        assert_eq!(
            pin(registry).unwrap(),
            registry.replace("\"agent\"", "\"app\"")
        );
        assert_eq!(
            Deps::parse(registry, || panic!("the git form only")).unwrap(),
            Deps::Registry {
                harness: "0.0.3".into(),
                engine: "=0.0.1".into()
            }
        );
        let git_engine = registry.replace("\"=0.0.1\"", "{ git = \"https://x/qa\" }");
        for text in [
            registry.replace("quantum-agent = \"=0.0.1\"\n", ""),
            git_engine,
        ] {
            assert!(
                pin(&text)
                    .unwrap_err()
                    .contains("must also declare `quantum-agent`"),
                "{text}"
            );
        }
    }

    const REGISTRY_DEPS: &str = "quantum-agent-harness = \"0.0.3\"\nquantum-agent = \"=0.0.1\"\n";

    #[test]
    fn registry_template_keeps_its_versions() {
        let f = Fixture::new();
        // the harness workspace on a path engine does not matter to a crates.io template
        f.write(
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"templates\"]\n\n[workspace.dependencies]\n\
             quantum-agent = { path = \"vendor/qa/crates/quantum-agent\" }\n",
        );
        f.write(
            "vendor/qa/crates/quantum-agent/Cargo.toml",
            "[package]\nname = \"quantum-agent\"\nversion = \"0.0.1\"\n",
        );
        f.add_template_with("crates", "Crates", REGISTRY_DEPS);
        f.commit();
        let template = std::fs::read_to_string(f.repo.join("templates/crates/Cargo.toml")).unwrap();

        let created = f.create("My App", "crates", None, None).unwrap();
        let cargo = std::fs::read_to_string(created.dir.join("Cargo.toml")).unwrap();
        assert_eq!(
            cargo,
            template.replace("name = \"crates\"", "name = \"my-app\"")
        );
        assert_eq!(
            Source::of_crate(&created.dir).unwrap(),
            Some(Source::Registry {
                version: "=0.0.1".into()
            })
        );
        assert_eq!(
            created.sources,
            [
                "quantum-agent-harness 0.0.3 from crates.io",
                "quantum-agent =0.0.1 from crates.io"
            ]
        );
    }

    #[test]
    fn registry_template_checks_the_flags_against_its_engine() {
        let f = Fixture::new();
        f.add_template_with("crates", "Crates", REGISTRY_DEPS);
        f.commit();
        let same = Source::Registry {
            version: "=0.0.1".into(),
        };
        assert!(f.create("same", "crates", Some(&same), None).is_ok());
        let git = Source::Git {
            url: "https://x/qa".into(),
            reference: GitRef::Rev("abc".into()),
        };
        let e = format!(
            "{:#}",
            f.create("app", "crates", Some(&git), None).unwrap_err()
        );
        assert!(
            e.contains("pins QuantumAgent crates.io quantum-agent =0.0.1")
                && e.contains("give https://x/qa@abc"),
            "{e}"
        );
        assert!(!f.work.join("app").exists());
        f.add_template_with("bare", "Bare", "quantum-agent-harness = \"0.0.3\"\n");
        f.commit();
        let e = format!("{:#}", f.create("bare", "bare", None, None).unwrap_err());
        assert!(e.contains("must also declare `quantum-agent`"), "{e}");
        assert!(!f.work.join("bare").exists());
    }
}
