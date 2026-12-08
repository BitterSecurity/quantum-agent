//! Where the QuantumAgent crates come from. The generated server crate depends on
//! `quantum-agent-api` from the same source as the graph crates' `quantum-agent`, so one engine
//! is linked: cargo treats two references of one git URL, a git and a path copy, or a registry
//! and a git copy, as different crates.

use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::project::{find_workspace_root, relative_path, toml_str};

pub const REPOSITORY: &str = env!("CARGO_PKG_REPOSITORY");
pub const BUILD_REV: Option<&str> = option_env!("QUANTUM_AGENT_BUILD_REV");

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// crates.io, with the version requirement as written (`=0.0.1`, `0.0.1`).
    Registry {
        version: String,
    },
    Git {
        url: String,
        reference: GitRef,
    },
    CratesDir(PathBuf),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GitRef {
    DefaultBranch,
    Rev(String),
    Tag(String),
    Branch(String),
}

impl GitRef {
    fn built(build_rev: Option<&str>) -> GitRef {
        build_rev.map_or(GitRef::DefaultBranch, |r| GitRef::Rev(r.to_string()))
    }
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Git { url, reference } => match reference {
                GitRef::DefaultBranch => write!(f, "{url} (default branch)"),
                GitRef::Rev(r) | GitRef::Tag(r) | GitRef::Branch(r) => write!(f, "{url}@{r}"),
            },
            Source::CratesDir(dir) => write!(f, "{}", dir.display()),
            Source::Registry { version } => write!(f, "crates.io quantum-agent {version}"),
        }
    }
}

impl Source {
    /// What `new` writes without flags: the commit this CLI was built from, or, for a CLI built
    /// outside a git checkout (`cargo install`), the crates.io release of its own version.
    pub fn built_in(build_rev: Option<&str>) -> Source {
        match build_rev {
            Some(rev) => Source::Git {
                url: REPOSITORY.to_string(),
                reference: GitRef::Rev(rev.to_string()),
            },
            None => Source::Registry {
                version: format!("={}", env!("CARGO_PKG_VERSION")),
            },
        }
    }

    pub fn from_flags(
        value: Option<&str>,
        rev: Option<&str>,
        build_rev: Option<&str>,
    ) -> Result<Option<Source>> {
        let reference = |fallback: Option<&str>| match rev {
            Some(r) => GitRef::Rev(r.to_string()),
            None => GitRef::built(fallback),
        };
        let Some(value) = value else {
            return Ok(rev.map(|_| Source::Git {
                url: REPOSITORY.to_string(),
                reference: reference(None),
            }));
        };
        let path = Path::new(value);
        let url = scp_to_ssh(value).unwrap_or_else(|| value.to_string());
        if url.contains("://") || (value.ends_with(".git") && !path.exists()) {
            return Ok(Some(Source::Git {
                url,
                reference: reference(build_rev),
            }));
        }
        if rev.is_some() {
            bail!("--quantum-agent-rev applies to a git URL, not to the path {value}");
        }
        let has_crates = |d: &Path| {
            d.join("quantum-agent/Cargo.toml").is_file()
                && d.join("quantum-agent-api/Cargo.toml").is_file()
        };
        let dir = [path.join("crates"), path.to_path_buf()].into_iter().find(|d| has_crates(d)).with_context(|| {
            format!("--quantum-agent {value}: neither a QuantumAgent checkout nor its crates directory (no quantum-agent and quantum-agent-api crates)")
        })?;
        Ok(Some(Source::CratesDir(std::fs::canonicalize(dir)?)))
    }

    pub fn of_crate(dir: &Path) -> Result<Option<Source>> {
        let manifest = dir.join("Cargo.toml");
        let doc = read_toml(&manifest)?;
        let mut tables: Vec<&toml::Table> = doc
            .get("dependencies")
            .and_then(toml::Value::as_table)
            .into_iter()
            .collect();
        for target in doc
            .get("target")
            .and_then(toml::Value::as_table)
            .into_iter()
            .flat_map(|t| t.values())
        {
            tables.extend(target.get("dependencies").and_then(toml::Value::as_table));
        }
        let workspace = find_workspace_root(dir)
            .map(|root| read_toml(&root.join("Cargo.toml")).map(|doc| (root, doc)))
            .transpose()?;
        let inherited = |key: &str| {
            let (root, doc) = workspace.as_ref()?;
            Some((
                doc.get("workspace")?.get("dependencies")?.get(key)?,
                root.as_path(),
            ))
        };
        for (key, spec) in tables.into_iter().flatten() {
            let (spec, base) = if spec.get("workspace").and_then(toml::Value::as_bool) == Some(true)
            {
                let Some(found) = inherited(key) else {
                    continue;
                };
                found
            } else {
                (spec, dir)
            };
            let package = spec.get("package").and_then(toml::Value::as_str);
            if key == "quantum-agent" || package == Some("quantum-agent") {
                return parse_spec(spec, base)
                    .map(Some)
                    .with_context(|| format!("{}: dependency `{key}`", manifest.display()));
            }
        }
        Ok(None)
    }

    /// Whether cargo takes both for one source: git URLs compare as cargo's `CanonicalUrl`,
    /// registry requirements as written.
    pub fn same_as(&self, other: &Source) -> bool {
        let canonical = |s: &Source| match s {
            Source::Git { url, reference } => Source::Git {
                url: canonical_url(url),
                reference: reference.clone(),
            },
            dir => dir.clone(),
        };
        canonical(self) == canonical(other)
    }

    /// The dependency entry for `krate`; a crates.io one without `extra` is the bare
    /// requirement string, as users write it.
    pub fn dependency(&self, krate: &str, from_dir: &Path, extra: &str) -> String {
        let mut s = match self {
            Source::Registry { version } if extra.is_empty() => return toml_str(version),
            Source::Git { url, reference } => {
                let pin = match reference {
                    GitRef::DefaultBranch => String::new(),
                    GitRef::Rev(r) => format!(", rev = {}", toml_str(r)),
                    GitRef::Tag(t) => format!(", tag = {}", toml_str(t)),
                    GitRef::Branch(b) => format!(", branch = {}", toml_str(b)),
                };
                format!("{{ git = {}{pin}", toml_str(url))
            }
            Source::CratesDir(dir) => format!(
                "{{ path = {}",
                toml_str(&relative_path(from_dir, &dir.join(krate)))
            ),
            Source::Registry { version } => format!("{{ version = {}", toml_str(version)),
        };
        if !extra.is_empty() {
            s.push_str(", ");
            s.push_str(extra);
        }
        s.push_str(" }");
        s
    }

    pub fn api_crate(&self) -> Option<PathBuf> {
        match self {
            Source::CratesDir(dir) => Some(dir.join("quantum-agent-api")),
            Source::Git { .. } | Source::Registry { .. } => None,
        }
    }

    pub fn lock_seed(&self) -> Option<PathBuf> {
        match self {
            Source::CratesDir(dir) => dir
                .parent()
                .map(|root| root.join("Cargo.lock"))
                .filter(|l| l.is_file()),
            Source::Git { .. } | Source::Registry { .. } => None,
        }
    }
}

/// `user@host:path`, the scp-like form git accepts, as the URL cargo needs.
fn scp_to_ssh(value: &str) -> Option<String> {
    let (user_host, path) = value.split_once(':')?;
    let (user, host) = user_host.split_once('@')?;
    let plain = |s: &str| !s.is_empty() && !s.contains('/');
    (plain(user) && plain(host))
        .then(|| format!("ssh://{user_host}/{}", path.trim_start_matches('/')))
}

/// cargo's `CanonicalUrl`: no trailing `/` or `.git`, and github.com as https in lower case.
fn canonical_url(url: &str) -> String {
    let url = url.strip_suffix('/').unwrap_or(url);
    let url = url.strip_suffix(".git").unwrap_or(url);
    let (scheme, rest) = url.split_once("://").unwrap_or(("", url));
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let authority = authority.to_lowercase();
    if authority.rsplit('@').next() == Some("github.com") {
        return format!("https://{authority}/{}", path.to_lowercase());
    }
    format!("{}://{authority}/{path}", scheme.to_lowercase())
}

fn read_toml(manifest: &Path) -> Result<toml::Table> {
    let text = std::fs::read_to_string(manifest)
        .with_context(|| format!("cannot read {}", manifest.display()))?;
    toml::from_str(&text).with_context(|| format!("invalid {}", manifest.display()))
}

/// The version requirement of a crates.io dependency entry: `"<req>"`, or a table with `version`
/// and neither `git` nor `path` (which cargo would take over the version).
pub fn registry_version(spec: &toml::Value) -> Option<&str> {
    if let Some(version) = spec.as_str() {
        return Some(version);
    }
    let local = spec.get("git").is_some() || spec.get("path").is_some();
    spec.get("version")
        .and_then(toml::Value::as_str)
        .filter(|_| !local)
}

fn parse_spec(spec: &toml::Value, base: &Path) -> Result<Source> {
    if let Some(version) = registry_version(spec) {
        return Ok(Source::Registry {
            version: version.to_string(),
        });
    }
    let get = |k: &str| spec.get(k).and_then(toml::Value::as_str);
    if let Some(p) = get("path") {
        let dir = std::fs::canonicalize(base.join(p))
            .with_context(|| format!("path {p} not found from {}", base.display()))?;
        return Ok(Source::CratesDir(
            dir.parent().context("path has no parent")?.to_path_buf(),
        ));
    }
    if let Some(url) = get("git") {
        let reference = match (get("rev"), get("tag"), get("branch")) {
            (Some(r), _, _) => GitRef::Rev(r.to_string()),
            (_, Some(t), _) => GitRef::Tag(t.to_string()),
            (_, _, Some(b)) => GitRef::Branch(b.to_string()),
            _ => GitRef::DefaultBranch,
        };
        return Ok(Source::Git {
            url: url.to_string(),
            reference,
        });
    }
    bail!(
        "no `version`, `git` or `path`: use a crates.io version (`quantum-agent = \"={}\"`), `git = \"{REPOSITORY}\"` with `rev`, or `path`",
        env!("CARGO_PKG_VERSION")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(p: &Path, s: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, s).unwrap();
    }

    fn registry(version: &str) -> Source {
        Source::Registry {
            version: version.into(),
        }
    }

    fn git(url: &str, reference: GitRef) -> Source {
        Source::Git {
            url: url.into(),
            reference,
        }
    }

    #[test]
    fn flags() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        write(&root.join("qa/crates/quantum-agent/Cargo.toml"), "");
        write(&root.join("qa/crates/quantum-agent-api/Cargo.toml"), "");
        let crates = Source::CratesDir(root.join("qa/crates"));
        let rev = |r: &str| GitRef::Rev(r.into());
        let url = "https://example.com/qa.git";
        assert_eq!(Source::from_flags(None, None, Some("abc")).unwrap(), None);
        assert_eq!(
            Source::from_flags(Some(url), None, Some("abc")).unwrap(),
            Some(git(url, rev("abc")))
        );
        assert_eq!(
            Source::from_flags(Some(url), None, None).unwrap(),
            Some(git(url, GitRef::DefaultBranch))
        );
        assert_eq!(
            Source::from_flags(Some(url), Some("v1"), Some("abc")).unwrap(),
            Some(git(url, rev("v1")))
        );
        assert_eq!(
            Source::from_flags(Some("git@host:owner/qa.git"), None, None).unwrap(),
            Some(git("ssh://git@host/owner/qa.git", GitRef::DefaultBranch))
        );
        assert_eq!(
            Source::from_flags(Some("git@host:/srv/qa"), None, None).unwrap(),
            Some(git("ssh://git@host/srv/qa", GitRef::DefaultBranch))
        );
        assert_eq!(
            Source::from_flags(None, Some("v1"), None).unwrap(),
            Some(git(REPOSITORY, rev("v1")))
        );
        assert_eq!(
            Source::from_flags(Some(root.join("qa").to_str().unwrap()), None, None).unwrap(),
            Some(crates.clone())
        );
        assert_eq!(
            Source::from_flags(Some(root.join("qa/crates").to_str().unwrap()), None, None).unwrap(),
            Some(crates)
        );
        assert!(
            Source::from_flags(Some(root.join("qa").to_str().unwrap()), Some("v1"), None).is_err()
        );
        assert!(Source::from_flags(Some(root.to_str().unwrap()), None, None).is_err());
    }

    #[test]
    fn built_in_default() {
        assert_eq!(
            Source::built_in(Some("abc")),
            git(REPOSITORY, GitRef::Rev("abc".into()))
        );
        // a CLI installed from crates.io: the release of its own version
        let installed = Source::built_in(None);
        assert_eq!(
            installed,
            registry(&format!("={}", env!("CARGO_PKG_VERSION")))
        );
        assert_eq!(
            installed.dependency("quantum-agent", Path::new("/p"), ""),
            format!("\"={}\"", env!("CARGO_PKG_VERSION"))
        );
    }

    #[test]
    fn manifest_specs() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        let url = "https://example.com/qa";
        let of = |body: &str| {
            write(
                &root.join("g/Cargo.toml"),
                &format!("[package]\nname = \"g\"\nversion = \"0.1.0\"\n{body}"),
            );
            Source::of_crate(&root.join("g"))
        };
        let spec = |s: &str| of(&format!("[dependencies]\n{s}\n")).unwrap();
        assert_eq!(
            spec(&format!(
                "quantum-agent = {{ git = \"{url}\", rev = \"abc\" }}"
            )),
            Some(git(url, GitRef::Rev("abc".into())))
        );
        assert_eq!(
            spec(&format!(
                "quantum-agent = {{ git = \"{url}\", tag = \"v0.0.1\" }}"
            )),
            Some(git(url, GitRef::Tag("v0.0.1".into())))
        );
        assert_eq!(
            spec(&format!(
                "quantum-agent = {{ git = \"{url}\", branch = \"dev\" }}"
            )),
            Some(git(url, GitRef::Branch("dev".into())))
        );
        assert_eq!(
            spec(&format!(
                "qa = {{ package = \"quantum-agent\", git = \"{url}\" }}"
            )),
            Some(git(url, GitRef::DefaultBranch))
        );
        assert_eq!(spec("serde = \"1\""), None);
        let target = of(&format!(
            "[target.'cfg(unix)'.dependencies]\nquantum-agent = {{ git = \"{url}\" }}\n"
        ))
        .unwrap();
        assert_eq!(target, Some(git(url, GitRef::DefaultBranch)));
        write(&root.join("qa/crates/quantum-agent/Cargo.toml"), "");
        assert_eq!(
            spec("quantum-agent = { path = \"../qa/crates/quantum-agent\" }"),
            Some(Source::CratesDir(root.join("qa/crates")))
        );
        assert_eq!(spec("quantum-agent = \"=0.0.1\""), Some(registry("=0.0.1")));
        assert_eq!(
            spec("quantum-agent = { version = \"0.0.1\", features = [\"x\"] }"),
            Some(registry("0.0.1"))
        );
        assert_eq!(
            spec("qa = { package = \"quantum-agent\", version = \"=0.0.1\" }"),
            Some(registry("=0.0.1"))
        );
        // cargo takes git or path over a version
        assert_eq!(
            spec(&format!(
                "quantum-agent = {{ version = \"=0.0.1\", git = \"{url}\", rev = \"abc\" }}"
            )),
            Some(git(url, GitRef::Rev("abc".into())))
        );
        assert_eq!(
            spec("quantum-agent = { version = \"=0.0.1\", path = \"../qa/crates/quantum-agent\" }"),
            Some(Source::CratesDir(root.join("qa/crates")))
        );
        assert!(
            format!(
                "{:#}",
                of("[dependencies]\nquantum-agent = { features = [\"x\"] }\n").unwrap_err()
            )
            .contains("no `version`, `git` or `path`")
        );
        assert_eq!(
            of(&format!(
                "[dev-dependencies]\nquantum-agent = {{ git = \"{url}\" }}\n"
            ))
            .unwrap(),
            None
        );
    }

    #[test]
    fn workspace_inherited_spec() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        write(&root.join("qa/crates/quantum-agent/Cargo.toml"), "");
        write(
            &root.join("ws/Cargo.toml"),
            "[workspace]\nmembers = [\"g\"]\n[workspace.dependencies]\nquantum-agent = { path = \"../qa/crates/quantum-agent\" }\n",
        );
        write(
            &root.join("ws/g/Cargo.toml"),
            "[package]\nname = \"g\"\nversion = \"0.1.0\"\n[dependencies]\nquantum-agent = { workspace = true }\n",
        );
        assert_eq!(
            Source::of_crate(&root.join("ws/g")).unwrap(),
            Some(Source::CratesDir(root.join("qa/crates")))
        );
        write(
            &root.join("ws/Cargo.toml"),
            "[workspace]\nmembers = [\"g\"]\n[workspace.dependencies]\nqa = { package = \"quantum-agent\", git = \"https://x/qa\", tag = \"v1\" }\n",
        );
        write(
            &root.join("ws/g/Cargo.toml"),
            "[package]\nname = \"g\"\nversion = \"0.1.0\"\n[dependencies]\nqa = { workspace = true }\n",
        );
        assert_eq!(
            Source::of_crate(&root.join("ws/g")).unwrap(),
            Some(git("https://x/qa", GitRef::Tag("v1".into())))
        );
    }

    #[test]
    fn sources_compare_as_cargo_does() {
        let rev = |url: &str| git(url, GitRef::Rev("abc".into()));
        let same = |a: &str, b: &str| rev(a).same_as(&rev(b));
        assert!(same("https://x.org/o/qa", "https://x.org/o/qa.git"));
        assert!(same("https://x.org/o/qa/", "HTTPS://X.org/o/qa"));
        assert!(same(
            "https://github.com/Owner/QA.git",
            "http://GitHub.com/owner/qa/"
        ));
        assert!(!same("https://x.org/Owner/qa", "https://x.org/owner/qa"));
        assert!(!same("https://x.org/o/qa", "https://x.org/o/qa2"));
        let tag = git("https://x.org/o/qa", GitRef::Tag("abc".into()));
        assert!(!rev("https://x.org/o/qa").same_as(&tag));
        let dir = Source::CratesDir(PathBuf::from("/w/qa/crates"));
        assert!(dir.same_as(&dir.clone()));
        assert!(!dir.same_as(&rev("https://x.org/o/qa")));
        assert!(registry("=0.0.1").same_as(&registry("=0.0.1")));
        assert!(!registry("=0.0.1").same_as(&registry("0.0.1")));
        assert!(!registry("=0.0.1").same_as(&rev("https://x.org/o/qa")));
    }

    #[test]
    fn dependency_tables() {
        let rev = git("https://x/qa", GitRef::Rev("abc".into()));
        assert_eq!(
            rev.dependency("quantum-agent", Path::new("/p"), ""),
            "{ git = \"https://x/qa\", rev = \"abc\" }"
        );
        assert_eq!(
            rev.dependency(
                "quantum-agent-llm",
                Path::new("/p"),
                "features = [\"openai\"]"
            ),
            "{ git = \"https://x/qa\", rev = \"abc\", features = [\"openai\"] }"
        );
        assert_eq!(
            git("https://x/qa", GitRef::DefaultBranch).dependency(
                "quantum-agent",
                Path::new("/p"),
                ""
            ),
            "{ git = \"https://x/qa\" }"
        );
        let path = Source::CratesDir(PathBuf::from("/w/qa/crates"));
        assert_eq!(
            path.dependency("quantum-agent", Path::new("/w/p"), ""),
            "{ path = \"../qa/crates/quantum-agent\" }"
        );
        let crates_io = registry("=0.0.1");
        assert_eq!(
            crates_io.dependency(
                "quantum-agent-api",
                Path::new("/p"),
                "default-features = false"
            ),
            "{ version = \"=0.0.1\", default-features = false }"
        );
        assert_eq!(crates_io.api_crate(), None);
        assert_eq!(crates_io.lock_seed(), None);
        assert_eq!(rev.to_string(), "https://x/qa@abc");
        assert_eq!(path.to_string(), "/w/qa/crates");
        assert_eq!(crates_io.to_string(), "crates.io quantum-agent =0.0.1");
    }
}
