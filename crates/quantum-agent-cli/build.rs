use std::path::Path;
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The commit of the QuantumAgent checkout holding this crate: none when the sources sit inside
/// another repository (vendored), whose commit would not name QuantumAgent.
fn checkout_rev(dir: &Path) -> Option<String> {
    let top = std::fs::canonicalize(git(dir, &["rev-parse", "--show-toplevel"])?).ok()?;
    if top != std::fs::canonicalize(dir.join("../..")).ok()? {
        return None;
    }
    git(dir, &["rev-parse", "HEAD"])
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let dir = Path::new(&dir);
    let Some(rev) = checkout_rev(dir) else {
        return;
    };
    // HEAD moves (checkout) or the branch it names gets a commit (reflog)
    for name in ["HEAD", "logs/HEAD"] {
        if let Some(path) = git(dir, &["rev-parse", "--git-path", name]).map(|p| dir.join(p))
            && path.is_file()
        {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    println!("cargo:rustc-env=QUANTUM_AGENT_BUILD_REV={rev}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(dir: &Path) -> String {
        std::fs::create_dir_all(dir).unwrap();
        let identity = ["-c", "user.name=t", "-c", "user.email=t@t"];
        git(dir, &["init", "-q"]).unwrap();
        git(
            dir,
            &[&identity[..], &["commit", "-q", "--allow-empty", "-m", "x"]].concat(),
        )
        .unwrap();
        git(dir, &["rev-parse", "HEAD"]).unwrap()
    }

    #[test]
    fn rev_only_from_own_checkout() {
        let d = tempfile::tempdir().unwrap();
        let outer = d.path().join("outer");
        repo(&outer);
        let qa = outer.join("vendor/qa");
        let cli = qa.join("crates/quantum-agent-cli");
        std::fs::create_dir_all(&cli).unwrap();
        assert_eq!(checkout_rev(&cli), None);
        let own = repo(&qa);
        assert_eq!(checkout_rev(&cli), Some(own));
    }
}
