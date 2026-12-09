use std::path::{Path, PathBuf};
use std::process::Command;

macro_rules! examples {
    ($($name:ident),* $(,)?) => {
        const NAMES: &[&str] = &[$(stringify!($name)),*];
        $(
            #[test]
            fn $name() {
                check(stringify!($name), env!(concat!("CARGO_BIN_EXE_", stringify!($name))));
            }
        )*
    };
}

examples!(
    functional_api,
    graph_api,
    interrupts,
    map_reduce,
    memory_store,
    persistence,
    quickstart,
    react_agent,
    streaming,
    subgraphs,
    tools,
);

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn check(name: &str, exe: &str) {
    let out = Command::new(exe).output().expect("run the example");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{name} failed: {stderr}");
    let got = String::from_utf8(out.stdout).expect("UTF-8 output");
    let path = root().join("expected").join(format!("{name}.txt"));
    if std::env::var_os("UPDATE_EXPECTED").is_some() {
        std::fs::write(&path, &got).expect("write the expected output");
    }
    let want = std::fs::read_to_string(&path).unwrap_or_default();
    assert_eq!(
        got,
        want,
        "{name}: output differs from {}; after a deliberate change, rerun with UPDATE_EXPECTED=1",
        path.display()
    );
}

fn sources() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(root().join("src/bin"))
        .expect("src/bin")
        .map(|e| e.expect("entry").path())
        .collect();
    files.sort();
    files
}

#[test]
fn every_example_has_a_test() {
    let bins: Vec<String> = sources()
        .iter()
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(bins, NAMES, "list every file in src/bin in examples!()");
}

#[test]
fn examples_use_only_documented_api() {
    for path in sources() {
        let text = std::fs::read_to_string(&path).expect("read the example");
        assert!(
            !text.contains("__private"),
            "{} uses a hidden module",
            path.display()
        );
    }
}

#[test]
fn readme_code_comes_from_examples() {
    let trimmed = |text: &str| -> Vec<String> {
        text.lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    };
    let examples: Vec<Vec<String>> = sources()
        .iter()
        .map(|p| trimmed(&std::fs::read_to_string(p).expect("read the example")))
        .collect();
    let readme = std::fs::read_to_string(root().join("../../README.md")).expect("README.md");
    let blocks: Vec<&str> = readme
        .split("```rust")
        .skip(1)
        .map(|b| b.split_once('\n').map_or("", |(_, code)| code))
        .map(|b| b.split("```").next().unwrap_or_default())
        .collect();
    assert!(!blocks.is_empty(), "README.md has no rust blocks");
    for block in blocks {
        let want = trimmed(block);
        assert!(
            want.len() >= 3,
            "README.md rust block is too short to identify its example:\n{block}"
        );
        let found = examples
            .iter()
            .any(|lines| lines.windows(want.len()).any(|w| w == want.as_slice()));
        assert!(
            found,
            "README.md block is not a run of lines in examples/graph/src/bin:\n{block}"
        );
    }
}
