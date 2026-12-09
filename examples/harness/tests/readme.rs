//! The README's Rust example is `src/bin/quickstart.rs`, which this package compiles.

#[test]
fn readme_example_is_the_quickstart_binary() {
    let root = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/quantum-agent-harness"
    );
    let readme = std::fs::read_to_string(format!("{root}/README.md")).unwrap();
    let mut block = String::new();
    let mut inside = false;
    for line in readme.lines() {
        match (inside, line) {
            (false, "```rust") => inside = true,
            (true, "```") => inside = false,
            (true, _) => block.push_str(&format!("{line}\n")),
            _ => {}
        }
    }
    let quickstart = include_str!("../src/bin/quickstart.rs");
    assert_eq!(
        block, quickstart,
        "README.md's Rust block differs from examples/harness/src/bin/quickstart.rs"
    );
}
