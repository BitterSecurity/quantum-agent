//! Checkpointer conformance (`langgraph-checkpoint-conformance` 0.0.2): detect which capabilities
//! a [`Saver`] implements, run upstream's spec tests per capability on a fresh saver, and report.
//!
//! ```ignore
//! let factory: SaverFactory = Arc::new(|| Box::pin(async { Saver::memory() }));
//! let report = validate(factory, ValidateOpts::named("MemorySaver")).await;
//! report.print_report();
//! assert!(report.passed_all_base());
//! ```

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Value, json};

use quantum_agent_checkpoint::base::{PruneStrategy, Saver};
use quantum_agent_checkpoint::value::BoxFut;

#[macro_use]
mod util;
mod spec_copy_thread;
mod spec_delete_for_runs;
mod spec_delete_thread;
mod spec_delta;
mod spec_get_tuple;
mod spec_list;
mod spec_prune;
mod spec_put;
mod spec_put_writes;

// ------------------------------------------------------------------------------ capabilities

/// `Capability`: a checkpointer method the suite can test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Capability {
    Put,
    PutWrites,
    GetTuple,
    List,
    DeleteThread,
    DeleteForRuns,
    CopyThread,
    Prune,
    DeltaChannelHistory,
}

impl Capability {
    /// Every capability, in upstream's declaration (and run) order.
    pub const ALL: [Capability; 9] = [
        Capability::Put,
        Capability::PutWrites,
        Capability::GetTuple,
        Capability::List,
        Capability::DeleteThread,
        Capability::DeleteForRuns,
        Capability::CopyThread,
        Capability::Prune,
        Capability::DeltaChannelHistory,
    ];

    /// The capability's name (`Capability.value`).
    pub fn as_str(self) -> &'static str {
        match self {
            Capability::Put => "put",
            Capability::PutWrites => "put_writes",
            Capability::GetTuple => "get_tuple",
            Capability::List => "list",
            Capability::DeleteThread => "delete_thread",
            Capability::DeleteForRuns => "delete_for_runs",
            Capability::CopyThread => "copy_thread",
            Capability::Prune => "prune",
            Capability::DeltaChannelHistory => "delta_channel_history",
        }
    }

    /// `Capability(name)`.
    pub fn parse(name: &str) -> Option<Capability> {
        Capability::ALL.into_iter().find(|c| c.as_str() == name)
    }

    /// In `BASE_CAPABILITIES` (every checkpointer must support it).
    pub fn is_base(self) -> bool {
        matches!(self, Capability::Put | Capability::PutWrites | Capability::GetTuple | Capability::List | Capability::DeleteThread)
    }

    /// `BASE_CAPABILITIES`.
    pub fn base() -> impl Iterator<Item = Capability> {
        Capability::ALL.into_iter().filter(|c| c.is_base())
    }

    /// `EXTENDED_CAPABILITIES`.
    pub fn extended() -> impl Iterator<Item = Capability> {
        Capability::ALL.into_iter().filter(|c| !c.is_base())
    }

    fn tests(self) -> Vec<(&'static str, util::TestFn)> {
        match self {
            Capability::Put => spec_put::all(),
            Capability::PutWrites => spec_put_writes::all(),
            Capability::GetTuple => spec_get_tuple::all(),
            Capability::List => spec_list::all(),
            Capability::DeleteThread => spec_delete_thread::all(),
            Capability::DeleteForRuns => spec_delete_for_runs::all(),
            Capability::CopyThread => spec_copy_thread::all(),
            Capability::Prune => spec_prune::all(),
            Capability::DeltaChannelHistory => spec_delta::all(),
        }
    }

    /// The spec test names of this capability, in run order.
    pub fn test_names(self) -> Vec<&'static str> {
        self.tests().into_iter().map(|(n, _)| n).collect()
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `DetectedCapabilities`: what a saver implements.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetectedCapabilities {
    pub detected: BTreeSet<Capability>,
    pub missing: BTreeSet<Capability>,
}

impl DetectedCapabilities {
    /// `DetectedCapabilities.from_instance(saver)`. Upstream checks which methods a subclass
    /// overrides; Rust has no override reflection, so the optional methods are probed with no-op
    /// arguments (an unknown thread, an empty id list) and count as missing when they fail with
    /// `NotImplementedError` (a custom saver's trait defaults; the built-in savers implement
    /// every method). `get_delta_channel_history` always counts: `Saver` supplies upstream's
    /// base walk when a custom saver has no override, which is what the facade's run measures.
    pub async fn from_saver(saver: &Saver) -> DetectedCapabilities {
        let mut detected = BTreeSet::new();
        if !saver.is_null() {
            let not_impl = |r: Result<(), quantum_agent_checkpoint::value::Error>| r.is_err_and(|e| e.kind() == "NotImplementedError");
            let probe = || format!("__conformance_probe_{}", uuid::Uuid::new_v4());
            detected.extend([Capability::Put, Capability::PutWrites, Capability::GetTuple, Capability::List, Capability::DeltaChannelHistory]);
            if !not_impl(saver.delete_thread(&probe()).await) {
                detected.insert(Capability::DeleteThread);
            }
            if !not_impl(saver.delete_for_runs(&[]).await) {
                detected.insert(Capability::DeleteForRuns);
            }
            if !not_impl(saver.copy_thread(&probe(), &probe()).await) {
                detected.insert(Capability::CopyThread);
            }
            if !not_impl(saver.prune(&[], PruneStrategy::KeepLatest).await) {
                detected.insert(Capability::Prune);
            }
        }
        let missing = Capability::ALL.into_iter().filter(|c| !detected.contains(c)).collect();
        DetectedCapabilities { detected, missing }
    }

    pub fn contains(&self, cap: Capability) -> bool {
        self.detected.contains(&cap)
    }
}

// ------------------------------------------------------------------------------ report

/// One spec test's outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestResult {
    pub name: &'static str,
    pub passed: bool,
    /// The assertion message (or panic) of a failed test.
    pub error: Option<String>,
}

/// `CapabilityResult`: one capability's suite.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapabilityResult {
    pub detected: bool,
    /// `None`: skipped (not detected, or not selected).
    pub passed: Option<bool>,
    pub tests_passed: usize,
    pub tests_failed: usize,
    pub tests_skipped: usize,
    /// `"{test_name}: {message}"` per failed test.
    pub failures: Vec<String>,
    /// Every test run, in order.
    pub tests: Vec<TestResult>,
}

impl CapabilityResult {
    fn skipped(detected: bool) -> Self {
        CapabilityResult { detected, passed: None, tests_skipped: 1, ..Default::default() }
    }
}

/// `CapabilityReport`: per-capability results of a [`validate`] run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub checkpointer_name: String,
    /// Keyed by capability name, in run order.
    pub results: IndexMap<String, CapabilityResult>,
}

impl Report {
    pub fn get(&self, cap: Capability) -> Option<&CapabilityResult> {
        self.results.get(cap.as_str())
    }

    /// `passed_all_base()`: every base capability ran and passed.
    pub fn passed_all_base(&self) -> bool {
        Capability::base().all(|c| self.get(c).is_some_and(|r| r.passed == Some(true)))
    }

    /// `passed_all()`: every detected capability passed.
    pub fn passed_all(&self) -> bool {
        self.results.values().all(|r| !r.detected || r.passed == Some(true))
    }

    /// `conformance_level()`: "FULL", "BASE+PARTIAL", "BASE" or "NONE".
    pub fn conformance_level(&self) -> &'static str {
        if self.passed_all() {
            "FULL"
        } else if self.passed_all_base() {
            "BASE+PARTIAL"
        } else if Capability::base().any(|c| self.get(c).is_some_and(|r| r.passed == Some(true))) {
            "BASE"
        } else {
            "NONE"
        }
    }

    /// `print_report()`: the report on stdout.
    pub fn print_report(&self) {
        print!("{self}");
    }

    /// `to_dict()`: the JSON form used by the conformance report.
    pub fn to_json(&self) -> Value {
        let results: serde_json::Map<String, Value> = self
            .results
            .iter()
            .map(|(k, r)| {
                let v = json!({
                    "detected": r.detected,
                    "passed": r.passed,
                    "tests_passed": r.tests_passed,
                    "tests_failed": r.tests_failed,
                    "tests_skipped": r.tests_skipped,
                    "failures": r.failures,
                });
                (k.clone(), v)
            })
            .collect();
        json!({"checkpointer_name": self.checkpointer_name, "conformance_level": self.conformance_level(), "results": results})
    }
}

/// `print_report()`'s text.
impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let border = "=".repeat(52);
        writeln!(f, "\n  {border}")?;
        writeln!(f, "    Checkpointer Validation: {}", self.checkpointer_name)?;
        writeln!(f, "  {border}")?;
        for (title, base) in [("BASE CAPABILITIES", true), ("EXTENDED CAPABILITIES", false)] {
            writeln!(f, "    {title}")?;
            let mut caps: Vec<Capability> = Capability::ALL.into_iter().filter(|c| c.is_base() == base).collect();
            caps.sort_by_key(|c| c.as_str());
            for cap in caps {
                let (icon, suffix) = match self.get(cap) {
                    None => ("  ", "(no tests)".to_string()),
                    Some(r) if !r.detected => ("⊘ ", "(not implemented)".to_string()),
                    Some(r) if r.passed == Some(true) => ("✅", String::new()),
                    Some(r) if r.passed == Some(false) => ("❌", format!("({} failed)", r.tests_failed)),
                    Some(_) => ("⏭ ", "(skipped)".to_string()),
                };
                writeln!(f, "      {icon} {:20} {suffix}", cap.as_str())?;
            }
            writeln!(f)?;
        }
        let total = self.results.values().filter(|r| r.detected).count();
        let passed = self.results.values().filter(|r| r.detected && r.passed == Some(true)).count();
        writeln!(f, "    Result: {} ({passed}/{total})", self.conformance_level())?;
        writeln!(f, "  {border}\n")
    }
}

// ------------------------------------------------------------------------------ validate

/// A fresh saver per capability suite (`RegisteredCheckpointer.create`).
pub type SaverFactory = Arc<dyn Fn() -> BoxFut<Saver> + Send + Sync>;

/// `ProgressCallbacks`: incremental output while validating.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Progress {
    /// `ProgressCallbacks.quiet()` / `None`.
    #[default]
    Quiet,
    /// `ProgressCallbacks.default()`: `.` per pass, `F` per fail.
    Dots,
    /// `ProgressCallbacks.verbose()`: per-test names and errors.
    Verbose,
}

impl Progress {
    fn cap_start(self, cap: Capability, detected: bool) {
        use std::io::Write;
        match (self, detected) {
            (Progress::Quiet, _) => {}
            (_, false) => println!("  ⊘ {cap} (not implemented)"),
            (Progress::Dots, true) => {
                print!("  {cap}: ");
                let _ = std::io::stdout().flush();
            }
            (Progress::Verbose, true) => println!("  {cap}:"),
        }
    }

    fn test_result(self, name: &str, passed: bool, error: Option<&str>) {
        use std::io::Write;
        match self {
            Progress::Quiet => {}
            Progress::Dots => {
                print!("{}", if passed { "." } else { "F" });
                let _ = std::io::stdout().flush();
            }
            Progress::Verbose => {
                println!("    {} {name}", if passed { "✓" } else { "✗" });
                for line in error.unwrap_or_default().trim_end().lines() {
                    println!("      {line}");
                }
            }
        }
    }

    fn cap_end(self) {
        if self == Progress::Dots {
            println!();
        }
    }
}

/// `validate(...)` options (`checkpointer_test(name=…, skip_capabilities=…)` plus
/// `validate(capabilities=…, progress=…)`).
#[derive(Clone, Debug, Default)]
pub struct ValidateOpts {
    /// The checkpointer's name in the report.
    pub name: String,
    /// Only these capabilities (`None`: all).
    pub capabilities: Option<BTreeSet<Capability>>,
    /// `skip_capabilities`: never run these.
    pub skip_capabilities: BTreeSet<Capability>,
    pub progress: Progress,
}

impl ValidateOpts {
    pub fn named(name: impl Into<String>) -> Self {
        ValidateOpts { name: name.into(), ..Default::default() }
    }
}

/// Run one capability's spec tests on `saver`: each test in its own task, so a panic fails
/// only that test (upstream catches every exception per test).
pub async fn run_capability(cap: Capability, saver: &Saver, progress: Progress) -> CapabilityResult {
    let mut r = CapabilityResult { detected: true, ..Default::default() };
    for (name, test) in cap.tests() {
        let outcome = match tokio::spawn(test(saver.clone())).await {
            Ok(res) => res.map_err(|f| f.0),
            Err(e) if e.is_panic() => {
                let p = e.into_panic();
                let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into());
                Err(format!("panicked: {msg}"))
            }
            Err(e) => Err(e.to_string()),
        };
        match outcome {
            Ok(()) => {
                r.tests_passed += 1;
                progress.test_result(name, true, None);
                r.tests.push(TestResult { name, passed: true, error: None });
            }
            Err(msg) => {
                r.tests_failed += 1;
                progress.test_result(name, false, Some(&msg));
                r.failures.push(format!("{name}: {msg}"));
                r.tests.push(TestResult { name, passed: false, error: Some(msg) });
            }
        }
    }
    r.passed = Some(r.tests_failed == 0);
    r
}

/// `validate(registered, capabilities=…, progress=…)`: for each capability (selected and not
/// skipped), make a fresh saver, detect, and run its suite when detected.
pub async fn validate(factory: SaverFactory, opts: ValidateOpts) -> Report {
    let mut report = Report { checkpointer_name: opts.name.clone(), results: IndexMap::new() };
    for cap in Capability::ALL {
        let selected = opts.capabilities.as_ref().is_none_or(|c| c.contains(&cap)) && !opts.skip_capabilities.contains(&cap);
        if !selected {
            opts.progress.cap_start(cap, false);
            report.results.insert(cap.as_str().into(), CapabilityResult::skipped(false));
            continue;
        }
        // Create a fresh checkpointer for each capability suite.
        let saver = factory().await;
        if !DetectedCapabilities::from_saver(&saver).await.contains(cap) {
            opts.progress.cap_start(cap, false);
            report.results.insert(cap.as_str().into(), CapabilityResult::skipped(false));
            continue;
        }
        opts.progress.cap_start(cap, true);
        let r = run_capability(cap, &saver, opts.progress).await;
        opts.progress.cap_end();
        report.results.insert(cap.as_str().into(), r);
    }
    report
}

/// [`validate`] on one saver shared by every suite (threads are random per test, so suites do
/// not collide).
pub async fn validate_saver(saver: &Saver, opts: ValidateOpts) -> Report {
    let s = saver.clone();
    validate(Arc::new(move || -> BoxFut<Saver> { let s = s.clone(); Box::pin(async move { s }) }), opts).await
}
