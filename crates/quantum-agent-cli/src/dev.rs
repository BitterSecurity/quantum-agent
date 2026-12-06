//! `quantum-agent dev`: build the generated server crate with cargo and run it in memory; with
//! reload (the default), source changes rebuild it and — when the build succeeds — restart the
//! server (a failed build keeps the running server).

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use notify::{EventKind, RecursiveMode, Watcher};

use crate::config;
use crate::project::{self, Project, SERVER_BIN};
use crate::source::Source;

pub struct DevOpts {
    pub host: String,
    pub port: u16,
    pub no_reload: bool,
    pub config: PathBuf,
    pub release: bool,
    pub server_log_level: String,
    pub studio_url: Option<String>,
    pub source_override: Option<Source>,
    /// `--tunnel`: a public Cloudflare quick tunnel to the server.
    pub tunnel: bool,
    /// `--debug-port`: a gdb remote-debugging server (`gdbserver`) on this port.
    pub debug_port: Option<u16>,
    /// `--wait-for-client`: start the server only once a debugger attached.
    pub wait_for_client: bool,
    /// `--n-jobs-per-worker` (see [`dev_n_jobs`]): runs the server executes at once.
    pub n_jobs_per_worker: u32,
}

/// `N_JOBS_PER_WORKER` of the dev server: the flag, else 1 — upstream's `run_server` sets
/// `N_JOBS_PER_WORKER = n_jobs_per_worker if not None else 1`, over the environment.
pub fn dev_n_jobs(flag: Option<u32>) -> u32 {
    flag.unwrap_or(1)
}

/// `RUST_LOG` of the dev server when it is not set. Upstream's `langgraph dev` applies
/// `--server-log-level` to the server's own loggers only (`uvicorn`, `uvicorn.error`,
/// `langgraph_api.server`: startup and shutdown); everything else, the per-request access log
/// and the run worker's log included, follows `LOG_LEVEL` (default `INFO`). Here the server's
/// own lifecycle messages are `quantum_agent_api::launch`'s.
pub fn dev_rust_log(log_level: Option<&str>, server_log_level: &str) -> Result<String> {
    let app = rust_log_level(log_level.filter(|v| !v.trim().is_empty()).unwrap_or("INFO"))?;
    Ok(format!("{app},quantum_agent_api::launch={}", rust_log_level(server_log_level)?))
}

/// `$XDG_CACHE_HOME/quantum-agent/target` (else `~/.cache/quantum-agent/target`).
fn shared_target_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("quantum-agent").join("target")
}

/// Python logging level names → `RUST_LOG` levels.
pub fn rust_log_level(py: &str) -> Result<&'static str> {
    Ok(match py.to_ascii_uppercase().as_str() {
        "CRITICAL" | "FATAL" | "ERROR" => "error",
        "WARNING" | "WARN" => "warn",
        "INFO" => "info",
        "DEBUG" => "debug",
        "TRACE" | "NOTSET" => "trace",
        other => bail!("invalid --server-log-level {other:?} (use DEBUG, INFO, WARNING, ERROR or CRITICAL)"),
    })
}

struct Dev {
    opts: DevOpts,
    project: Project,
    target_dir: PathBuf,
    stop: Arc<AtomicBool>,
    /// The tunnel's public URL (`--tunnel`).
    public_url: Option<String>,
    /// `--debug-port` without `--wait-for-client`: the `gdbserver --multi` the server lets
    /// trace it (`QUANTUM_AGENT_DEBUG_PTRACER`).
    debugger: Option<Child>,
}

impl Dev {
    fn load(opts: DevOpts, stop: Arc<AtomicBool>) -> Result<Dev> {
        let project = load_project(&opts.config, opts.source_override.as_ref())?;
        // one cargo target directory for every project (dependencies compile once), the
        // binary copied into the project's work dir after each build
        let target_dir = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(shared_target_dir);
        Ok(Dev { opts, project, target_dir, stop, public_url: None, debugger: None })
    }

    /// Resolve the project again: the config and the crates' manifests (their QuantumAgent
    /// source) may have changed since the last build.
    fn reload(&mut self) -> Result<()> {
        self.project = load_project(
            &self.project.config_path,
            self.opts.source_override.as_ref(),
        )?;
        Ok(())
    }

    fn built(&self) -> PathBuf {
        self.target_dir.join(if self.opts.release { "release" } else { "debug" }).join(SERVER_BIN)
    }

    /// The project's copy of the server binary (projects share the target directory).
    fn binary(&self) -> PathBuf {
        self.project.work_dir().join("bin").join(SERVER_BIN)
    }

    /// Regenerate the server crate and `cargo build` it.
    fn build(&self) -> Result<bool> {
        let server_dir = self.project.server_dir();
        self.project.write_server_crate(&server_dir, None, false)?;
        let mut cmd = Command::new("cargo");
        cmd.arg("build").arg("--manifest-path").arg(server_dir.join("Cargo.toml")).arg("--bin").arg(SERVER_BIN);
        if self.opts.release {
            cmd.arg("--release");
        }
        cmd.env("CARGO_TARGET_DIR", &self.target_dir);
        // bundled SQLite syncs commits with fdatasync, as the system SQLite Python uses
        cmd.env("LIBSQLITE3_FLAGS", "-DHAVE_FDATASYNC=1");
        let st = cmd.status().context("cannot run cargo (is the Rust toolchain installed?)")?;
        if st.success() {
            let bin = self.binary();
            std::fs::create_dir_all(bin.parent().expect("bin dir"))?;
            // a new inode: the running server keeps its executable until it is restarted
            let tmp = bin.with_extension("new");
            std::fs::copy(self.built(), &tmp).with_context(|| format!("cannot copy {}", self.built().display()))?;
            std::fs::rename(&tmp, &bin)?;
        }
        Ok(st.success())
    }

    fn start(&self) -> Result<Child> {
        // `--debug-port --wait-for-client`: the server runs under gdbserver, stopped at its entry
        // until a debugger attaches and continues (debugpy's `wait_for_client()`)
        let mut cmd = match self.opts.debug_port.filter(|_| self.opts.wait_for_client) {
            Some(port) => {
                let mut c = Command::new("gdbserver");
                c.arg(format!("{}:{port}", self.opts.host)).arg(self.binary());
                c
            }
            None => Command::new(self.binary()),
        };
        if let Some(g) = &self.debugger {
            // only this gdbserver may attach (Yama `ptrace_scope` 1 refuses non-ancestors)
            cmd.env("QUANTUM_AGENT_DEBUG_PTRACER", g.id().to_string());
        }
        cmd.arg("--host").arg(&self.opts.host).arg("--port").arg(self.opts.port.to_string());
        // the dev server is in memory, as upstream's
        cmd.env_remove("DATABASE_URI");
        for (k, v) in self.project.config.env_vars(&self.project.config_dir)? {
            // values already in the environment win (dotenv semantics)
            if std::env::var_os(&k).is_none() {
                cmd.env(k, v);
            }
        }
        // quantum-agent.json settings as JSON (`run_server`), local development (Studio auth)
        for (k, v) in self.project.config.server_env() {
            cmd.env(k, v);
        }
        cmd.env("QUANTUM_AGENT_API_VARIANT", "local_dev");
        if self.project.config.ui.is_some() {
            cmd.env("QUANTUM_AGENT_UI_ROOT_DIR", self.project.work_dir().join("ui"));
        }
        // in-memory state kept across restarts and reloads (upstream pickles it into .langgraph_api)
        if !self.project.config.disable_persistence {
            cmd.env("QUANTUM_AGENT_DEV_STATE", self.project.work_dir().join("dev-state.json"));
        }
        // concurrent runs: the flag or 1, over the environment and the env file (upstream)
        cmd.env("N_JOBS_PER_WORKER", self.opts.n_jobs_per_worker.to_string());
        if std::env::var_os("RUST_LOG").is_none() {
            cmd.env("RUST_LOG", dev_rust_log(std::env::var("LOG_LEVEL").ok().as_deref(), &self.opts.server_log_level)?);
        }
        cmd.current_dir(&self.project.config_dir);
        cmd.spawn().with_context(|| format!("cannot start {}", self.binary().display()))
    }

    fn api_url(&self) -> String {
        let host = if self.opts.host == "0.0.0.0" || self.opts.host == "::" { "127.0.0.1" } else { self.opts.host.as_str() };
        format!("http://{host}:{}", self.opts.port)
    }
}

/// Load and validate the config, printing warnings.
pub fn load_project(config_path: &Path, source_override: Option<&Source>) -> Result<Project> {
    let path = config::resolve_config_path(config_path)?;
    let raw = config::load_raw(&path)?;
    for w in config::unknown_keys(&raw) {
        eprintln!("warning: {w}");
    }
    let cfg = config::validate(&raw).map_err(anyhow::Error::msg)?;
    for w in &cfg.warnings {
        eprintln!("warning: {w}");
    }
    Project::resolve(&path, cfg, source_override)
}

/// `GET /ok` answered with 200.
pub fn probe_ok(url_host: &str, port: u16) -> bool {
    let Some(addr) = (url_host, port).to_socket_addrs().ok().and_then(|mut a| a.next()) else { return false };
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else { return false };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    if s.write_all(format!("GET /ok HTTP/1.1\r\nHost: {url_host}\r\nConnection: close\r\n\r\n").as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 12];
    s.read_exact(&mut buf).is_ok() && buf.starts_with(b"HTTP/1.1 200")
}

/// Wait until the server answers `/ok`, the child exits, or Ctrl-C.
fn wait_ready(dev: &Dev, child: &mut Child) -> Result<Option<ExitStatus>> {
    let host = if dev.opts.host == "0.0.0.0" || dev.opts.host == "::" { "127.0.0.1".to_string() } else { dev.opts.host.clone() };
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if let Some(st) = child.try_wait()? {
            return Ok(Some(st));
        }
        if probe_ok(&host, dev.opts.port) || dev.stop.load(Ordering::SeqCst) {
            return Ok(None);
        }
        if Instant::now() > deadline && !(dev.opts.debug_port.is_some() && dev.opts.wait_for_client) {
            bail!("the server did not answer /ok within 120 s");
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// SIGTERM (graceful drain), then SIGKILL after `grace`.
fn stop_child(child: &mut Child, grace: Duration) {
    if child.try_wait().ok().flatten().is_some() {
        return;
    }
    let pid = nix::unistd::Pid::from_raw(child.id() as i32);
    let _ = nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGTERM);
    let deadline = Instant::now() + grace;
    while Instant::now() < deadline {
        if child.try_wait().ok().flatten().is_some() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn banner(dev: &Dev) {
    let api = dev.public_url.clone().unwrap_or_else(|| dev.api_url());
    let studio = dev.opts.studio_url.clone().unwrap_or_else(|| "https://smith.langchain.com".into());
    println!(
        "\n        Welcome to\n\n╦  ┌─┐┌┐┌┌─┐╔═╗┬─┐┌─┐┌─┐┬ ┬\n║  ├─┤││││ ┬║ ╦├┬┘├─┤├─┘├─┤\n╩═╝┴ ┴┘└┘└─┘╚═╝┴└─┴ ┴┴  ┴ ┴  (Rust)\n\n\
         - 🚀 API: {api}\n- 🎨 Studio UI: {}/studio/?baseUrl={api}\n\n\
         This in-memory server is designed for development and testing.\nFor production use, please use `quantum-agent up` or `quantum-agent build`.\n",
        studio.trim_end_matches('/')
    );
}

/// Paths whose changes trigger a rebuild (sources, manifests, the config, the env file).
fn relevant(path: &Path, dev: &Dev) -> bool {
    if path.components().any(|c| matches!(c.as_os_str().to_str(), Some("target" | ".git" | project::WORK_DIR))) {
        return false;
    }
    if path == dev.project.config_path || dev.project.config.env_file(&dev.project.config_dir).is_some_and(|f| f == path) {
        return true;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    !(name.ends_with('~') || name.starts_with(".#") || name.ends_with(".swp") || name.ends_with(".tmp"))
}

/// (Re)register the watched paths: crate directories, and the config / env file when they are
/// outside them.
fn rewatch(w: &mut notify::RecommendedWatcher, dev: &Dev, watched: &mut Vec<PathBuf>) -> Result<()> {
    for p in watched.drain(..) {
        let _ = w.unwatch(&p);
    }
    for d in dev.project.watch_dirs() {
        w.watch(&d, RecursiveMode::Recursive)?;
        watched.push(d);
    }
    if !watched.iter().any(|d| dev.project.config_dir.starts_with(d)) {
        w.watch(&dev.project.config_path, RecursiveMode::NonRecursive)?;
        watched.push(dev.project.config_path.clone());
        if let Some(f) = dev.project.config.env_file(&dev.project.config_dir).filter(|f| f.exists()) {
            w.watch(&f, RecursiveMode::NonRecursive)?;
            watched.push(f);
        }
    }
    Ok(())
}

/// Watch the project's crates, `dependencies`, the config and the env file; call `on_change`
/// after each debounced burst of relevant changes, until `stop` (`up --watch`).
pub fn watch_project(p: &Project, stop: Arc<AtomicBool>, mut on_change: impl FnMut() -> Result<()>) -> Result<()> {
    let (tx, rx) = mpsc::channel::<PathBuf>();
    let mut w = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
        if let Ok(ev) = res
            && matches!(ev.kind, EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_))
        {
            for p in ev.paths {
                let _ = tx.send(p);
            }
        }
    })?;
    let mut dirs = p.watch_dirs();
    for d in &dirs {
        w.watch(d, RecursiveMode::Recursive)?;
    }
    if !dirs.iter().any(|d| p.config_dir.starts_with(d)) {
        w.watch(&p.config_path, RecursiveMode::NonRecursive)?;
        dirs.push(p.config_path.clone());
    }
    eprintln!("Watching for changes in: {}", dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "));
    let skip = |path: &Path| {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        path.components().any(|c| matches!(c.as_os_str().to_str(), Some("target" | ".git" | project::WORK_DIR)))
            || name.ends_with('~')
            || name.starts_with(".#")
            || name.ends_with(".swp")
            || name.ends_with(".tmp")
    };
    while !stop.load(Ordering::SeqCst) {
        let first = match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(p) => p,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("file watcher stopped"),
        };
        let mut changed = vec![first];
        while let Ok(p) = rx.recv_timeout(Duration::from_millis(300)) {
            changed.push(p);
        }
        changed.retain(|c| !skip(c));
        if let Some(c) = changed.first() {
            eprintln!("Changes detected in {}; rebuilding...", c.display());
            if let Err(e) = on_change() {
                eprintln!("error: {e:#}");
            }
        }
    }
    Ok(())
}

const CLOUDFLARED_VERSION: &str = "2025.2.1";

/// `cloudflared`: on `PATH`, else downloaded to `~/.quantum-agent/cloudflared/<version>/` (upstream's
/// `ensure_cloudflared`; `QUANTUM_AGENT_CLOUDFLARED_VERSION` overrides the version).
fn ensure_cloudflared() -> Result<PathBuf> {
    if let Ok(out) = Command::new("cloudflared").arg("--version").output()
        && out.status.success()
    {
        return Ok(PathBuf::from("cloudflared"));
    }
    let version = std::env::var("QUANTUM_AGENT_CLOUDFLARED_VERSION").unwrap_or_else(|_| CLOUDFLARED_VERSION.into());
    let arch = match std::env::consts::ARCH {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        "x86" => "386",
        a => bail!("Unsupported architecture: {a}"),
    };
    let (file, archive) = match std::env::consts::OS {
        "linux" => (format!("cloudflared-linux-{arch}"), false),
        "macos" => (format!("cloudflared-darwin-{arch}.tgz"), true),
        os => bail!("Unsupported platform: {os}"),
    };
    let home = std::env::var_os("HOME").map(PathBuf::from).context("HOME is not set")?;
    let dir = home.join(".quantum-agent").join("cloudflared").join(&version);
    let bin = dir.join(if archive { "cloudflared" } else { file.as_str() });
    if !bin.exists() {
        std::fs::create_dir_all(&dir)?;
        let url = format!("https://github.com/cloudflare/cloudflared/releases/download/{version}/{file}");
        eprintln!("Downloading cloudflared from {url}");
        let dl = dir.join(format!("{file}.part"));
        let st = Command::new("curl").args(["-fsSL", "--retry", "3", "-o"]).arg(&dl).arg(&url).status().context("curl is needed to download cloudflared")?;
        if !st.success() {
            bail!("cannot download {url}");
        }
        if archive {
            let st = Command::new("tar").arg("-xzf").arg(&dl).arg("-C").arg(&dir).arg("cloudflared").status()?;
            if !st.success() {
                bail!("cannot extract {}", dl.display());
            }
            std::fs::remove_file(&dl)?;
        } else {
            std::fs::rename(&dl, &bin)?;
        }
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))?;
    }
    Ok(bin)
}

/// Start `cloudflared tunnel --url http://localhost:<port>` and wait for its public
/// `*.trycloudflare.com` URL (upstream `start_tunnel`).
fn start_tunnel(port: u16) -> Result<(Child, String)> {
    let bin = ensure_cloudflared()?;
    let mut child = Command::new(&bin)
        .args(["tunnel", "--url", &format!("http://localhost:{port}")])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .with_context(|| format!("cannot start {}", bin.display()))?;
    let (tx, rx) = mpsc::channel::<String>();
    for stream in [child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>), child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>)].into_iter().flatten() {
        let tx = tx.clone();
        std::thread::spawn(move || {
            use std::io::BufRead;
            for line in std::io::BufReader::new(stream).lines().map_while(Result::ok) {
                if let Some(i) = line.find("https://") {
                    let url: String = line[i..].chars().take_while(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '/' | '.' | '-')).collect();
                    if url.ends_with(".trycloudflare.com") {
                        let _ = tx.send(url);
                    }
                }
            }
        });
    }
    match rx.recv_timeout(Duration::from_secs(60)) {
        Ok(url) => Ok((child, url)),
        Err(_) => {
            let _ = child.kill();
            bail!("cloudflared did not report a tunnel URL within 60 s")
        }
    }
}

/// Upstream's UI bundler (`npx @langchain/langgraph-ui watch`), when `ui` is set: bundles the
/// components into `.quantum-agent/ui` (`schemas.json`, `public/`), rebuilding on changes.
fn start_ui_bundler(p: &Project) -> Result<Option<Child>> {
    let Some(ui) = &p.config.ui else { return Ok(None) };
    let out = p.work_dir().join("ui");
    std::fs::create_dir_all(&out)?;
    let mut cmd = Command::new("npx");
    cmd.args(["-y", "@langchain/langgraph-ui@latest", "watch", "-o"]).arg(&out).current_dir(&p.config_dir).env("LANGGRAPH_UI", ui.to_string());
    for (_, v) in p.config.server_env().into_iter().filter(|(k, _)| k == "QUANTUM_AGENT_UI_CONFIG") {
        cmd.env("LANGGRAPH_UI_CONFIG", v);
    }
    let child = cmd.spawn().context("To run QuantumAgent with UI support, Node.js and npm are required (npx not found)")?;
    eprintln!("Started UI bundler process [{}]", child.id());
    Ok(Some(child))
}

pub fn run(opts: DevOpts) -> Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGINT, stop.clone())?;
    signal_hook::flag::register(signal_hook::consts::SIGTERM, stop.clone())?;
    let mut dev = Dev::load(opts, stop.clone())?;
    // watch before the first build: changes made while it builds or starts are not lost
    let (tx, rx) = mpsc::channel::<PathBuf>();
    let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
        if let Ok(ev) = res
            && matches!(ev.kind, EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_))
        {
            for p in ev.paths {
                let _ = tx.send(p);
            }
        }
    })?;
    let mut watched: Vec<PathBuf> = Vec::new();
    if !dev.opts.no_reload {
        rewatch(&mut watcher, &dev, &mut watched)?;
    }
    let t0 = Instant::now();
    eprintln!("Building the server for {} graph(s) with cargo...", dev.project.graphs.len());
    if !dev.build()? {
        bail!("cargo build failed");
    }
    if stop.load(Ordering::SeqCst) {
        return Ok(());
    }
    let mut tunnel = None;
    if dev.opts.tunnel {
        eprintln!("Starting Cloudflare Tunnel...");
        let (child, url) = start_tunnel(dev.opts.port)?;
        dev.public_url = Some(url);
        tunnel = Some(child);
    }
    let _tunnel_guard = scopeguard_kill(&mut tunnel);
    let mut bundler = start_ui_bundler(&dev.project)?;
    let _bundler_guard = scopeguard_kill(&mut bundler);
    if let Some(port) = dev.opts.debug_port
        && !start_debugger(&mut dev, port)?
    {
        return Ok(());
    }
    let _debugger_guard = scopeguard_kill(&mut dev.debugger);
    let mut child = Some(dev.start()?);
    if dev.debugger.is_some() {
        attach_hint(&dev, child.as_ref().expect("child").id());
    }
    if let Some(st) = wait_ready(&dev, child.as_mut().expect("child"))? {
        bail!("the server exited during startup ({st})");
    }
    banner(&dev);
    eprintln!("Server ready in {:.1}s", t0.elapsed().as_secs_f64());
    if !watched.is_empty() {
        eprintln!("Watching for changes in: {}", watched.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
    }

    if dev.opts.no_reload {
        loop {
            if stop.load(Ordering::SeqCst) {
                if let Some(c) = child.as_mut() {
                    stop_child(c, Duration::from_secs(35));
                }
                return Ok(());
            }
            if let Some(st) = child.as_mut().expect("child").try_wait()? {
                if st.success() {
                    return Ok(());
                }
                bail!("server exited ({st})");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    let mut reported_exit = false;
    loop {
        if stop.load(Ordering::SeqCst) {
            if let Some(c) = child.as_mut() {
                stop_child(c, Duration::from_secs(35));
            }
            return Ok(());
        }
        if let Some(c) = child.as_mut()
            && let Some(st) = c.try_wait()?
            && !reported_exit
        {
            eprintln!("Server exited ({st}); waiting for changes to rebuild...");
            reported_exit = true;
        }
        let first = match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(p) => p,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("file watcher stopped"),
        };
        // debounce: collect the burst of events of one save
        let mut changed = vec![first];
        while let Ok(p) = rx.recv_timeout(Duration::from_millis(150)) {
            changed.push(p);
        }
        changed.retain(|p| relevant(p, &dev));
        if changed.is_empty() {
            continue;
        }
        let t = Instant::now();
        eprintln!("Changes detected in {}; rebuilding...", changed[0].display());
        let config_changed = changed.contains(&dev.project.config_path);
        if let Err(e) = dev.reload() {
            eprintln!("error: {e:#}\nKeeping the running server.");
            continue;
        }
        if config_changed {
            rewatch(&mut watcher, &dev, &mut watched)?;
        }
        match dev.build() {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("Build failed; keeping the running server.");
                continue;
            }
            Err(e) => {
                eprintln!("error: {e:#}");
                continue;
            }
        }
        if let Some(mut c) = child.take() {
            stop_child(&mut c, Duration::from_secs(35));
        }
        let mut c = dev.start()?;
        match wait_ready(&dev, &mut c)? {
            Some(st) => {
                eprintln!("Server exited during startup ({st}); waiting for changes...");
                reported_exit = true;
            }
            None => {
                eprintln!("Reloaded in {:.1}s — {}", t.elapsed().as_secs_f64(), dev.api_url());
                if dev.debugger.is_some() {
                    attach_hint(&dev, c.id());
                }
                reported_exit = false;
            }
        }
        child = Some(c);
    }
}

/// Kills the UI bundler when `dev` returns.
struct KillOnDrop(Option<u32>);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            let _ = nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), nix::sys::signal::Signal::SIGTERM);
        }
    }
}

/// `--debug-port`, as upstream's `debugpy.listen((host, port))`: a gdb remote server on the port.
/// Without `--wait-for-client` it is `gdbserver --multi` (the server runs; a debugger attaches
/// when it likes); with it, the server runs under gdbserver ([`Dev::start`]). Without gdbserver
/// installed, `dev` warns and returns without serving, as upstream's does without debugpy.
fn start_debugger(dev: &mut Dev, port: u16) -> Result<bool> {
    if Command::new("gdbserver").arg("--version").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().is_err() {
        eprintln!("WARNING: gdbserver is not installed. Debugging will not be available.");
        eprintln!("To enable debugging, install gdbserver (e.g. apt install gdbserver).");
        return Ok(false);
    }
    let addr = format!("{}:{port}", dev.opts.host);
    eprintln!("🐛 Debugger listening on port {port}. Waiting for client to attach...");
    eprintln!("To attach the debugger:");
    eprintln!("1. Open your debugger client (rust-gdb, gdb, or an IDE's gdb remote configuration).");
    eprintln!("2. Connect to the server:\n   - Host: {}\n   - Port: {port}", dev.opts.host);
    if dev.opts.wait_for_client {
        eprintln!("3. `rust-gdb {}`, `target remote {addr}`, then `continue` to start the server.", dev.binary().display());
    } else {
        let mut c = Command::new("gdbserver");
        c.arg("--multi").arg(&addr).stdin(std::process::Stdio::null());
        dev.debugger = Some(c.spawn().context("cannot start gdbserver")?);
    }
    Ok(true)
}

/// How to attach to the running server (its pid changes with every reload).
fn attach_hint(dev: &Dev, pid: u32) {
    if let Some(port) = dev.opts.debug_port {
        // with the binary loaded locally gdb reads its symbols from disk, not over the connection
        eprintln!("3. `rust-gdb {}`, `target extended-remote {}:{port}`, then `attach {pid}` (the server's pid).", dev.binary().display(), dev.opts.host);
    }
}

fn scopeguard_kill(c: &mut Option<Child>) -> KillOnDrop {
    KillOnDrop(c.as_ref().map(Child::id))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A graph crate's new QuantumAgent rev reaches the regenerated server crate.
    #[test]
    fn reload_follows_crate_manifests() {
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        let manifest = |rev: &str| {
            let deps = format!("quantum-agent = {{ git = \"https://x/qa\", rev = \"{rev}\" }}");
            let s =
                format!("[package]\nname = \"a\"\nversion = \"0.1.0\"\n[dependencies]\n{deps}\n");
            std::fs::write(root.join("Cargo.toml"), s).unwrap();
        };
        manifest("abc");
        std::fs::create_dir(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "").unwrap();
        std::fs::write(
            root.join("quantum-agent.json"),
            r#"{"graphs": {"a": ".:graph"}}"#,
        )
        .unwrap();
        let opts = DevOpts {
            host: "127.0.0.1".into(),
            port: 0,
            no_reload: false,
            config: root.join("quantum-agent.json"),
            release: false,
            server_log_level: "WARNING".into(),
            studio_url: None,
            source_override: None,
            tunnel: false,
            debug_port: None,
            wait_for_client: false,
            n_jobs_per_worker: 1,
        };
        let mut dev = Dev::load(opts, Arc::new(AtomicBool::new(false))).unwrap();
        let server = |dev: &Dev| {
            dev.project
                .server_sources(&dev.project.server_dir(), false)
                .0
        };
        assert!(server(&dev).contains("rev = \"abc\""));
        manifest("def");
        dev.reload().unwrap();
        assert!(server(&dev).contains("rev = \"def\""), "{}", server(&dev));
    }

    #[test]
    fn log_levels() {
        assert_eq!(rust_log_level("WARNING").unwrap(), "warn");
        assert_eq!(rust_log_level("debug").unwrap(), "debug");
        assert!(rust_log_level("loud").is_err());
    }

    #[test]
    fn n_jobs_default_is_one_as_upstream_dev() {
        assert_eq!(dev_n_jobs(None), 1);
        assert_eq!(dev_n_jobs(Some(10)), 10);
        assert_eq!(dev_n_jobs(Some(0)), 0);
    }

    #[test]
    fn dev_logs_app_at_log_level_and_server_at_server_level() {
        // upstream defaults: LOG_LEVEL INFO, --server-log-level WARNING
        assert_eq!(dev_rust_log(None, "WARNING").unwrap(), "info,quantum_agent_api::launch=warn");
        assert_eq!(dev_rust_log(Some(""), "WARNING").unwrap(), "info,quantum_agent_api::launch=warn");
        assert_eq!(dev_rust_log(Some("debug"), "INFO").unwrap(), "debug,quantum_agent_api::launch=info");
        assert!(dev_rust_log(Some("loud"), "INFO").is_err());
    }
}
