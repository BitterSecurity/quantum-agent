//! `quantum-agent`: the Quantum Agent CLI for Rust projects.
//!
//! Graphs in `quantum-agent.json` are `"<crate dir>:<function>"`; the CLI generates a server crate
//! that registers them with `quantum-agent-api` and builds it with cargo (`dev`) or in a
//! multi-stage Docker image (`build`, `up`, `dockerfile`). See `DEVIATIONS.md` for compatibility
//! notes and Rust-specific options.

#[cfg(test)]
#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;
mod config;
mod dev;
mod docker;
mod project;
mod source;
mod templates;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::docker::{ApiImage, ComposeOpts, ImageOpts};
use crate::project::Project;
use crate::source::Source;

const DEFAULT_PORT: u16 = 8123;

#[derive(Parser)]
#[command(name = "quantum-agent", version, about = "QuantumAgent CLI for Rust projects", propagate_version = true)]
struct Cli {
    /// Where `new` takes the QuantumAgent crates from: a git URL, or a local checkout (or its
    /// `crates` directory). Default: the commit this CLI was built from, or, for a CLI installed
    /// from crates.io, the crates.io release of its own version (`quantum-agent = "=<version>"`).
    /// Other commands follow the graph crates' `quantum-agent` dependency (a crates.io version, git
    /// or path) and use this only when no graph crate declares one (it reaches QuantumAgent
    /// indirectly); a different one is an error.
    #[arg(
        long,
        global = true,
        env = "QUANTUM_AGENT",
        value_name = "PATH|GIT-URL"
    )]
    quantum_agent: Option<String>,
    /// Commit or tag of the QuantumAgent git repository (written as `rev`, so not a branch).
    /// Alone, it applies to the repository this CLI was built from.
    #[arg(long, global = true, env = "QUANTUM_AGENT_REV", value_name = "REV")]
    quantum_agent_rev: Option<String>,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum RuntimeMode {
    #[value(name = "combined_queue_worker")]
    CombinedQueueWorker,
    Distributed,
}

#[derive(Args)]
struct ImageArgs {
    /// Runtime-stage base image (Debian bookworm compatible, glibc). Defaults to debian:bookworm-slim.
    #[arg(long)]
    base_image: Option<String>,
    /// Accepted for compatibility and ignored: the server is built from the QuantumAgent sources.
    #[arg(long)]
    api_version: Option<String>,
    /// Runtime mode. Only `combined_queue_worker` is supported.
    #[arg(long, value_enum, default_value = "combined_queue_worker")]
    engine_runtime_mode: RuntimeMode,
}

#[derive(Subcommand)]
enum Cmd {
    /// 🌱 Create a new QuantumAgent project from a template.
    New {
        /// Directory to create (must be empty or missing).
        path: Option<String>,
        #[arg(long, help = templates::help())]
        template: Option<String>,
        /// Commit, tag or branch of the quantum-agent repository to take an agent template from
        /// (default: its default branch). The generated project pins the resolved commit.
        #[arg(long, value_name = "REV")]
        templates_rev: Option<String>,
    },
    /// 🏃‍♀️‍➡️ Run the server in development mode with hot reloading.
    Dev {
        /// Network interface to bind the development server to. 127.0.0.1 is recommended; only use
        /// 0.0.0.0 in trusted networks.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port number to bind the development server to.
        #[arg(long, default_value_t = 2024)]
        port: u16,
        /// Disable automatic rebuild/restart when code changes are detected.
        #[arg(long)]
        no_reload: bool,
        /// Path to configuration file declaring graphs and environment variables.
        #[arg(long, short = 'c', default_value = "quantum-agent.json")]
        config: PathBuf,
        /// Number of runs the server executes at once (`N_JOBS_PER_WORKER`); default 1, as
        /// upstream's `langgraph dev`.
        #[arg(long)]
        n_jobs_per_worker: Option<u32>,
        /// Accepted for compatibility; the CLI never opens a browser.
        #[arg(long)]
        no_browser: bool,
        /// Enable remote debugging by listening on the specified port (a gdb remote server,
        /// `gdbserver`; attach with rust-gdb / gdb / an IDE).
        #[arg(long)]
        debug_port: Option<u16>,
        /// Wait for a debugger client to attach to the debug port before starting the server.
        #[arg(long)]
        wait_for_client: bool,
        /// URL of the Studio instance the printed link points to.
        #[arg(long)]
        studio_url: Option<String>,
        /// Accepted for compatibility; has no effect (there is no blocking-call detector).
        #[arg(long)]
        allow_blocking: bool,
        /// Expose the server through a public Cloudflare quick tunnel (`cloudflared`, downloaded
        /// on first use as upstream's), for remote frontends such as Studio.
        #[arg(long)]
        tunnel: bool,
        /// Log level of the server's own startup/shutdown messages (DEBUG, INFO, WARNING, ERROR,
        /// CRITICAL), as upstream's; application logs follow LOG_LEVEL (default INFO). RUST_LOG
        /// wins when set.
        #[arg(long, default_value = "WARNING")]
        server_log_level: String,
        /// Not supported: serve HTTPS through a reverse proxy.
        #[arg(long)]
        ssl_certfile: Option<PathBuf>,
        /// Not supported (see --ssl-certfile).
        #[arg(long)]
        ssl_keyfile: Option<PathBuf>,
        /// Build the server with the release profile (slower builds, faster runs).
        #[arg(long)]
        release: bool,
    },
    /// 📦 Build the server Docker image.
    Build {
        #[arg(long, short = 'c', default_value = "quantum-agent.json")]
        config: PathBuf,
        /// Tag for the docker image.
        #[arg(long, short = 't')]
        tag: String,
        /// Target platform(s) to build the image for (`linux/amd64,linux/arm64`; upstream
        /// `langgraph build --platform`).
        #[arg(long, value_name = "PLATFORM")]
        platform: Option<String>,
        /// Pull newer base images (rust builder, runtime base) during the build.
        #[arg(long, overrides_with = "no_pull")]
        pull: bool,
        #[arg(long)]
        no_pull: bool,
        #[command(flatten)]
        image: ImageArgs,
        /// Custom install command, run in the project directory in the builder stage before the
        /// server is compiled (e.g. installing system packages).
        #[arg(long)]
        install_command: Option<String>,
        /// Custom build command, run after the install command and before `cargo build`
        /// (e.g. code generation).
        #[arg(long)]
        build_command: Option<String>,
        /// Extra arguments passed to `docker build`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        docker_build_args: Vec<String>,
    },
    /// 🐳 Generate a Dockerfile for the server, with Docker Compose options.
    Dockerfile {
        /// Where to write the Dockerfile.
        save_path: PathBuf,
        #[arg(long, short = 'c', default_value = "quantum-agent.json")]
        config: PathBuf,
        /// Also write docker-compose.yml (with Postgres), .env and .dockerignore.
        #[arg(long)]
        add_docker_compose: bool,
        #[command(flatten)]
        image: ImageArgs,
    },
    /// 🚀 Launch the server with Docker Compose (and Postgres).
    Up {
        #[arg(long, short = 'c', default_value = "quantum-agent.json")]
        config: PathBuf,
        /// Advanced: path to a docker-compose.yml with additional services to launch.
        #[arg(long, short = 'd')]
        docker_compose: Option<PathBuf>,
        /// Target platform(s) for the API image build (`linux/amd64,linux/arm64`; upstream
        /// `langgraph up --platform`).
        #[arg(long, value_name = "PLATFORM")]
        platform: Option<String>,
        /// Port to expose.
        #[arg(long, short = 'p', default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Interface the API port is published on (upstream publishes on all interfaces).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Recreate containers even if their configuration and image haven't changed.
        #[arg(long, overrides_with = "no_recreate")]
        recreate: bool,
        #[arg(long)]
        no_recreate: bool,
        /// Pull the Postgres image and newer base images (default).
        #[arg(long, overrides_with = "no_pull")]
        pull: bool,
        /// Use local images only.
        #[arg(long)]
        no_pull: bool,
        /// Show more output from docker.
        #[arg(long)]
        verbose: bool,
        /// Rebuild and restart the API container when the sources change (the CLI watches the
        /// sources and re-stages the build context).
        #[arg(long)]
        watch: bool,
        /// Postgres URI to use for the database. Defaults to launching a local database.
        #[arg(long)]
        postgres_uri: Option<String>,
        #[command(flatten)]
        image_args: ImageArgs,
        /// URL of the Studio instance. Defaults to https://smith.langchain.com
        #[arg(long)]
        studio_url: Option<String>,
        /// URL that Studio uses to access the API. Defaults to http://127.0.0.1:[PORT]
        #[arg(long)]
        api_url: Option<String>,
        /// Deprecated alias of `--api-url` (hidden, as upstream's).
        #[arg(long, hide = true)]
        debugger_base_url: Option<String>,
        /// Docker image for the API service (skips building), e.g. one made by `quantum-agent build`.
        #[arg(long)]
        image: Option<String>,
        /// Wait for services to start before returning. Implies --detach.
        #[arg(long)]
        wait: bool,
    },
    /// 🛑 Stop the services started by `quantum-agent up` (Rust CLI addition).
    Down {
        #[arg(long, short = 'c', default_value = "quantum-agent.json")]
        config: PathBuf,
        /// Also remove the Postgres data volume.
        #[arg(long, short = 'v')]
        volumes: bool,
    },
    /// ✅ Validate the QuantumAgent configuration file.
    Validate {
        #[arg(long, short = 'c', default_value = "quantum-agent.json")]
        config: PathBuf,
    },
}

fn check_image_args(a: &ImageArgs) -> Result<()> {
    if a.engine_runtime_mode == RuntimeMode::Distributed {
        bail!("--engine-runtime-mode distributed is not supported by the Rust server (runs execute in the API process)");
    }
    if a.api_version.is_some() {
        eprintln!("warning: --api-version is ignored: the server is built from the QuantumAgent sources");
    }
    Ok(())
}

fn studio_link(port: u16, studio_url: Option<&str>, api_url: Option<&str>) -> Result<String> {
    let valid = |u: &str, opt: &str| -> Result<()> {
        let ok = (u.starts_with("http://") || u.starts_with("https://")) && u.trim() == u && {
            let rest = u.split_once("://").map(|x| x.1).unwrap_or("");
            let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
            !authority.is_empty() && !authority.contains('@')
        };
        if !ok {
            bail!("{opt} must be a valid HTTP(S) URL without credentials.");
        }
        Ok(())
    };
    let studio = studio_url.unwrap_or("https://smith.langchain.com");
    let api = api_url.map(String::from).unwrap_or_else(|| format!("http://127.0.0.1:{port}"));
    valid(studio, "--studio-url")?;
    valid(&api, "--api-url")?;
    if studio.contains('?') || studio.contains('#') {
        bail!("--studio-url must not include a query string or fragment.");
    }
    let enc: String = api.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect();
    Ok(format!("{}/studio/?baseUrl={enc}", studio.trim_end_matches('/')))
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    let source = Source::from_flags(
        cli.quantum_agent.as_deref(),
        cli.quantum_agent_rev.as_deref(),
        source::BUILD_REV,
    )?;
    match cli.command {
        Cmd::New {
            path,
            template,
            templates_rev,
        } => {
            let templates = templates::TemplatesRef {
                url: templates::TEMPLATES_REPOSITORY.to_string(),
                rev: templates_rev,
            };
            let created = templates::create_new(path, template, source.as_ref(), &templates)?;
            println!("🎉 New project created at {}", created.dir.display());
            for s in &created.sources {
                println!("📦 {s}");
            }
            Ok(())
        }
        Cmd::Validate { config } => validate(&config),
        Cmd::Dev { host, port, no_reload, config, n_jobs_per_worker, no_browser: _, debug_port, wait_for_client, studio_url, allow_blocking: _, tunnel, server_log_level, ssl_certfile, ssl_keyfile, release } => {
            if ssl_certfile.is_some() != ssl_keyfile.is_some() {
                bail!("Both --ssl-certfile and --ssl-keyfile must be provided to enable HTTPS.");
            }
            if ssl_certfile.is_some() {
                bail!("--ssl-certfile/--ssl-keyfile are not supported by the Rust dev server; terminate TLS in a reverse proxy.");
            }
            dev::rust_log_level(&server_log_level)?;
            if let Some(s) = &studio_url {
                studio_link(port, Some(s), None)?;
            }
            let n_jobs_per_worker = dev::dev_n_jobs(n_jobs_per_worker);
            dev::run(dev::DevOpts {
                host,
                port,
                no_reload,
                config,
                release,
                server_log_level,
                studio_url,
                source_override: source,
                tunnel,
                debug_port,
                wait_for_client,
                n_jobs_per_worker,
            })
        }
        Cmd::Build { config, tag, platform, pull: _, no_pull, image, install_command, build_command, docker_build_args } => {
            check_image_args(&image)?;
            for (what, c) in [("install_command", &install_command), ("build_command", &build_command)] {
                if c.as_deref().is_some_and(docker::has_disallowed_build_command_content) {
                    bail!("{what} contains disallowed characters or patterns.");
                }
            }
            let p = dev::load_project(&config, source.as_ref())?;
            build(&p, &tag, platform, !no_pull, &ImageOpts { base_image: image.base_image, install_command, build_command }, &docker_build_args)
        }
        Cmd::Dockerfile { save_path, config, add_docker_compose, image } => {
            check_image_args(&image)?;
            dockerfile_cmd(&save_path, &config, add_docker_compose, image.base_image, source.as_ref())
        }
        Cmd::Up { config, docker_compose, platform, port, host, recreate, no_recreate: _, pull: _, no_pull, verbose, watch, postgres_uri, image_args, studio_url, api_url, debugger_base_url, image, wait } => {
            check_image_args(&image_args)?;
            let api_url = match debugger_base_url {
                Some(d) => {
                    if api_url.as_ref().is_some_and(|a| *a != d) {
                        bail!("--api-url and --debugger-base-url cannot specify different URLs.");
                    }
                    eprintln!("Warning: --debugger-base-url is deprecated; use --api-url instead.");
                    Some(d)
                }
                None => api_url,
            };
            let link = studio_link(port, studio_url.as_deref(), api_url.as_deref())?;
            up(UpOpts { config, docker_compose, platform, port, host, recreate, pull: !no_pull, verbose, postgres_uri, base_image: image_args.base_image, image, wait, link, watch }, source.as_ref())
        }
        Cmd::Down { config, volumes } => {
            let path = config::resolve_config_path(&config)?;
            let dir = path.parent().unwrap_or(Path::new("."));
            let cap = docker::check_capabilities()?;
            let mut cmd = compose_cmd(&cap);
            cmd.args(["-p", &docker::compose_project(dir), "down", "--remove-orphans"]);
            if volumes {
                cmd.arg("--volumes");
            }
            docker::run(&mut cmd, "docker compose down")
        }
    }
}

fn validate(config: &Path) -> Result<()> {
    let path = config::resolve_config_path(config)?;
    let raw = config::load_raw(&path)?;
    let unknown = config::unknown_keys(&raw);
    match config::validate(&raw) {
        Ok(cfg) => {
            let n = cfg.graphs.len();
            println!("Configuration file {} is valid. ({n} graph{} found)", path.display(), if n == 1 { "" } else { "s" });
            for w in cfg.warnings.iter().chain(&unknown) {
                println!("  warning: {w}");
            }
            Ok(())
        }
        Err(e) => {
            eprintln!("Error: {e}");
            if !unknown.is_empty() {
                eprintln!();
                for w in &unknown {
                    eprintln!("  warning: {w}");
                }
            }
            std::process::exit(1);
        }
    }
}

fn build(p: &Project, tag: &str, platform: Option<String>, pull: bool, opts: &ImageOpts, extra: &[String]) -> Result<()> {
    eprintln!("Staging the build context...");
    let ctx = docker::stage_context(p, opts)?;
    let mut cmd = Command::new("docker");
    cmd.args(["build", "-f"]).arg(ctx.join("Dockerfile")).args(["-t", tag]);
    if let Some(ref platform) = platform {
        // `docker build --platform a,b` builds multi-platform only through buildx; a plain
        // build errors on a comma, which the message below then explains
        cmd.args(["--platform", platform]);
    }
    if pull {
        cmd.arg("--pull");
    }
    cmd.args(extra).arg(&ctx);
    if let Err(e) = docker::run(&mut cmd, "docker build") {
        if platform.as_deref().is_some_and(|p| p.contains(',')) {
            bail!("{e}\n\nbuilding several platforms at once needs `docker buildx build` — run `docker buildx create` once, then retry");
        }
        return Err(e);
    }
    eprintln!("Built image {tag}");
    Ok(())
}

fn dockerfile_cmd(
    save_path: &Path,
    config: &Path,
    add_compose: bool,
    base_image: Option<String>,
    source: Option<&Source>,
) -> Result<()> {
    let save_path = std::path::absolute(save_path)?;
    let path = config::resolve_config_path(config)?;
    println!("🔍 Validating configuration at path: {}", path.display());
    let p = dev::load_project(&path, source)?;
    println!("✅ Configuration validated!");
    println!("📝 Generating Dockerfile at {}", save_path.display());
    let opts = ImageOpts { base_image, ..Default::default() };
    let ctx = docker::stage_context(&p, &opts)?;
    std::fs::write(&save_path, docker::dockerfile(&p, &opts))?;
    println!("✅ Created: Dockerfile");
    println!("📝 Build it with the staged context (regenerated by every `quantum-agent dockerfile`/`build`/`up`):\n   docker build -f {} {}", save_path.display(), ctx.display());
    if add_compose {
        let dir = save_path.parent().unwrap_or(Path::new("."));
        std::fs::write(dir.join(".dockerignore"), docker::DOCKER_IGNORE)?;
        println!("✅ Created: .dockerignore");
        let cap = docker::check_capabilities()?;
        let context = project::relative_path(dir, &ctx);
        let dockerfile = project::relative_path(&ctx, &save_path);
        let y = docker::compose_yaml(
            &cap,
            &ComposeOpts {
                port: DEFAULT_PORT,
                host: "127.0.0.1".into(),
                postgres_uri: None,
                image: ApiImage::Build { context, dockerfile, pull: false, platform: None },
                env_vars: vec![],
                env_file: Some(".env".into()),
                watch_trigger: None,
            },
        );
        std::fs::write(dir.join("docker-compose.yml"), y)?;
        println!("✅ Created: docker-compose.yml");
        let env = dir.join(".env");
        if env.exists() {
            println!("➖ Skipped: .env. It already exists!");
        } else {
            std::fs::write(&env, "# Add any environment variables for the server below...\n")?;
            println!("✅ Created: .env");
        }
    }
    println!("🎉 Files generated successfully at path {}!", save_path.parent().unwrap_or(Path::new(".")).display());
    Ok(())
}

fn compose_cmd(cap: &docker::Capabilities) -> Command {
    let mut c = Command::new(&cap.compose[0]);
    c.args(&cap.compose[1..]);
    c
}

struct UpOpts {
    config: PathBuf,
    docker_compose: Option<PathBuf>,
    platform: Option<String>,
    port: u16,
    host: String,
    recreate: bool,
    pull: bool,
    verbose: bool,
    postgres_uri: Option<String>,
    base_image: Option<String>,
    image: Option<String>,
    wait: bool,
    link: String,
    /// Rebuild and restart the API service when sources change.
    watch: bool,
}

fn up(o: UpOpts, source: Option<&Source>) -> Result<()> {
    println!("Starting QuantumAgent API server...");
    let cap = docker::check_capabilities()?;
    let p = dev::load_project(&o.config, source)?;
    if o.watch && o.image.is_some() {
        bail!("--watch rebuilds the API image from the sources; it cannot be combined with --image");
    }
    let image = match &o.image {
        Some(i) => ApiImage::Image(i.clone()),
        None => {
            let ctx = docker::stage_context(&p, &ImageOpts { base_image: o.base_image.clone(), ..Default::default() })?;
            ApiImage::Build { context: ctx.display().to_string(), dockerfile: "Dockerfile".into(), pull: o.pull, platform: o.platform.clone() }
        }
    };
    if o.pull && o.postgres_uri.is_none() {
        let mut pull = Command::new("docker");
        pull.args(["pull", docker::POSTGRES_IMAGE]);
        if !o.verbose {
            pull.arg("-q");
        }
        docker::run(&mut pull, "docker pull")?;
    }
    let env_file = p.config.env_file(&p.config_dir).map(|f| f.display().to_string());
    let env_vars = match &p.config.env {
        config::EnvSpec::Vars(_) => p.config.env_vars(&p.config_dir)?,
        _ => vec![],
    };
    let mut env_vars = env_vars;
    env_vars.extend(p.config.server_env());
    // `--watch`, as upstream's: compose's `develop.watch` rebuilds the API (`action: rebuild`) and
    // `docker compose up --watch` runs attached. Upstream watches the sources, which are its build
    // context; here the context is staged from the sources, so compose watches a trigger file the
    // CLI rewrites after re-staging the context from the changed sources.
    let trigger = p.work_dir().join("watch-trigger");
    if o.watch {
        std::fs::create_dir_all(p.work_dir())?;
        std::fs::write(&trigger, "0\n")?;
    }
    let watch_trigger = o.watch.then(|| trigger.display().to_string());
    let yaml = docker::compose_yaml(&cap, &ComposeOpts { port: o.port, host: o.host.clone(), postgres_uri: o.postgres_uri.clone(), image, env_vars, env_file, watch_trigger });
    let project_name = docker::compose_project(&p.config_dir);
    if o.recreate {
        // a fresh database volume, as upstream's `docker volume rm langgraph-data`
        let _ = Command::new("docker").args(["volume", "rm", &format!("{project_name}_quantum-agent-data")]).output();
    }
    let mut cmd = compose_cmd(&cap);
    cmd.arg("-p").arg(&project_name).arg("--project-directory").arg(&p.config_dir);
    if let Some(f) = &o.docker_compose {
        cmd.arg("-f").arg(f);
    }
    cmd.args(["-f", "-", "up", "--remove-orphans"]);
    if o.recreate {
        cmd.args(["--force-recreate", "--renew-anon-volumes"]);
    }
    if o.watch {
        cmd.arg("--watch");
    }
    if o.wait {
        cmd.arg("--wait");
    } else {
        cmd.arg("--abort-on-container-exit");
    }
    // the source watcher (re-stage, then touch the trigger) for as long as compose runs; Ctrl-C
    // reaches the attached compose, which stops the services and exits, then the CLI returns
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGINT, stop.clone())?;
    signal_hook::flag::register(signal_hook::consts::SIGTERM, stop.clone())?;
    let watcher = o.watch.then(|| {
        let (p2, stop2, config, source2, base_image, trigger) = (
            p.clone(),
            stop.clone(),
            o.config.clone(),
            source.cloned(),
            o.base_image.clone(),
            trigger.clone(),
        );
        std::thread::spawn(move || {
            let mut n = 0u64;
            let r = dev::watch_project(&p2, stop2, || {
                // regenerate the server crate and the staged context; compose rebuilds on the trigger
                let p3 = dev::load_project(&config, source2.as_ref())?;
                docker::stage_context(&p3, &ImageOpts { base_image: base_image.clone(), ..Default::default() })?;
                n += 1;
                std::fs::write(&trigger, format!("{n}\n"))?;
                println!("Sources changed; build context re-staged, compose rebuilds the API.");
                Ok(())
            });
            if let Err(e) = r {
                eprintln!("error: source watcher: {e:#}");
            }
        })
    });
    let api = format!("http://{}:{}", if o.host == "0.0.0.0" { "localhost" } else { o.host.as_str() }, o.port);
    let ready = format!("Ready!\n- API: {api}\n- Studio: {}\n", o.link);
    let mut announced = false;
    let r = docker::run_with_stdin(&mut cmd, &yaml, "docker compose up", |line| {
        if o.verbose || !announced {
            println!("{line}");
        }
        if !announced && line.contains("listening") {
            print!("{ready}");
            announced = true;
        }
    });
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    if let Some(w) = watcher {
        let _ = w.join();
    }
    r?;
    if o.wait {
        print!("{ready}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_links() {
        assert_eq!(studio_link(8123, None, None).unwrap(), "https://smith.langchain.com/studio/?baseUrl=http%3A%2F%2F127.0.0.1%3A8123");
        assert_eq!(studio_link(1, Some("https://s.example/"), Some("https://api.example")).unwrap(), "https://s.example/studio/?baseUrl=https%3A%2F%2Fapi.example");
        assert!(studio_link(1, Some("ftp://x"), None).is_err());
        let credential_url = format!("{}://{}:{}@{}", "https", "u", "p", "x");
        assert!(studio_link(1, Some(&credential_url), None).is_err());
        assert!(studio_link(1, Some("https://x?q=1"), None).is_err());
    }

    #[test]
    fn cli_parses() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
        let c = Cli::try_parse_from(["quantum-agent", "build", "-t", "img", "--no-pull", "--", "--network", "host"]).unwrap();
        let Cmd::Build { tag, no_pull, docker_build_args, .. } = c.command else { panic!() };
        assert_eq!(tag, "img");
        assert!(no_pull);
        assert_eq!(docker_build_args, ["--network", "host"]);
        let c = Cli::try_parse_from(["quantum-agent", "up", "--wait", "--port", "9000", "--recreate"]).unwrap();
        assert!(matches!(c.command, Cmd::Up { wait: true, port: 9000, recreate: true, .. }));
        assert!(Cli::try_parse_from(["quantum-agent", "build"]).is_err());
        let secret = "id=git-credentials,src=/home/u/.git-credentials";
        let c =
            Cli::try_parse_from(["quantum-agent", "build", "-t", "img", "--secret", secret]).unwrap();
        let Cmd::Build {
            docker_build_args, ..
        } = c.command
        else {
            panic!()
        };
        assert_eq!(docker_build_args, ["--secret", secret]);
        let c = Cli::try_parse_from([
            "quantum-agent",
            "new",
            "--quantum-agent",
            "https://x/qa",
            "--quantum-agent-rev",
            "v1",
        ])
        .unwrap();
        assert_eq!(
            (c.quantum_agent.as_deref(), c.quantum_agent_rev.as_deref()),
            (Some("https://x/qa"), Some("v1"))
        );
        let c = Cli::try_parse_from([
            "quantum-agent",
            "new",
            "app",
            "--template",
            "agent",
            "--templates-rev",
            "abc",
        ])
        .unwrap();
        let Cmd::New { templates_rev, .. } = c.command else {
            panic!()
        };
        assert_eq!(templates_rev.as_deref(), Some("abc"));
    }
}
