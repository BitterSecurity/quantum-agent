# Quantum Agent CLI compatibility notes

Quantum Agent is an independent Rust runtime. Its CLI offers familiar command and option names
for people coming from the LangGraph CLI. The Rust project model and the differences relevant to
users are documented here. This is a compatibility guide, not a claim of complete CLI parity.

## The model: graphs are Rust functions, the server is generated

- `quantum-agent.json` `graphs` entries are `"<crate dir>:<function>"` (e.g. `"./my-agent:build_graph"`,
  `".:build_graph"`, `"./agents:graphs::research"`), the analogue of upstream's
  `"./agent.py:graph"`. The object form `{"path": ..., "description": ...}` is accepted; the
  `description` becomes the graph's default assistant's `description` (upstream `register_graph`). The crate must have a library target; the function takes no
  arguments and returns a `Graph`, an `Arc<Graph>`, a typed `Compiled<S>`, or a
  `Result<_, Fail | String | Box<dyn Error + Send + Sync>>` of one.
- The CLI generates a server crate in `<config dir>/.quantum-agent/server/` (upstream also keeps
  dev state in `.langgraph_api`): it depends on each graph crate by path and on
  `quantum-agent-api` (`default-features = false, features = ["postgres", "profiling"]`; `dev` only `["profiling"]`), and its `main` calls
  `quantum_agent_api::launch::main_with(|s| …)` registering each graph (`s.graph("<id>",
  <crate>::<function>)`, `s.describe(…)`) and the code settings (`s.auth(…)`, `s.encryption(…)`,
  `s.routes(…)`, `s.embeddings(…)`, see `quantum-agent.json` below). With a path source its
  `Cargo.lock` is seeded from the QuantumAgent checkout's lock file, so dependency versions match
  the tested ones. The crate is its own workspace root.
- Run-level `interrupt_before`/`interrupt_after`: an owned graph is rebuilt by calling the
  function again and the run's interrupt nodes replace the compiled ones (upstream semantics); a
  function returning an `Arc<Graph>` that is also held elsewhere is served as is and refuses such
  runs.
- Where `quantum-agent-api` comes from: the source of the graph crates' `quantum-agent`
  dependency, copied into the server crate. The source is a crates.io version requirement
  (`quantum-agent = "=0.0.1"`, or a table with `version` and no `git` or `path`) copied exactly, a
  git URL with its `rev`, `tag` or `branch` copied exactly, a path (`quantum-agent-api` next to
  `quantum-agent`), or an entry of `[workspace.dependencies]` that the crate inherits. Graph
  crates that name different sources are an error, because cargo would link two engines and the
  graph types would not match. Git URLs compare as cargo's (no trailing `/` or `.git`, github.com
  case-insensitive); crates.io requirements compare as written. `--quantum-agent <PATH|GIT-URL>` (env `QUANTUM_AGENT`) is for `new`, and for
  projects whose graph crates reach QuantumAgent only indirectly: when a crate declares a source,
  the crates' `Cargo.toml` decides, and a different override is an error naming both. A path
  names a checkout or its `crates` directory; `user@host:path` becomes `ssh://user@host/path`.
  `--quantum-agent-rev <REV>` (env `QUANTUM_AGENT_REV`) pins a git URL to a commit or tag (written
  as `rev`, so a branch fails in cargo). Alone, it pins the public repository. Without either,
  `new` uses the commit a CLI built from a git checkout embeds, and a CLI installed from
  crates.io writes the crates.io release of its own version (`quantum-agent = "=<version>"`).

## Commands

| upstream | Rust | notes |
|---|---|---|
| `new [PATH] --template` | same | The built-in `new-project-rust` template uses the source named by `--quantum-agent` or `--quantum-agent-rev`; without them, a CLI built from a Git checkout pins that checkout's revision and a crates.io installation uses the crates.io release of its own version. Agent templates (`deep-agent`, `agent`, `react-agent`) are fetched from the public Quantum Agent repository (`templates/`); `--templates-rev` pins that checkout. A template that takes `quantum-agent-harness` and `quantum-agent` as crates.io versions is copied with both requirements as written. A template that takes `quantum-agent-harness = { git = … }` gets the fetched revision pinned and `quantum-agent` from the same revision added, because the harness and the engine are packages of one repository. A source override other than the template's Quantum Agent is rejected. |
| `dev` | same | `cargo build` of the generated crate, then the binary runs in memory. See options below. |
| `build -t TAG [DOCKER_BUILD_ARGS]` | same | Multi-stage Dockerfile (see Docker). |
| `dockerfile SAVE_PATH [--add-docker-compose]` | same | The Dockerfile is built against a **staged context** (see Docker); the command prints the `docker build` line. |
| `up` | same | Compose with Postgres. See options below. |
| `validate` | same | Same output shape (`Configuration file … is valid. (N graphs found)`, warnings). |
| `deploy …` | unavailable | LangSmith Deployment is a separate hosted product and is outside Quantum Agent's CLI. |
| — | `down [-c] [-v]` | Addition: `docker compose -p <project> down --remove-orphans [--volumes]` for the services of `up` (upstream has no counterpart; its compose file only exists on stdin). |

Global additions: `--quantum-agent <PATH|GIT-URL>` (env `QUANTUM_AGENT`) and `--quantum-agent-rev <REV>` (env `QUANTUM_AGENT_REV`), see above.

### `dev` options

| option | status |
|---|---|
| `--host` (127.0.0.1), `--port` (2024), `--config` (quantum-agent.json), `--studio-url` | as upstream (`--config` also takes `-c`). |
| `--no-reload` | as upstream. **Reload** = watch the graph crates' directories (and `dependencies`, the config and the env file), debounce, `cargo build`; on success stop the old server (SIGTERM, graceful drain) and start the new binary; a **failed build keeps the old server running** (upstream restarts into the broken code). Each rebuild re-reads `quantum-agent.json` and the crates' `Cargo.toml` (their QuantumAgent source) and regenerates the server crate. |
| `--server-log-level` (WARNING) | as upstream, it sets the level of the server's own startup/shutdown messages only (`quantum_agent_api::launch`; upstream `uvicorn`, `langgraph_api.server`); application logs (per-request log, run log) follow `LOG_LEVEL` (default `INFO`) — `RUST_LOG=info,quantum_agent_api::launch=warn` by default; an explicit `RUST_LOG` wins. |
| `--n-jobs-per-worker` | same as upstream: `N_JOBS_PER_WORKER` of the dev server, default 1 when not given (over the environment and the env file). |
| `--no-browser`, `--allow-blocking` | accepted, no effect: the CLI never opens a browser; there is no blocking-I/O detector in Rust (blocking a tokio worker is the user's responsibility). |
| `--debug-port`, `--wait-for-client` | a gdb remote server (`gdbserver`) on the port instead of debugpy, with upstream's messages: without `--wait-for-client` it is `gdbserver --multi host:port`, the server runs and lets that gdbserver trace it (`QUANTUM_AGENT_DEBUG_PTRACER` → `PR_SET_PTRACER`, needed under Yama `ptrace_scope` 1) and the CLI prints `target extended-remote host:port` / `attach <pid>` (again after each reload); with it the server runs under `gdbserver host:port` and starts once a debugger connects and continues (debugpy's `wait_for_client()`); `/ok` is not awaited with a deadline then. Without gdbserver installed, `dev` warns (`gdbserver is not installed. Debugging will not be available.`) and returns without serving, as upstream's `run_server` does without debugpy. Attach with rust-gdb, gdb or an IDE's gdb-remote configuration. |
| `--tunnel` | as upstream: a Cloudflare quick tunnel (`cloudflared` from `PATH`, else downloaded to `~/.quantum-agent/cloudflared/<version>/` with curl; `QUANTUM_AGENT_CLOUDFLARED_VERSION`); the banner's API URL and Studio link use the tunnel URL. |
| `--ssl-certfile`, `--ssl-keyfile` | rejected (same pairing check first): the server has no TLS listener; terminate TLS in a proxy. |
| `--release` | addition: build the server with the release profile. |

`dev` builds the generated server without `quantum-agent-api`'s Postgres support (the dev server is
in memory) in one cargo target directory shared by all projects (`$XDG_CACHE_HOME/quantum-agent/target`,
or `CARGO_TARGET_DIR`), so dependencies compile once; the binary is copied to
`.quantum-agent/bin/` after each build.

Dev state is **kept across restarts and reloads** as upstream's: the server writes its records,
checkpoints and store to `.quantum-agent/dev-state.json` every 10 s and at shutdown, and loads
them at start (system assistants are registered again; runs left `running` are retried);
`disable_persistence: true` turns it off. An unreadable state file is set aside as
`dev-state.bak-<time>`. Upstream pickles into `.langgraph_api/*.pckl` (the file formats differ).
`DATABASE_URI` is removed from the dev server's environment so `dev` never writes to a database
by accident. Values from `env` do not override variables already set in the environment (dotenv
semantics). `dev` passes `quantum-agent.json` settings as upstream's `run_server` does
(`QUANTUM_AGENT_AUTH`, `QUANTUM_AGENT_HTTP`, `QUANTUM_AGENT_STORE`, `QUANTUM_AGENT_CHECKPOINTER`,
`QUANTUM_AGENT_WEBHOOKS`, `QUANTUM_AGENT_UI`, `QUANTUM_AGENT_UI_CONFIG`) plus `QUANTUM_AGENT_API_VARIANT=
local_dev` (Studio auth); `encryption` is compiled into the server, so it also applies in `dev`
(upstream's `dev` does not pass `encryption`). With `ui`, `dev` runs upstream's bundler
(`npx -y @langchain/langgraph-ui@latest watch -o .quantum-agent/ui`, Node.js required) and the
server serves its output.

### `build` / `dockerfile` options

| option | status |
|---|---|
| `-t/--tag`, `-c/--config`, trailing docker build args | as upstream. |
| `--pull/--no-pull` (default pull) | `--pull` is passed to `docker build` (newer `rust:` builder and runtime base images); upstream runs `docker pull <base image>` first. |
| `--base-image` / `base_image` | the **runtime stage** base image (must be glibc / Debian bookworm compatible). Default `debian:bookworm-slim`. |
| `--api-version` / `api_version` | accepted, warns, ignored: the server is compiled from the quantum-agent sources, there are no versioned server base images. |
| `--engine-runtime-mode` | only `combined_queue_worker`; `distributed` is rejected (no separate executor/orchestrator). |
| `--install-command`, `--build-command` | checked with upstream's `has_disallowed_build_command_content` (same message), then run in the builder stage, in the project directory (`RUN <install>`, `RUN <build>`) before `cargo build --release` — system packages / dependency fetching, then code generation. Upstream applies them to JS projects (install and prebuild steps) and validates but ignores them for Python. |
| `dockerfile --add-docker-compose` | writes `docker-compose.yml` (Postgres + API, API built from the staged context), `.env` (if missing) and upstream's `.dockerignore`. Port 8123 like upstream; the port is published on 127.0.0.1. |

### `up` options

| option | status |
|---|---|
| `-c`, `-d/--docker-compose`, `-p/--port` (8123), `--recreate/--no-recreate`, `--pull/--no-pull`, `--verbose`, `--postgres-uri`, `--image`, `--base-image`, `--wait`, `--studio-url`, `--api-url` | as upstream. `--recreate` adds `--force-recreate --renew-anon-volumes` and removes the project's data volume (`<project>_quantum-agent-data`; upstream tries the unprefixed `langgraph-data`). `--pull` pulls the Postgres image and sets `build.pull`. |
| `--host` | addition: interface the API port is published on, default **127.0.0.1** (upstream publishes on all interfaces). |
| `--watch` | as upstream: the API service gets `develop.watch` with `action: rebuild` and compose runs attached with `--watch` (plus `--wait` or `--abort-on-container-exit`). Upstream's watch paths are its sources, which are its build context; here the context is staged from the sources, so the watched path is a trigger file (`.quantum-agent/watch-trigger`) the CLI rewrites after re-staging the context when the graph crates, `dependencies` or the config change. Ctrl-C reaches the attached compose. Not combinable with `--image`. |
| `--api-version`, `--engine-runtime-mode` | as for `build`. |
| `--debugger-base-url` (hidden, deprecated) | as upstream: an alias of `--api-url` with a deprecation warning; differing values are an error. |

The compose project name is set explicitly (`-p`, sanitized config directory name) so `down`
finds it. Services, as upstream's production stack: `quantum-agent-redis` (`redis:6`, health check
`redis-cli ping`, as upstream), `quantum-agent-postgres` (`pgvector/pgvector:pg16`, health check as
upstream, **port not published** — upstream publishes 5433) and `quantum-agent-api` (depends on both
being healthy; `REDIS_URI=redis://quantum-agent-redis:6379` — the run event log and cross-instance
notifications, unless the config's `env` gives
another; `DATABASE_URI` → Postgres for records, checkpoints, the store and run leases; health
check = the server binary's `healthcheck` subcommand, since the runtime image has no
curl/python). `env` dicts become `environment`, an env file becomes `env_file` (as upstream).
No license key is needed: upstream's `up` requires `LANGGRAPH_CLOUD_LICENSE_KEY` for production
use; the Rust server is a separate implementation that accepts the variable and ignores it.

## Docker

- Image: `FROM rust:<rust_version>-slim-bookworm AS builder` → `cargo build --release` with
  BuildKit cache mounts (cargo registry, git checkouts and target dir shared by all projects, `sharing=locked`) → `FROM
  debian:bookworm-slim` (or `base_image`) with `ca-certificates`, a non-root `quantum-agent` user,
  `dockerfile_lines` (inserted right after the runtime `FROM`, as upstream inserts them after the
  base image), `ENV QUANTUM_AGENT_HOST=0.0.0.0 PORT=8000`, the settings `ENV`s (`QUANTUM_AGENT_AUTH`,
  `QUANTUM_AGENT_ENCRYPTION`, `QUANTUM_AGENT_HTTP`, `QUANTUM_AGENT_STORE`, `QUANTUM_AGENT_CHECKPOINTER`,
  `QUANTUM_AGENT_WEBHOOKS`, `QUANTUM_AGENT_UI`, `QUANTUM_AGENT_UI_CONFIG`, as upstream's
  `_build_runtime_env_vars`), `LANGSERVE_GRAPHS`
  (informational, as upstream), `ENTRYPOINT` the server. Upstream runs as root; this image runs
  as uid 10001 (lines in `dockerfile_lines` still run as root, before `USER`).
- **Staged build context** (`<config dir>/.quantum-agent/docker-context`): path dependencies
  can live outside the project, and Docker contexts cannot reach outside their directory. The CLI
  copies every needed crate directory into `root/`, **mirroring absolute paths**, so relative and
  absolute path dependencies resolve unchanged in the builder. The crates are the graph crates,
  `dependencies`, and their path dependencies, transitively. With a path source,
  `quantum-agent-api` and its QuantumAgent checkout are copied too. With a crates.io or git
  source, cargo fetches QuantumAgent in the builder. Copies skip `target/`, `.git`, `.quantum-agent`, `node_modules`, `.venv` and env files
  (`.env`, `.env.*` except `.env.example`) — upstream excludes `.env` through `.dockerignore`.
  Modification times are kept, so cargo's fingerprints stay valid in cached builds. Upstream uses
  the config directory plus `--build-context` for parent-directory dependencies instead.
- Crates using Cargo workspace inheritance (`workspace = true`) — e.g. a graph crate's path
  dependency on a library that lives in its own Cargo workspace — bring their workspace root:
  the root directory is copied whole (its members included) along with the path entries of its
  `[workspace.dependencies]`, so cargo resolves the inheritance in the builder as it does locally.
- Git dependencies (QuantumAgent from git, and any git dependency of the graph crates): the
  builder installs `git` and sets `CARGO_NET_GIT_FETCH_WITH_CLI=true`, so cargo fetches with the
  git CLI. `cargo build` mounts two optional BuildKit secrets, which never land in a layer.
  `git-credentials` is a git credential store file for private repositories, and `gitconfig` is a
  git config file (for example `url.<mirror>.insteadOf = <url>` for a mirror). Pass them to
  `build` as `docker build` arguments:
  `quantum-agent build -t img --secret id=git-credentials,src=$HOME/.git-credentials`.
  `up` builds through compose without these secrets. For a private repository, build the image
  with `build` and start it with `up --image`.

## `quantum-agent.json`

Validation follows `validate_config`: missing/empty `graphs` (same message, Rust example),
`Cannot specify both _INTERNAL_docker_tag and api_version.`,
unknown keys with "did you mean" suggestions (`get_unknown_keys`; close matches by normalized
Levenshtein ≥ 0.6 instead of difflib's ratio), legacy `project_root`/`package` error, `image_distro`
`bullseye` error. Rust-specific rules:

| key | Rust CLI |
|---|---|
| `graphs` | `"<crate dir>:<function>"`; `.py`/`.js`/`.ts`… paths get a clear error. |
| `dependencies` | optional; local crate directories (`.`/`/`-prefixed) to include in Docker builds and watch in `dev`. Package names are rejected (they belong in `Cargo.toml`). Upstream requires it for Python. |
| `env` | as upstream (path to a `.env` file or a dict). |
| `dockerfile_lines`, `base_image` | see Docker. |
| `image_distro` | `debian` (default) / `bookworm`; `wolfi` rejected (the binary is built against glibc on bookworm). |
| `rust_version` | **addition** (known key): builder image `rust:<v>-slim-bookworm`, default `1`. |
| `webhooks` | passed to the server (`QUANTUM_AGENT_WEBHOOKS`): URL policy (`require_https`, `allowed_domains`, `allowed_ports`, `max_url_length`, `disable_loopback`, `disable_private_ips`), `headers` with `${{ env.VAR }}` templates (`env_prefix`), `allowed_fields`; delivery retried as upstream. |
| `python_version`, `node_version`, `source` | rejected: Python/JS deployment settings. |
| `auth` | `path` is `"<crate dir>:<function>"` returning a `quantum_agent_api::Auth` (the Rust `langgraph_sdk.Auth`: `authenticate`, `on(resource, action, …)` handlers); the other keys (`disable_studio_auth`, `openapi`, `cache`) reach the server as `QUANTUM_AGENT_AUTH`: `openapi` is merged into `/openapi.json`; `cache` (`cache_keys`, `ttl_seconds`, `max_size`) caches successful authenticate results per header values (upstream applies it to its out-of-process JS auth; the Rust authenticate handler may call out too). A Python path is an error. |
| `encryption` | `path` is `"<crate dir>:<function>"` returning a `quantum_agent_api::Encryption` (JSON/blob/context handlers; synchronous in Rust). |
| `http` | passed as `QUANTUM_AGENT_HTTP` (route groups, `cors`, `mount_prefix`, `configurable_headers`, `enable_custom_route_auth`, `disable_webhooks`, …); `app` is `"<crate dir>:<function>"` returning a `quantum_agent_api::axum::Router`. `middleware_order` and `logging_headers` are accepted without effect (Rust custom routes carry their own tower layers). |
| `store` | passed as `QUANTUM_AGENT_STORE`: `path` (`"<crate dir>:<function>"` returning a `BaseStore`, registered as `s.store(…)`, replacing the built-in store as upstream's custom store), `index` (`dims`, `fields`, `embed` = `"openai:<model>"` — any OpenAI-compatible `/embeddings` endpoint via `OPENAI_BASE_URL`/`OPENAI_API_KEY` — or `"<crate dir>:<function>"` returning an `impl Embeddings`, e.g. `FnEmbeddings`), `ttl` (Postgres store; the in-memory store does not sweep, as upstream's). Other `init_embeddings` providers are errors. |
| `checkpointer` | passed as `QUANTUM_AGENT_CHECKPOINTER`: `ttl` (`strategy`, `default_ttl` for threads created without a TTL, `sweep_interval_minutes`); `backend` `default`/`custom`; `path` is `"<crate dir>:<function>"` returning a `BaseCheckpointSaver` (or `Arc<dyn …>`, a `Result`, a future of one), registered as `s.checkpointer(…)`; `serde` is validated as upstream's `SerdeConfig` (the Rust serializer never revives Python objects or pickles, so nothing else applies). `backend: "mongo"` (the licensed runtime's MongoDB checkpointer) is an error: no Rust implementation; serve one through `path`. |
| `ui`, `ui_config` | bundled with upstream's bundler (`dev`: `watch`; images: a Node stage runs `build`, the output is copied to `/app/ui`); passed as `QUANTUM_AGENT_UI`/`QUANTUM_AGENT_UI_CONFIG`. |
| `disable_persistence` | read by `dev` (as upstream's, which `validate` calls unknown). |
| `priority`, `api_version`, `pip_config_file`, `pip_installer`, `keep_pkg_tools`, `_INTERNAL_docker_tag` | warn, ignored (`priority` is a Python run-priority callback). |
| `$schema` | known (no warning): upstream's own templates carry it, while upstream `validate` reports it as unknown. |


## Verification scope

The CLI's tests cover option parsing, project generation, source selection, and template
rendering. The compatibility notes above describe implemented behavior; they do not establish
complete parity with another CLI. Run `quantum-agent --help` and each subcommand's `--help` for
the current public interface.
