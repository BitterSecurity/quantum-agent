# Quantum Agent CLI

The `quantum-agent` command, from the `quantum-agent-cli` crate, creates projects whose graphs are Rust functions, runs them on a local development server, and packages them as Docker images. Its command and option names follow the LangGraph CLI. [The compatibility notes](../crates/quantum-agent-cli/DEVIATIONS.md) list every difference.

This guide describes the CLI on `main`. The published `quantum-agent-cli` 0.0.1 package predates crates.io dependency support: with it, `new` with the built-in template needs `--quantum-agent-rev` or `--quantum-agent`, and graph crates need a Git or path `quantum-agent` dependency. Run `quantum-agent --help` or `quantum-agent <command> --help` to see the interface of the binary you installed.

## Requirements

| Tool | Needed for |
| --- | --- |
| Rust 1.100 or later, with `cargo` | Installing the CLI. `dev` builds the generated server with `cargo`. |
| `git` | `new` with an agent template. It clones the Quantum Agent repository with your `git`. |
| Docker with BuildKit, and Docker Compose | `build`, `up`, `down`, and `dockerfile --add-docker-compose` |
| `gdbserver` | `dev --debug-port` |
| `curl` | `dev --tunnel`, when `cloudflared` is not on `PATH` |
| Node.js with `npx` | Projects that set `ui` in `quantum-agent.json` |

## Install

From crates.io:

```sh
cargo install quantum-agent-cli --version 0.0.1 --locked
quantum-agent --version
```

From source:

```sh
cargo install --git https://github.com/BitterSecurity/quantum-agent quantum-agent-cli --locked
```

The two installs differ in one way. A binary built from a Git checkout, including `cargo install --git` and `cargo build` in a clone, records the commit of that checkout. `new` writes that commit into projects made from the built-in template. A binary installed from crates.io records no commit, so `new` writes the crates.io release of the CLI's own version, `quantum-agent = "=<version>"`. See [Choose the Quantum Agent source](#choose-the-quantum-agent-source).

## Create and run a project

The built-in template is a single-node graph with typed state and no model call:

```sh
quantum-agent new my-graph --template new-project
cd my-graph
quantum-agent dev
```

`new` writes `Cargo.toml`, `src/lib.rs`, `quantum-agent.json`, `.env`, `.env.example`, `.gitignore`, and `.cargo/config.toml`. With a crates.io binary, the manifest depends on `quantum-agent = "=<version>"`, the release of the CLI's own version. A binary built from a Git checkout writes `quantum-agent = { git = "https://github.com/BitterSecurity/quantum-agent", rev = "<commit>" }` instead. `dev` compiles the server, which can take a few minutes on the first run, and then serves the API on `http://127.0.0.1:2024`. Run the graph from another terminal:

```sh
curl -s http://127.0.0.1:2024/runs/wait -H 'Content-Type: application/json' \
  -d '{"assistant_id": "agent", "input": {"changeme": "hello"}}'
```

It returns `{"changeme":"output from call_model. Configured with None"}`.

The agent templates live in this repository under [`templates/`](https://github.com/BitterSecurity/quantum-agent/tree/main/templates). They need no Quantum Agent flags:

```sh
quantum-agent new my-agent --template react-agent
cd my-agent
# Set OPENAI_BASE_URL, OPENAI_MODEL, and OPENAI_API_KEY in .env. See .env.example.
quantum-agent dev
```

The repository lists its templates in `templates/index.json`: `deep-agent`, `agent`, and `react-agent` at the time of writing. Run `new` on a terminal without `--template` to choose from the current list.

## Choose the Quantum Agent source

The CLI generates a server crate in `.quantum-agent/server/`. That crate depends on `quantum-agent-api` from the same source as your graph crates' `quantum-agent` dependency, so the server links one engine. The CLI accepts these `quantum-agent` dependencies:

- A crates.io version requirement, such as `quantum-agent = "=0.0.1"`, or a table with `version` and neither `git` nor `path`. The server takes `quantum-agent-api` with the same requirement.
- A Git dependency, with its `rev`, `tag`, or `branch` copied as written.
- A path dependency on a Quantum Agent checkout.
- Any of the above, inherited from `[workspace.dependencies]` with `workspace = true`.

For commands other than `new`, the graph crates' `Cargo.toml` decides the source. Two crates with different sources are an error. The global options below apply only when no graph crate declares `quantum-agent`, for example when a crate reaches it through another library. A different override is an error.

| Option | Environment variable | Value |
| --- | --- | --- |
| `--quantum-agent <PATH\|GIT-URL>` | `QUANTUM_AGENT` | A Git URL, a local Quantum Agent checkout, or its `crates` directory. `user@host:path` becomes `ssh://user@host/path`. |
| `--quantum-agent-rev <REV>` | `QUANTUM_AGENT_REV` | A commit or tag, written as `rev`. On its own, it applies to `https://github.com/BitterSecurity/quantum-agent`. It cannot be combined with a path. |

`new` with the built-in template uses the first source that applies:

1. The options above. A Git URL without `--quantum-agent-rev` is written without a pin, except on a binary built from a checkout, which pins its own commit.
2. The commit recorded in the binary, when it was built from a Git checkout.
3. The crates.io release of the CLI's own version, `quantum-agent = "=<version>"`.

`new` with an agent template clones `https://github.com/BitterSecurity/quantum-agent` with your `git` at its default branch, or at `--templates-rev`, which takes a commit, tag, or branch. A template that takes `quantum-agent-harness` and `quantum-agent` as crates.io versions is copied with both requirements as written, and only the package is renamed. A template that takes `quantum-agent-harness = { git = … }` gets that dependency pinned to the resolved commit and `quantum-agent` added from the same Git revision, because the harness and the engine are packages of one repository. Leave out `--quantum-agent` and `--quantum-agent-rev` here, because a source other than the template's is an error.

## Commands

Every command except `new` reads `quantum-agent.json` from the current directory. Use `-c <path>` to pick another file.

### `new [PATH]`

Creates a project in `PATH`, which must be missing or empty. Without `PATH`, `new` asks on a terminal and uses `.` otherwise. Without `--template`, it asks on a terminal and uses the built-in template otherwise.

| Option | Effect |
| --- | --- |
| `--template <ID>` | `new-project-rust` (also `new-project`), or an agent template ID |
| `--templates-rev <REV>` | Commit, tag, or branch of the Quantum Agent repository to take an agent template from |

### `dev`

Builds the server with `cargo` and runs it in memory. When a graph crate, a `dependencies` directory, `quantum-agent.json`, or the env file changes, `dev` rebuilds and restarts the server. A failed build keeps the old server running. `dev` saves state to `.quantum-agent/dev-state.json` and loads it after a restart, unless the config sets `disable_persistence: true`.

| Option | Default | Effect |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Interface to bind. Use `0.0.0.0` only on trusted networks. |
| `--port` | `2024` | Port to bind |
| `--no-reload` | off | Do not watch for changes |
| `--release` | off | Build with the release profile |
| `--n-jobs-per-worker <N>` | `1` | Runs executed at once (`N_JOBS_PER_WORKER`) |
| `--server-log-level` | `WARNING` | Level of the server's startup and shutdown messages |
| `--debug-port <PORT>`, `--wait-for-client` | off | Serve through `gdbserver` for `rust-gdb`, `gdb`, or an IDE |
| `--tunnel` | off | Expose the server through a Cloudflare quick tunnel |
| `--studio-url <URL>` | `https://smith.langchain.com` | Studio address in the printed link |

`--no-browser` and `--allow-blocking` are accepted and have no effect. `--ssl-certfile` and `--ssl-keyfile` are rejected. Terminate TLS in a reverse proxy.

All projects share one `cargo` target directory, so dependencies compile once. It is `CARGO_TARGET_DIR` when set, else `$XDG_CACHE_HOME/quantum-agent/target`, else `~/.cache/quantum-agent/target`.

### `build -t <TAG>`

Builds a Docker image. The builder stage runs `cargo build --release` on `rust:<rust_version>-slim-bookworm`. The runtime stage runs the server as a non-root user on `debian:bookworm-slim` or `--base-image`. The image listens on port 8000.

```sh
quantum-agent build -t my-graph
docker run --rm -p 127.0.0.1:8123:8000 --env-file .env my-graph
```

Without `DATABASE_URI`, the image keeps its state in memory. With `DATABASE_URI` pointing at Postgres, it also needs `REDIS_URI`. `.env` files are not copied into the image, so pass the variables when you run it.

| Option | Effect |
| --- | --- |
| `--platform <PLATFORMS>` | For example `linux/amd64,linux/arm64`. Several platforms need `docker buildx`. |
| `--pull`, `--no-pull` | Pass `--pull` to `docker build` (default) or not |
| `--base-image <IMAGE>` | Runtime base image, glibc and Debian bookworm compatible |
| `--install-command <CMD>`, `--build-command <CMD>` | Commands run in the project directory before `cargo build` |
| Arguments after the options | Passed to `docker build`, for example `--network host` |

crates.io and Git dependencies are fetched in the builder. For a private Git repository, pass a Git credential store file as a BuildKit secret. It is not stored in an image layer:

```sh
quantum-agent build -t my-graph --secret id=git-credentials,src=$HOME/.git-credentials
```

A Git config file passed as `--secret id=gitconfig,src=<file>` can redirect fetches with `url.<mirror>.insteadOf`.

### `dockerfile <SAVE_PATH>`

Writes the Dockerfile that `build` uses and prints the matching `docker build` command. Its build context is `.quantum-agent/docker-context`, which `dockerfile`, `build`, and `up` regenerate. Path dependencies outside the project are copied into that context. `--add-docker-compose` also writes `docker-compose.yml`, `.env` if it is missing, and `.dockerignore`.

### `up`

Builds the image and starts it with Docker Compose, Postgres (`pgvector/pgvector:pg16`), and Redis (`redis:6`). The API is published on `127.0.0.1:8123`.

| Option | Default | Effect |
| --- | --- | --- |
| `-p`, `--port` | `8123` | Published port |
| `--host` | `127.0.0.1` | Interface the port is published on |
| `--image <IMAGE>` | none | Use an existing image, for example one from `build`, instead of building |
| `--postgres-uri <URI>` | none | Use an external Postgres instead of starting one |
| `-d`, `--docker-compose <FILE>` | none | Extra Compose file with more services |
| `--watch` | off | Rebuild and restart the API when the sources change. Not combinable with `--image`. |
| `--wait` | off | Return once the services are healthy |
| `--recreate` | off | Recreate containers and remove the Postgres data volume |
| `--no-pull` | off | Use local images only |
| `--verbose` | off | Show all Compose output |

`up` builds through Compose without BuildKit secrets. For private Git dependencies, run `build` with `--secret`, then `up --image <TAG>`.

### `down`

Stops the services that `up` started. `-v` also removes the Postgres data volume.

### `validate`

Checks `quantum-agent.json`, prints the number of graphs, and warns about ignored or unknown keys.

## `quantum-agent.json`

```json
{
  "graphs": {
    "agent": ".:build_graph",
    "research": { "path": "./agents:graphs::research", "description": "Research agent" }
  },
  "env": ".env",
  "rust_version": "1.100"
}
```

A graph entry is `"<crate dir>:<function>"`. The crate directory is relative to the config file and needs a library target. The function is public, takes no arguments, and returns a `Graph`, an `Arc<Graph>`, a `Compiled<S>`, or a `Result` of one.

| Key | Meaning |
| --- | --- |
| `graphs` | Required. Graph IDs mapped to entries as above. |
| `env` | Path of a `.env` file, or an object of variables. Variables already set in the environment win in `dev`. |
| `dependencies` | Extra local crate directories, starting with `.` or `/`, that `dev` watches and Docker builds copy. Package names belong in `Cargo.toml`. |
| `rust_version` | Builder image `rust:<version>-slim-bookworm`. Default `1`, the latest stable release. |
| `base_image`, `image_distro`, `dockerfile_lines` | Runtime base image, `debian` or `bookworm`, and lines added to the runtime stage |
| `auth`, `encryption`, `http`, `store`, `checkpointer`, `webhooks` | Server settings. `auth.path`, `encryption.path`, `http.app`, `store.path`, `checkpointer.path`, and a `store.index.embed` that starts with `.` or `/` name Rust functions as `"<crate dir>:<function>"`. |
| `ui`, `ui_config` | Graph IDs mapped to UI component files, bundled with Node.js |
| `disable_persistence` | `true` stops `dev` from saving state. `validate` reports it as an unknown key. |

`api_version`, `_INTERNAL_docker_tag`, `pip_config_file`, `pip_installer`, `keep_pkg_tools`, and `priority` are accepted and ignored with a warning. `python_version`, `node_version`, `source`, `project_root`, and `package` are errors. [The compatibility notes](../crates/quantum-agent-cli/DEVIATIONS.md#quantum-agentjson) describe each server setting.

## Environment variables

| Variable | Read by | Effect |
| --- | --- | --- |
| `QUANTUM_AGENT`, `QUANTUM_AGENT_REV` | All commands | Same as `--quantum-agent` and `--quantum-agent-rev` |
| `CARGO_TARGET_DIR`, `XDG_CACHE_HOME` | `dev` | Shared target directory |
| `LOG_LEVEL` | `dev` | Application log level, default `INFO` |
| `RUST_LOG` | `dev` | Overrides both `LOG_LEVEL` and `--server-log-level` |
| `QUANTUM_AGENT_CLOUDFLARED_VERSION` | `dev --tunnel` | `cloudflared` version to download |

`dev` removes `DATABASE_URI` from the server's environment, so it never writes to a database. `up` sets `DATABASE_URI` and `REDIS_URI` for the API container. A `REDIS_URI` in `env` replaces the bundled Redis.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `this quantum-agent binary was not built from a git checkout, so it has no QuantumAgent commit to pin` | Only `quantum-agent-cli` 0.0.1 prints this. Pass `--quantum-agent-rev <commit>`, or `--quantum-agent` with a Git URL or local checkout. |
| `this CLI generates server projects from a Git or path dependency` | Only `quantum-agent-cli` 0.0.1 prints this. Replace the crates.io requirement in the graph crate's `Cargo.toml` with `quantum-agent = { git = "https://github.com/BitterSecurity/quantum-agent", rev = "<commit>" }` or a `path`. |
| ``no `version`, `git` or `path` `` | Give the graph crate's `quantum-agent` dependency a crates.io version, a Git URL, or a path. |
| ``no graph crate depends on `quantum-agent` `` | Add that dependency, for example `quantum-agent = "=0.0.1"`, to a graph crate, or pass `--quantum-agent`. |
| ``crate `<name>` depends on QuantumAgent from <A>, but --quantum-agent/--quantum-agent-rev (or QUANTUM_AGENT/QUANTUM_AGENT_REV) give <B>`` | Drop the option or the environment variable, or change the crate's dependency. |
| ``template `<id>` pins QuantumAgent <source>`` | Drop `--quantum-agent` and `--quantum-agent-rev` when you use an agent template. |
| ``it takes quantum-agent-harness from crates.io, so it must also declare `quantum-agent` `` | The template at that harness revision is incomplete. Pick another `--templates-rev`, or add the `quantum-agent = "=<version>"` that the harness release depends on to the template. |
| `cannot fetch the templates from https://github.com/BitterSecurity/quantum-agent at <rev>` | Check `git` and network access, and that `--templates-rev` names an existing commit, tag, or branch. |
| `The specified directory already exists and is not empty` | Pass a new or empty directory to `new`. |
| ``has no library target (add src/lib.rs exporting `pub fn <function>()`)`` | Graph crates must be libraries. |
| `Invalid value for '--config' / '-c': Path 'quantum-agent.json' does not exist.` | Run the command in the project directory or pass `-c`. |
| `Docker not installed or not running`, `Docker Compose not installed` | Start Docker, or install the Compose plugin or `docker-compose`. |
| `the server did not answer /ok within 120 s` | Read the server output above the message. A graph function that fails at startup stops the server. |

## Differences from the LangGraph CLI

- Graphs are Rust crate functions, and the CLI generates and compiles the server instead of using a prebuilt server image.
- There is no `deploy` command. `down` is an addition.
- `dev` keeps the old server when a rebuild fails.
- `up` publishes the API on `127.0.0.1` by default, and the image runs as a non-root user.
- `--engine-runtime-mode distributed` is rejected, and `--api-version` is ignored.
- No license key is needed.

[The compatibility notes](../crates/quantum-agent-cli/DEVIATIONS.md) cover every command, option, and configuration key.
