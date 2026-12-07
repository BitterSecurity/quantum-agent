# Optional graph activation

`quantum-agent-api` can declare a known graph without compiling it during
default startup. A host can activate it for later requests or leave it off.
This is a local, process-scoped control for known graph factories. It does not
load new code into a running process or coordinate multiple API workers.

```rust,ignore
let mut setup = quantum_agent_api::launch::Setup::default();
setup.graph("core", build_core)?;
setup.dormant_graph("optional", build_optional)?;
if enable_optional_at_startup {
    setup.initially_enable("optional")?;
}
```

Trusted custom `http.app` routes can extract `axum::Extension<App>` and call
`app.set_graph_active("optional", true).await` or pass `false` to disable.
The result is `true` when state changed and `false` for an idempotent request.
The host owns bundle names, authorization, and rules such as refusing to
disable its core graph. When exposed outside a trusted local boundary, custom
routes require a configured `Auth` handler together with
`enable_custom_route_auth`; the option alone does not authenticate requests.

On first enable, the factory compiles once and the API ensures the graph's
deterministic system assistant exists before admitting new runs. A failed
build or metadata write leaves it disabled. Disabling hides its system
assistant from search and count before pagination and rejects new graph
lookups. The system assistant row, versions, user-created assistants,
checkpoints, and workspaces remain stored. User-created assistants still
appear in search, but their runs fail while their graph is disabled. A run
that already resolved an `Arc<Graph>` can finish; a queued run that resolves
after disable cannot start that graph.

The startup activation choice wins after a restart; runtime toggles do not
persist. A shared database does not broadcast changes to other API
processes, so a multi-worker deployment must add a separate coordinated
control plane before using this capability. Reuse the same graph ID to retain
its default assistant and history. See [issue #8](https://github.com/BitterSecurity/quantum-agent/issues/8)
for the acceptance and verification work.
