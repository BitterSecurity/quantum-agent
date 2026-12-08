# syntax=docker/dockerfile:1
# The Quantum Agent benchmark server, built from this checkout. Build context: the repository root.
#   docker build -f benchmarks/server-load/server/Dockerfile -t quantum-agent-bench-server:local .
FROM rust:1.100-slim-bookworm AS build
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/benchmarks/server-load/target \
    cargo build --release --locked --manifest-path benchmarks/server-load/Cargo.toml -p server-load-server \
    && cp benchmarks/server-load/target/release/server-load-server /usr/local/bin/server-load-server

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/bin/server-load-server /usr/local/bin/server-load-server
ENTRYPOINT ["/usr/local/bin/server-load-server"]
