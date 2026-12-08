#!/usr/bin/env python3
"""Server load benchmark: Quantum Agent API server vs the Python LangGraph Agent Server.

    python3 benchmarks/server-load/bench.py build [--langgraph-cli PATH] [--only rust|python|loadgen]
    python3 benchmarks/server-load/bench.py run --out DIR [--profile reference|smoke] [--scenarios a,b]
        [--model-profile realistic|zero] [--langsmith-key-file FILE] [--no-pin]
    python3 benchmarks/server-load/bench.py report DIR

Both servers run as Docker containers in the Helm chart's split topology (an API container and a
queue container, each limited to 2 vCPU and 4 GiB) against one Postgres and one Redis container.
An open-loop load generator replays one seeded Poisson schedule per point against both, and a
mock model answers with the same latency for the same call on both sides. METHOD.md defines every
step and metric; ENVIRONMENT.md lists what the host needs.

Results go to DIR/result.json (all points, settings read back, environment) and DIR/raw/
(schedules, HdrHistogram logs, server logs). `report` writes DIR/summary.md from result.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOADGEN = HERE / "target" / "release" / "loadgen"
PROFILES_FILE = HERE / "profiles.json"
API_VERSION = "0.18.3"  # langchain/langgraph-api base image of the Python server
IMAGES = {"python": f"quantum-agent-bench-langgraph:{API_VERSION}", "rust": "quantum-agent-bench-server:local"}
TARGETS = ("python", "rust")
LABEL = "quantum-agent.bench=server-load"

MOCK_PORT, PG_PORT, REDIS_PORT = 2690, 2691, 2692
PORTS = {"api": 2700, "queue": 2701}
# The Python image starts a Go core (gRPC) and a pprof server beside each Python process. Both
# listen on fixed ports by default; with host networking the API's and the queue's would collide,
# and the defaults lie inside the kernel's ephemeral port range. Each component gets its own,
# below the ephemeral range.
PY_CORE_PORTS = {"api": 2710, "queue": 2711}
PY_PPROF_PORTS = {"api": 2720, "queue": 2721}

# The langgraph-cloud Helm chart's default resources (langchain-ai/helm charts/langgraph-cloud
# values.yaml, chart 0.3.5): API and queue 2 vCPU and 4 GiB each, Postgres 4 vCPU and 16 GiB,
# Redis 2 vCPU and 4 GiB.
CHART = {"api": (2, "4g"), "queue": (2, "4g"), "postgres": (4, "16g"), "redis": (2, "4g")}
# The chart's HPA target: 80 % CPU of a 1000m request (limit 2000m).
HPA = {"target_cpu_utilization": 0.80, "cpu_request_vcpu": 1.0, "cpu_limit_vcpu": 2.0,
       "source": "https://github.com/langchain-ai/helm/blob/main/charts/langgraph-cloud/values.yaml (chart 0.3.5)"}
PG_IMAGE, REDIS_IMAGE = "pgvector/pgvector:pg18", "redis:6"
# COST.md: AWS Fargate Linux/x86 US East prices for one API + queue pair (4 vCPU, 8 GiB), USD per second
PAIR_SECOND = 4 * 0.000011244 + 8 * 0.000001235

EXPECT_CALLS = {"w1": 3}  # model calls per run
TEXT_CALLS = {"w1": 1}    # of which streamed text answers
SLO_OVERHEAD_MS = {"w1": 1000}
SLO_ERRORS = 0.001
ACHIEVED_MIN = 0.98   # measured arrivals completed OK
LOAD_MAX = 0.50       # load generator + mock above this share of the load CPUs: the point is invalid
STEADY_CV = 0.10      # completions per second vary more than the arrivals' own: measure again, longer
A_RATE = 1.0          # scenario A: offered runs/s per API + queue pair, both servers
B_FALLBACK = 0.7      # scenario B: a target rate that fails is measured once at 0.7 ×
HEADROOM = 2.0        # N_JOBS sizing headroom
UPSTREAM_N_JOBS = 10  # the Python image's default N_JOBS_PER_WORKER
PG_POOL_DEFAULT, REDIS_POOL_DEFAULT = 150, 2000
PG_MAX_CONNECTIONS = 3000
MAX_N_JOBS = PG_MAX_CONNECTIONS // 4  # four Postgres pools fit: API, queue and the Python image's Go cores
LAMBDA_MAX = 64.0     # scenario B never offers more per pair
STREAM_MODE = ["messages-tuple", "values"]  # what @langchain/langgraph-sdk useStream requests for `messages`

PROFILES = {
    "reference": {"warmup": 30, "window": 120, "window_ext": 300, "reps": 3, "idle_s": 10, "n_target": 2000},
    "smoke": {"warmup": 5, "window": 15, "window_ext": 25, "reps": 1, "idle_s": 3, "n_target": 20},
}


class PointAbort(RuntimeError):
    pass


# ------------------------------------------------------------------ small helpers

def sh(*cmd: str, check: bool = False, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check, **kw)


def http(method: str, url: str, body: dict | None = None, timeout: float = 600) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except (urllib.error.URLError, OSError) as e:
        return 0, repr(e)


def wait_until(pred, timeout: float, step: float = 0.25) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(step)
    return False


def container_cgroup(name: str) -> Path | None:
    pid = sh("docker", "inspect", "-f", "{{.State.Pid}}", name).stdout.strip()
    try:
        rel = Path(f"/proc/{int(pid)}/cgroup").read_text().strip().split("::", 1)[1]
    except (OSError, ValueError, IndexError):
        return None
    return Path("/sys/fs/cgroup") / rel.lstrip("/")


def cg_cpu_s(cg: Path | None) -> float | None:
    try:
        for line in (cg / "cpu.stat").read_text().splitlines():
            if line.startswith("usage_usec"):
                return int(line.split()[1]) / 1e6
    except (OSError, TypeError):
        pass
    return None


def cg_anon_mb(cg: Path | None) -> float | None:
    try:
        for line in (cg / "memory.stat").read_text().splitlines():
            k, _, v = line.partition(" ")
            if k == "anon":
                return int(v) / 2**20
    except (OSError, TypeError, ValueError):
        pass
    return None


def proc_cpu_s(pid: int) -> float:
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError):
        return 0.0


def steal_jiffies() -> int:
    f = Path("/proc/stat").read_text().splitlines()[0].split()
    return int(f[8]) if len(f) > 8 else 0


def spread(xs: list) -> dict:
    v = [x for x in xs if x is not None]
    return {"median": statistics.median(v) if v else None, "min": min(v) if v else None, "max": max(v) if v else None, "per_rep": xs}


def cv(xs: list) -> float | None:
    m = statistics.mean(xs) if xs else 0
    return statistics.pstdev(xs) / m if m else None


def fmt(v, d: int = 1) -> str:
    return "-" if v is None else f"{v:.{d}f}"


# ------------------------------------------------------------------ workload sizing

def model_profile(name: str) -> dict:
    return {"name": name, **json.loads(PROFILES_FILE.read_text())[name]}


def expected_run_s(w: str, mp: dict) -> float:
    """E[model time of a run] = calls × E[TTFT] + text answers × text tokens ÷ tokens/s
    (E of a lognormal = median × exp(σ²/2))."""
    ttft = mp["ttft_median_ms"] / 1000 * math.exp(mp["ttft_sigma"] ** 2 / 2)
    tok = mp["text_tokens"] / mp["tokens_per_s"] if mp.get("tokens_per_s") else 0.0
    return EXPECT_CALLS[w] * ttft + TEXT_CALLS[w] * tok


def sizing_run_s(w: str, mp: dict) -> float:
    """Run time for N_JOBS sizing: the model time, but at least the SLO's overhead budget (only
    matters for the `zero` model profile, whose model time is 0)."""
    return max(expected_run_s(w, mp), SLO_OVERHEAD_MS[w] / 1000)


def timeout_s(w: str, mp: dict) -> float:
    return max(60.0, 4 * (expected_run_s(w, mp) + SLO_OVERHEAD_MS[w] / 1000))


def n_jobs_for(w: str, rate: float, mp: dict) -> int:
    """The upstream sizing rule (queue workers = throughput × run time ÷ N_JOBS_PER_WORKER) solved
    for N_JOBS with one queue worker per pair, with headroom; never below the upstream default."""
    return max(UPSTREAM_N_JOBS, math.ceil(rate * sizing_run_s(w, mp) * HEADROOM))


def settings(n_jobs: int) -> dict:
    """Run slots and pools for a point, the same for both servers: every run in flight can hold
    its connections; at N_JOBS ≤ 150 these are the chart's defaults."""
    return {"n_jobs_per_worker": n_jobs, "pg_pool_max": max(PG_POOL_DEFAULT, n_jobs), "redis_max_connections": max(REDIS_POOL_DEFAULT, 4 * n_jobs)}


def rate_cap(w: str, mp: dict) -> tuple[float, str]:
    by_pools = MAX_N_JOBS / (sizing_run_s(w, mp) * HEADROOM)
    return (LAMBDA_MAX, "load side") if LAMBDA_MAX <= by_pools else (by_pools, f"connection limits (N_JOBS <= {MAX_N_JOBS})")


def target_rate(cpu_ms: float | None) -> float | None:
    """The per-pair rate at which a pod with this CPU per run sits at the HPA target."""
    return HPA["target_cpu_utilization"] * HPA["cpu_request_vcpu"] * 1000 / cpu_ms if cpu_ms else None


def schedule(raw: Path, key: str, w: str, rate: float, warm: float, window: float) -> Path:
    """The point's arrival schedule, written once and replayed for both servers: Poisson arrivals
    from a seed that depends on the point key only."""
    p = raw / f"sched-{key}.tsv"
    if p.exists():
        return p
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rnd = random.Random(seed)
    lines, t, i = [], rnd.expovariate(rate), 0
    while t < warm + window:
        lines.append(f"{t:.6f}\t{w}\t{key}-{i:06d}")
        i += 1
        t += rnd.expovariate(rate)
    head = {"seed": seed, "rate": rate, "warmup_s": warm, "window_s": window, "dist": "poisson", "sid_prefix": key, "arrivals": len(lines)}
    p.write_text("# " + json.dumps(head) + "\n" + "\n".join(lines) + "\n")
    return p


# ------------------------------------------------------------------ CPU placement

def cpu_layout(pin: bool) -> dict:
    """Whole physical cores per component (SMT siblings stay together), in the order API, queue,
    Postgres, Redis; the rest is the load side's (load generator and mock model)."""
    allowed = sorted(os.sched_getaffinity(0))
    if not pin:
        return {"pinned": False, "load": ",".join(map(str, allowed)), "load_n": len(allowed)}
    cores: list[list[int]] = []
    seen: set[int] = set()
    for c in allowed:
        if c in seen:
            continue
        try:
            sib = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()
            group = sorted(x for x in parse_cpuset(sib) if x in allowed)
        except OSError:
            group = [c]
        seen.update(group)
        cores.append(group)
    out: dict = {"pinned": True}
    for comp in ("api", "queue", "postgres", "redis"):
        need, got = CHART[comp][0], []
        while len(got) < need and cores:
            got += cores.pop(0)
        if len(got) < need:
            raise SystemExit(f"not enough CPUs to pin {comp}: run on a larger host or pass --no-pin (ENVIRONMENT.md)")
        out[comp] = ",".join(map(str, got))
    rest = [c for group in cores for c in group]
    if len(rest) < 2:
        raise SystemExit("fewer than 2 CPUs left for the load generator and mock: run on a larger host or pass --no-pin")
    out["load"], out["load_n"] = ",".join(map(str, rest)), len(rest)
    return out


def parse_cpuset(text: str) -> list[int]:
    out = []
    for r in text.strip().split(","):
        if r:
            a, _, b = r.partition("-")
            out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def limit_flags(lay: dict, comp: str) -> list[str]:
    vcpu, mem = CHART[comp]
    pin = ["--cpuset-cpus", lay[comp]] if lay["pinned"] else []
    return [*pin, "--cpus", str(vcpu), "--memory", mem, "--memory-swap", mem]


# ------------------------------------------------------------------ Postgres, Redis, mock model

class Infra:
    def __init__(self, lay: dict, raw: Path, model: str):
        self.lay, self.raw, self.model = lay, raw, model
        self.mock: subprocess.Popen | None = None
        self.pg, self.redis = "qa-bench-postgres", "qa-bench-redis"

    def start(self) -> None:
        self.stop()
        sh("docker", "run", "-d", "--name", self.pg, "--label", LABEL, *limit_flags(self.lay, "postgres"), "-p", f"127.0.0.1:{PG_PORT}:5432",
           "-e", "POSTGRES_PASSWORD=postgres", PG_IMAGE, "postgres", "-c", f"max_connections={PG_MAX_CONNECTIONS}", check=True)
        sh("docker", "run", "-d", "--name", self.redis, "--label", LABEL, *limit_flags(self.lay, "redis"), "-p", f"127.0.0.1:{REDIS_PORT}:6379", REDIS_IMAGE, check=True)
        if not wait_until(lambda: sh("docker", "exec", self.pg, "psql", "-U", "postgres", "-h", "127.0.0.1", "-qc", "select 1").returncode == 0, 120, 0.5):
            raise SystemExit("postgres did not start")
        log = open(self.raw / "mock.log", "w")
        self.mock = subprocess.Popen(["taskset", "-c", self.lay["load"], str(LOADGEN), "mock-llm", "--port", str(MOCK_PORT), "--profile", self.model,
                                      "--profiles", str(PROFILES_FILE)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        if not wait_until(lambda: http("GET", f"http://127.0.0.1:{MOCK_PORT}/health", timeout=2)[0] == 200, 10, 0.1):
            raise SystemExit("mock model did not start")

    def stop(self) -> None:
        if self.mock and self.mock.poll() is None:
            os.killpg(self.mock.pid, signal.SIGTERM)
            self.mock.wait(10)
        self.mock = None
        sh("docker", "rm", "-f", self.pg, self.redis)

    def psql(self, sql: str, db: str = "postgres") -> subprocess.CompletedProcess:
        return sh("docker", "exec", self.pg, "psql", "-U", "postgres", "-d", db, "-At", "-qc", sql)

    def setting(self, name: str) -> str:
        return self.psql(f"show {name}").stdout.strip()

    def reset(self, template: str | None) -> None:
        """A fresh `bench` database (empty, or a copy of `template`) and an empty Redis."""
        self.psql("drop database if exists bench with (force)")
        r = self.psql("create database bench" + (f" template {template}" if template else ""))
        if r.returncode:
            raise RuntimeError(f"create database bench failed: {r.stderr[-300:]}")
        sh("docker", "exec", self.redis, "redis-cli", "flushall", check=True)
        if sh("docker", "exec", self.redis, "redis-cli", "dbsize").stdout.strip() != "0":
            raise RuntimeError("redis is not empty after FLUSHALL")

    def checkpoint(self) -> None:
        """Between servers: flush dirty pages so the next one does not pay for the previous one's writes."""
        if self.psql("checkpoint").returncode:
            raise RuntimeError("CHECKPOINT failed")
        time.sleep(3)

    def counters(self) -> dict:
        r = self.psql("select (select coalesce(sum(xact_commit),0) from pg_stat_database), "
                      "(select coalesce(sum(tup_inserted+tup_updated+tup_deleted),0) from pg_stat_database), (select wal_bytes from pg_stat_wal)")
        try:
            xact, tupw, wal = (int(float(v)) for v in r.stdout.strip().split("|"))
        except ValueError:
            xact = tupw = wal = 0
        info = dict(line.strip().partition(":")[::2] for line in sh("docker", "exec", self.redis, "redis-cli", "info", "stats").stdout.splitlines() if ":" in line)
        return {"pg_cpu_s": cg_cpu_s(container_cgroup(self.pg)), "redis_cpu_s": cg_cpu_s(container_cgroup(self.redis)), "pg_xact": xact, "pg_tup_w": tupw,
                "pg_wal_bytes": wal, "redis_cmds": int(info.get("total_commands_processed", 0) or 0), "mock_cpu_s": proc_cpu_s(self.mock.pid) if self.mock else 0.0}

    def mock_stats(self) -> dict:
        code, body = http("GET", f"http://127.0.0.1:{MOCK_PORT}/stats", timeout=5)
        return json.loads(body) if code == 200 else {}


# ------------------------------------------------------------------ the servers under test

class Server:
    """One server: an API container and a queue container, each limited as the chart's pods."""

    def __init__(self, target: str, lay: dict, infra: Infra, key: str | None):
        self.target, self.lay, self.infra, self.key = target, lay, infra, key
        self.names = {c: f"qa-bench-{target}-{c}" for c in PORTS}
        self.url = f"http://127.0.0.1:{PORTS['api']}"
        self.cgroups: dict[str, Path | None] = {}
        self.started_s: float | None = None

    def env(self, comp: str, n: dict) -> list[str]:
        """Settings as -e flags; values with secrets are passed by name only."""
        api_jobs = 0 if comp == "api" else n["n_jobs_per_worker"]  # split mode: the API executes no runs
        common = {"PORT": PORTS[comp], "DATABASE_URI": f"postgres://postgres:postgres@127.0.0.1:{PG_PORT}/bench?sslmode=disable",
                  "REDIS_URI": f"redis://127.0.0.1:{REDIS_PORT}", "BENCH_MODEL_URL": f"http://127.0.0.1:{MOCK_PORT}/v1",
                  "N_JOBS_PER_WORKER": api_jobs, "REDIS_MAX_CONNECTIONS": n["redis_max_connections"]}
        if self.target == "python":
            own = {"HOST": "127.0.0.1", "LANGGRAPH_POSTGRES_POOL_MAX_SIZE": n["pg_pool_max"], "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
                   "LSD_GRPC_SERVER_ADDRESS": f"localhost:{PY_CORE_PORTS[comp]}", "PPROF_ADDR": f"127.0.0.1:{PY_PPROF_PORTS[comp]}"}
            out = [x for k, v in {**common, **own}.items() for x in ("-e", f"{k}={v}")]
            return out + ["-e", "LANGSMITH_API_KEY"]  # the image's licence check; the value comes from this process's environment
        own = {"QUANTUM_AGENT_SERVER_HOST": "127.0.0.1", "QUANTUM_AGENT_POSTGRES_POOL_MAX_SIZE": n["pg_pool_max"]}
        return [x for k, v in {**common, **own}.items() for x in ("-e", f"{k}={v}")]

    def start(self, n_jobs: int, template: str | None) -> None:
        t0 = time.perf_counter()
        n = settings(n_jobs)
        self.infra.reset(template)
        for comp in ("api", "queue"):  # the queue starts once the API answers, as both register assistants at start
            sh("docker", "rm", "-f", self.names[comp])
            if self.target == "python":
                entry, cmd = (["--entrypoint", "/storage/queue_entrypoint.sh"] if comp == "queue" else []), []
            else:
                entry, cmd = [], (["worker"] if comp == "queue" else [])
            r = sh("docker", "run", "-d", "--no-healthcheck", "--name", self.names[comp], "--label", LABEL, "--network", "host",
                   *limit_flags(self.lay, comp), "--ulimit", "nofile=1048576:1048576", *entry, *self.env(comp, n), IMAGES[self.target], *cmd)
            if r.returncode:
                raise RuntimeError(f"{self.target} {comp}: docker run failed: {r.stderr[-400:]}")
            url = f"http://127.0.0.1:{PORTS[comp]}/ok"
            if not wait_until(lambda: http("GET", url, timeout=2)[0] == 200 or not self.alive(comp), 300):
                raise RuntimeError(f"{self.target} {comp} did not answer /ok")
            if not self.alive(comp):
                raise RuntimeError(f"{self.target} {comp} exited at start")
            self.cgroups[comp] = container_cgroup(self.names[comp])
        self.started_s = time.perf_counter() - t0
        time.sleep(2)

    def alive(self, comp: str | None = None) -> bool:
        comps = [comp] if comp else list(PORTS)
        return all(sh("docker", "inspect", "-f", "{{.State.Running}}", self.names[c]).stdout.strip() == "true" for c in comps)

    def applied(self) -> dict:
        """What the running containers use, read back: limits, settings and the run slots the queue reports."""
        out = {}
        for comp, name in self.names.items():
            ins = json.loads(sh("docker", "inspect", name).stdout or "[{}]")[0]
            hc, env = ins.get("HostConfig", {}), dict(x.split("=", 1) for x in ins.get("Config", {}).get("Env", []) if "=" in x)
            keep = ("N_JOBS_PER_WORKER", "REDIS_MAX_CONNECTIONS", "LANGGRAPH_POSTGRES_POOL_MAX_SIZE", "QUANTUM_AGENT_POSTGRES_POOL_MAX_SIZE", "LANGSMITH_TRACING")
            metrics = {}
            code, body = http("GET", f"http://127.0.0.1:{PORTS[comp]}/metrics", timeout=5)
            for line in body.splitlines() if code == 200 else []:
                if line.startswith("lg_api_workers_max"):
                    metrics["workers_max"] = float(line.split()[-1])
            out[comp] = {"cpus": hc.get("NanoCpus", 0) / 1e9, "cpuset": hc.get("CpusetCpus") or None, "memory_mb": hc.get("Memory", 0) / 2**20,
                         "env": {k: env[k] for k in keep if k in env}, "metrics": metrics, "image": ins.get("Image")}
        return out

    def cpu_by(self) -> dict:
        return {c: cg_cpu_s(cg) for c, cg in self.cgroups.items()}

    def anon_by(self) -> dict:
        return {c: cg_anon_mb(cg) for c, cg in self.cgroups.items()}

    def stop(self, raw: Path, tag: str) -> None:
        key = os.environ.get("LANGSMITH_API_KEY")
        for comp, name in self.names.items():
            r = sh("docker", "logs", name)
            text = r.stdout + r.stderr
            if key:
                text = text.replace(key, "<redacted>")
            (raw / f"{tag}-{self.target}-{comp}.log").write_text(text[-200_000:])
            sh("docker", "rm", "-f", name)


# ------------------------------------------------------------------ the run

class Bench:
    def __init__(self, prof: dict, mp: dict, lay: dict, out: Path, log):
        self.prof, self.mp, self.lay, self.out, self.log = prof, mp, lay, out, log
        self.raw = out / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.infra = Infra(lay, self.raw, mp["name"])
        self.templates: dict[str, str] = {}
        self.applied: dict[str, dict] = {}

    def launch(self, t: str, n_jobs: int, key: str, template: bool = True) -> Server:
        self.infra.checkpoint()
        for attempt in (1, 2):  # one retry: a start failure is not a measurement
            s = Server(t, self.lay, self.infra, key)
            try:
                s.start(n_jobs, self.templates.get(t) if template else None)
                return s
            except RuntimeError as e:
                self.log(f"  {t} {key}: start attempt {attempt} failed: {e}")
                s.stop(self.raw, f"{key}-start{attempt}")
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    def gate(self, t: str, s: Server, key: str, n_jobs: int) -> dict:
        """Read back the applied settings; they must equal what the point sets and the other server's."""
        a = s.applied()
        want = settings(n_jobs)
        q, api = a["queue"], a["api"]
        bad = []
        if q["metrics"].get("workers_max") not in (None, float(n_jobs)):
            bad.append(f"queue reports {q['metrics'].get('workers_max')} run slots, want {n_jobs}")
        if str(q["env"].get("N_JOBS_PER_WORKER")) != str(n_jobs) or str(api["env"].get("N_JOBS_PER_WORKER")) != "0":
            bad.append("N_JOBS_PER_WORKER not as set")
        if str(q["env"].get("REDIS_MAX_CONNECTIONS")) != str(want["redis_max_connections"]):
            bad.append("REDIS_MAX_CONNECTIONS not as set")
        pool = q["env"].get("LANGGRAPH_POSTGRES_POOL_MAX_SIZE") or q["env"].get("QUANTUM_AGENT_POSTGRES_POOL_MAX_SIZE")
        if str(pool) != str(want["pg_pool_max"]):
            bad.append("Postgres pool size not as set")
        shape = {c: (a[c]["cpus"], a[c]["cpuset"], a[c]["memory_mb"]) for c in PORTS}
        for other, oa in self.applied.get(key, {}).items():
            if other != t and {c: (oa[c]["cpus"], oa[c]["cpuset"], oa[c]["memory_mb"]) for c in PORTS} != shape:
                bad.append(f"limits differ from {other}")
        if bad:
            raise PointAbort(f"{t} {key}: " + "; ".join(bad))
        self.applied.setdefault(key, {})[t] = a
        return a

    def make_templates(self) -> dict:
        """Per server, its schema after one start on an empty database; every point starts from a copy."""
        out = {}
        for t in TARGETS:
            name = f"bench_tpl_{t}"
            self.infra.psql(f"drop database if exists {name} with (force)")
            s = self.launch(t, UPSTREAM_N_JOBS, f"template-{t}", template=False)
            took = s.started_s
            s.stop(self.raw, f"template-{t}")
            self.infra.psql("select pg_terminate_backend(pid) from pg_stat_activity where datname = 'bench'")
            r = self.infra.psql(f"alter database bench rename to {name}")
            if r.returncode:
                raise SystemExit(f"template {name}: {r.stderr[-300:]}")
            self.templates[t] = name
            out[t] = {"database": name, "first_start_s": took}
            self.log(f"== template {name}: first start (migrations) {took:.1f} s")
        return out

    def functional(self, w: str) -> dict:
        """One run per server with `runs/wait`: the expected answer, and the same model calls on both."""
        out = {}
        for t in TARGETS:
            s = self.launch(t, UPSTREAM_N_JOBS, f"functional-{w}")
            try:
                s0 = self.infra.mock_stats()
                code, body = http("POST", s.url + "/threads", {})
                if code != 200:
                    raise SystemExit(f"{t}: POST /threads {code}: {body[:200]}")
                tid = json.loads(body)["thread_id"]
                code, body = http("POST", f"{s.url}/threads/{tid}/runs/wait",
                                  {"assistant_id": w, "input": {"messages": [{"role": "user", "content": f"Please help with request [sid=functional-{t}]."}]}})
                if code != 200 or "W1 done" not in body:
                    raise SystemExit(f"{t}: functional run failed ({code}): {body[:300]}")
                s1 = self.infra.mock_stats()
                out[t] = {k: s1.get(k, 0) - s0.get(k, 0) for k in set(s0) | set(s1) if s1.get(k, 0) - s0.get(k, 0)}
            finally:
                s.stop(self.raw, f"functional-{w}")
            self.log(f"  functional {w} {t}: model calls {out[t]}")
        if any(v != {w: EXPECT_CALLS[w]} for v in out.values()):
            raise SystemExit(f"{w}: model calls differ from {EXPECT_CALLS[w]} per run: {out}")
        return out

    def drive(self, s: Server, sched: Path, w: str, hdr: Path, win: float) -> dict:
        """The load generator over one schedule; server CPU and database counters sampled at its
        `BENCHMARK warm` / `BENCHMARK end` markers, memory every 0.5 s."""
        prof, mp, lay = self.prof, self.mp, self.lay
        samples: list[dict] = []
        stop = threading.Event()

        def sampler():
            while not stop.is_set():
                samples.append({"t": time.time(), **s.anon_by()})
                stop.wait(0.5)

        def sample():
            return self.infra.counters(), s.cpu_by(), time.time(), steal_jiffies()

        cmd = ["taskset", "-c", lay["load"], str(LOADGEN), "open", "--url", s.url, "--schedule", str(sched), "--mock-url", f"http://127.0.0.1:{MOCK_PORT}",
               "--warmup", str(prof["warmup"]), "--window", str(win), "--timeout", str(timeout_s(w, mp)),
               "--expect-calls", ",".join(f"{k}={v}" for k, v in EXPECT_CALLS.items()), "--stream-mode", ",".join(STREAM_MODE), "--hdr-out", str(hdr)]
        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        lp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        marks: dict[str, tuple] = {}

        def reader():
            for line in lp.stderr:
                if line.startswith("BENCHMARK "):
                    marks[line.split()[1]] = sample()

        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        out = lp.stdout.read()
        lp.wait()
        rt.join(10)
        stop.set()
        th.join()
        if "warm" not in marks or "end" not in marks:
            raise RuntimeError(f"load generator markers missing ({sorted(marks)}); exit code {lp.returncode}")
        (c0, cpu0, t0, st0), (c1, cpu1, t1, st1) = marks["warm"], marks["end"]
        r = json.loads(out)
        wall = t1 - t0
        runs = max(r["runs"], 1)
        d = lambda k: (c1[k] or 0) - (c0[k] or 0)  # noqa: E731
        cpu_comp = {k: (cpu1.get(k) or 0) - (cpu0.get(k) or 0) for k in cpu0}
        anon_win = [sum(x[c] for c in PORTS) for x in samples if t0 <= x["t"] <= t1 and all(x.get(c) is not None for c in PORTS)]
        anon_all = [sum(x[c] for c in PORTS) for x in samples if all(x.get(c) is not None for c in PORTS)]
        comps = {c: {"cpu_cores": cpu_comp.get(c, 0) / wall, "cpu_ms_per_run": 1000 * cpu_comp.get(c, 0) / runs, "util_of_limit": cpu_comp.get(c, 0) / wall / CHART[c][0],
                     "mem_anon_mb_peak": max((x[c] for x in samples if x.get(c) is not None), default=None)} for c in PORTS}
        comps["postgres"] = {"cpu_cores": d("pg_cpu_s") / wall, "cpu_ms_per_run": 1000 * d("pg_cpu_s") / runs, "util_of_limit": d("pg_cpu_s") / wall / CHART["postgres"][0]}
        comps["redis"] = {"cpu_cores": d("redis_cpu_s") / wall, "cpu_ms_per_run": 1000 * d("redis_cpu_s") / runs, "util_of_limit": d("redis_cpu_s") / wall / CHART["redis"][0]}
        return {
            "load": r, "window_measured_s": wall, "runs_counted": r["runs"],
            "sut_cpu_cores": sum(cpu_comp.values()) / wall, "sut_cpu_ms_per_run": 1000 * sum(cpu_comp.values()) / runs, "components": comps,
            "sut_mem_anon_mb_avg": sum(anon_win) / len(anon_win) if anon_win else None, "sut_mem_anon_mb_peak": max(anon_all) if anon_all else None,
            "pg_xact_per_run": d("pg_xact") / runs, "pg_tup_writes_per_run": d("pg_tup_w") / runs, "pg_wal_kb_per_run": d("pg_wal_bytes") / 1000 / runs,
            "pg_cpu_ms_per_run": 1000 * d("pg_cpu_s") / runs, "redis_cmds_per_run": d("redis_cmds") / runs, "redis_cpu_ms_per_run": 1000 * d("redis_cpu_s") / runs,
            "load_util": (r["loadgen_cpu_s"] / max(r["elapsed_s"], 1e-9) + d("mock_cpu_s") / wall) / lay["load_n"],
            "steal_frac": (st1 - st0) / os.sysconf("SC_CLK_TCK") / max(wall, 1e-9) / (os.cpu_count() or 1),
            "loadavg": os.getloadavg(), "sut_alive": s.alive(),
        }

    def point(self, t: str, w: str, rate: float, n_jobs: int, key: str, rep: int, win: float | None = None) -> dict:
        prof = self.prof
        win = win or prof["window"]
        sched = schedule(self.raw, key, w, rate, prof["warmup"], win)
        hdr = self.raw / f"{key}-{t}.hlog"
        base = {"target": t, "workload": w, "rep": rep, "n_jobs": n_jobs, "rate": rate, "key": key, "warmup_s": prof["warmup"], "window_s": win,
                "schedule": f"raw/{sched.name}", "hdr": f"raw/{hdr.name}"}
        t_start = time.perf_counter()
        try:
            s = self.launch(t, n_jobs, key)
        except RuntimeError as e:
            return {**base, "valid": False, "passed": False, "invalid_reasons": [f"start failed: {e}"]}
        try:
            applied = self.gate(t, s, key, n_jobs)
            c0, i0 = s.cpu_by(), time.perf_counter()
            time.sleep(prof["idle_s"])
            c1, i1 = s.cpu_by(), time.perf_counter()
            idle = {c: ((c1[c] or 0) - (c0[c] or 0)) / (i1 - i0) for c in c0}
            mem_idle = sum(v or 0 for v in s.anon_by().values())
            http("POST", f"http://127.0.0.1:{MOCK_PORT}/sessions/reset?prefix={key}", {})
            lv = self.drive(s, sched, w, hdr, win)
        finally:
            s.stop(self.raw, key)
        p = {**base, **judge(lv, w, prof, idle), "applied": applied, "startup_s": s.started_s, "mem_idle_anon_mb": mem_idle,
             "steady": steadiness(lv["load"], sched, prof["warmup"], win), "point_s": time.perf_counter() - t_start}
        eq = p["equivalence"]
        self.log(f"  {t} {key} n_jobs {n_jobs}: offered {rate:.3g} completed {p['runs_per_s']:.3g} run/s ({p['achieved_ratio']:.0%} of measured arrivals) "
                 f"overhead p50/p99 {fmt(p['overhead_ms'].get('p50'))}/{fmt(p['overhead_ms'].get('p99'))} ms errors {p['errors']} "
                 f"cpu {fmt(p['sut_cpu_ms_per_run'])} ms/run (api {fmt(p['components']['api']['cpu_ms_per_run'])}, queue {fmt(p['components']['queue']['cpu_ms_per_run'])}) "
                 f"anon {fmt(p['sut_mem_anon_mb_avg'])} MiB wal {fmt(p['pg_wal_kb_per_run'])} kB/run load side {p['load_util']:.0%} "
                 f"equivalence {eq.get('checked')}/{eq.get('mismatched')}/{eq.get('missing')} -> {'PASS' if p['passed'] else 'fail'}"
                 f"{'' if p['valid'] else ' INVALID: ' + '; '.join(p['invalid_reasons'])}")
        if eq.get("mismatched") or eq.get("missing"):
            raise PointAbort(f"{t} {key}: model-call equivalence failed ({eq})")
        return p

    def measure(self, t: str, w: str, rate: float, n_jobs: int, key: str, rep: int) -> dict:
        p = self.point(t, w, rate, n_jobs, key, rep)
        ex = (p.get("steady") or {}).get("excess")
        if p.get("valid") and ex is not None and ex > STEADY_CV:
            self.log(f"  {t} {key}: not steady (excess CV {ex:.2f} > {STEADY_CV}), measuring once more with a {self.prof['window_ext']} s window")
            q = self.point(t, w, rate, n_jobs, key + "-ext", rep, win=self.prof["window_ext"])
            q["extended"], q["first_attempt"] = True, {k: p.get(k) for k in ("passed", "overhead_ms", "runs_per_s", "steady")}
            return q
        p["extended"] = False
        return p

    def scenario_a(self, w: str, save) -> dict:
        """Both servers at A_RATE per pair with the same N_JOBS, pools and schedule; the order
        alternates per repetition."""
        n = n_jobs_for(w, A_RATE, self.mp)
        out = {"rate": A_RATE, "n_jobs": n, "points": {t: [] for t in TARGETS}}
        for rep in range(self.prof["reps"]):
            for t in (TARGETS if rep % 2 == 0 else TARGETS[::-1]):
                out["points"][t].append(self.measure(t, w, A_RATE, n, f"a-{w}-r{rep}", rep))
                save()
        out["summary"] = {t: a_summary(out["points"][t]) for t in TARGETS}
        return out

    def scenario_b(self, w: str, a: dict, save) -> dict:
        """Per server: the rate at which its busier pod sits at the HPA target (from A's CPU per run
        per component); a rate that fails most repetitions is measured once at B_FALLBACK ×."""
        out: dict = {"hpa": HPA, "targets": {}}
        for t in TARGETS:
            sm = a["summary"][t]
            lam = {c: target_rate((sm.get(f"{c}_cpu_ms_per_run") or {}).get("median")) for c in PORTS}
            bind = min((c for c in lam if lam[c]), key=lambda c: lam[c], default=None)
            cap, why = rate_cap(w, self.mp)
            rate = min(lam[bind], cap) if bind else None
            out["targets"][t] = {"lambda": lam, "binding": bind if rate is None or rate < cap else why, "rate": rate,
                                 "n_jobs": n_jobs_for(w, rate, self.mp) if rate else None, "points": [], "fallback": None}
            self.log(f"  b {w} {t}: rate at the HPA target: api {fmt(lam['api'], 2)} queue {fmt(lam['queue'], 2)} run/s -> {fmt(rate, 2)}")
        for rep in range(self.prof["reps"]):
            for t in (TARGETS if rep % 2 == 0 else TARGETS[::-1]):
                bt = out["targets"][t]
                if bt["rate"]:
                    bt["points"].append(self.measure(t, w, bt["rate"], bt["n_jobs"], f"b-{w}-{t}-r{rep}", rep))
                    save()
        for t in TARGETS:
            bt = out["targets"][t]
            if bt["points"] and not majority(bt["points"]):
                r2 = bt["rate"] * B_FALLBACK
                bt["fallback"] = {"rate": r2, "n_jobs": n_jobs_for(w, r2, self.mp)}
                bt["fallback"]["points"] = [self.measure(t, w, r2, bt["fallback"]["n_jobs"], f"b-{w}-{t}-fallback", 0)]
                save()
            bt["summary"] = b_summary(bt)
        return out


# ------------------------------------------------------------------ judging and summarising

def judge(lv: dict, w: str, prof: dict, idle: dict) -> dict:
    r = lv["load"]
    reasons = []
    if lv["load_util"] > LOAD_MAX:
        reasons.append(f"load side at {lv['load_util']:.0%} of its CPUs (> {LOAD_MAX:.0%})")
    sc = r.get("self_check") or {}
    if not sc.get("ok"):
        reasons.append(f"load generator self check failed: send lag p99 {sc.get('send_lag_p99_ms')} ms, dropped {sc.get('dropped')}")
    if not lv["sut_alive"]:
        reasons.append("a server container exited")
    valid = not reasons
    over, run, eq = r.get("overhead_ms") or {}, r.get("run_ms") or {}, r.get("equivalence") or {}
    achieved = (run.get("n") or 0) / r["arrivals_window"] if r.get("arrivals_window") else 0.0
    p99 = over.get("p99")
    passed = (valid and r["runs"] > 0 and r["error_rate"] < SLO_ERRORS and p99 is not None and p99 <= SLO_OVERHEAD_MS[w]
              and achieved >= ACHIEVED_MIN and not eq.get("mismatched") and not eq.get("missing"))
    comps = lv["components"]
    for c in PORTS:
        comps[c]["idle_cores"] = idle.get(c)
    return {
        "valid": valid, "invalid_reasons": reasons, "passed": passed, "low_n": (over.get("n") or 0) < prof["n_target"],
        "achieved_ratio": achieved, "offered_runs_per_s": r.get("offered_runs_per_s"), "runs_per_s": r["runs_per_s"],
        "error_rate": r["error_rate"], "errors": r["errors"], "error_sample": r.get("error_sample"), "arrivals_window": r.get("arrivals_window"),
        "run_ms": run, "overhead_ms": over, "model_ms": r.get("model_ms") or {}, "ttft_added_ms": r.get("ttft_added_ms") or {}, "itl_ms": r.get("itl_ms") or {},
        "send_lag_p99_ms": sc.get("send_lag_p99_ms"), "dropped": sc.get("dropped"), "equivalence": eq,
        "stream_events_per_run": r.get("stream_events_per_run"), "idle_cpu_cores": sum(v for v in idle.values() if v is not None),
        **{k: lv[k] for k in ("sut_cpu_ms_per_run", "sut_cpu_cores", "components", "sut_mem_anon_mb_avg", "sut_mem_anon_mb_peak", "pg_xact_per_run",
                              "pg_tup_writes_per_run", "pg_wal_kb_per_run", "pg_cpu_ms_per_run", "redis_cmds_per_run", "redis_cpu_ms_per_run",
                              "load_util", "steal_frac", "loadavg", "window_measured_s")},
        "loadgen": {k: r.get(k) for k in ("arrivals", "dispatched", "elapsed_s", "loadgen_cpu_s", "completions_per_s")},
    }


def steadiness(r: dict, sched: Path, warm: float, win: float) -> dict:
    """CV of OK completions per second over the window minus the CV of the schedule's arrivals per
    second over the same window (Poisson arrivals vary on their own)."""
    comp = r.get("completions_per_s") or []
    arr = [0] * len(comp)
    for line in sched.read_text().splitlines():
        if line and not line.startswith("#"):
            off = float(line.split("\t", 1)[0])
            if warm <= off < warm + win and arr:
                arr[min(int(off - warm), len(arr) - 1)] += 1
    c, a = cv(comp), cv(arr)
    return {"cv_completions": c, "cv_arrivals": a, "excess": (c - a) if c is not None and a is not None else None}


def majority(ps: list[dict]) -> bool:
    ok = [bool(p.get("passed")) for p in ps]
    return bool(ok) and sum(ok) * 2 > len(ok)


def comp_of(p: dict, c: str, k: str):
    return ((p.get("components") or {}).get(c) or {}).get(k)


A_KEYS = {
    "sut_cpu_ms_per_run": lambda p: p.get("sut_cpu_ms_per_run"),
    "api_cpu_ms_per_run": lambda p: comp_of(p, "api", "cpu_ms_per_run"),
    "queue_cpu_ms_per_run": lambda p: comp_of(p, "queue", "cpu_ms_per_run"),
    "idle_cpu_cores": lambda p: p.get("idle_cpu_cores"),
    "mem_anon_mb_avg": lambda p: p.get("sut_mem_anon_mb_avg"),
    "mem_anon_mb_peak": lambda p: p.get("sut_mem_anon_mb_peak"),
    "mem_idle_anon_mb": lambda p: p.get("mem_idle_anon_mb"),
    "pg_xact_per_run": lambda p: p.get("pg_xact_per_run"),
    "pg_tup_writes_per_run": lambda p: p.get("pg_tup_writes_per_run"),
    "pg_wal_kb_per_run": lambda p: p.get("pg_wal_kb_per_run"),
    "pg_cpu_ms_per_run": lambda p: p.get("pg_cpu_ms_per_run"),
    "redis_cmds_per_run": lambda p: p.get("redis_cmds_per_run"),
    "overhead_p50_ms": lambda p: (p.get("overhead_ms") or {}).get("p50"),
    "overhead_p99_ms": lambda p: (p.get("overhead_ms") or {}).get("p99"),
    "ttft_added_p50_ms": lambda p: (p.get("ttft_added_ms") or {}).get("p50"),
    "ttft_added_p99_ms": lambda p: (p.get("ttft_added_ms") or {}).get("p99"),
    "itl_p50_ms": lambda p: (p.get("itl_ms") or {}).get("p50"),
    "run_p50_ms": lambda p: (p.get("run_ms") or {}).get("p50"),
    "run_p99_ms": lambda p: (p.get("run_ms") or {}).get("p99"),
    "runs_per_s": lambda p: p.get("runs_per_s"),
}
# Latency needs a valid point (the load generator's self check). CPU, memory and database work per
# run hold for any point that measured runs.
A_LATENCY = {k for k in A_KEYS if k.startswith(("overhead", "ttft", "itl", "run_p"))}


def a_summary(pts: list[dict]) -> dict:
    ok = [p for p in pts if p.get("valid")]
    measured = [p for p in pts if p.get("runs_per_s") and p.get("components")]
    out = {k: spread([f(p) for p in (ok if k in A_LATENCY else measured)]) for k, f in A_KEYS.items()}
    out.update(reps=len(pts), valid=len(ok), measured=len(measured), passed=sum(1 for p in pts if p.get("passed")))
    return out


def b_summary(bt: dict) -> dict:
    """Capacity = the highest measured rate (target, else fallback) that passes most repetitions."""
    fb = bt.get("fallback") or {}
    for rate, pts in ((bt["rate"], bt["points"]), (fb.get("rate"), fb.get("points") or [])):
        if pts and majority(pts):
            util = {c: spread([(comp_of(p, c, "cpu_cores") or 0) / HPA["cpu_request_vcpu"] for p in pts if p.get("valid")]) for c in PORTS}
            return {"capacity": rate, "from": "target" if rate == bt["rate"] else "fallback", "cpu_of_request": util,
                    "runs_per_s": spread([p.get("runs_per_s") for p in pts])}
    return {"capacity": None, "from": None, "cpu_of_request": None, "runs_per_s": spread([p.get("runs_per_s") for p in bt["points"]])}


# ------------------------------------------------------------------ environment record

def git(*args: str) -> str:
    return sh("git", "-C", str(ROOT), *args).stdout.strip()


def environment(lay: dict) -> dict:
    def read(p: str) -> str:
        try:
            return Path(p).read_text()
        except OSError:
            return ""
    cpu = next((ln.split(":", 1)[1].strip() for ln in read("/proc/cpuinfo").splitlines() if ln.startswith("model name")), platform.processor())
    os_name = next((ln.split("=", 1)[1].strip('"') for ln in read("/etc/os-release").splitlines() if ln.startswith("PRETTY_NAME=")), platform.system())
    mem_kb = next((int(ln.split()[1]) for ln in read("/proc/meminfo").splitlines() if ln.startswith("MemTotal:")), 0)
    images = {}
    for name in (*IMAGES.values(), PG_IMAGE, REDIS_IMAGE):
        ins = json.loads(sh("docker", "image", "inspect", name).stdout or "[{}]")[0]
        images[name] = {"id": ins.get("Id"), "repo_digests": ins.get("RepoDigests"), "size_mb": (ins.get("Size") or 0) / 1e6}
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkout": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))},
        "cpu": cpu, "logical_cpus": os.cpu_count(), "mem_gib": round(mem_kb / 2**20, 1), "kernel": platform.release(), "os": os_name,
        "cgroup": "v2" if Path("/sys/fs/cgroup/cgroup.controllers").exists() else "v1",
        "hypervisor": "hypervisor" in read("/proc/cpuinfo"),
        "docker": sh("docker", "version", "-f", "{{.Server.Version}}").stdout.strip(),
        "rustc": sh("rustc", "--version", cwd=str(ROOT)).stdout.strip(), "python": platform.python_version(),
        "loadgen_sha256": hashlib.sha256(LOADGEN.read_bytes()).hexdigest() if LOADGEN.exists() else None,
        "images": images, "layout": lay, "loadavg_start": os.getloadavg(),
    }


# ------------------------------------------------------------------ commands

def cmd_build(a) -> None:
    only = set(a.only.split(",")) if a.only else {"loadgen", "rust", "python"}
    if "loadgen" in only:
        subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", str(HERE / "Cargo.toml"), "-p", "server-load-loadgen"], check=True)
    if "rust" in only:
        subprocess.run(["docker", "build", "-f", str(HERE / "server" / "Dockerfile"), "-t", IMAGES["rust"], str(ROOT)], check=True,
                       env={**os.environ, "DOCKER_BUILDKIT": "1"})
    if "python" in only:
        cli = a.langgraph_cli or shutil.which("langgraph")
        if not cli:
            raise SystemExit("the LangGraph CLI is not installed: pip install -r benchmarks/server-load/requirements.txt, or pass --langgraph-cli")
        subprocess.run([cli, "build", "-t", IMAGES["python"], "-c", str(HERE / "python" / "langgraph.json"), "--api-version", API_VERSION], check=True)


def cmd_run(a) -> None:
    prof, mp = PROFILES[a.profile], model_profile(a.model_profile)
    if a.langsmith_key_file:
        os.environ["LANGSMITH_API_KEY"] = Path(a.langsmith_key_file).read_text().strip()
    if not os.environ.get("LANGSMITH_API_KEY"):
        raise SystemExit("the Python server image needs LANGSMITH_API_KEY (or --langsmith-key-file) for its licence check (ENVIRONMENT.md)")
    if not LOADGEN.exists():
        raise SystemExit("build first: bench.py build")
    for t, img in IMAGES.items():
        if sh("docker", "image", "inspect", img).returncode:
            raise SystemExit(f"image {img} ({t}) is missing: bench.py build")
    out = Path(a.out).resolve()
    if (out / "result.json").exists():
        raise SystemExit(f"{out} already holds a result; pick a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    lay = cpu_layout(not a.no_pin)
    logf = open(out / "bench.log", "a")

    def log(msg: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    b = Bench(prof, mp, lay, out, log)
    res: dict = {"profile": a.profile, "model_profile": mp, "workloads": ["w1"], "targets": list(TARGETS), "scenarios": a.scenarios.split(","),
                 "params": prof, "chart": {k: {"vcpu": v[0], "memory": v[1]} for k, v in CHART.items()}, "hpa": HPA,
                 "slo": {"overhead_p99_ms": SLO_OVERHEAD_MS, "error_rate_lt": SLO_ERRORS, "achieved_ge": ACHIEVED_MIN},
                 "expected_run_s": {"w1": expected_run_s("w1", mp)}, "stream_mode": STREAM_MODE, "env": environment(lay),
                 "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "a": {}, "b": {}, "aborted": []}

    def save() -> None:
        (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")

    log(f"== layout {lay}")
    b.infra.start()
    try:
        res["postgres_max_connections"] = b.infra.setting("max_connections")
        res["templates"] = b.make_templates()
        res["functional"] = {"w1": b.functional("w1")}
        save()
        try:
            if "a" in res["scenarios"]:
                log("== scenario a: same offered rate")
                res["a"]["w1"] = b.scenario_a("w1", save)
                save()
            if "b" in res["scenarios"] and "w1" in res["a"]:
                log("== scenario b: throughput at the HPA CPU target")
                res["b"]["w1"] = b.scenario_b("w1", res["a"]["w1"], save)
        except PointAbort as e:
            log(f"ABORT {e}")
            res["aborted"].append(str(e))
    finally:
        b.infra.stop()
        res["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        res["env"]["loadavg_end"] = os.getloadavg()
        save()
    (out / "summary.md").write_text(render(res))
    log(f"== wrote {out / 'result.json'} and {out / 'summary.md'}")


# ------------------------------------------------------------------ report

A_ROWS = [  # (label, key, lower is better)
    ("Server CPU per run, API + queue (ms)", "sut_cpu_ms_per_run", True),
    ("API CPU per run (ms)", "api_cpu_ms_per_run", True),
    ("Queue CPU per run (ms)", "queue_cpu_ms_per_run", True),
    ("Idle CPU, API + queue (cores)", "idle_cpu_cores", True),
    ("Mean anonymous memory, API + queue (MiB)", "mem_anon_mb_avg", True),
    ("Peak anonymous memory, API + queue (MiB)", "mem_anon_mb_peak", True),
    ("Framework overhead p50 (ms)", "overhead_p50_ms", True),
    ("Framework overhead p99 (ms)", "overhead_p99_ms", True),
    ("Added time to first answer token p50 (ms)", "ttft_added_p50_ms", True),
    ("Inter-token gap p50 (ms)", "itl_p50_ms", True),
    ("End-to-end p50 (ms)", "run_p50_ms", True),
    ("End-to-end p99 (ms)", "run_p99_ms", True),
    ("Completed runs/s", "runs_per_s", False),
    ("Postgres transactions per run", "pg_xact_per_run", True),
    ("Postgres row writes per run", "pg_tup_writes_per_run", True),
    ("Postgres WAL per run (kB)", "pg_wal_kb_per_run", True),
    ("Postgres CPU per run (ms)", "pg_cpu_ms_per_run", True),
    ("Redis commands per run", "redis_cmds_per_run", True),
]


def g(v) -> str:
    return "-" if v is None else (f"{v:,.3g}" if abs(v) < 1000 else f"{v:,.0f}")


def cell(s: dict) -> str:
    return "-" if s.get("median") is None else f"{g(s['median'])} [{g(s['min'])}–{g(s['max'])}]"


def ratio(py: dict, rs: dict, lower: bool) -> str:
    """Ratio of medians, > 1 favours Quantum Agent; the range uses opposite extremes."""
    if None in (py.get("median"), rs.get("median")) or 0 in (py["median"], rs["median"], py["min"], rs["min"]):
        return "-"
    num, den = (py, rs) if lower else (rs, py)
    return f"{num['median'] / den['median']:.3f} [{num['min'] / den['max']:.3f}–{num['max'] / den['min']:.3f}]"


def render(res: dict) -> str:
    env = res["env"]
    lines = ["# Server load benchmark result", "", "<!-- Generated by bench.py report from result.json. -->", "",
             "| Item | Value |", "| --- | --- |",
             f"| Profile | `{res['profile']}`, model profile `{res['model_profile']['name']}` |",
             f"| Checkout | `{env['checkout']['commit']}`{' (uncommitted changes)' if env['checkout']['dirty'] else ''} |",
             f"| Host | {env['cpu']}, {env['logical_cpus']} logical CPUs, {env['mem_gib']} GiB, {env['os']}, Linux {env['kernel']}, cgroup {env['cgroup']} |",
             f"| CPU pinning | {'whole cores per component' if env['layout']['pinned'] else 'off (--no-pin): numbers are not comparable across hosts'} |",
             f"| Load average at start and end | {fmt(env['loadavg_start'][0], 2)} / {fmt((env.get('loadavg_end') or [None])[0], 2)} |",
             f"| Started | {res['started_at']} |", ""]
    if res["profile"] != "reference":
        lines += [f"This is a `{res['profile']}` run: short windows and one repetition check that the benchmark runs. Its numbers are not results.", ""]
    if res.get("aborted"):
        lines += ["Aborted: " + "; ".join(res["aborted"]), ""]
    a = res.get("a", {}).get("w1")
    if a and a.get("summary"):
        sm = a["summary"]
        lines += [f"## A. Same offered rate ({a['rate']:g} run/s per pair, N_JOBS {a['n_jobs']})", "",
                  "Median [min–max] over repetitions. Relative difference > 1 favours Quantum Agent.", "",
                  "| Metric | Python LangGraph | Quantum Agent | Relative difference |", "| --- | ---: | ---: | ---: |"]
        for label, key, lower in A_ROWS:
            lines.append(f"| {label} | {cell(sm['python'][key])} | {cell(sm['rust'][key])} | {ratio(sm['python'][key], sm['rust'][key], lower)} |")
        lines += ["", "| Server | Repetitions | Valid | Passed the SLO |", "| --- | ---: | ---: | ---: |"]
        lines += [f"| {t} | {sm[t]['reps']} | {sm[t]['valid']} | {sm[t]['passed']} |" for t in TARGETS]
        lines.append("")
    bres = res.get("b", {}).get("w1")
    if bres:
        lines += ["## B. Throughput at the HPA CPU target", "", "| Server | Offered runs/s | N_JOBS | Binding pod | Capacity (runs/s) | Measured completions/s |",
                  "| --- | ---: | ---: | --- | ---: | ---: |"]
        for t in TARGETS:
            bt = bres["targets"][t]
            s = bt.get("summary") or {}
            lines.append(f"| {t} | {fmt(bt['rate'], 2)} | {bt['n_jobs'] or '-'} | {bt['binding'] or '-'} | {fmt(s.get('capacity'), 2)} | {cell(s.get('runs_per_s') or {})} |")
        rates = {t: ((bres["targets"][t].get("summary") or {}).get("runs_per_s") or {}).get("median") for t in TARGETS}
        if all(rates.values()):
            lines += ["", "Estimated AWS Fargate compute per 1,000 completed runs (cost model in benchmarks/server-load/COST.md): "
                      + ", ".join(f"{t} ${PAIR_SECOND * 1000 / rates[t]:.4f}" for t in TARGETS) + "."]
        lines.append("")
    pts = [p for sc in ("a", "b") for w in res.get(sc, {}).values() for p in iter_points(w)]
    if pts:
        lines += ["## Points", "", "| Point | Server | Valid | Passed | Completed in window | Errors | Model-call mismatches | Load side CPU |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for p in pts:
            eq = p.get("equivalence") or {}
            lines.append(f"| {p['key']} | {p['target']} | {'yes' if p.get('valid') else 'no: ' + '; '.join(p.get('invalid_reasons', []))} | "
                         f"{'yes' if p.get('passed') else 'no'} | {round((p.get('runs_per_s') or 0) * p.get('window_s', 0))} | {p.get('errors', '-')} | "
                         f"{(eq.get('mismatched') or 0) + (eq.get('missing') or 0)} | {fmt((p.get('load_util') or 0) * 100, 0)}% |")
        lines.append("")
    return "\n".join(lines)


def iter_points(w: dict):
    if "points" in w and isinstance(w["points"], dict):
        for t in TARGETS:
            yield from w["points"].get(t, [])
    for bt in (w.get("targets") or {}).values():
        yield from bt.get("points", [])
        yield from (bt.get("fallback") or {}).get("points", [])


def cmd_report(a) -> None:
    out = Path(a.dir)
    (out / "summary.md").write_text(render(json.loads((out / "result.json").read_text())))
    print(out / "summary.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the load generator and both server images")
    b.add_argument("--only", help="comma-separated subset of loadgen,rust,python")
    b.add_argument("--langgraph-cli", help="path of the `langgraph` CLI (default: on PATH)")
    r = sub.add_parser("run", help="measure")
    r.add_argument("--out", required=True, help="a fresh output directory")
    r.add_argument("--profile", choices=sorted(PROFILES), default="reference")
    r.add_argument("--scenarios", default="a,b")
    r.add_argument("--model-profile", default="realistic", help="a profile of profiles.json")
    r.add_argument("--langsmith-key-file", help="file holding the LangSmith API key the Python image needs")
    r.add_argument("--no-pin", action="store_true", help="do not pin components to CPUs (small hosts; results are not comparable)")
    p = sub.add_parser("report", help="write DIR/summary.md from DIR/result.json")
    p.add_argument("dir")
    a = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
