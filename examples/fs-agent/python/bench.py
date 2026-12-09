"""Runs the twin agents over tasks/tasks.json and measures them (stdlib only).

    python bench.py live   --out DIR [--runs N] [--sides py,rs] [--only id,id]
    python bench.py replay --out DIR --cassettes LIVE_DIR [--from py] [--runs K] [--only id,id]
    python bench.py size   --out DIR
    python bench.py table  --out DIR [--out DIR ...]

live: every run goes through proxy.py in record mode against the real model (FS_AGENT_UPSTREAM,
FS_AGENT_UPSTREAM_KEY_FILE, FS_AGENT_MODEL); the agents only ever see the proxy and a dummy key.
replay: proxy.py answers each run with the responses one side recorded in a live run
(LIVE_DIR/llm/<task>.<side>.1.jsonl), so both sides get identical model output and model time is ~0.
Within a task the sides alternate and the first side flips each round (py, rs, rs, py, ...). Per run: wall time, CPU (os.wait4 rusage, children
included), peak RSS, time to the first model request, model time (time spent waiting on the
upstream), model and tool calls, tokens, the answer and whether it passes the task's checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent
SPEC = json.loads((APP / "tasks" / "tasks.json").read_text())
FIXTURE = APP / "tasks" / SPEC["fixture"]["dir"]
BIN = Path(os.environ.get("FS_AGENT_BIN", APP.parent.parent / "target" / "release" / "fs-agent"))
PY = Path(os.environ.get("FS_AGENT_PY", HERE / ".venv" / "bin" / "python"))


def side_cmd(side: str, db: Path, question: str) -> list[str]:
    if side == "py":
        return [str(PY), str(HERE / "fs_agent.py"), "--root", str(FIXTURE), "--db", str(db), question]
    return [str(BIN), "--root", str(FIXTURE), "--db", str(db), question]


def fixture_digest() -> str:
    h = hashlib.sha256()
    for p in sorted(FIXTURE.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(FIXTURE)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Proxy:
    def __init__(self, logs: Path, args: list[str]):
        self.port, self.logs = free_port(), logs
        self.p = subprocess.Popen([sys.executable, "-I", str(HERE / "proxy.py"), "--port", str(self.port), "--logs", str(logs), *args], stdout=subprocess.PIPE, text=True)
        line = self.p.stdout.readline()
        if "listening" not in line:
            raise RuntimeError(f"proxy did not start: {line!r}")

    def url(self, session: str) -> str:
        return f"http://127.0.0.1:{self.port}/{session}/v1"

    def log(self, session: str) -> list[dict]:
        p = self.logs / f"{session}.jsonl"
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    def close(self) -> None:
        self.p.terminate()
        self.p.wait()


def measured_run(proxy: Proxy, side: str, task: dict, session: str, key_file: Path) -> dict:
    """One process, with its rusage taken from os.wait4 (CPU of the process and its reaped children)."""
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "FS_AGENT_BASE_URL": proxy.url(session), "FS_AGENT_KEY_FILE": str(key_file), "FS_AGENT_MODEL": os.environ.get("FS_AGENT_MODEL", "glm-5.3-flash")}
        out_f, err_f = Path(tmp) / "out", Path(tmp) / "err"
        with out_f.open("wb") as o, err_f.open("wb") as e:
            t0 = time.time()
            p = subprocess.Popen(side_cmd(side, Path(tmp) / "threads.sqlite", task["question"]), stdout=o, stderr=e, env=env)
            _, status, ru = os.wait4(p.pid, 0)
            wall = time.time() - t0
        p.returncode = os.waitstatus_to_exitcode(status)
        stdout, stderr = out_f.read_text(errors="replace"), err_f.read_text(errors="replace")
    log = proxy.log(session)
    model_s = sum(x["t_up1"] - x["t_up0"] for x in log if "t_up0" in x) if log and "t_up0" in log[0] else sum(x["t_sent"] - x["t_recv"] for x in log)
    usage = [x.get("usage") or {} for x in log]
    calls = [c["name"] for x in log for c in (x.get("assistant") or {}).get("tool_calls", [])]
    answer = stdout.strip()
    return {
        "task": task["id"], "side": side, "session": session, "rc": p.returncode,
        "pass": p.returncode == 0 and all(re.search(rx, answer, re.I) for rx in task["expect"]),
        "wall_s": wall, "cpu_s": ru.ru_utime + ru.ru_stime, "cpu_user_s": ru.ru_utime, "cpu_sys_s": ru.ru_stime,
        "maxrss_mb": ru.ru_maxrss / 1024,
        "first_request_s": (log[0]["t_recv"] - t0) if log else None,
        "model_s": model_s, "framework_s": wall - model_s,
        "model_calls": len(log), "tool_calls": calls,
        "tokens_in": sum(u.get("prompt_tokens") or 0 for u in usage), "tokens_out": sum(u.get("completion_tokens") or 0 for u in usage),
        "http_errors": sum(1 for x in log if x.get("status") != 200),
        "answer": answer, "stderr_tail": stderr[-2000:],
    }


def norm_message(m: dict) -> dict:
    content = m.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    out = {"role": m.get("role"), "content": content or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [{"id": c.get("id"), "name": c["function"]["name"], "args": json.loads(c["function"]["arguments"] or "{}")} for c in m["tool_calls"]]
    if m.get("tool_call_id"):
        out["tool_call_id"] = m["tool_call_id"]
    return out


def norm_request(r: dict) -> dict:
    """What the model sees: the messages and the tool definitions."""
    return {"messages": [norm_message(m) for m in r.get("messages", [])], "tools": r.get("tools", [])}


def transport(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("messages", "tools")}


def compare(recorded: list[dict], replayed: list[dict]) -> dict:
    same = sum(1 for a, b in zip(recorded, replayed) if norm_request(a["request"]) == norm_request(b["request"]))
    first_diff = None
    for i, (a, b) in enumerate(zip(recorded, replayed)):
        na, nb = norm_request(a["request"]), norm_request(b["request"])
        if na != nb:
            if na["tools"] != nb["tools"]:
                first_diff = {"request": i, "part": "tools"}
            else:
                j = next((j for j, (x, y) in enumerate(zip(na["messages"], nb["messages"])) if x != y), min(len(na["messages"]), len(nb["messages"])))
                first_diff = {"request": i, "part": f"messages[{j}]", "recorded": na["messages"][j:j + 1], "replayed": nb["messages"][j:j + 1]}
            break
    return {"requests": len(recorded), "replayed": len(replayed), "identical": same, "first_diff": first_diff,
            "transport_recorded": transport(recorded[0]["request"]) if recorded else None,
            "transport_replayed": transport(replayed[0]["request"]) if replayed else None}


def tasks_of(only: str | None) -> list[dict]:
    ts = SPEC["tasks"]
    return [t for t in ts if t["id"] in only.split(",")] if only else ts


def cmd_live(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = out / "dummy-key"
    key.write_text("proxy-holds-the-key\n")
    digest = fixture_digest()
    upstream, key_file = os.environ["FS_AGENT_UPSTREAM"], os.environ["FS_AGENT_UPSTREAM_KEY_FILE"]
    proxy = Proxy(out / "llm", ["--upstream", upstream, "--key-file", key_file])
    runs = []
    try:
        for task in tasks_of(a.only):
            for n in range(1, a.runs + 1):
                sides = a.sides.split(",")
                for side in sides if n % 2 else sides[::-1]:  # who goes first alternates (prefix cache)
                    r = measured_run(proxy, side, task, f"{task['id']}.{side}.{n}", key)
                    r["run"] = n
                    runs.append(r)
                    print(f"[live] {task['id']} {side} #{n}: pass={r['pass']} wall={r['wall_s']:.1f}s model={r['model_s']:.1f}s calls={r['model_calls']} tools={r['tool_calls']}", flush=True)
                    (out / "live.json").write_text(json.dumps({"kind": "live", "runs": runs}, ensure_ascii=False, indent=1))
    finally:
        proxy.close()
    assert fixture_digest() == digest, "the fixture changed during the runs"


def cmd_replay(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = out / "dummy-key"
    key.write_text("replay\n")
    cassettes = Path(a.cassettes) / "llm"
    digest = fixture_digest()
    proxy = Proxy(out / "llm", ["--cassettes", str(cassettes)])
    runs = []
    try:
        for task in tasks_of(a.only):
            cas = f"{task['id']}.{a.source}.1"
            recorded = [json.loads(line) for line in (cassettes / f"{cas}.jsonl").read_text().splitlines()]
            for n in range(1, a.runs + 1):
                for side in ("py", "rs") if n % 2 else ("rs", "py"):
                    r = measured_run(proxy, side, task, f"{cas}~{side}.{n}", key)
                    r["run"] = n
                    r["match"] = compare(recorded, proxy.log(r["session"]))
                    runs.append(r)
                    m = r["match"]
                    print(f"[replay] {task['id']} {side} #{n}: identical {m['identical']}/{m['requests']} (served {m['replayed']}) rc={r['rc']} wall={r['wall_s'] * 1000:.0f}ms cpu={r['cpu_s'] * 1000:.0f}ms rss={r['maxrss_mb']:.0f}MB", flush=True)
                    (out / "replay.json").write_text(json.dumps({"kind": "replay", "source": a.source, "runs": runs}, ensure_ascii=False, indent=1))
    finally:
        proxy.close()
    assert fixture_digest() == digest, "the fixture changed during the runs"
    # A request the Python control also fails to reproduce (at the same place) comes from the
    # upstream itself, e.g. ripgrep's parallel search deciding which files fill a max_count cap.
    def differs(r: dict) -> bool:
        m = r["match"]
        return m["identical"] != m["requests"] or m["replayed"] != m["requests"]

    def where(r: dict) -> tuple | None:
        d = r["match"]["first_diff"]
        return (d["request"], d["part"]) if d else None

    control = {(r["task"], r["run"]): r for r in runs if r["side"] == "py"}
    for r in runs:
        c = control[(r["task"], r["run"])]
        r["status"] = "match" if not differs(r) else "control_mismatch" if differs(c) and where(c) == where(r) else "differs"
    bad = [r for r in runs if r["rc"] != 0 or (r["side"] == "rs" and r["status"] == "differs")]
    print(json.dumps({"failed": len(bad), "by_status": {side: {s: sum(1 for r in runs if r["side"] == side and r["status"] == s) for s in ("match", "control_mismatch", "differs")} for side in ("py", "rs")}}), flush=True)
    (out / "replay.json").write_text(json.dumps({"kind": "replay", "source": a.source, "runs": runs}, ensure_ascii=False, indent=1))
    sys.exit(1 if bad else 0)


def du(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def cmd_size(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    venv = PY.parent.parent
    site = next(venv.glob("lib/python*/site-packages"))
    sizes = {"rust_binary_bytes": BIN.stat().st_size, "python_venv_bytes": du(venv), "python_site_packages_bytes": du(site),
             "python_interpreter": os.path.realpath(PY)}
    (out / "size.json").write_text(json.dumps(sizes, indent=1))
    print(json.dumps(sizes))


def median(xs: list[float]) -> float:
    xs = sorted(xs)
    n = len(xs)
    return (xs[n // 2] + xs[(n - 1) // 2]) / 2 if n else float("nan")


def cmd_table(a: argparse.Namespace) -> None:
    for d in a.out:
        for name in ("live.json", "replay.json"):
            p = Path(d) / name
            if not p.exists():
                continue
            runs = json.loads(p.read_text())["runs"]
            print(f"\n## {p}\n")
            print("| task | side | n | pass | wall s | model s | framework s | first req s | CPU s | RSS MB | model calls | tool calls | tokens in/out |")
            print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for task in SPEC["tasks"]:
                for side in ("py", "rs"):
                    rs = [r for r in runs if r["task"] == task["id"] and r["side"] == side]
                    if not rs:
                        continue
                    f = lambda k: median([r[k] for r in rs if r[k] is not None])  # noqa: E731
                    print(f"| {task['id']} | {side} | {len(rs)} | {sum(r['pass'] for r in rs)}/{len(rs)} | {f('wall_s'):.3f} | {f('model_s'):.3f} | {f('framework_s'):.3f} | {f('first_request_s'):.3f} | {f('cpu_s'):.3f} | {f('maxrss_mb'):.0f} | {f('model_calls'):.0f} | {median([len(r['tool_calls']) for r in rs]):.0f} | {f('tokens_in'):.0f}/{f('tokens_out'):.0f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("live")
    p.add_argument("--out", required=True)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--sides", default="py,rs")
    p.add_argument("--only")
    p = sub.add_parser("replay")
    p.add_argument("--out", required=True)
    p.add_argument("--cassettes", required=True)
    p.add_argument("--from", dest="source", default="py")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--only")
    p = sub.add_parser("size")
    p.add_argument("--out", required=True)
    p = sub.add_parser("table")
    p.add_argument("--out", action="append", required=True)
    a = ap.parse_args()
    {"live": cmd_live, "replay": cmd_replay, "size": cmd_size, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
