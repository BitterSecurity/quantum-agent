import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def command_output(*command):
    return subprocess.check_output(command, cwd=ROOT, text=True).strip()


def cpu_model():
    for entry in Path("/proc/cpuinfo").read_text().splitlines():
        name, _, value = entry.partition(":")
        if name.strip() == "model name":
            return value.strip()
    return None


def sample(command, time_file):
    result = subprocess.run(
        ["/usr/bin/time", "-o", time_file, "-f", "%U %S %M", *command],
        cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE,
    )
    rows = list(csv.DictReader(result.stdout.splitlines()))
    if len(rows) != 1:
        raise ValueError(f"expected one benchmark sample, got {len(rows)}")
    row = rows[0]
    if (row["backend"], row["operations"], row["failures"]) != ("memory", "100", "0"):
        raise ValueError(f"unexpected benchmark result: {row}")
    elapsed_ns = int(row["elapsed_ns"])
    if elapsed_ns <= 0:
        raise ValueError("sample elapsed time must be positive")
    user, system, rss = Path(time_file).read_text().split()
    return {
        "operations": 100,
        "errors": 0,
        "elapsed_ms": elapsed_ns / 1_000_000,
        "operations_per_second": 100_000_000_000 / elapsed_ns,
        "process_cpu_ms": (float(user) + float(system)) * 1_000,
        "peak_rss_mib": int(rss) / 1024,
    }


def table(samples, trials):
    columns = {
        "elapsed_ms": "Graph + checkpoint elapsed (ms) ↓",
        "operations_per_second": "Invocations per second ↑",
        "process_cpu_ms": "Whole-process CPU (ms) ↓",
        "peak_rss_mib": "Peak process RSS (MiB) ↓",
    }
    lines = [
        "| Metric | Python LangGraph | Quantum Agent |",
        "| --- | ---: | ---: |",
    ]
    for field, label in columns.items():
        cells = []
        for engine in ("python", "rust"):
            values = [row[field] for row in samples if row["engine"] == engine]
            cells.append(f"{median(values):.2f} ({min(values):.2f}–{max(values):.2f})")
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines.extend([f"| Trials | {trials} | {trials} |", "| Errors | 0 | 0 |"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Compare one public checkpointed graph.")
    parser.add_argument("--rust-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if not args.rust_bin.is_file():
        parser.error("--rust-bin must be the built checkpoint_benchmark executable")
    with args.rust_bin.open("rb") as binary:
        binary_sha256 = file_digest(binary, "sha256").hexdigest()
    metadata = {
        "quantum_agent_commit": command_output("git", "rev-parse", "HEAD"),
        "tracked_source_modified": bool(command_output("git", "status", "--porcelain", "--untracked-files=no")),
        "rustc": command_output("rustc", "--version"),
        "rust_binary_sha256": binary_sha256,
        "python": platform.python_version(),
        "langgraph": version("langgraph"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "cpu_model": cpu_model(),
        "trials_per_engine": args.trials,
    }
    commands = {
        "python": [sys.executable, HERE / "langgraph_counter.py"],
        "rust": [args.rust_bin.resolve(), "--memory"],
    }
    samples = []
    with TemporaryDirectory() as tmp:
        time_file = Path(tmp) / "time"
        for trial in range(1, args.trials + 1):
            order = ("python", "rust") if trial % 2 else ("rust", "python")
            for engine in order:
                samples.append({"trial": trial, "engine": engine, **sample(commands[engine], time_file)})
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summary = table(samples, args.trials)
    (args.out / "results.md").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
