#!/usr/bin/env python3
"""Render the recorded benchmark tables from data/*.csv.

Writes benchmarks/archived-comparison/README.md, benchmarks/README.md, and the block between the
benchmark markers in the repository README. `--check` fails when any of them differs from the data.
"""
import argparse
import csv
from math import ceil, isfinite
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
TARGETS = ("python", "rust")
PYTHON = "Python LangGraph"
QUANTUM = "Earlier Rust runtime¹"
# server-load/COST.md: AWS Fargate Linux/x86 US East, one API + queue pair (4 vCPU, 8 GiB), USD per second
PAIR_SECOND = 4 * 0.000011244 + 8 * 0.000001235
README_START, README_END = "<!-- benchmarks:start -->", "<!-- benchmarks:end -->"

# (label, column, lower is better)
SERVER_METRICS = [
    ("CPU per completed run, API + queue (ms)", "cpu_ms_per_run", True),
    ("API CPU per run (ms)", "api_cpu_ms_per_run", True),
    ("Queue CPU per run (ms)", "queue_cpu_ms_per_run", True),
    ("Idle CPU, API + queue (cores)", "idle_cpu_cores", True),
    ("Mean anonymous memory (MiB)", "mem_anon_mib", True),
    ("Peak anonymous memory (MiB)", "mem_anon_peak_mib", True),
    ("Idle anonymous memory (MiB)", "idle_anon_mib", True),
    ("Framework overhead p50 (ms)", "overhead_p50_ms", True),
    ("Framework overhead p99 (ms)", "overhead_p99_ms", True),
    ("Framework overhead p99.9 (ms)", "overhead_p999_ms", True),
    ("Added time to first answer token p50 (ms)", "ttft_added_p50_ms", True),
    ("Added time to first answer token p99 (ms)", "ttft_added_p99_ms", True),
    ("Inter-token gap p50 (ms)", "itl_p50_ms", True),
    ("Inter-token gap p99 (ms)", "itl_p99_ms", True),
    ("End-to-end p50 (ms)", "run_p50_ms", True),
    ("End-to-end p99 (ms)", "run_p99_ms", True),
    ("Completed runs/s", "achieved_rate", False),
    ("Postgres transactions per run", "pg_xact_per_run", True),
    ("Postgres row writes per run", "pg_tup_writes_per_run", True),
    ("Postgres CPU per run (ms)", "pg_cpu_ms_per_run", True),
    ("Redis commands per run", "redis_cmds_per_run", True),
]
EMBEDDED_METRICS = [
    ("CPU per completed run (ms)", "cpu_ms_per_run", True),
    ("Mean anonymous memory (MiB)", "mem_anon_mib", True),
    ("Mean resident memory (RSS, MiB)", "rss_mib", True),
    ("Framework overhead p50 (ms)", "overhead_p50_ms", True),
    ("Framework overhead p99 (ms)", "overhead_p99_ms", True),
    ("End-to-end p50 (ms)", "run_p50_ms", True),
    ("End-to-end p99 (ms)", "run_p99_ms", True),
    ("Completed runs/s", "achieved_rate", False),
]
STORAGE_METRICS = [
    ("Postgres transactions per run", "pg_xact_per_run", True),
    ("Postgres row writes per run, all tables", "pg_tup_writes_per_run", True),
    ("Postgres row writes per run, server tables", "table_writes_per_run", True),
    ("Postgres WAL per run (kB)", "pg_wal_kb_per_run", True),
    ("Postgres CPU per run (ms)", "pg_cpu_ms_per_run", True),
    ("Redis commands per run", "redis_cmds_per_run", True),
    ("Redis CPU per run (ms)", "redis_cpu_ms_per_run", True),
    ("Run record row size (bytes)", "run_row_bytes", True),
    ("Thread record row size (bytes)", "thread_row_bytes", True),
    ("End-to-end p50 (s)", "run_p50_s", True),
    ("End-to-end p99 (s)", "run_p99_s", True),
]
# The repository README shows these W1 rows, then every other W1 row that does not favour the earlier runtime.
README_SERVER = ["cpu_ms_per_run", "mem_anon_mib", "overhead_p50_ms", "overhead_p99_ms"]
README_STORAGE = ["pg_cpu_ms_per_run"]


def lineage(to_benchmarks):
    """The footnotes every table carries. `to_benchmarks` is the relative path to benchmarks/."""
    return (
        "¹ An earlier Rust runtime from which Quantum Agent was derived, not this repository's code. Its source is not public. "
        "The server and embedded rows were measured on November 30, 2026. "
        "The rows marked ² were measured on December 4, 2026, with a later build that had fixes to its Postgres writes, "
        "so its Postgres numbers differ from the November 30 ones. "
        "Both runs used a 16 vCPU Intel Xeon Gold 6338 KVM guest "
        f"([environment]({to_benchmarks}server-load/ENVIRONMENT.md)). "
        f"[`benchmarks/server-load`]({to_benchmarks}server-load/) runs the W1 server method against this repository. "
        "No result of it on that hardware has been recorded yet. "
        "W2 needs a deep-agent library that this repository does not include, and the embedded rows have no public reproduction."
    )


def format_value(value):
    return f"{value:#.3g}".rstrip(".") if value < 1000 else f"{value:,.0f}"


def spread(values):
    return f"{format_value(median(values))} [{format_value(min(values))}–{format_value(max(values))}]"


def read_cohorts(name, expected, repeats, keys):
    with (ROOT / "data" / name).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    cohorts = {}
    for row in rows:
        cohorts.setdefault(tuple(row[k] for k in keys), []).append(row)
    if set(cohorts) != {(*e, t) for e in expected for t in TARGETS}:
        raise ValueError(f"{name}: unexpected cohort")
    for key, cohort in cohorts.items():
        if sorted(int(row["repeat"]) for row in cohort) != list(range(1, repeats + 1)):
            raise ValueError(f"{name}: expected exactly {repeats} repeats for {key}")
        for row in cohort:
            if int(row["errors"]) or int(row.get("mismatches") or 0) or int(row.get("dropped") or 0):
                raise ValueError(f"{name}: failed or mismatched work for {key}")
    return cohorts


def read_timed(name, expected):
    cohorts = read_cohorts(name, expected, 3, ("cohort", "workload", "target"))
    for key, cohort in cohorts.items():
        for row in cohort:
            if int(row["completed"]) <= 0 or int(row["checks"]) <= 0:
                raise ValueError(f"{name}: empty work window for {key}")
            if abs(int(row["completed"]) / float(row["achieved_rate"]) - int(row["window_s"])) > 0.01:
                raise ValueError(f"{name}: inconsistent completion rate for {key}")
    return cohorts


def pick(cohorts, *key):
    return [cohorts[(*key, target)] for target in TARGETS]


def numbers(cohort, key):
    samples = [float(row[key]) for row in cohort]
    if any(not isfinite(value) or value <= 0 for value in samples):
        raise ValueError(f"Nonpositive or nonfinite value for {key}: {samples}")
    return samples


def comparison(cohorts, metric, lower):
    py, qa = [numbers(cohort, metric) for cohort in cohorts]
    num, den = (py, qa) if lower else (qa, py)
    return f"{spread(py)} | {spread(qa)} | {median(num) / median(den):.3f} [{min(num) / max(den):.3f}–{max(num) / min(den):.3f}]"


def verdict(cohorts, metric, lower):
    """Quantum Agent against Python: 'better', 'worse', or 'none' when the repeat ranges overlap."""
    py, qa = [numbers(cohort, metric) for cohort in cohorts]
    ratio = median(qa) / median(py)
    if min(py) <= max(qa) and min(qa) <= max(py):
        return "none", "no measurable difference (ranges overlap)"
    word, factor = ("higher", ratio) if ratio >= 1 else ("lower", 1 / ratio)
    side = "better" if (ratio < 1) == lower else "worse"
    return side, f"{factor:.2f}× {word}, {side}"


def table_row(*cells):
    return "| " + " | ".join(cells) + " |"


def compared(key, lower, cohorts):
    py, qa = [median(numbers(cohort, key)) for cohort in cohorts]
    return format_value(py), format_value(qa), verdict(cohorts, key, lower)[1]


def summary_row(first, label, key, lower, cohorts):
    return table_row(first, label, *compared(key, lower, cohorts))


def quality(label, py, rs):
    def counts(key):
        return " / ".join(str(sum(int(row[key] or 0) for row in cohort)) for cohort in (py, rs))

    drops = counts("dropped") if py[0]["dropped"] else "—"
    return f"| {label} | {counts('completed')} | {counts('checks')} | {counts('errors')} | {counts('mismatches')} | {drops} |"


def cost_row(workload, metric, py, qa, places):
    return f"| {workload} | {metric} | ${py:,.{places}f} | ${qa:,.{places}f} | {100 * (1 - qa / py):.1f}% |"


def capacity(server, w):
    return [median(numbers(rows, "achieved_rate")) for rows in pick(server, "cpu-target", w)]


def sections(server, embedded, storage):
    """Every compared row, as (section, condition, label, column, lower, cohorts)."""
    for w in ("w1", "w2"):
        for label, key, lower in SERVER_METRICS:
            yield "Server at 1 run/s", w.upper(), label, key, lower, pick(server, "matched", w)
        yield "Server at the HPA CPU target", w.upper(), "Completed runs/s", "achieved_rate", False, pick(server, "cpu-target", w)
    for cond, cohort in (("No persistence", "in-memory"), ("SQLite", "sqlite")):
        for label, key, lower in EMBEDDED_METRICS:
            yield "Embedded W1, 16 agents", cond, label, key, lower, pick(embedded, cohort, "w1")
    for w in ("w1", "w2"):
        for label, key, lower in STORAGE_METRICS:
            yield "Postgres and Redis per run²", w.upper(), label, key, lower, pick(storage, w)


def render_readme_block(server, storage):
    lines = [
        README_START,
        "<!-- Generated by benchmarks/archived-comparison/render.py. -->",
        "",
        f"| W1 | {PYTHON} | {QUANTUM} | {QUANTUM} vs Python |",
        "| --- | ---: | ---: | --- |",
    ]
    def chosen(metrics, headline, cohorts):
        for label, key, lower in metrics:
            if key in headline or verdict(cohorts, key, lower)[0] != "better":
                yield label, key, lower

    matched = pick(server, "matched", "w1")
    lines += [table_row(label, *compared(key, lower, matched)) for label, key, lower in chosen(SERVER_METRICS, README_SERVER, matched)]
    py, qa = capacity(server, "w1")
    lines.append(table_row("Completed runs/s at the HPA CPU target", f"{py:.2f}", f"{qa:.2f}", f"{qa / py:.2f}× higher, better"))
    rows = pick(storage, "w1")
    lines += [table_row(f"{label}²", *compared(key, lower, rows)) for label, key, lower in chosen(STORAGE_METRICS, README_STORAGE, rows)]
    py_cost, qa_cost = PAIR_SECOND * 1000 / py, PAIR_SECOND * 1000 / qa
    lines.append(table_row("Modeled AWS Fargate compute per 1,000 completed runs", f"${py_cost:.4f}", f"${qa_cost:.4f}", f"{100 * (1 - qa_cost / py_cost):.1f}% less"))
    lines += [
        "",
        lineage("benchmarks/"),
        "",
        "[All recorded results, including W2 and every result that does not favour the earlier runtime](benchmarks/README.md) · "
        "[Reproduce the W1 server benchmark on this repository](benchmarks/server-load/) · "
        "[Cost model](benchmarks/server-load/COST.md)",
        README_END,
    ]
    return "\n".join(lines)


def render_overview(server, embedded, storage):
    lines = [
        "# Quantum Agent benchmarks",
        "",
        "<!-- Generated by archived-comparison/render.py. -->",
        "",
        lineage(""),
        "",
        "## Server results at the same load",
        "",
        "One offered run/s per API and queue pair, in the Helm chart's split topology. W1 makes three mock model calls and W2 makes nine. "
        "Each number is the median of three repetitions. A difference counts only when the repetition ranges do not overlap.",
        "",
        f"| Workload | Metric | {PYTHON} | {QUANTUM} | {QUANTUM} vs Python |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for w in ("w1", "w2"):
        for label, key, lower in SERVER_METRICS:
            lines.append(summary_row(w.upper(), label, key, lower, pick(server, "matched", w)))
    lines += [
        "",
        "## Server throughput at the same CPU target",
        "",
        "The busier API or queue component targets 80% of a 1 vCPU request. Each implementation has its own offered rate and worker job limit.",
        "",
        f"| Workload | Metric | {PYTHON} | {QUANTUM} | {QUANTUM} vs Python |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for w in ("w1", "w2"):
        cohorts = pick(server, "cpu-target", w)
        py, qa = capacity(server, w)
        lines.append(f"| {w.upper()} | Completed runs/s | {py:.2f} | {qa:.2f} | {qa / py:.2f}× higher, better |")
        offered = [median(numbers(rows, "target_rate")) for rows in cohorts]
        limits = [median(numbers(rows, "worker_jobs")) for rows in cohorts]
        lines.append(f"| {w.upper()} | Offered runs/s | {offered[0]:.2f} | {offered[1]:.2f} | — |")
        lines.append(f"| {w.upper()} | Worker job limit | {limits[0]:.0f} | {limits[1]:.0f} | — |")
    lines += [
        "",
        "## Postgres and Redis work per run²",
        "",
        "² Measured on December 4, 2026 with a later build of the same earlier runtime, after fixes to its Postgres writes. "
        "60 runs at 1 run/s per server, two repetitions in alternating order. Counters cover the whole window, so they include background work. "
        "See the [method](archived-comparison/METHOD.md#postgres-and-redis-per-run).",
        "",
        f"| Workload | Metric | {PYTHON} | {QUANTUM} | {QUANTUM} vs Python |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for w in ("w1", "w2"):
        for label, key, lower in STORAGE_METRICS:
            lines.append(summary_row(w.upper(), label, key, lower, pick(storage, w)))
    lines += [
        "",
        "## Estimated cloud compute cost",
        "",
        "AWS Fargate Linux/x86 in US East (N. Virginia), with the benchmark container limits as Fargate requests: 4 vCPU and 8 GiB for each API + queue pair. "
        "Cost uses measured completions at the CPU target above. See the [cost model](server-load/COST.md).",
        "",
        f"| Workload | Scenario | {PYTHON} | {QUANTUM} | Modeled savings |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    rates = {w: capacity(server, w) for w in ("w1", "w2")}
    for w, (py, qa) in rates.items():
        lines.append(cost_row(w.upper(), "Compute per 1,000 completed runs", PAIR_SECOND * 1000 / py, PAIR_SECOND * 1000 / qa, 4))
    monthly_pair = PAIR_SECOND * 3600 * 730
    lines.append(cost_row("W1 or W2", "One always-on pair per month", monthly_pair, monthly_pair, 2))
    for w, (py, qa) in rates.items():
        lines.append(cost_row(w.upper(), "5 completed runs/s, always on", monthly_pair * ceil(5 / py), monthly_pair * ceil(5 / qa), 2))
    lines += [
        "",
        "Postgres, Redis, model tokens, networking, and fees are excluded.",
        "",
        "## Embedded W1 at 16 concurrent agents",
        "",
        f"| Storage | Metric | {PYTHON} | {QUANTUM} | {QUANTUM} vs Python |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for cond, cohort in (("None", "in-memory"), ("SQLite", "sqlite")):
        for label, key, lower in EMBEDDED_METRICS:
            lines.append(summary_row(cond, label, key, lower, pick(embedded, cohort, "w1")))
    lines += [
        "",
        "## Results that do not favour the earlier runtime",
        "",
        "Every row above where the earlier runtime is worse or where the repetition ranges overlap.",
        "",
        f"| Section | Condition | Metric | {PYTHON} | {QUANTUM} | {QUANTUM} vs Python |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for section, cond, label, key, lower, cohorts in sections(server, embedded, storage):
        side, text = verdict(cohorts, key, lower)
        if side != "better":
            py, qa = [median(numbers(c, key)) for c in cohorts]
            lines.append(f"| {section} | {cond} | {label} | {format_value(py)} | {format_value(qa)} | {text} |")
    lines += [
        "",
        "## Data and reproduction",
        "",
        "| What | Where |",
        "| --- | --- |",
        "| Ranges, ratios, run counts, errors, and work checks | [Detailed comparison](archived-comparison/) |",
        "| Per-repeat samples | [Server CSV](archived-comparison/data/server.csv) · [Postgres and Redis CSV](archived-comparison/data/storage.csv) · [Embedded CSV](archived-comparison/data/embedded.csv) |",
        "| How the recorded numbers were measured | [Method and provenance](archived-comparison/METHOD.md) |",
        "| Rebuild or verify these tables | `python3 benchmarks/archived-comparison/render.py [--check]` |",
        "| Measure this repository's server against Python LangGraph | [Server load benchmark](server-load/) |",
        "| Measure this repository's graph runtime against Python LangGraph | [Paired in-memory counter](paired/) |",
        "| Compare this repository's memory and SQLite checkpoint backends | [Checkpoint measurements](checkpoint/) |",
        "",
    ]
    return "\n".join(lines)


def render_archive(server, embedded, storage):
    header = [
        f"| Workload | Metric | {PYTHON} | {QUANTUM} | Relative difference |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    matched = [(w.upper(), pick(server, "matched", w)) for w in ("w1", "w2")]
    target = [(w.upper(), pick(server, "cpu-target", w)) for w in ("w1", "w2")]
    library = [("No persistence", pick(embedded, "in-memory", "w1")), ("SQLite", pick(embedded, "sqlite", "w1"))]
    lines = [
        "# Archived Python LangGraph comparison",
        "",
        "<!-- Generated by render.py. -->",
        "",
        lineage("../"),
        "",
        "Each value is the median [min–max] of the repetitions. A relative difference above 1 favours the earlier runtime. "
        "A ratio range spanning 1 does not establish a direction. Ranges are observed bounds, not confidence intervals.",
        "",
        "## Server at the same offered rate",
        "",
        "One configured arrival per second per API and queue pair. W1 calls the mock model three times. W2 calls it nine times. Three repetitions.",
        "",
        *header,
    ]
    for label, cohorts in matched:
        lines.extend(f"| {label} | {title} | {comparison(cohorts, key, lower)} |" for title, key, lower in SERVER_METRICS)
    lines += [
        "",
        "## Server throughput at CPU targets",
        "",
        "The target is based on the 80% CPU request policy for the busier component. "
        "Configured rates differ between targets. Measured completions per second are shown separately.",
        "",
        f"| Workload | Configured {PYTHON} runs/s | Configured {QUANTUM} runs/s | Measured {PYTHON} runs/s | Measured {QUANTUM} runs/s | Relative difference |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, (py, rs) in target:
        configured = [numbers(rows, "target_rate") for rows in (py, rs)]
        if any(min(values) != max(values) for values in configured):
            raise ValueError(f"{label}: inconsistent configured rates across repeats")
        lines.append(f"| {label} | {configured[0][0]:.3f} | {configured[1][0]:.3f} | {comparison((py, rs), 'achieved_rate', False)} |")
    lines += ["", "## Postgres and Redis per run²", "", "Two repetitions. See the [method](METHOD.md#postgres-and-redis-per-run).", "", *header]
    for w in ("w1", "w2"):
        lines.extend(f"| {w.upper()} | {title} | {comparison(pick(storage, w), key, lower)} |" for title, key, lower in STORAGE_METRICS)
    lines += ["", "## Embedded W1 at 16 concurrent agents", "", "Three repetitions.", "", *header]
    for label, cohorts in library:
        lines.extend(f"| {label} | {title} | {comparison(cohorts, key, lower)} |" for title, key, lower in EMBEDDED_METRICS)
    lines += [
        "",
        "## Work completed and checked",
        "",
        f"Totals across repetitions. Each cell is {PYTHON} / {QUANTUM}. The output-check population "
        "may include requests outside the throughput window.",
        "",
        "| Workload | Completions in window | Output checks | Errors | Mismatches | Drops recorded |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for section, pairs in (("Matched server", matched), ("CPU-target server", target), ("Embedded W1", library)):
        lines.extend(quality(f"{section}, {label}", *cohorts) for label, cohorts in pairs)
    for w in ("w1", "w2"):
        py, qa = pick(storage, w)
        runs = " / ".join(str(sum(int(r["runs"]) for r in c)) for c in (py, qa))
        errors = " / ".join(str(sum(int(r["errors"]) for r in c)) for c in (py, qa))
        lines.append(f"| Postgres and Redis², {w.upper()} | {runs} | {runs} | {errors} | — | — |")
    lines += [
        "",
        "## Rebuild the tables",
        "",
        "| Operation | Command or source |",
        "| --- | --- |",
        "| Verify from repository root | `python3 benchmarks/archived-comparison/render.py --check` |",
        "| Regenerate from repository root | `python3 benchmarks/archived-comparison/render.py` |",
        "| Per-repeat inputs | [Server](data/server.csv), [Postgres and Redis](data/storage.csv), [embedded](data/embedded.csv) |",
        "| Hardware, versions, conditions, and limits | [Method and provenance](METHOD.md) |",
        "",
    ]
    return "\n".join(lines)


def render():
    server = read_timed("server.csv", [(c, w) for c in ("matched", "cpu-target") for w in ("w1", "w2")])
    embedded = read_timed("embedded.csv", [(c, "w1") for c in ("in-memory", "sqlite")])
    storage = read_cohorts("storage.csv", [("w1",), ("w2",)], 2, ("workload", "target"))
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    start, end = readme.index(README_START), readme.index(README_END) + len(README_END)
    return {
        ROOT / "README.md": render_archive(server, embedded, storage),
        ROOT.parent / "README.md": render_overview(server, embedded, storage),
        REPO / "README.md": readme[:start] + render_readme_block(server, storage) + readme[end:],
    }


def main():
    parser = argparse.ArgumentParser(description="Render the recorded benchmark tables from the included data.")
    parser.add_argument("--check", action="store_true", help="Check that the committed files match the data.")
    args = parser.parse_args()
    for path, content in render().items():
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"{path} is stale. Run render.py to regenerate it.")
        else:
            path.write_text(content, encoding="utf-8")
    if args.check:
        print("Benchmark tables match all 44 recorded repeats.")


if __name__ == "__main__":
    main()
