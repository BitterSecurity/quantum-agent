#!/usr/bin/env python3
"""Per-package ceilings for rustfmt changed lines and clippy warnings (tools/budgets.txt).

usage: budgets.py fmt|clippy [--measure]
`--measure` prints the current counts in budgets.txt format instead of checking them.
A package missing from budgets.txt has a ceiling of 0 for both.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def metadata() -> list[dict]:
    meta = json.loads(
        subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"], cwd=root)
    )
    return [p for p in meta["packages"] if p["id"] in set(meta["workspace_members"])]


def owners(packages: list[dict]) -> list[tuple[str, str]]:
    """(directory prefix, package) pairs, longest directory first: each manifest directory and
    each target source directory."""
    pairs = {
        (str(d) + "/", package["name"])
        for package in packages
        for d in [Path(package["manifest_path"]).parent] + [Path(t["src_path"]).parent for t in package["targets"]]
    }
    return sorted(pairs, key=lambda pair: -len(pair[0]))


def owner(path: str, pairs: list[tuple[str, str]]) -> str:
    file = str((root / path).resolve())
    return next((name for prefix, name in pairs if file.startswith(prefix)), "(none)")


def count_fmt(packages: list[dict]) -> Counter:
    pairs = owners(packages)
    out = subprocess.run(["cargo", "fmt", "--all", "--check", "--", "--color", "never"], cwd=root, capture_output=True, text=True)
    text = out.stdout + out.stderr
    if re.search(r"^error", text, re.M):
        sys.exit(text)
    counts: Counter = Counter()
    current = "(none)"
    for line in text.splitlines():
        header = re.match(r"Diff in (.+?):\d+:?$", line)
        if header:
            current = owner(header.group(1), pairs)
        elif line[:1] in "+-" and not line.startswith(("+++", "---")):
            counts[current] += 1
    return counts


def count_clippy(packages: list[dict]) -> Counter:
    by_id = {p["id"]: p["name"] for p in packages}
    run = subprocess.run(
        ["cargo", "clippy", "--workspace", "--all-targets", "--all-features", "--locked", "--message-format=json"],
        cwd=root, capture_output=True, text=True,
    )
    seen = set()
    for line in run.stdout.splitlines():
        if not line.startswith("{"):
            continue
        message = json.loads(line)
        if message.get("reason") != "compiler-message":
            continue
        body = message["message"]
        if body["level"] != "warning" or body["code"] is None:
            continue
        primary = next((s for s in body["spans"] if s["is_primary"]), None)
        where = (primary["file_name"], primary["line_start"], primary["column_start"]) if primary else ()
        seen.add((by_id.get(message["package_id"], message["package_id"]), body["code"]["code"], where))
    if run.returncode != 0 and not seen:
        sys.exit(run.stderr)
    return Counter(name for name, _, _ in seen)


def read_budgets() -> dict[str, dict[str, int]]:
    budgets = {}
    for line in (root / "tools/budgets.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, clippy, fmt = line.split()
            budgets[name] = {"clippy": int(clippy), "fmt": int(fmt)}
    return budgets


def main() -> None:
    kind = sys.argv[1]
    packages = metadata()
    counts = count_fmt(packages) if kind == "fmt" else count_clippy(packages)
    if "--measure" in sys.argv:
        for name, n in sorted(counts.items()):
            print(f"{name} {n}")
        return
    budgets = read_budgets()
    bad = False
    for name, n in sorted(counts.items()):
        limit = budgets.get(name, {}).get(kind, 0)
        if n > limit:
            print(f"{name}: {kind} {n} is above its budget {limit} in tools/budgets.txt", file=sys.stderr)
            bad = True
    print(f"{kind}: {sum(counts.values())} total; " + ", ".join(f"{n} {c}" for n, c in sorted(counts.items())) if counts else f"{kind}: 0")
    if bad:
        sys.exit(1)


main()
