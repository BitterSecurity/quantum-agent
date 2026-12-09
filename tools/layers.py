#!/usr/bin/env python3
"""Check the crate layering in tools/layers.toml against `cargo metadata`."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parent.parent
layers = tomllib.loads((root / "tools/layers.toml").read_text())["layers"]
meta = json.loads(
    subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--all-features", "--locked"],
        cwd=root,
    )
)
members = {p["id"]: p for p in meta["packages"] if p["id"] in set(meta["workspace_members"])}
by_name = {p["name"]: p for p in members.values()}
errors = []

crates = {p["name"]: p for p in members.values() if Path(p["manifest_path"]).parent.parent == root / "crates"}
for name, package in sorted(crates.items()):
    folder = Path(package["manifest_path"]).parent.name
    if folder != name:
        errors.append(f"crates/{folder}: the folder name must equal the package name {name}")
    if name not in layers:
        errors.append(f"{name}: not listed in tools/layers.toml")
for name in sorted(set(layers) - set(crates)):
    errors.append(f"{name}: listed in tools/layers.toml but there is no such package under crates/")

for name, package in sorted(crates.items()):
    if name not in layers:
        continue
    if package["publish"] == []:
        errors.append(f"{name}: packages under crates/ are published; set publish = true")
    for dep in package["dependencies"]:
        target = by_name.get(dep["name"])
        if target is None or dep["kind"] == "dev":
            continue
        if target["publish"] == []:
            errors.append(f"{name} depends on {dep['name']}, which is not published")
        elif dep["name"] not in layers:
            errors.append(f"{name} depends on {dep['name']}, which is not in tools/layers.toml")
        elif layers[dep["name"]] >= layers[name]:
            errors.append(
                f"{name} (layer {layers[name]}) depends on {dep['name']} (layer {layers[dep['name']]}); "
                "dependencies must point to a strictly lower layer"
            )

for finding in errors:
    print(finding, file=sys.stderr)
if errors:
    raise SystemExit(1)
print(f"layers: {len(crates)} packages OK")
