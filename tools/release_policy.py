#!/usr/bin/env python3
"""Require version changes to come from an explicitly named release branch."""

import argparse
import re
import subprocess
import tomllib
from pathlib import Path


VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def workspace_version(manifest: str) -> str:
    return tomllib.loads(manifest)["workspace"]["package"]["version"]


def internal_dependency_errors(manifest: str) -> list[str]:
    """Every path dependency in [workspace.dependencies] must pin the workspace version."""
    data = tomllib.loads(manifest)
    version = data["workspace"]["package"]["version"]
    errors = []
    for name, spec in data["workspace"].get("dependencies", {}).items():
        if isinstance(spec, dict) and "path" in spec and spec.get("version") != f"={version}":
            errors.append(f"{name} must require version ={version}, found {spec.get('version')!r}")
    return errors


def version_parts(version: str) -> tuple[int, int, int]:
    match = VERSION.fullmatch(version)
    if match is None:
        raise ValueError(f"expected a stable X.Y.Z version, got {version!r}")
    return tuple(map(int, match.groups()))


def validate(base_version: str, version: str, branch: str) -> None:
    if version == base_version:
        if branch.startswith("release/"):
            raise ValueError(f"{branch} must change the workspace version from {base_version}")
        return

    expected_branch = f"release/v{version}"
    if branch != expected_branch:
        raise ValueError(
            f"version changed from {base_version} to {version}; use {expected_branch}"
        )
    if version_parts(version) <= version_parts(base_version):
        raise ValueError(f"release version {version} must exceed {base_version}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--base-ref", default="FETCH_HEAD")
    args = parser.parse_args()
    base_manifest = subprocess.run(
        ["git", "show", f"{args.base_ref}:Cargo.toml"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    base_version = workspace_version(base_manifest)
    manifest = Path("Cargo.toml").read_text()
    version = workspace_version(manifest)
    validate(base_version, version, args.branch)
    errors = internal_dependency_errors(manifest)
    if errors:
        raise ValueError("; ".join(errors))
    action = "keeps" if version == base_version else "selects"
    print(f"release policy: {args.branch} {action} {version}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"release policy: {error}") from error
