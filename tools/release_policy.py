"""Check that a pull request changes the crate version only for a chosen release."""

import argparse
import subprocess
import tomllib
from pathlib import Path


def check(base_version: str, current_version: str, branch: str) -> None:
    if branch.startswith("release/"):
        expected = f"release/v{current_version}"
        if branch != expected:
            raise ValueError(f"release branch must be named {expected}")
        if current_version == base_version:
            raise ValueError("release branch must change the workspace version")
    elif current_version != base_version:
        raise ValueError("workspace version changes require a release/v<version> branch")


def version(manifest: bytes) -> str:
    return tomllib.loads(manifest.decode())["workspace"]["package"]["version"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ref", required=True)
    parser.add_argument("--branch", required=True)
    args = parser.parse_args()
    base = subprocess.check_output(["git", "show", f"{args.base_ref}:Cargo.toml"])
    current = Path("Cargo.toml").read_bytes()
    try:
        check(version(base), version(current), args.branch)
    except ValueError as error:
        parser.exit(1, f"release policy: {error}\n")


if __name__ == "__main__":
    main()
