#!/usr/bin/env python3
"""Check the files selected for the public source snapshot."""

from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).split(b"\0")
checks = {
    "Korean text": re.compile(r"[\uac00-\ud7a3]"),
    "private development URL": re.compile("Purple" + "CHOIms", re.I),
    "personal model gateway": re.compile("mlapi" + r"\.run", re.I),
    "local user path": re.compile("/home/" + "catow/" + "|/mnt/c/" + "Users/", re.I),
    "private key header": re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"),
    "GitHub access token": re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"),
    "AWS access key ID": re.compile("AK" + r"IA[0-9A-Z]{16}"),
    "OpenAI access token": re.compile("sk" + r"-(?:proj-)?[A-Za-z0-9_-]{30,}"),
    "Slack access token": re.compile("xox" + r"[aboprs]-[A-Za-z0-9-]{20,}"),
    "credential in remote URL": re.compile(r"https?://[^/\s:@]+:[^/\s@]+@", re.I),
}

findings = []
for raw in paths:
    if not raw:
        continue
    path = root / raw.decode("utf-8")
    if path.name in {".env", "id_rsa", "id_ed25519", "credentials"} or path.suffix in {".pem", ".key", ".p12"}:
        findings.append(f"{path.relative_to(root)}: sensitive filename")
    if not path.is_file() or path.is_symlink():
        continue
    content = path.read_bytes().decode("utf-8", errors="ignore")
    for label, pattern in checks.items():
        if pattern.search(content):
            findings.append(f"{path.relative_to(root)}: {label}")

for finding in findings:
    print(finding, file=sys.stderr)
if findings:
    raise SystemExit(1)
print(f"Public source scan passed for {len(paths) - 1} tracked paths.")
