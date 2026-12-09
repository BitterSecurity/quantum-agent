"""Golden outputs of the real deepagents 0.7.41 file tools, for the Rust conformance test.

    python golden.py [--out ../tests/golden.json]

Builds the FilesystemMiddleware tools over FilesystemBackend(virtual_mode=True) and the
TodoListMiddleware tool, invokes each case through the tool (pydantic argument validation
included), and writes the inputs and the observed results. Cases run against the pinned fixture
or against a temporary tree whose spec is part of the output, so the Rust test rebuilds the same
tree. Absolute paths in results are replaced by <FIXTURE> and <BASE>. Engine "python" disables
ripgrep (the backend's fallback search); "rg" needs `rg` on PATH and runs it with `--sort path`.
Unsorted, ripgrep emits files in thread order, so a search that the total max_count cap stops
across several files keeps different matches from run to run (upstream included); sorted, the
result is one of upstream's and the same every run, and the Rust backend sorts the same way.
"""

from __future__ import annotations

import argparse
import base64
import json
import stat
import tempfile
from pathlib import Path

import deepagents
import deepagents.backends.filesystem as fsb
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import TodoListMiddleware
from langchain.tools import ToolRuntime
from langgraph.types import Command

HERE = Path(__file__).resolve().parent
APP = HERE.parent
FIXTURE = (APP / "tasks" / json.loads((APP / "tasks" / "tasks.json").read_text())["fixture"]["dir"]).resolve()

TREE: list[dict] = [
    {"path": "outside/secret.txt", "text": "secret\n"},
    {"path": "outside/dir/inner.txt", "text": "inner secret\n"},
    {"path": "root/empty.txt", "text": ""},
    {"path": "root/blank.txt", "text": "  \n\t\n"},
    {"path": "root/no_newline.txt", "text": "first\nsecond"},
    {"path": "root/trailing_blanks.txt", "text": "a\n\n\n"},
    {"path": "root/crlf.txt", "text": "one\r\ntwo\rthree\n"},
    {"path": "root/breaks.txt", "text": "a\fb\vc\x1cd\u2028e\x85f\n"},
    {"path": "root/unicode.txt", "text": "café ünïcode → 日本語\nsecond line\n"},
    {"path": "root/long_line.txt", "text": "x", "repeat": 90000},
    {"path": "root/long_rows.txt", "text": ("y" * 999) + "\n", "repeat": 100},
    {"path": "root/grep_long.txt", "text": ("a" * 1500) + "NEEDLE" + ("b" * 1500) + "\n"},
    {"path": "root/many.txt", "text": "".join(f"line {i} needle\n" for i in range(1, 251))},
    {"path": "root/it's.txt", "text": "quote\n"},
    {"path": "root/a..b.txt", "text": "dots\n"},
    {"path": "root/bad_utf8.txt", "b64": base64.b64encode(b"ok line\n\xff\xfe bad\n").decode()},
    {"path": "root/late_bad_utf8.txt", "b64": base64.b64encode(b"needle first\n" + b"x" * 10 + b"\xc3\x28 needle\n").decode()},
    {"path": "root/big_bad_utf8.txt", "b64": base64.b64encode(b"".join(b"needle line %04d\n" % i for i in range(1000)) + b"\xff needle\n").decode()},
    {"path": "root/binary.dat", "b64": base64.b64encode(b"needle\x00\x01\x02binary").decode()},
    {"path": "root/pixel.png", "b64": base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()},
    {"path": "root/empty.gif", "text": ""},
    {"path": "root/clip.MKV", "text": "not really a video"},
    {"path": "root/.hidden.txt", "text": "hidden needle\n"},
    {"path": "root/.dotdir/inside.py", "text": "print('needle')\n"},
    {"path": "root/src/app.py", "text": "def main():\n    return 'needle'\n"},
    {"path": "root/src/util.py", "text": "NEEDLE = 1\nneedle = 2\n"},
    {"path": "root/src/notes.md", "text": "# needle notes\n"},
    {"path": "root/src/deep/er/mod.py", "text": "needle()\n"},
    {"path": "root/src/deep/er/conf.yml", "text": "needle: true\n"},
    {"path": "root/top.py", "text": "needle = 'top'\n"},
    {"path": "root/empty_dir", "dir": True},
    {"path": "root/link_out.txt", "symlink": "../outside/secret.txt"},
    {"path": "root/link_out_dir", "symlink": "../outside/dir"},
    {"path": "root/link_in.txt", "symlink": "top.py"},
    {"path": "root/link_in_dir", "symlink": "src/deep"},
    {"path": "root/link_broken", "symlink": "does_not_exist"},
]


def build_tree(base: Path) -> None:
    for e in TREE:
        p = base / e["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        if e.get("dir"):
            p.mkdir(exist_ok=True)
        elif "symlink" in e:
            p.symlink_to(e["symlink"])
        elif "b64" in e:
            p.write_bytes(base64.b64decode(e["b64"]))
        else:
            p.write_bytes((e["text"] * e.get("repeat", 1)).encode())


def C(tool: str, root: str, engine: str = "rg", **args) -> dict:  # noqa: N802
    return {"tool": tool, "root": root, "engine": engine, "args": args}


F, T = "fixture", "tree"

CASES: list[dict] = [
    C("ls", F, path="/"),
    C("ls", F, path="/src"),
    C("ls", F, path="/src/dotenv/"),
    C("ls", F, path="src"),
    C("ls", F, path="/./src//dotenv"),
    C("ls", F, path="/nope"),
    C("ls", F, path="/README.md"),
    C("ls", F, path="/../etc"),
    C("ls", F, path="~/x"),
    C("ls", F, path="C:/Windows"),
    C("ls", T, path="/"),
    C("ls", T, path="/empty_dir"),
    C("ls", T, path="/link_in_dir"),
    C("ls", T, path="/link_out_dir"),
    C("ls", T, path="/a..b"),
    C("read_file", F, file_path="/src/dotenv/main.py"),
    C("read_file", F, file_path="/src/dotenv/main.py", offset=270, limit=10),
    C("read_file", F, file_path="/src/dotenv/main.py", offset=390),
    C("read_file", F, file_path="/src/dotenv/main.py", offset=100000),
    C("read_file", F, file_path="/src/dotenv/main.py", offset=-5, limit=3),
    C("read_file", F, file_path="/src/dotenv/main.py", limit=0),
    C("read_file", F, file_path="/src/dotenv/main.py", limit=-1),
    C("read_file", F, file_path="/src/dotenv/main.py", offset="3", limit=2.0),
    C("read_file", F, file_path="src/dotenv/version.py"),
    C("read_file", F, file_path="/missing.py"),
    C("read_file", F, file_path="/src"),
    C("read_file", F, file_path="/../etc/passwd"),
    C("read_file", F, file_path="/.editorconfig"),
    C("read_file", T, file_path="/empty.txt"),
    C("read_file", T, file_path="/empty.txt", limit=0),
    C("read_file", T, file_path="/blank.txt"),
    C("read_file", T, file_path="/no_newline.txt"),
    C("read_file", T, file_path="/trailing_blanks.txt"),
    C("read_file", T, file_path="/trailing_blanks.txt", offset=1),
    C("read_file", T, file_path="/crlf.txt"),
    C("read_file", T, file_path="/breaks.txt"),
    C("read_file", T, file_path="/breaks.txt", offset=3, limit=2),
    C("read_file", T, file_path="/unicode.txt"),
    C("read_file", T, file_path="/long_line.txt"),
    C("read_file", T, file_path="/long_rows.txt"),
    C("read_file", T, file_path="/many.txt", offset=240),
    C("read_file", T, file_path="/it's.txt"),
    C("read_file", T, file_path="/a..b.txt"),
    C("read_file", T, file_path="/bad_utf8.txt"),
    C("read_file", T, file_path="/link_in.txt"),
    C("read_file", T, file_path="/link_out.txt"),
    C("read_file", T, file_path="/link_out_dir/inner.txt"),
    C("read_file", T, file_path="/link_broken"),
    C("read_file", T, file_path="/pixel.png", offset=5),
    C("read_file", T, file_path="/empty.gif"),
    C("read_file", T, file_path="/clip.MKV"),
    C("glob", F, pattern="*.py"),
    C("glob", F, pattern="**/*.py"),
    C("glob", F, pattern="/*.py"),
    C("glob", F, pattern="src/**/*.py"),
    C("glob", F, pattern="*.{md,txt}"),
    C("glob", F, pattern="docs/*.md"),
    C("glob", F, pattern="*.py", path="/src"),
    C("glob", F, pattern="dotenv/*.py", path="/src"),
    C("glob", F, pattern="*", path="/docs"),
    C("glob", F, pattern="**", path="/docs"),
    C("glob", F, pattern="test_[mp]*.py"),
    C("glob", F, pattern="?ain.py"),
    C("glob", F, pattern=".editorconfig"),
    C("glob", F, pattern="*.editorconfig"),
    C("glob", F, pattern="*.nothing"),
    C("glob", F, pattern="*.py", path="/nope"),
    C("glob", F, pattern="*.py", path="/README.md"),
    C("glob", F, pattern="*.py", path="/../x"),
    C("glob", F, pattern="../*.py"),
    C("glob", F, pattern="{a,b}" * 12),
    C("glob", T, pattern="*.py"),
    C("glob", T, pattern="**/*.py"),
    C("glob", T, pattern="*"),
    C("glob", T, pattern=".*"),
    C("glob", T, pattern=".dotdir/*.py"),
    C("glob", T, pattern="*.txt", path="/link_in_dir"),
    C("glob", T, pattern="*.txt", path="/link_out_dir"),
    C("glob", T, pattern="*.txt", path="/a..b"),
    C("grep", F, pattern="def find_dotenv", output_mode="content"),
    C("grep", F, pattern="find_dotenv"),
    C("grep", F, pattern="find_dotenv", output_mode="count"),
    C("grep", F, pattern="def test_", path="/tests/test_main.py", output_mode="count"),
    C("grep", F, pattern="def test_", path="/tests/test_main.py", output_mode="content", max_count=3),
    C("grep", F, pattern="import", glob="*.py", path="/src/dotenv", output_mode="count"),
    C("grep", F, pattern="import", glob="dotenv/*.py", path="/src"),
    C("grep", F, pattern="dotenv", glob="*.{md,txt}"),
    C("grep", F, pattern="click", glob="/setup.py", output_mode="content"),
    C("grep", F, pattern="foo|bar"),
    C("grep", F, pattern="no such text anywhere"),
    C("grep", F, pattern="def main", path="/src/dotenv/cli.py", output_mode="content"),
    C("grep", F, pattern="x", path="/nope"),
    C("grep", F, pattern="x", path="/../etc"),
    C("grep", F, pattern="x", glob="../*.py"),
    C("grep", F, pattern="x", max_count=0),
    C("grep", T, pattern="needle", output_mode="content"),
    C("grep", T, pattern="needle", output_mode="count"),
    C("grep", T, pattern="needle", path="/many.txt", max_count=5, output_mode="content"),
    C("grep", T, pattern="needle", path="/many.txt", max_count=250, output_mode="count"),
    C("grep", T, pattern="needle", path="/many.txt", max_count=249, output_mode="count"),
    C("grep", T, pattern="NEEDLE", path="/grep_long.txt", output_mode="content"),
    C("grep", T, pattern="needle", path="/link_in_dir", output_mode="content"),
    C("grep", T, pattern="secret", path="/link_out_dir"),
    C("grep", T, pattern="needle", glob=".*", output_mode="content"),
    C("grep", T, pattern="dots", path="/a..b.txt"),
    C("grep", T, pattern="needle", engine="python", path="/big_bad_utf8.txt", output_mode="content"),
    C("grep", T, pattern="needle", engine="python", glob="**/*.py"),
    C("grep", T, pattern="needle", engine="python", path="/src", glob="*.py", output_mode="count"),
    C("grep", T, pattern="needle", engine="python", path="/many.txt", max_count=5, output_mode="content"),
    C("grep", T, pattern="NEEDLE", engine="python", path="/grep_long.txt", output_mode="content"),
    C("grep", T, pattern="needle", engine="python", path="/late_bad_utf8.txt", output_mode="content"),
    C("grep", T, pattern="foo|bar", engine="python"),
    C("grep", T, pattern="needle", engine="python", path="/big_bad_utf8.txt", output_mode="count"),
    C("grep", T, pattern="t", path="/crlf.txt", output_mode="content"),
    C("grep", T, pattern="t", engine="python", path="/crlf.txt", output_mode="content"),
    C("grep", F, pattern="def find_dotenv", engine="python", output_mode="content"),
    C("grep", F, pattern="click", engine="python", glob="*.{cfg,py}"),
    C("write_todos", T, todos=[]),
    C("write_todos", T, todos=[{"content": "Find the definition", "status": "in_progress"}, {"content": "Answer", "status": "pending"}]),
    C("write_todos", T, todos=[{"status": "completed", "content": "It's \"done\"\n"}]),
]


def runtime() -> ToolRuntime:
    return ToolRuntime(state={}, context=None, config={}, stream_writer=lambda _: None, tool_call_id="golden", store=None)


def observe(tool, args: dict, subst: list[tuple[str, str]]) -> dict:
    def clean(s: str) -> str:
        for real, name in subst:
            s = s.replace(real, name)
        return s

    try:
        out = tool.invoke({"type": "tool_call", "id": "golden", "name": tool.name, "args": {**args, "runtime": runtime()}})
    except Exception as e:  # noqa: BLE001
        return {"raises": type(e).__name__, "message": clean(str(e))}
    if isinstance(out, Command):
        msg = out.update["messages"][0]
        return {"content": msg.content, "status": msg.status, "update": {k: v for k, v in out.update.items() if k != "messages"}}
    content = clean(out.content) if isinstance(out.content, str) else out.content
    return {"content": content, "status": out.status, **({"additional_kwargs": out.additional_kwargs} if out.additional_kwargs else {})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(APP / "tests" / "golden.json"))
    a = ap.parse_args()
    real_rg = fsb._resolve_ripgrep_path()
    assert real_rg, "rg must be on PATH"
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as bin_dir:
        rg = Path(bin_dir) / "rg"
        rg.write_text(f'#!/bin/sh\nexec {real_rg} --sort path "$@"\n')
        rg.chmod(rg.stat().st_mode | stat.S_IXUSR)
        rg = str(rg)
        base = Path(tmp).resolve()
        build_tree(base)
        roots = {F: FIXTURE, T: base / "root"}
        subst = [(str(base), "<BASE>"), (str(FIXTURE), "<FIXTURE>")]
        tools = {}
        for name, root in roots.items():
            mw = FilesystemMiddleware(backend=FilesystemBackend(root_dir=root, virtual_mode=True))
            tools[name] = {t.name: t for t in [*mw.tools, *TodoListMiddleware().tools]}
        cases = []
        for i, case in enumerate(CASES):
            fsb._resolve_ripgrep_path = (lambda: rg) if case["engine"] == "rg" else (lambda: None)
            tool = tools[case["root"]][case["tool"]]
            cases.append({"id": i, **case, "expect": observe(tool, case["args"], subst)})
    doc = {
        "about": "Generated by python/golden.py from the real deepagents tools; see its docstring.",
        "deepagents": deepagents.__version__,
        "tree": TREE,
        "cases": cases,
    }
    Path(a.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(cases)} cases -> {a.out}")


if __name__ == "__main__":
    main()
