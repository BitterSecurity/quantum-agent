"""The deepagents twin of fs-agent: a read-only filesystem agent on deepagents 0.7.41.

    python fs_agent.py --root <dir> [--thread ID] [--db PATH] "<question>"

Same prompt, tools and model settings as the Rust binary (../src). The answer streams to stdout;
tool calls and the thread id go to stderr. Model: FS_AGENT_BASE_URL, FS_AGENT_MODEL and
FS_AGENT_KEY_FILE (a file holding the API key).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import FilesystemBackend
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.messages import AIMessageChunk
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

TASKS = Path(__file__).resolve().parent.parent / "tasks" / "tasks.json"
SYSTEM_PROMPT = json.loads(TASKS.read_text())["system_prompt"]

register_harness_profile(
    "openai",
    HarnessProfile(
        excluded_tools=frozenset({"write_file", "edit_file", "delete", "execute", "task"}),
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    ),
)


def model() -> ChatOpenAI:
    env = {k: os.environ.get(k) for k in ("FS_AGENT_BASE_URL", "FS_AGENT_MODEL", "FS_AGENT_KEY_FILE")}
    missing = [k for k, v in env.items() if not v]
    if missing:
        sys.exit(f"set {', '.join(missing)}")
    return ChatOpenAI(
        model=env["FS_AGENT_MODEL"],
        base_url=env["FS_AGENT_BASE_URL"],
        api_key=Path(env["FS_AGENT_KEY_FILE"]).read_text().strip(),
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        use_responses_api=False,
        timeout=120,
    )


def main() -> None:
    ap = argparse.ArgumentParser(prog="fs-agent")
    ap.add_argument("--root", required=True)
    ap.add_argument("--thread")
    ap.add_argument("--db", default=str(Path.home() / ".fs-agent" / "threads.sqlite"))
    ap.add_argument("question")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.is_dir():
        sys.exit(f"--root {a.root}: not a directory")
    Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    thread = a.thread or uuid.uuid4().hex
    print(f"thread {thread}", file=sys.stderr)

    with SqliteSaver.from_conn_string(a.db) as saver:
        agent = create_deep_agent(
            model=model(),
            system_prompt=SYSTEM_PROMPT,
            backend=FilesystemBackend(root_dir=root, virtual_mode=True),
            middleware=[TodoListMiddleware()],
            checkpointer=saver,
        )
        config = {"configurable": {"thread_id": thread}}
        inp = {"messages": [{"role": "user", "content": a.question}]}
        for chunk, meta in agent.stream(inp, config, stream_mode="messages"):
            if meta.get("langgraph_node") != "model" or not isinstance(chunk, AIMessageChunk):
                continue
            if chunk.text:
                print(chunk.text, end="", flush=True)
            for call in chunk.tool_call_chunks:
                if call.get("name"):
                    print(f"\n-> {call['name']}", file=sys.stderr, flush=True)
        print()


if __name__ == "__main__":
    main()
