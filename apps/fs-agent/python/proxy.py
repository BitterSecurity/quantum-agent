"""Recording and replaying proxy for OpenAI-compatible chat completions (stdlib only).

    python proxy.py --port P --logs DIR --upstream URL --key-file F     record: forward, log
    python proxy.py --port P --logs DIR --cassettes DIR                  replay: answer from a log

Clients use base URL http://127.0.0.1:P/<session>/v1. Every exchange appends one line to
DIR/<session>.jsonl: the request body, the raw response, the assistant message it carries, usage,
and timestamps (t_up0..t_up1 is the time spent waiting on the upstream model).

Replay: a session named <cassette>~<run> gets the n-th recorded response of <cassette>.jsonl for its
n-th request, whatever the request says; the caller compares the logged requests afterwards. The
key file is read per request and never logged.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def assistant_of(raw: str, stream: bool) -> tuple[dict, dict | None]:
    """The assistant message (content, tool_calls) and usage carried by a response body."""
    if not stream:
        body = json.loads(raw)
        msg = body["choices"][0]["message"]
        calls = [{"id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in msg.get("tool_calls") or []]
        return {"content": msg.get("content") or "", "tool_calls": calls}, body.get("usage")
    content, calls, usage = [], {}, None
    for line in raw.splitlines():
        if not line.startswith("data:") or line.strip() == "data: [DONE]":
            continue
        chunk = json.loads(line[5:])
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            for tc in delta.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                c["id"] = tc.get("id") or c["id"]
                fn = tc.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["arguments"] += fn.get("arguments") or ""
    return {"content": "".join(content), "tool_calls": [calls[i] for i in sorted(calls)]}, usage


class State:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.logs = Path(a.logs)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.counts: dict[str, int] = {}
        self.cassettes: dict[str, list[dict]] = {}
        self.lock = threading.Lock()

    def next_index(self, session: str) -> int:
        with self.lock:
            i = self.counts.get(session, 0)
            self.counts[session] = i + 1
            return i

    def cassette(self, name: str) -> list[dict]:
        with self.lock:
            if name not in self.cassettes:
                path = Path(self.a.cassettes) / f"{name}.jsonl"
                self.cassettes[name] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            return self.cassettes[name]

    def log(self, session: str, entry: dict) -> None:
        with self.lock, (self.logs / f"{session}.jsonl").open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def handler(state: State):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # Headers and body go out as two writes; without TCP_NODELAY the body waits ~40 ms for
        # the client's delayed ACK, a stall that would be billed to the agent as framework time.
        disable_nagle_algorithm = True

        def log_message(self, *args):
            pass

        def do_POST(self):
            t_recv = time.time()
            parts = self.path.strip("/").split("/", 1)
            session, rest = parts[0], "/" + (parts[1] if len(parts) > 1 else "")
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            request = json.loads(body)
            stream = bool(request.get("stream"))
            index = state.next_index(session)
            entry = {"session": session, "i": index, "path": rest, "t_recv": t_recv, "request": request}
            if state.a.cassettes:
                cassette, _, _ = session.partition("~")
                recorded = state.cassette(cassette)
                if index >= len(recorded):
                    return self.reply(500, "text/plain", f"cassette {cassette} has {len(recorded)} exchanges".encode(), entry)
                rec = recorded[index]
                entry |= {"assistant": rec["assistant"], "usage": rec.get("usage"), "replayed_from": f"{cassette}:{index}"}
                ctype = "text/event-stream" if rec["stream"] else "application/json"
                return self.reply(rec["status"], ctype, rec["response"].encode(), entry, stream=rec["stream"])
            upstream = dict(request)
            if stream and not (upstream.get("stream_options") or {}).get("include_usage"):
                upstream["stream_options"] = {**(upstream.get("stream_options") or {}), "include_usage": True}
                entry["injected_include_usage"] = True
            key = Path(state.a.key_file).read_text().strip()
            req = urllib.request.Request(
                state.a.upstream.rstrip("/") + rest.removeprefix("/v1"),
                data=json.dumps(upstream).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            entry["t_up0"] = time.time()
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    status, raw = r.status, r.read().decode()
            except urllib.error.HTTPError as e:
                status, raw = e.code, e.read().decode(errors="replace")
            entry["t_up1"] = time.time()
            if status == 200:
                entry["assistant"], entry["usage"] = assistant_of(raw, stream)
            ctype = "text/event-stream" if stream and status == 200 else "application/json"
            self.reply(status, ctype, raw.encode(), entry, stream=stream)

        def reply(self, status: int, ctype: str, data: bytes, entry: dict, stream: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
            entry |= {"status": status, "stream": stream, "response": data.decode(errors="replace"), "t_sent": time.time()}
            state.log(entry["session"], entry)

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--upstream")
    ap.add_argument("--key-file")
    ap.add_argument("--cassettes")
    a = ap.parse_args()
    if bool(a.cassettes) == bool(a.upstream):
        ap.error("give exactly one of --upstream (record) or --cassettes (replay)")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(State(a)))
    print(f"listening on {a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
