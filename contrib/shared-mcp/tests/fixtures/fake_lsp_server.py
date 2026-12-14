"""Disposable external LSP server fixture for shared Serena MCP end-to-end tests.

Implements minimal Content-Length framed JSON-RPC over stdio with file-based gate
markers so tests can deterministically hold, release, or fault LSP initialization
without importing Serena internals or touching external networks.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any


def _start_watchdog(timeout_seconds: float) -> None:
    def _watchdog() -> None:
        time.sleep(timeout_seconds)
        os._exit(2)

    threading.Thread(target=_watchdog, name="fake-lsp-watchdog", daemon=True).start()


def _read_message() -> dict[str, Any] | None:
    content_len: int | None = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line.lower().startswith(b"content-length:"):
            content_len = int(line.split(b":", 1)[1].strip())
        if line in (b"\r\n", b"\n"):
            break
    if content_len is None:
        return None
    body = bytearray()
    while len(body) < content_len:
        chunk = sys.stdin.buffer.read(content_len - len(body))
        if not chunk:
            return None
        body.extend(chunk)
    return json.loads(body.decode("utf-8"))


def _send_message(payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header = f"Content-Length: {len(raw)}\r\n\r\n".encode("utf-8")
    sys.stdout.buffer.write(header + raw)
    sys.stdout.buffer.flush()


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--language", default="python")
    parser.add_argument("--watchdog-seconds", type=float, default=30.0)
    args, _unknown = parser.parse_known_args(argv)

    _start_watchdog(args.watchdog_seconds)

    control_dir = Path(args.control_dir)
    control_dir.mkdir(parents=True, exist_ok=True)
    record = {"pid": os.getpid(), "pgid": os.getpgrp(), "language": args.language}
    with (control_dir / "spawns.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        fh.flush()

    hold_limit = max(1.0, args.watchdog_seconds - 2.0)

    while True:
        msg = _read_message()
        if msg is None:
            return 0
        method = msg.get("method")
        req_id = msg.get("id")

        if method == "initialize":
            _write_atomic(control_dir / "initialize_received", str(os.getpid()))
            if (control_dir / "hold_initialize").exists():
                deadline = time.monotonic() + hold_limit
                while time.monotonic() < deadline:
                    if (
                        (control_dir / "release_initialize").exists()
                        or (control_dir / "abort_initialize").exists()
                    ):
                        break
                    time.sleep(0.02)
            if (control_dir / "abort_initialize").exists():
                return 0
            if (control_dir / "fail_initialize").exists():
                _send_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32603,
                            "message": f"Simulated external {args.language} LSP initialization failure",
                        },
                    }
                )
                continue
            _send_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "capabilities": {
                            "textDocumentSync": {"openClose": True, "change": 2},
                            "completionProvider": {},
                            "definitionProvider": True,
                            "documentSymbolProvider": True,
                        }
                    },
                }
            )
        elif method == "initialized":
            if args.language == "python":
                _send_message(
                    {
                        "jsonrpc": "2.0",
                        "method": "pyright/endProgress",
                        "params": {"message": "ready"},
                    }
                )
        elif method == "textDocument/documentSymbol":
            _send_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": [
                        {
                            "name": "ready_symbol",
                            "kind": 12,
                            "range": {
                                "start": {"line": 0, "character": 0},
                                "end": {"line": 1, "character": 11},
                            },
                            "selectionRange": {
                                "start": {"line": 0, "character": 4},
                                "end": {"line": 0, "character": 16},
                            },
                            "children": [],
                        }
                    ],
                }
            )
        elif method == "shutdown":
            _send_message({"jsonrpc": "2.0", "id": req_id, "result": None})
        elif method == "exit":
            return 0
        elif req_id is not None:
            _send_message({"jsonrpc": "2.0", "id": req_id, "result": None})


if __name__ == "__main__":
    raise SystemExit(main())
