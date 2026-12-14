"""Behavioral tests for Serena shared LSP startup isolation and tool boundaries."""
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.server import MCPServer
from mcp.types import CallToolResult, TextContent

from serena.config.serena_config import SerenaConfig
from serena.config.serena_paths import SerenaPaths
from serena.lsp.shared_startup import (
    EMPTY_PROJECT_FILESYSTEM_TOOL_NAMES,
    INDEPENDENT_MEMORY_TOOL_NAMES,
    SharedLspStartup,
    SharedLspStartupState,
)
from serena.mcp import SerenaMCPFactory
from serena.memories.memory_manager import MemoryManager
from serena.project import Project
from serena.tools.tools_base import ToolRegistry
from serena.util.yaml import load_yaml, save_yaml
from solidlsp.ls_config import LanguageServerId

FAKE_PYRIGHT_LSP_SOURCE = textwrap.dedent(
    """\
    import json
    import os
    import sys
    import threading
    import time
    from pathlib import Path


    def _watchdog() -> None:
        time.sleep(30.0)
        os._exit(2)


    def _read_message() -> dict | None:
        content_len: int | None = None
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line.startswith(b"Content-Length:"):
                content_len = int(line.split(b":", 1)[1].strip())
            if line in (b"\\r\\n", b"\\n"):
                break
        if content_len is None:
            return None
        body = b""
        while len(body) < content_len:
            chunk = sys.stdin.buffer.read(content_len - len(body))
            if not chunk:
                return None
            body += chunk
        return json.loads(body.decode("utf-8"))


    def _send_message(payload: dict) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        header = f"Content-Length: {len(raw)}\\r\\n\\r\\n".encode("utf-8")
        sys.stdout.buffer.write(header + raw)
        sys.stdout.buffer.flush()


    def main() -> int:
        threading.Thread(target=_watchdog, daemon=True).start()
        control_dir = Path(sys.argv[1])
        spawns_file = control_dir / "spawns.log"
        with spawns_file.open("a", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\\n")
            fh.flush()

        while True:
            msg = _read_message()
            if msg is None:
                return 0
            method = msg.get("method")
            req_id = msg.get("id")

            if method == "initialize":
                (control_dir / "initialize_received").write_text(str(os.getpid()), encoding="utf-8")
                if (control_dir / "hold_initialize").exists():
                    deadline = time.monotonic() + 25.0
                    while time.monotonic() < deadline:
                        if (control_dir / "release_initialize").exists() or (control_dir / "abort_initialize").exists():
                            break
                        time.sleep(0.02)
                if (control_dir / "fail_initialize").exists():
                    _send_message(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32603,
                                "message": "Simulated external LSP initialization failure",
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
    """
)


def _reset_serena_paths_singleton() -> Any:
    closure = getattr(SerenaPaths, "__closure__", None)
    assert closure is not None
    for cell in closure:
        contents = cell.cell_contents
        if contents is None or not isinstance(contents, type):
            previous = contents
            cell.cell_contents = None
            return cell, previous
    raise AssertionError("Could not locate singleton instance cell on SerenaPaths")


def _wait_until(predicate: Any, *, timeout: float = 3.0, description: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise TimeoutError(f"Timed out after {timeout:.2f}s waiting for {description}")


def _extract_tool_text(result: Any) -> str:
    assert isinstance(result, CallToolResult)
    parts = [item.text for item in result.content if isinstance(item, TextContent)]
    return "\n".join(parts)


@dataclass
class ExternalLspHarness:
    """Controls and cleans up a real out-of-process Python LSP fixture."""

    script_path: Path
    control_dir: Path

    @property
    def base_cmd(self) -> list[str]:
        return [sys.executable, "-u", str(self.script_path), str(self.control_dir)]

    def hold_initialize(self) -> None:
        (self.control_dir / "hold_initialize").write_text("1", encoding="utf-8")

    def release_initialize(self) -> None:
        (self.control_dir / "release_initialize").write_text("1", encoding="utf-8")

    def fail_initialize(self) -> None:
        (self.control_dir / "fail_initialize").write_text("1", encoding="utf-8")

    def wait_for_initialize_received(self, timeout: float = 4.0) -> int:
        marker = self.control_dir / "initialize_received"
        _wait_until(marker.exists, timeout=timeout, description="external LSP initialize receipt")
        return int(marker.read_text(encoding="utf-8").strip())

    def spawned_pids(self) -> list[int]:
        spawns_file = self.control_dir / "spawns.log"
        if not spawns_file.exists():
            return []
        return [int(line) for line in spawns_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    def cleanup_processes(self) -> None:
        (self.control_dir / "abort_initialize").write_text("1", encoding="utf-8")
        for pid in self.spawned_pids():
            try:
                proc = psutil.Process(pid)
                if proc.is_running():
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except psutil.TimeoutExpired:
                        proc.kill()
            except psutil.NoSuchProcess:
                pass


@dataclass
class ScopeRecorder:
    """Records threads entering ``startup_process_scope`` and tracks active thread-local ownership."""

    _tls: threading.local = field(default_factory=threading.local)
    entered_threads: list[tuple[str, bool]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @contextmanager
    def scope(self) -> Iterator[None]:
        prev = getattr(self._tls, "in_startup", False)
        self._tls.in_startup = True
        current = threading.current_thread()
        with self._lock:
            self.entered_threads.append((current.name, current.daemon))
        try:
            yield
        finally:
            self._tls.in_startup = prev

    def is_current_thread_scoped(self) -> bool:
        return bool(getattr(self._tls, "in_startup", False))


@pytest.fixture
def isolated_serena_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, ExternalLspHarness]]:
    """Provide an isolated ``SERENA_HOME`` and controllable out-of-process LSP server."""
    serena_home = tmp_path / "serena_home"
    serena_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SERENA_HOME", str(serena_home))
    monkeypatch.setenv("SERENA_USAGE_REPORTING", "false")

    cell, saved_instance = _reset_serena_paths_singleton()
    saved_global_dir = MemoryManager._global_memory_dir

    control_dir = tmp_path / "lsp_control"
    control_dir.mkdir(parents=True, exist_ok=True)
    script_path = tmp_path / "fake_pyright_lsp.py"
    script_path.write_text(FAKE_PYRIGHT_LSP_SOURCE, encoding="utf-8")
    harness = ExternalLspHarness(script_path=script_path, control_dir=control_dir)

    try:
        paths = SerenaPaths()
        MemoryManager._global_memory_dir = paths.global_memories_path
        config = SerenaConfig.from_config_file()
        config_path = Path(paths.serena_user_home_dir) / SerenaConfig.CONFIG_FILE
        raw_cfg = load_yaml(str(config_path))
        raw_cfg["web_dashboard"] = False
        raw_cfg["gui_log_window"] = False
        raw_cfg["agent_interface"] = "tools"
        raw_cfg["trusted_project_path_patterns"] = ["**"]
        raw_cfg["ls_specific_settings"] = {"python": {"ls_base_cmd": harness.base_cmd}}
        save_yaml(str(config_path), raw_cfg)
        assert config is not None
        yield serena_home, harness
    finally:
        harness.cleanup_processes()
        MemoryManager._global_memory_dir = saved_global_dir
        cell.cell_contents = saved_instance


def _write_project(
    root: Path,
    *,
    name: str = "sample_proj",
    languages: list[str] | None = None,
    read_only: bool = False,
    read_only_memory_patterns: list[str] | None = None,
    included_optional_tools: list[str] | None = None,
    activation_command: str | None = None,
    agent_interface: str | None = None,
) -> Path:
    serena_dir = root / ".serena"
    serena_dir.mkdir(parents=True, exist_ok=True)
    project_cfg: dict[str, Any] = {
        "project_name": name,
        "language_servers": ["python"] if languages is None else languages,
        "encoding": "utf-8",
        "read_only": read_only,
        "read_only_memory_patterns": read_only_memory_patterns or [],
        "included_optional_tools": included_optional_tools or [],
    }
    if activation_command is not None:
        project_cfg["activation_command"] = activation_command
    if agent_interface is not None:
        project_cfg["agent_interface"] = agent_interface
    save_yaml(str(serena_dir / "project.yml"), project_cfg)
    (root / "app.py").write_text("def ready_symbol() -> int:\n    return 42\n", encoding="utf-8")
    return root


@asynccontextmanager
async def _running_mcp_server(factory: SerenaMCPFactory, mcp_server: MCPServer):
    assert factory.agent is not None
    try:
        async with factory.server_lifespan(mcp_server):
            yield mcp_server
    finally:
        factory.agent.on_shutdown(timeout=1.5)


def test_factory_default_keeps_serialized_startup(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """Default ``SerenaMCPFactory`` keeps LSP startup on ``TaskExecutor`` so queued tools wait for startup."""
    _, harness = isolated_serena_env
    harness.hold_initialize()
    project_dir = _write_project(tmp_path / "default_proj", name="default_proj")

    async def exercise() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(project_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
        )
        assert factory.agent is not None
        assert factory.agent.shared_lsp_startup is None

        async with _running_mcp_server(factory, mcp_server):
            harness.wait_for_initialize_received(timeout=4.0)

            call_finished = threading.Event()
            call_results: list[str] = []

            def call_write_in_background() -> None:
                res = asyncio.run(
                    mcp_server.call_tool(
                        "write_memory",
                        {"memory_name": "queued_note", "content": "# Queued\nbody\n"},
                    )
                )
                call_results.append(_extract_tool_text(res))
                call_finished.set()

            worker = threading.Thread(target=call_write_in_background, daemon=True)
            worker.start()

            # while LSP initialize is held, the default serialized executor keeps write_memory queued
            assert not call_finished.wait(timeout=0.35)
            assert not (project_dir / ".serena" / "memories" / "queued_note.md").exists()

            harness.release_initialize()
            assert call_finished.wait(timeout=4.0)
            worker.join(timeout=1.0)

            assert len(call_results) == 1
            assert (project_dir / ".serena" / "memories" / "queued_note.md").exists()
            assert factory.agent.get_active_language_server_ids() == [LanguageServerId.PYTHON]
            assert len(harness.spawned_pids()) == 1

    asyncio.run(exercise())


def test_opted_in_startup_publishes_one_manager_after_release(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """Opted-in startup runs memory tools while LSP starts, gates LSP/mixed tools, and publishes one manager on release."""
    _, harness = isolated_serena_env
    harness.hold_initialize()
    sentinel = tmp_path / "activation_ran.txt"
    project_dir = _write_project(
        tmp_path / "shared_proj",
        name="shared_proj",
        included_optional_tools=["read_file"],
        activation_command=f"{sys.executable} -c \"from pathlib import Path; Path(r'{sentinel}').write_text('ok')\"",
    )

    recorder = ScopeRecorder()
    owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )

    async def exercise() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(project_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=owner,
        )
        assert factory.agent is not None
        assert factory.agent.shared_lsp_startup is owner
        assert owner.state == SharedLspStartupState.STARTING

        async with _running_mcp_server(factory, mcp_server):
            owner.arm()
            owner.arm()  # repeated arm must be idempotent

            _wait_until(sentinel.exists, timeout=3.0, description="activation command sentinel")
            lsp_pid = harness.wait_for_initialize_received(timeout=4.0)
            assert lsp_pid > 0
            assert owner.state == SharedLspStartupState.STARTING
            assert len(harness.spawned_pids()) == 1

            exposed_names = {tool.name for tool in await mcp_server.list_tools()}
            assert {
                "list_memories",
                "read_memory",
                "write_memory",
                "edit_memory",
                "rename_memory",
                "delete_memory",
                "get_symbols_overview",
                "read_file",
            }.issubset(exposed_names)

            # LSP-dependent and non-memory tools return fast starting errors without queueing executor tasks
            with pytest.raises(ToolError, match="Language servers are starting"):
                await asyncio.wait_for(
                    mcp_server.call_tool("get_symbols_overview", {"relative_path": "app.py"}),
                    timeout=1.0,
                )
            with pytest.raises(ToolError, match="Language servers are starting"):
                await asyncio.wait_for(
                    mcp_server.call_tool("read_file", {"relative_path": "app.py"}),
                    timeout=1.0,
                )
            assert factory.agent.get_current_tasks() == []

            # disabled optional tool still reports not-active before any readiness message
            inactive_tool = factory.agent.get_tool_by_name("restart_language_server")
            with pytest.raises(Exception, match="Tool 'restart_language_server' is not active"):
                inactive_tool.apply_ex(catch_exceptions=False)

            # all six memory tools succeed while LSP initialize remains blocked
            await asyncio.wait_for(
                mcp_server.call_tool("write_memory", {"memory_name": "startup_note", "content": "# Note\noriginal\n"}),
                timeout=1.5,
            )
            assert not recorder.is_current_thread_scoped()

            read_initial = _extract_tool_text(
                await asyncio.wait_for(
                    mcp_server.call_tool("read_memory", {"memory_name": "startup_note"}),
                    timeout=1.5,
                )
            )
            assert "# Note\noriginal" in read_initial

            listed = _extract_tool_text(await asyncio.wait_for(mcp_server.call_tool("list_memories", {}), timeout=1.5))
            assert "startup_note" in listed

            await asyncio.wait_for(
                mcp_server.call_tool(
                    "edit_memory",
                    {"memory_name": "startup_note", "needle": "original", "repl": "updated", "mode": "literal"},
                ),
                timeout=1.5,
            )
            read_edited = _extract_tool_text(
                await asyncio.wait_for(
                    mcp_server.call_tool("read_memory", {"memory_name": "startup_note"}),
                    timeout=1.5,
                )
            )
            assert "# Note\nupdated" in read_edited

            await asyncio.wait_for(
                mcp_server.call_tool("rename_memory", {"old_name": "startup_note", "new_name": "renamed_note"}),
                timeout=1.5,
            )
            assert not (project_dir / ".serena" / "memories" / "startup_note.md").exists()
            assert (project_dir / ".serena" / "memories" / "renamed_note.md").exists()

            await asyncio.wait_for(
                mcp_server.call_tool("delete_memory", {"memory_name": "renamed_note"}),
                timeout=1.5,
            )
            assert not (project_dir / ".serena" / "memories" / "renamed_note.md").exists()

            # release LSP initialize and verify single-manager publication and concrete symbol retrieval
            harness.release_initialize()
            _wait_until(
                lambda: owner.state == SharedLspStartupState.READY,
                timeout=4.0,
                description="SharedLspStartup READY state",
            )
            owner.arm()  # repeated arm after readiness must not spawn again

            assert len(harness.spawned_pids()) == 1
            assert factory.agent.get_active_language_server_ids() == [LanguageServerId.PYTHON]
            assert any(name == "StartLS:python" and is_daemon for name, is_daemon in recorder.entered_threads)

            overview_text = _extract_tool_text(
                await asyncio.wait_for(
                    mcp_server.call_tool("get_symbols_overview", {"relative_path": "app.py"}),
                    timeout=2.0,
                )
            )
            overview_data = json.loads(overview_text)
            assert overview_data == {"Function": ["ready_symbol"]}

    registered_tools = set(ToolRegistry().get_tool_names())
    expected_memory_tools = {
        "list_memories",
        "read_memory",
        "write_memory",
        "edit_memory",
        "rename_memory",
        "delete_memory",
    }
    assert expected_memory_tools == INDEPENDENT_MEMORY_TOOL_NAMES
    assert INDEPENDENT_MEMORY_TOOL_NAMES.issubset(registered_tools)
    assert EMPTY_PROJECT_FILESYSTEM_TOOL_NAMES.issubset(registered_tools)
    assert INDEPENDENT_MEMORY_TOOL_NAMES.isdisjoint(EMPTY_PROJECT_FILESYSTEM_TOOL_NAMES)

    asyncio.run(exercise())


def test_memory_permissions_are_unchanged_while_starting(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """Read-only memory patterns and read-only project mode remain enforced while LSP startup is held."""
    _, harness = isolated_serena_env
    harness.hold_initialize()
    project_dir = _write_project(
        tmp_path / "perm_proj",
        name="perm_proj",
        read_only_memory_patterns=[r"protected/.*"],
    )

    recorder = ScopeRecorder()
    owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )

    async def exercise() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(project_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=owner,
        )
        async with _running_mcp_server(factory, mcp_server):
            owner.arm()
            harness.wait_for_initialize_received(timeout=4.0)
            assert owner.state == SharedLspStartupState.STARTING

            with pytest.raises(ToolError, match="read_only"):
                await asyncio.wait_for(
                    mcp_server.call_tool(
                        "write_memory",
                        {"memory_name": "protected/secret", "content": "# Forbidden\n"},
                    ),
                    timeout=1.5,
                )
            assert not (project_dir / ".serena" / "memories" / "protected" / "secret.md").exists()

            await asyncio.wait_for(
                mcp_server.call_tool(
                    "write_memory",
                    {"memory_name": "writable/allowed", "content": "# Allowed\nok\n"},
                ),
                timeout=1.5,
            )
            assert (project_dir / ".serena" / "memories" / "writable" / "allowed.md").exists()
            harness.release_initialize()
            _wait_until(
                lambda: owner.state == SharedLspStartupState.READY,
                timeout=4.0,
                description="SharedLspStartup READY in perm_proj",
            )

    asyncio.run(exercise())

    # read-only project mode keeps read/list exposed while excluding memory write tools during startup
    ro_dir = _write_project(tmp_path / "ro_proj", name="ro_proj", read_only=True)
    (ro_dir / ".serena" / "memories").mkdir(parents=True, exist_ok=True)
    (ro_dir / ".serena" / "memories" / "seeded.md").write_text("# Seeded\nreadonly body\n", encoding="utf-8")
    harness.hold_initialize()
    (harness.control_dir / "release_initialize").unlink(missing_ok=True)
    (harness.control_dir / "initialize_received").unlink(missing_ok=True)
    ro_owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )

    async def exercise_read_only_project() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(ro_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=ro_owner,
        )
        assert factory.agent is not None
        async with _running_mcp_server(factory, mcp_server):
            ro_owner.arm()
            harness.wait_for_initialize_received(timeout=4.0)
            assert ro_owner.state == SharedLspStartupState.STARTING

            ro_exposed = {tool.name for tool in await mcp_server.list_tools()}
            assert {"list_memories", "read_memory"}.issubset(ro_exposed)
            assert ro_exposed.isdisjoint({"write_memory", "edit_memory", "rename_memory", "delete_memory"})

            with pytest.raises(ToolError, match="Unknown tool: write_memory"):
                await mcp_server.call_tool("write_memory", {"memory_name": "blocked_ro", "content": "nope"})
            assert not (ro_dir / ".serena" / "memories" / "blocked_ro.md").exists()

            seeded_text = _extract_tool_text(
                await asyncio.wait_for(mcp_server.call_tool("read_memory", {"memory_name": "seeded"}), timeout=1.5)
            )
            assert "readonly body" in seeded_text
            harness.release_initialize()
            _wait_until(
                lambda: ro_owner.state == SharedLspStartupState.READY,
                timeout=4.0,
                description="SharedLspStartup READY in ro_proj",
            )

    asyncio.run(exercise_read_only_project())


def test_memory_calls_do_not_restart_exited_lsp_after_ready(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """Memory tools bypass ``save_all_caches()`` after readiness so a dead LS is not restarted by memory calls."""
    _, harness = isolated_serena_env
    project_dir = _write_project(tmp_path / "dead_ls_proj", name="dead_ls_proj")
    recorder = ScopeRecorder()
    owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )

    pids_after_opted_in: list[int] = []

    async def exercise() -> None:
        nonlocal pids_after_opted_in
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(project_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=owner,
        )
        async with _running_mcp_server(factory, mcp_server):
            owner.arm()
            _wait_until(
                lambda: owner.state == SharedLspStartupState.READY,
                timeout=4.0,
                description="SharedLspStartup READY",
            )
            pids_before = harness.spawned_pids()
            assert len(pids_before) == 1

            # terminate the running external LSP process and confirm exit
            ls_proc = psutil.Process(pids_before[0])
            ls_proc.terminate()
            ls_proc.wait(timeout=2.0)

            await asyncio.wait_for(
                mcp_server.call_tool(
                    "write_memory",
                    {"memory_name": "post_exit_note", "content": "# Survived\nno restart\n"},
                ),
                timeout=1.5,
            )
            body = _extract_tool_text(
                await asyncio.wait_for(
                    mcp_server.call_tool("read_memory", {"memory_name": "post_exit_note"}),
                    timeout=1.5,
                )
            )
            assert "no restart" in body
            assert harness.spawned_pids() == pids_before
            pids_after_opted_in = list(pids_before)

    asyncio.run(exercise())
    # opted-in on_shutdown -> stop_all also skips restarting an already-exited LS
    assert harness.spawned_pids() == pids_after_opted_in

    # stock/legacy stop_all retains iter_language_servers() (_ensure_functional_ls) behavior
    legacy_dir = _write_project(tmp_path / "legacy_dead_ls_proj", name="legacy_dead_ls_proj")

    async def exercise_legacy_stop_all() -> None:
        legacy_factory = SerenaMCPFactory(transport="sse", context="ide", project=str(legacy_dir))
        legacy_mcp = legacy_factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
        )
        assert legacy_factory.agent is not None
        assert legacy_factory.agent.shared_lsp_startup is None
        async with _running_mcp_server(legacy_factory, legacy_mcp):
            _wait_until(
                lambda: len(harness.spawned_pids()) == 2,
                timeout=4.0,
                description="legacy external LSP startup",
            )
            legacy_pid = harness.spawned_pids()[1]
            legacy_proc = psutil.Process(legacy_pid)
            legacy_proc.terminate()
            legacy_proc.wait(timeout=2.0)

    asyncio.run(exercise_legacy_stop_all())
    final_pids = harness.spawned_pids()
    assert len(final_pids) == 3
    _wait_until(
        lambda: not psutil.pid_exists(final_pids[2]),
        timeout=3.0,
        description="restarted legacy LSP clean shutdown",
    )


def test_clean_startup_failure_and_unverified_failure_containment(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """Verified startup failure enters ``FAILED`` with memory working and LSP unavailable; unverified enters ``STOPPING``."""
    _, harness = isolated_serena_env
    harness.fail_initialize()
    project_dir = _write_project(tmp_path / "fail_proj", name="fail_proj")

    lock_free_observed: list[bool] = []
    recorder = ScopeRecorder()
    owner: SharedLspStartup

    def on_verified_failure() -> bool:
        # reading owner.state acquires owner._lock; succeeding proves the callback runs outside owner._lock
        lock_free_observed.append(owner.state == SharedLspStartupState.STARTING)
        return True

    owner = SharedLspStartup(
        on_startup_failure=on_verified_failure,
        startup_process_scope=recorder.scope,
    )

    async def exercise_verified() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(project_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=owner,
        )
        assert factory.agent is not None
        async with _running_mcp_server(factory, mcp_server):
            owner.arm()
            _wait_until(
                lambda: owner.state == SharedLspStartupState.FAILED,
                timeout=4.0,
                description="SharedLspStartup FAILED state",
            )
            assert lock_free_observed == [True]
            assert len(harness.spawned_pids()) == 1

            await asyncio.wait_for(
                mcp_server.call_tool("write_memory", {"memory_name": "degraded_ok", "content": "# Degraded\ndurable\n"}),
                timeout=1.5,
            )
            read_back = _extract_tool_text(
                await asyncio.wait_for(
                    mcp_server.call_tool("read_memory", {"memory_name": "degraded_ok"}),
                    timeout=1.5,
                )
            )
            assert "durable" in read_back

            with pytest.raises(ToolError) as exc_info:
                await asyncio.wait_for(
                    mcp_server.call_tool("get_symbols_overview", {"relative_path": "app.py"}),
                    timeout=1.0,
                )
            err_text = str(exc_info.value)
            assert "Language servers are unavailable" in err_text
            assert "restart" in err_text.lower()
            assert len(harness.spawned_pids()) == 1

            # lower-level manager recreation is also blocked while FAILED
            with pytest.raises(RuntimeError, match="Language servers are unavailable"):
                factory.agent.reset_language_server_manager()

    asyncio.run(exercise_verified())

    # unverified failure callback (False) never yields FAILED or licenses follow-on memory work
    unverified_dir = _write_project(tmp_path / "unverified_proj", name="unverified_proj")
    unverified_owner = SharedLspStartup(
        on_startup_failure=lambda: False,
        startup_process_scope=recorder.scope,
    )

    async def exercise_unverified() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(unverified_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=unverified_owner,
        )
        async with _running_mcp_server(factory, mcp_server):
            unverified_owner.arm()
            _wait_until(
                lambda: unverified_owner.state != SharedLspStartupState.STARTING,
                timeout=4.0,
                description="unverified failure state transition",
            )
            assert unverified_owner.state == SharedLspStartupState.STOPPING
            with pytest.raises(ToolError, match="Language servers are unavailable"):
                await asyncio.wait_for(
                    mcp_server.call_tool("write_memory", {"memory_name": "blocked_write", "content": "nope"}),
                    timeout=1.0,
                )
            assert not (unverified_dir / ".serena" / "memories" / "blocked_write.md").exists()

    asyncio.run(exercise_unverified())


def test_begin_shutdown_prevents_late_manager_publication(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """``begin_shutdown`` invalidates late startup completion and stops the unpublished manager."""
    _, harness = isolated_serena_env
    harness.hold_initialize()
    project_dir = _write_project(tmp_path / "shutdown_proj", name="shutdown_proj")
    recorder = ScopeRecorder()
    owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )

    async def exercise() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(project_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=owner,
        )
        assert factory.agent is not None
        project = factory.agent.get_active_project_or_raise()

        async with _running_mcp_server(factory, mcp_server):
            owner.arm()
            lsp_pid = harness.wait_for_initialize_received(timeout=4.0)
            owner.begin_shutdown()
            assert owner.state == SharedLspStartupState.STOPPING

            harness.release_initialize()
            _wait_until(
                lambda: not psutil.pid_exists(lsp_pid),
                timeout=4.0,
                description="late external LSP process exit after begin_shutdown",
            )
            assert owner.state == SharedLspStartupState.STOPPING
            assert project.language_server_manager is None

    asyncio.run(exercise())


def test_opted_in_no_language_short_timeout_and_real_lsp_minimum_ruling(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """Verify opted-in empty-project short timeout, dynamic-add 10s guard, real-LSP admission check, and legacy behavior."""
    _, harness = isolated_serena_env
    recorder = ScopeRecorder()

    # 1. Explicitly empty opted-in project with short 0.4s tool_timeout reaches READY without race and preserves activation order
    activation_marker = tmp_path / "empty_activation.txt"
    empty_dir = _write_project(
        tmp_path / "empty_proj",
        name="empty_proj",
        languages=[],
        included_optional_tools=["read_file"],
        activation_command=f"{sys.executable} -c \"import time; from pathlib import Path; time.sleep(0.08); Path(r'{activation_marker}').write_text('activated')\"",
    )
    (empty_dir / "hello.txt").write_text("hello empty project\n", encoding="utf-8")
    empty_owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )

    async def exercise_empty() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(empty_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=0.4,
            shared_lsp_startup=empty_owner,
        )
        assert factory.agent is not None
        assert factory.agent.shared_lsp_startup is empty_owner
        project = factory.agent.get_active_project_or_raise()

        async with _running_mcp_server(factory, mcp_server):
            # call read_file immediately while activation_command is still running on TaskExecutor (before arm completes READY)
            empty_owner.arm()
            file_text = _extract_tool_text(
                await asyncio.wait_for(
                    mcp_server.call_tool("read_file", {"relative_path": "hello.txt"}),
                    timeout=2.0,
                )
            )
            assert activation_marker.exists()
            assert "hello empty project" in file_text
            assert empty_owner.state == SharedLspStartupState.READY
            assert project.language_server_manager is not None
            assert harness.spawned_pids() == []

            # dynamic language addition on this short-timeout manager rejects <10s before spawn or config persistence
            with pytest.raises(ValueError, match="Tool timeout must be at least 10 seconds"):
                project.add_language_server(LanguageServerId.PYTHON)
            assert project.project_config.language_servers == []
            saved_project_yml = load_yaml(project.path_to_project_yml())
            assert saved_project_yml["language_servers"] == []
            assert harness.spawned_pids() == []

    asyncio.run(exercise_empty())

    # 2. Real-LSP project with tool_timeout < 10 fails closed on admission rather than becoming a degraded daemon
    real_lsp_dir = _write_project(tmp_path / "real_short_timeout", name="real_short_timeout", languages=["python"])
    rejected_owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )
    rejected_factory = SerenaMCPFactory(transport="sse", context="ide", project=str(real_lsp_dir))
    rejected_factory.create_mcp_server(
        enable_web_dashboard=False,
        enable_gui_log_window=False,
        open_web_dashboard=False,
        tool_timeout=0.4,
        shared_lsp_startup=rejected_owner,
    )
    assert rejected_factory.agent is not None
    try:
        assert rejected_factory.agent.get_active_project() is None
        assert rejected_factory.agent.shared_lsp_startup is None
        assert rejected_owner.state == SharedLspStartupState.STARTING
        assert "Tool timeout must be at least 10 seconds" in (rejected_factory.agent._project_activation_error or "")
        assert harness.spawned_pids() == []
    finally:
        rejected_factory.agent.on_shutdown(timeout=1.0)

    # 3. Legacy Project.create_language_server_manager() keeps unconditional 10s check even on empty projects
    legacy_cfg = SerenaConfig.from_config_file().with_headless_mode_overrides()
    legacy_cfg.tool_timeout = 0.4
    legacy_project = Project.load(empty_dir, serena_config=legacy_cfg)
    try:
        with pytest.raises(ValueError, match="Tool timeout must be at least 10 seconds"):
            legacy_project.create_language_server_manager()
    finally:
        legacy_project.shutdown(timeout=1.0)

    # 4. Effective REPL interface or non-single-project context leaves shared_lsp_startup as None
    repl_dir = _write_project(tmp_path / "repl_proj", name="repl_proj", languages=[], agent_interface="REPL")
    repl_owner = SharedLspStartup(on_startup_failure=lambda: True, startup_process_scope=recorder.scope)
    repl_factory = SerenaMCPFactory(transport="sse", context="ide", project=str(repl_dir))
    repl_factory.create_mcp_server(
        enable_web_dashboard=False,
        enable_gui_log_window=False,
        open_web_dashboard=False,
        tool_timeout=15.0,
        shared_lsp_startup=repl_owner,
    )
    assert repl_factory.agent is not None
    try:
        assert repl_factory.agent.shared_lsp_startup is None
    finally:
        repl_factory.agent.on_shutdown(timeout=1.0)

    multi_owner = SharedLspStartup(on_startup_failure=lambda: True, startup_process_scope=recorder.scope)
    multi_factory = SerenaMCPFactory(transport="sse", context="desktop-app", project=str(empty_dir))
    multi_factory.create_mcp_server(
        enable_web_dashboard=False,
        enable_gui_log_window=False,
        open_web_dashboard=False,
        tool_timeout=15.0,
        shared_lsp_startup=multi_owner,
    )
    assert multi_factory.agent is not None
    try:
        assert multi_factory.agent.shared_lsp_startup is None
    finally:
        multi_factory.agent.on_shutdown(timeout=1.0)


def test_single_snapshot_readiness_and_stopping_pre_enqueue_fence(
    tmp_path: Path,
    isolated_serena_env: tuple[Path, ExternalLspHarness],
) -> None:
    """STARTING->READY races never report unavailable, and READY->STOPPING blocks pre-enqueue while preserving enablement checks."""
    _, harness = isolated_serena_env
    harness.hold_initialize()
    project_dir = _write_project(tmp_path / "snapshot_proj", name="snapshot_proj")
    recorder = ScopeRecorder()
    owner = SharedLspStartup(
        on_startup_failure=lambda: True,
        startup_process_scope=recorder.scope,
    )

    async def exercise() -> None:
        factory = SerenaMCPFactory(transport="sse", context="ide", project=str(project_dir))
        mcp_server = factory.create_mcp_server(
            enable_web_dashboard=False,
            enable_gui_log_window=False,
            open_web_dashboard=False,
            tool_timeout=15.0,
            shared_lsp_startup=owner,
        )
        assert factory.agent is not None
        project = factory.agent.get_active_project_or_raise()

        async with _running_mcp_server(factory, mcp_server):
            owner.arm()
            harness.wait_for_initialize_received(timeout=4.0)

            observed_errors: list[str] = []
            observed_successes: list[dict[str, Any]] = []
            stop_probing = threading.Event()

            def probe_symbols_across_release() -> None:
                while not stop_probing.is_set():
                    try:
                        res = asyncio.run(mcp_server.call_tool("get_symbols_overview", {"relative_path": "app.py"}))
                        observed_successes.append(json.loads(_extract_tool_text(res)))
                    except ToolError as exc:
                        observed_errors.append(str(exc))

            probers = [threading.Thread(target=probe_symbols_across_release, daemon=True) for _ in range(3)]
            for t in probers:
                t.start()
            try:
                _wait_until(lambda: len(observed_errors) >= 3, timeout=2.0, description="initial STARTING errors")
                harness.release_initialize()
                _wait_until(
                    lambda: owner.state == SharedLspStartupState.READY and len(observed_successes) >= 1,
                    timeout=4.0,
                    description="READY transition under concurrent probing",
                )
            finally:
                stop_probing.set()
                for t in probers:
                    t.join(timeout=2.0)

            assert observed_errors
            for err in observed_errors:
                assert "Language servers are starting" in err
                assert "Language servers are unavailable" not in err
                assert "restart" not in err.lower()
            for payload in observed_successes:
                assert payload == {"Function": ["ready_symbol"]}

            assert owner.non_ready_error(project_name=project.project_name) is None
            assert owner.pre_enqueue_readiness_error("get_symbols_overview", active_project=project) is None

            # once STOPPING begins after READY, neither LSP nor memory calls may enqueue onto TaskExecutor
            owner.begin_shutdown()
            assert owner.state == SharedLspStartupState.STOPPING

            inactive_tool = factory.agent.get_tool_by_name("restart_language_server")
            with pytest.raises(Exception, match="Tool 'restart_language_server' is not active"):
                inactive_tool.apply_ex(catch_exceptions=False)

            with pytest.raises(ToolError, match="Language servers are unavailable"):
                await asyncio.wait_for(
                    mcp_server.call_tool("get_symbols_overview", {"relative_path": "app.py"}),
                    timeout=1.0,
                )
            with pytest.raises(ToolError, match="Language servers are unavailable"):
                await asyncio.wait_for(
                    mcp_server.call_tool("write_memory", {"memory_name": "after_stopping", "content": "nope"}),
                    timeout=1.0,
                )
            assert factory.agent.get_current_tasks() == []
            assert not (project_dir / ".serena" / "memories" / "after_stopping.md").exists()

    asyncio.run(exercise())
