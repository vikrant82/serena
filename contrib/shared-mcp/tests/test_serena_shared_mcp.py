"""Integration and behavioral tests for contrib/shared-mcp/serena-shared-mcp.py.

Exercises real subprocesses, temporary projects, git worktrees, POSIX FIFOs,
AF_UNIX sockets, and Serena's TaskExecutor without mocking our own code.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import errno
import importlib.util
import io
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any

import psutil
import pytest


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "serena-shared-mcp.py"
SERENA_PYTHON = Path(sys.executable)
FAKE_LSP_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fake_lsp_server.py"
SERENA_REPO_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SERENA_REV = "c83cfea5"
SLEEP_BIN = shutil.which("sleep") or "/bin/sleep"


def _load_shared_module() -> Any:
    """Import ``serena-shared-mcp.py`` in-process for direct unit/integration checks."""
    spec = importlib.util.spec_from_file_location("serena_shared_mcp", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _create_serena_project(root: Path, name: str = "test_proj") -> Path:
    """Create a minimal valid Serena project directory with ``.serena/project.yml``."""
    serena_dir = root / ".serena"
    serena_dir.mkdir(parents=True, exist_ok=True)
    (serena_dir / "project.yml").write_text(
        f'project_name: "{name}"\nlanguages: []\nencoding: "utf-8"\nincluded_optional_tools:\n  - read_file\n',
        encoding="utf-8",
    )
    (root / "hello.txt").write_text(f"hello from {name}\n", encoding="utf-8")
    return root


class MCPStdioClient:
    """Helper driving a real ``serena-shared-mcp.py`` client subprocess over stdio pipes."""

    def __init__(
        self,
        cwd: Path,
        env: dict[str, str],
        extra_args: list[str] | None = None,
        *,
        script_path: Path = SCRIPT_PATH,
    ) -> None:
        cmd = [
            str(SERENA_PYTHON),
            str(script_path),
            "start-mcp-server",
            "--context",
            "ide",
        ]
        if extra_args:
            cmd.extend(extra_args)

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._buf = bytearray()

    def send_json(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        raw = json.dumps(payload).encode("utf-8") + b"\n"
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()

    def read_message(self, timeout: float = 20.0) -> dict[str, Any]:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[:nl]).strip()
                del self._buf[: nl + 1]
                if line:
                    return json.loads(line.decode("utf-8"))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for MCP response; stderr={self.read_stderr_nonblock()}")
            readable, _, _ = select.select([fd], [], [], min(0.25, remaining))
            if not readable:
                if self.proc.poll() is not None and nl < 0:
                    raise EOFError(
                        f"Client exited with code {self.proc.returncode}; stderr={self.read_stderr_nonblock()}"
                    )
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError(
                    f"Client stdout EOF (returncode={self.proc.poll()}); stderr={self.read_stderr_nonblock()}"
                )
            self._buf.extend(chunk)

    def read_stderr_nonblock(self) -> str:
        if self.proc.stderr is None:
            return ""
        fd = self.proc.stderr.fileno()
        out = bytearray()
        while True:
            r, _, _ = select.select([fd], [], [], 0.0)
            if not r:
                break
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            out.extend(chunk)
        return out.decode("utf-8", errors="replace")

    def handshake(self, req_id: int = 1, timeout: float = 30.0) -> dict[str, Any]:
        self.send_json(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-mcp", "version": "1.0"},
                },
            }
        )
        resp = self.read_message(timeout=timeout)
        self.send_json({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        return resp

    def list_tools(self, req_id: int = 2) -> list[str]:
        self.send_json({"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}})
        resp = self.read_message()
        return [t["name"] for t in resp["result"]["tools"]]

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        req_id: int = 3,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        self.send_json(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        return self.read_message(timeout=timeout)

    def close_cleanly(self, timeout: float = 5.0) -> int:
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return self.proc.wait(timeout=2.0)

    def terminate_forcefully(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=2.0)
        except Exception:
            pass


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    """Provide isolated ``SERENA_HOME`` and ``SERENA_SHARED_STATE_DIR`` per test and clean up daemons."""
    serena_home = tmp_path / "serena_home"
    state_dir = tmp_path / "shared_state"
    serena_home.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("SERENA_HOME", str(serena_home))
    monkeypatch.setenv("SERENA_SHARED_STATE_DIR", str(state_dir))
    monkeypatch.setenv("SERENA_SHARED_IDLE_TIMEOUT", "15")

    env = os.environ.copy()
    env["SERENA_HOME"] = str(serena_home)
    env["SERENA_SHARED_STATE_DIR"] = str(state_dir)
    env["SERENA_SHARED_IDLE_TIMEOUT"] = "15"

    yield env

    # Teardown any remaining daemons spawned inside this test's isolated state_dir.
    mod = _load_shared_module()
    if state_dir.exists():
        for state_file in state_dir.glob("*/state.json"):
            mod.cleanup_stale_state(str(state_file))


def _read_single_state_file(state_dir: Path) -> dict[str, Any]:
    state_files = list(state_dir.glob("*/state.json"))
    assert len(state_files) == 1, f"Expected 1 state.json, found {state_files}"
    return json.loads(state_files[0].read_text(encoding="utf-8"))


def test_concurrent_starts_same_project_and_subdirs_share_single_daemon(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Concurrent clients from root, subdir, and symlink share one daemon and complete handshakes."""
    proj = _create_serena_project(tmp_path / "proj_shared", "proj_shared")
    subdir = proj / "nested" / "pkg"
    subdir.mkdir(parents=True)
    symlink_dir = tmp_path / "proj_symlink"
    symlink_dir.symlink_to(proj)

    cwds = [proj, subdir, symlink_dir, proj]
    barrier = threading.Barrier(len(cwds))

    def start_and_handshake(idx: int) -> tuple[list[str], str]:
        barrier.wait(timeout=10.0)
        client = MCPStdioClient(cwds[idx], isolated_env)
        try:
            init_resp = client.handshake(req_id=10 + idx)
            assert "result" in init_resp
            tools = client.list_tools(req_id=20 + idx)
            if idx == 0:
                client.call_tool(
                    "write_memory",
                    {"memory_name": "shared_note", "content": "shared-across-clients"},
                    req_id=30,
                )
            read_resp = client.call_tool(
                "read_file",
                {"relative_path": "hello.txt"},
                req_id=40 + idx,
            )
            text = json.dumps(read_resp)
            return tools, text
        finally:
            rc = client.close_cleanly()
            assert rc == 0

    with ThreadPoolExecutor(max_workers=len(cwds)) as pool:
        results = list(pool.map(start_and_handshake, range(len(cwds))))

    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])
    state = _read_single_state_file(state_dir)
    assert os.path.realpath(state["project_root"]) == os.path.realpath(proj)

    for tools, text in results:
        assert "read_file" in tools
        assert "activate_project" not in tools
        assert "remove_project" not in tools
        assert "hello from proj_shared" in text

    # Verify memory written by client 0 is immediately readable by a subsequent client on the same daemon.
    verify_client = MCPStdioClient(subdir, isolated_env)
    try:
        verify_client.handshake()
        mem_resp = verify_client.call_tool(
            "read_memory",
            {"memory_name": "shared_note"},
            req_id=99,
        )
        assert "shared-across-clients" in json.dumps(mem_resp)
        state_after = _read_single_state_file(state_dir)
        assert state_after["daemon_pid"] == state["daemon_pid"]
    finally:
        assert verify_client.close_cleanly() == 0


def test_different_projects_and_git_worktrees_are_strictly_isolated(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Separate projects and git worktrees of the same repo run isolated daemons with pinned roots."""
    repo_main = _create_serena_project(tmp_path / "repo_main", "repo_main")
    subprocess.run(["git", "init"], cwd=repo_main, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_main, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        cwd=repo_main,
        check=True,
        capture_output=True,
    )

    repo_wt = tmp_path / "repo_worktree"
    subprocess.run(
        ["git", "worktree", "add", "-b", "wt-branch", str(repo_wt)],
        cwd=repo_main,
        check=True,
        capture_output=True,
    )
    # Confirm .git in worktree is a file, not a directory.
    assert (repo_wt / ".git").is_file()
    (repo_wt / "hello.txt").write_text("hello from worktree\n", encoding="utf-8")

    other_proj = _create_serena_project(tmp_path / "other_proj", "other_proj")

    c_main = MCPStdioClient(repo_main, isolated_env)
    c_wt = MCPStdioClient(repo_wt, isolated_env)
    c_other = MCPStdioClient(other_proj, isolated_env)
    try:
        c_main.handshake()
        c_wt.handshake()
        c_other.handshake()

        r_main = json.dumps(c_main.call_tool("read_file", {"relative_path": "hello.txt"}))
        r_wt = json.dumps(c_wt.call_tool("read_file", {"relative_path": "hello.txt"}))
        r_other = json.dumps(c_other.call_tool("read_file", {"relative_path": "hello.txt"}))

        assert "hello from repo_main" in r_main
        assert "hello from worktree" in r_wt
        assert "hello from other_proj" in r_other

        state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])
        states = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in state_dir.glob("*/state.json")
        ]
        assert len(states) == 3
        pids = {s["daemon_pid"] for s in states}
        roots = {os.path.realpath(s["project_root"]) for s in states}
        assert len(pids) == 3
        assert roots == {
            os.path.realpath(repo_main),
            os.path.realpath(repo_wt),
            os.path.realpath(other_proj),
        }
    finally:
        c_main.close_cleanly()
        c_wt.close_cleanly()
        c_other.close_cleanly()


def test_private_socket_permissions_and_long_state_dir_fallback(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Verify 0700 dir / 0600 socket permissions, short socket fallback <=100 bytes, and symlink rejection."""
    mod = _load_shared_module()

    # 1. Symlinked state directory must fail closed.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir(mode=0o700)
    symlink_state = tmp_path / "symlink_state"
    symlink_state.symlink_to(real_dir)
    with pytest.raises(mod.SecurityValidationError):
        mod.ensure_private_dir(str(symlink_state))

    # 2. Extremely long SERENA_SHARED_STATE_DIR triggers short /tmp/srn-<uid> socket fallback.
    deep_state_dir = tmp_path / ("deep_" + "x" * 95) / "shared_state"
    env = isolated_env.copy()
    env["SERENA_SHARED_STATE_DIR"] = str(deep_state_dir)

    proj = _create_serena_project(tmp_path / "proj_perms", "proj_perms")
    client = MCPStdioClient(proj, env)
    try:
        client.handshake()
        state = _read_single_state_file(deep_state_dir)
        sock_path = state["socket_path"]
        assert len(sock_path.encode("utf-8")) <= 100
        assert sock_path.startswith(f"/tmp/srn-{os.getuid()}/")

        sock_stat = os.lstat(sock_path)
        assert stat.S_ISSOCK(sock_stat.st_mode)
        assert stat.S_IMODE(sock_stat.st_mode) == 0o600
        assert sock_stat.st_uid == os.getuid()

        parent_stat = os.lstat(os.path.dirname(sock_path))
        assert stat.S_ISDIR(parent_stat.st_mode)
        assert stat.S_IMODE(parent_stat.st_mode) == 0o700
        assert parent_stat.st_uid == os.getuid()
    finally:
        client.close_cleanly()
        for sf in deep_state_dir.glob("*/state.json"):
            mod.cleanup_stale_state(str(sf))


def test_non_project_cwd_falls_back_to_stock_serena() -> None:
    """Outside any .git or .serena/project.yml ancestor, stock unshared Serena runs with activate_project."""
    # Create a temp directory in /tmp where no ancestor has .git or .serena/project.yml.
    mod = _load_shared_module()
    base_tmp = Path("/tmp") / f"serena_no_proj_test_{os.getpid()}"
    serena_home = base_tmp / "serena_home"
    state_dir = base_tmp / "shared_state"
    work_dir = base_tmp / "empty_workspace"
    work_dir.mkdir(parents=True, exist_ok=True)
    serena_home.mkdir(parents=True, exist_ok=True)

    assert mod.find_canonical_project_root(str(work_dir)) is None

    env = os.environ.copy()
    env["SERENA_HOME"] = str(serena_home)
    env["SERENA_SHARED_STATE_DIR"] = str(state_dir)

    client = MCPStdioClient(work_dir, env)
    try:
        client.handshake()
        tools = client.list_tools()
        assert "activate_project" in tools
        assert not state_dir.exists() or list(state_dir.glob("*/state.json")) == []
    finally:
        client.terminate_forcefully()
        import shutil

        shutil.rmtree(base_tmp, ignore_errors=True)


def test_activation_failure_and_incompatible_api_fail_closed(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Invalid project, non-single-project context, or incompatible API must fail closed before serving."""
    # 1. Forced runtime API incompatibility fails closed with exit code 2.
    proj = _create_serena_project(tmp_path / "proj_compat", "proj_compat")
    incompat_env = isolated_env.copy()
    incompat_env["SERENA_SHARED_FORCE_INCOMPATIBLE"] = "1"
    proc = subprocess.run(
        [str(SERENA_PYTHON), str(SCRIPT_PATH), "start-mcp-server", "--context", "ide"],
        cwd=str(proj),
        env=incompat_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 2
    assert "RuntimeCompatibilityError" in proc.stderr or "Forced incompatibility" in proc.stderr

    # 2. Non-existent explicit --project fails closed without binding a socket.
    bad_proj_proc = subprocess.run(
        [
            str(SERENA_PYTHON),
            str(SCRIPT_PATH),
            "start-mcp-server",
            "--context",
            "ide",
            "--project",
            str(tmp_path / "does_not_exist"),
        ],
        cwd=str(proj),
        env=isolated_env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_proj_proc.returncode != 0

    # 3. Context that is not single-project (desktop-app keeps activate_project enabled) fails closed.
    multi_ctx_proc = subprocess.run(
        [
            str(SERENA_PYTHON),
            str(SCRIPT_PATH),
            "start-mcp-server",
            "--context",
            "desktop-app",
        ],
        cwd=str(proj),
        env=isolated_env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert multi_ctx_proc.returncode != 0
    assert "single-project" in multi_ctx_proc.stderr or "failed to start" in multi_ctx_proc.stderr


def _wait_until_fifo_has_reader(fifo_path: Path, timeout: float = 10.0) -> int:
    """Open ``fifo_path`` with ``O_WRONLY | O_NONBLOCK`` to detect when the daemon reader has opened it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            fd = os.open(str(fifo_path), os.O_WRONLY | os.O_NONBLOCK)
            return fd
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                time.sleep(0.02)
                continue
            raise
    raise TimeoutError(f"Timed out waiting for reader on FIFO {fifo_path}")


def test_timeout_containment_prevents_task_overlap_and_drops_clients(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """When a running tool times out, queued task 2 NEVER executes and daemon fail-stops without blocking."""
    proj = _create_serena_project(tmp_path / "proj_timeout", "proj_timeout")
    fifo_path = proj / "hung_fifo.txt"
    os.mkfifo(fifo_path)

    c1 = MCPStdioClient(proj, isolated_env, extra_args=["--tool-timeout", "0.4"])
    c2 = MCPStdioClient(proj, isolated_env, extra_args=["--tool-timeout", "0.4"])
    writer_fd: int | None = None
    try:
        c1.handshake(req_id=1)
        c2.handshake(req_id=2)

        # Client 1 triggers ReadFileTool on the blocking POSIX FIFO.
        c1.send_json(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "read_file", "arguments": {"relative_path": "hung_fifo.txt"}},
            }
        )
        # Wait until ReadFileTool is actively blocked inside open()/read() on the TaskExecutor thread.
        writer_fd = _wait_until_fifo_has_reader(fifo_path)

        # Client 2 queues a write_memory call behind Client 1's running task.
        c2.send_json(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "write_memory",
                    "arguments": {"memory_name": "must_never_run", "content": "overlap_bug"},
                },
            }
        )

        # Keep writer_fd open without writing so the FIFO reader remains hung past the 0.4s tool timeout.
        # Both clients must disconnect and exit non-zero quickly (non-blocking containment!).
        rc1 = c1.proc.wait(timeout=5.0)
        rc2 = c2.proc.wait(timeout=5.0)
        assert rc1 != 0
        assert rc2 != 0

        # Prove Task 2 NEVER executed concurrently after Task 1 timed out.
        memories_dir = proj / ".serena" / "memories"
        assert not (memories_dir / "must_never_run.md").exists()
    finally:
        if writer_fd is not None:
            try:
                os.close(writer_fd)
            except OSError:
                pass
        c1.terminate_forcefully()
        c2.terminate_forcefully()


def test_cancellation_containment_prevents_task_overlap(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Cancelling an active tool call or task future NEVER allows a queued task to execute concurrently."""
    # Part A: Direct TaskExecutor verification proving future.cancel() (wait_until_done()==True) never overlaps.
    mod = _load_shared_module()
    import serena.task_executor as task_executor_mod

    fail_stop_events: list[str] = []
    task1_started = threading.Event()
    task1_release = threading.Event()
    task2_executed = threading.Event()

    class DummyController:
        poisoned = False
        shutting_down = False

        def trigger_fail_stop(self, reason: str) -> None:
            self.poisoned = True
            fail_stop_events.append(reason)

        def write_state(self) -> None:
            pass

    dummy_ctrl = DummyController()
    mod.install_strict_task_executor_guards(dummy_ctrl)
    executor = task_executor_mod.TaskExecutor("TestCancelNoOverlap")

    def blocking_task_1() -> str:
        task1_started.set()
        task1_release.wait(timeout=5.0)
        return "t1"

    def queued_task_2() -> str:
        task2_executed.set()
        return "t2"

    t1 = executor.issue_task(blocking_task_1, name="t1", timeout=10.0)
    t2 = executor.issue_task(queued_task_2, name="t2", timeout=10.0)
    assert task1_started.wait(timeout=2.0)

    # Directly cancel t1's future while blocking_task_1 is still running.
    # In stock Serena, wait_until_done() returns True on CancelledError and starts t2!
    t1.cancel()
    assert t1.wait_until_done() is True

    deadline = time.monotonic() + 2.0
    while not fail_stop_events and time.monotonic() < deadline:
        time.sleep(0.02)

    assert len(fail_stop_events) == 1
    assert not task2_executed.is_set()
    assert t2 is not None
    task1_release.set()

    # Part B: End-to-end daemon test where Client 1 disconnects/cancels mid-tool-call while Client 2 is queued.
    proj = _create_serena_project(tmp_path / "proj_cancel", "proj_cancel")
    fifo_path = proj / "cancel_fifo.txt"
    os.mkfifo(fifo_path)

    c1 = MCPStdioClient(proj, isolated_env, extra_args=["--tool-timeout", "30"])
    c2 = MCPStdioClient(proj, isolated_env, extra_args=["--tool-timeout", "30"])
    writer_fd: int | None = None
    try:
        c1.handshake(req_id=1)
        c2.handshake(req_id=2)

        c1.send_json(
            {
                "jsonrpc": "2.0",
                "id": 100,
                "method": "tools/call",
                "params": {"name": "read_file", "arguments": {"relative_path": "cancel_fifo.txt"}},
            }
        )
        writer_fd = _wait_until_fifo_has_reader(fifo_path)

        # Queue Task 2 from Client 2 while Task 1 is blocked on cancel_fifo.txt.
        c2.send_json(
            {
                "jsonrpc": "2.0",
                "id": 200,
                "method": "tools/call",
                "params": {
                    "name": "write_memory",
                    "arguments": {"memory_name": "cancel_overlap_check", "content": "forbidden"},
                },
            }
        )
        time.sleep(0.1)

        # Client 1 sends notifications/cancelled AND disconnects abruptly while Task 1 is still blocked.
        c1.send_json(
            {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 100, "reason": "user cancelled"},
            }
        )
        c1.terminate_forcefully()

        # Daemon must trigger immediate non-blocking containment and drop Client 2 without running Task 2.
        rc2 = c2.proc.wait(timeout=5.0)
        assert rc2 != 0
        assert not (proj / ".serena" / "memories" / "cancel_overlap_check.md").exists()
    finally:
        if writer_fd is not None:
            try:
                os.close(writer_fd)
            except OSError:
                pass
        c1.terminate_forcefully()
        c2.terminate_forcefully()


def test_crash_sigkill_reaps_separately_grouped_descendants_and_recovers(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """SIGKILL of daemon reaps start_new_session=True child process groups and recovers on next start."""
    proj = _create_serena_project(tmp_path / "proj_crash", "proj_crash")
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])

    c1 = MCPStdioClient(proj, isolated_env)
    grouped_child: subprocess.Popen[bytes] | None = None
    try:
        c1.handshake()
        state_files = list(state_dir.glob("*/state.json"))
        assert len(state_files) == 1
        state_file = state_files[0]
        state = json.loads(state_file.read_text(encoding="utf-8"))
        old_daemon_pid = int(state["daemon_pid"])

        # Spawn a separately grouped descendant (start_new_session=True -> pgid == pid, matching solidlsp)
        # and register it in the daemon's state.json to verify the crash reaper + stale cleanup reaps it.
        grouped_child = subprocess.Popen(
            [str(SERENA_PYTHON), "-c", "import time; time.sleep(120)"],
            start_new_session=True,
        )
        child_pid = grouped_child.pid
        child_pgid = os.getpgid(child_pid)
        assert child_pgid == child_pid
        child_ct = psutil.Process(child_pid).create_time()

        state["children"].append(
            {"pid": child_pid, "pgid": child_pgid, "create_time": child_ct}
        )
        state_file.write_text(json.dumps(state), encoding="utf-8")

        # SIGKILL the daemon abruptly.
        os.kill(old_daemon_pid, signal.SIGKILL)

        # Client 1 must exit non-zero without silent reconnect.
        rc1 = c1.proc.wait(timeout=5.0)
        assert rc1 != 0

        # Wait briefly for the lifelink pipe reaper sidecar (or next client) to reap the grouped child.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not psutil.pid_exists(child_pid) or grouped_child.poll() is not None:
                break
            time.sleep(0.05)

        # Start a new client in the same project and verify clean recovery.
        c2 = MCPStdioClient(proj, isolated_env)
        try:
            c2.handshake()
            resp = c2.call_tool("read_file", {"relative_path": "hello.txt"})
            assert "hello from proj_crash" in json.dumps(resp)
            new_state = _read_single_state_file(state_dir)
            assert int(new_state["daemon_pid"]) != old_daemon_pid
            assert not psutil.pid_exists(child_pid) or grouped_child.poll() is not None
        finally:
            assert c2.close_cleanly() == 0
    finally:
        if grouped_child is not None and grouped_child.poll() is None:
            try:
                grouped_child.kill()
                grouped_child.wait(timeout=1.0)
            except Exception:
                pass
        c1.terminate_forcefully()


def test_split_and_coalesced_multibyte_unicode_frames(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Split multi-byte UTF-8 codepoints and coalesced newline frames decode without corruption."""
    proj = _create_serena_project(tmp_path / "proj_unicode", "proj_unicode")
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])

    bootstrap = MCPStdioClient(proj, isolated_env)
    try:
        bootstrap.handshake()
        state = _read_single_state_file(state_dir)
        sock_path = state["socket_path"]

        raw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw_sock.settimeout(10.0)
        raw_sock.connect(sock_path)
        try:
            init_req = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "raw-unicode-client", "version": "1.0"},
                        },
                    }
                ).encode("utf-8")
                + b"\n"
            )
            raw_sock.sendall(init_req)

            buf = bytearray()

            def recv_line() -> dict[str, Any]:
                while True:
                    nl = buf.find(b"\n")
                    if nl >= 0:
                        line = bytes(buf[:nl])
                        del buf[: nl + 1]
                        if line.strip():
                            return json.loads(line.decode("utf-8"))
                    chunk = raw_sock.recv(65536)
                    if not chunk:
                        raise EOFError("Socket closed early")
                    buf.extend(chunk)

            init_resp = recv_line()
            assert init_resp["id"] == 1

            # Build a write_memory request containing multi-byte UTF-8 characters (4-byte 🚀, 3-byte 日本語, 2-byte é)
            # and split the raw bytes right in the middle of the 4-byte 🚀 (\xf0\x9f\x9a\x80).
            unicode_text = "Café 🚀 日本語 नमस्ते"
            write_req_bytes = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "write_memory",
                            "arguments": {"memory_name": "unicode_mem", "content": unicode_text},
                        },
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                + b"\n"
            )
            rocket_bytes = "🚀".encode("utf-8")
            split_pos = write_req_bytes.index(rocket_bytes) + 2  # Mid-codepoint!

            init_notif = (
                json.dumps(
                    {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
                ).encode("utf-8")
                + b"\n"
            )
            raw_sock.sendall(init_notif + write_req_bytes[:split_pos])
            time.sleep(0.05)
            raw_sock.sendall(write_req_bytes[split_pos:])

            write_resp = recv_line()
            assert write_resp["id"] == 2

            # Now send two complete JSON-RPC requests coalesced into a single sendall() call.
            req_read = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "read_memory", "arguments": {"memory_name": "unicode_mem"}},
                }
            ).encode("utf-8")
            req_list = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "list_memories", "arguments": {}},
                }
            ).encode("utf-8")
            raw_sock.sendall(req_read + b"\n" + req_list + b"\n")

            resp3 = recv_line()
            resp4 = recv_line()
            by_id = {resp3["id"]: resp3, resp4["id"]: resp4}
            assert unicode_text in json.dumps(by_id[3], ensure_ascii=False)
            assert "unicode_mem" in json.dumps(by_id[4], ensure_ascii=False)
        finally:
            raw_sock.close()
    finally:
        bootstrap.close_cleanly()


def test_idle_shutdown_and_attach_race(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Daemon stays alive for attach within idle grace, shuts down cleanly after idle timeout, and handles boundary attach."""
    proj = _create_serena_project(tmp_path / "proj_idle", "proj_idle")
    env = isolated_env.copy()
    env["SERENA_SHARED_IDLE_TIMEOUT"] = "0.6"
    state_dir = Path(env["SERENA_SHARED_STATE_DIR"])

    c1 = MCPStdioClient(proj, env, extra_args=["--idle-timeout", "0.6"])
    c1.handshake()
    state1 = _read_single_state_file(state_dir)
    pid1 = int(state1["daemon_pid"])
    assert c1.close_cleanly() == 0

    # Attach within grace window (0.1s < 0.6s): must reuse pid1.
    time.sleep(0.1)
    c2 = MCPStdioClient(proj, env, extra_args=["--idle-timeout", "0.6"])
    c2.handshake()
    state2 = _read_single_state_file(state_dir)
    assert int(state2["daemon_pid"]) == pid1
    assert c2.close_cleanly() == 0

    # Wait past idle timeout (0.6s) and verify daemon shuts down and cleans up state.json and socket.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if not list(state_dir.glob("*/state.json")) and not psutil.pid_exists(pid1):
            break
        time.sleep(0.05)

    assert list(state_dir.glob("*/state.json")) == []

    # Attach again after idle shutdown: must seamlessly spawn a fresh daemon and serve requests.
    c3 = MCPStdioClient(proj, env, extra_args=["--idle-timeout", "0.6"])
    try:
        c3.handshake()
        resp = c3.call_tool("read_file", {"relative_path": "hello.txt"})
        assert "hello from proj_idle" in json.dumps(resp)
    finally:
        assert c3.close_cleanly() == 0


def test_git_worktree_shares_main_memories_and_inherits_project_config(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Linked git worktrees keep isolated code roots while seeding project.yml and routing memories to the main checkout."""
    repo_main = _create_serena_project(tmp_path / "repo_main", "repo_main")
    (repo_main / ".serena" / ".gitignore").write_text("cache/\n", encoding="utf-8")
    main_memories = repo_main / ".serena" / "memories"
    main_memories.mkdir(parents=True, exist_ok=True)
    (main_memories / "core.md").write_text("# Core\nfrom main checkout\n", encoding="utf-8")
    (repo_main / ".gitignore").write_text(".serena/\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=repo_main, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_main, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        cwd=repo_main,
        check=True,
        capture_output=True,
    )

    repo_wt = tmp_path / "repo_wt"
    subprocess.run(
        ["git", "worktree", "add", "-b", "wt-mem", str(repo_wt)],
        cwd=repo_main,
        check=True,
        capture_output=True,
    )
    assert not (repo_wt / ".serena" / "project.yml").exists()
    (repo_wt / "hello.txt").write_text("hello from worktree\n", encoding="utf-8")

    c_wt = MCPStdioClient(repo_wt, isolated_env)
    try:
        c_wt.handshake()

        # project.yml should be seeded from main checkout into the worktree (preserving main settings).
        wt_yml = (repo_wt / ".serena" / "project.yml").read_text(encoding="utf-8")
        assert 'project_name: "repo_main"' in wt_yml
        assert "read_file" in wt_yml

        # Code reads still target the worktree's own files.
        r_file = json.dumps(c_wt.call_tool("read_file", {"relative_path": "hello.txt"}))
        assert "hello from worktree" in r_file

        # Memories are read from and written to the main checkout, not trapped in the worktree.
        r_list = json.dumps(c_wt.call_tool("list_memories", {}))
        assert "core" in r_list

        r_read = json.dumps(c_wt.call_tool("read_memory", {"memory_name": "core"}))
        assert "from main checkout" in r_read

        wt_write_err, _ = _extract_mcp_tool_text(
            c_wt.call_tool(
                "write_memory",
                {"memory_name": "wt_note", "content": "written from worktree\n"},
            )
        )
        assert wt_write_err is False
        wt_fm, wt_body = _split_memory_frontmatter(
            (main_memories / "wt_note.md").read_text(encoding="utf-8")
        )
        assert "updated" in wt_fm and wt_fm["updated"]
        assert wt_body == "written from worktree\n"
        assert not (repo_wt / ".serena" / "memories" / "wt_note.md").exists()
    finally:
        c_wt.close_cleanly()


def _wait_until_condition(predicate: Any, timeout: float = 5.0, description: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise TimeoutError(f"Timed out waiting for {description}")


def _configure_isolated_python_lsp(
    serena_home: Path,
    lsp_cmd: list[str],
) -> None:
    """Write an isolated ``serena_config.yml`` configuring ``ls_base_cmd`` for Python."""
    serena_home.mkdir(parents=True, exist_ok=True)
    cmd_json = json.dumps(lsp_cmd)
    (serena_home / "serena_config.yml").write_text(
        "projects: []\n"
        "web_dashboard: false\n"
        "gui_log_window: false\n"
        "agent_interface: tools\n"
        'trusted_project_path_patterns:\n  - "**"\n'
        f"ls_specific_settings:\n  python:\n    ls_base_cmd: {cmd_json}\n",
        encoding="utf-8",
    )


def _create_python_serena_project(root: Path, name: str) -> Path:
    """Create a minimal Serena project configured with ``python`` language server."""
    serena_dir = root / ".serena"
    serena_dir.mkdir(parents=True, exist_ok=True)
    (serena_dir / "project.yml").write_text(
        f'project_name: "{name}"\n'
        "languages:\n  - python\n"
        'encoding: "utf-8"\n'
        "included_optional_tools:\n  - read_file\n",
        encoding="utf-8",
    )
    (root / "hello.py").write_text("x = 1\n", encoding="utf-8")
    (root / "hello.txt").write_text(f"hello from {name}\n", encoding="utf-8")
    return root


def test_pending_startup_cleanup_blocks_same_key_only(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Unverified startup group descendants or unresolved spawns block only that key until cleanup is verified."""
    import fcntl

    mod = _load_shared_module()
    serena_home = Path(isolated_env["SERENA_HOME"])
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])

    # External LSP spawns a surviving group descendant and exits when gated, exercising the real
    # daemon startup_process_scope + finish_lsp_startup_failure containment without live-file edits.
    lsp_ctrl = tmp_path / "lsp_ctrl"
    lsp_ctrl.mkdir(parents=True, exist_ok=True)
    lsp_script = tmp_path / "failing_descendant_lsp.py"
    lsp_script.write_text(
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "ctrl = Path(sys.argv[1])\n"
        "if (ctrl / 'fail_with_descendant').exists():\n"
        "    desc = subprocess.Popen(\n"
        "        [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "    )\n"
        "    (ctrl / 'desc_ready.json').write_text(json.dumps({'leader_pid': os.getpid(), 'desc_pid': desc.pid}), encoding='utf-8')\n"
        "    deadline = time.monotonic() + 15.0\n"
        "    while time.monotonic() < deadline and not (ctrl / 'exit_leader').exists():\n"
        "        time.sleep(0.02)\n"
        "    raise SystemExit(1)\n"
        "while sys.stdin.buffer.read(1):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (lsp_ctrl / "fail_with_descendant").write_text("1", encoding="utf-8")
    _configure_isolated_python_lsp(
        serena_home,
        [str(SERENA_PYTHON), "-u", str(lsp_script), str(lsp_ctrl)],
    )

    proj_a = _create_python_serena_project(tmp_path / "proj_cleanup_a", "proj_cleanup_a")
    proj_b = _create_serena_project(tmp_path / "proj_cleanup_b", "proj_cleanup_b")

    c1 = MCPStdioClient(proj_a, isolated_env)
    desc_pid: int | None = None
    state_file: Path | None = None
    try:
        c1.handshake()
        _wait_until_condition(
            (lsp_ctrl / "desc_ready.json").exists,
            timeout=10.0,
            description="external LSP descendant spawn",
        )
        ids = json.loads((lsp_ctrl / "desc_ready.json").read_text(encoding="utf-8"))
        desc_pid = int(ids["desc_pid"])
        assert psutil.pid_exists(desc_pid)

        state_files = list(state_dir.glob("*/state.json"))
        assert len(state_files) == 1
        state_file = state_files[0]
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert state.get("shared_lsp_startup") is True
        old_daemon_pid = int(state["daemon_pid"])
        old_daemon_ct = float(state["daemon_create_time"])
        sock_path = str(state["socket_path"])

        # Trigger leader exit; daemon sees startup failure with surviving group descendant, enters
        # containment, drops client c1, unlinks m.sock, and retains marked state.json cleanly.
        (lsp_ctrl / "exit_leader").write_text("1", encoding="utf-8")
        assert c1.proc.wait(timeout=10.0) != 0
        _wait_until_condition(
            lambda: not psutil.pid_exists(old_daemon_pid) and not os.path.exists(sock_path),
            timeout=5.0,
            description="daemon containment exit and socket unlink",
        )

        assert psutil.pid_exists(desc_pid)
        assert state_file.exists()

        # Same-key attach must fail closed with project + exact state path and preserve state.json.
        refused = subprocess.run(
            [str(SERENA_PYTHON), str(SCRIPT_PATH), "start-mcp-server", "--context", "ide"],
            cwd=str(proj_a),
            env=isolated_env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert refused.returncode == 2
        assert "Previous Serena startup cleanup is not verified" in refused.stderr
        assert os.path.realpath(proj_a) in refused.stderr
        assert str(state_file) in refused.stderr
        assert state_file.exists()
        assert psutil.pid_exists(desc_pid)

        # Unrelated project key must start and serve normally without waiting on proj_a.
        c_other = MCPStdioClient(proj_b, isolated_env)
        try:
            c_other.handshake()
            other_resp = c_other.call_tool("read_file", {"relative_path": "hello.txt"})
            assert "hello from proj_cleanup_b" in json.dumps(other_resp)
        finally:
            assert c_other.close_cleanly() == 0
        other_state_files = [p for p in state_dir.glob("*/state.json") if p != state_file]
        for p in other_state_files:
            assert mod.cleanup_stale_state(str(p)) is True

        # Switch external LSP to healthy passive mode, terminate surviving descendant, and verify attach recovers.
        (lsp_ctrl / "fail_with_descendant").unlink(missing_ok=True)
        os.kill(desc_pid, signal.SIGKILL)
        _wait_until_condition(
            lambda: not psutil.pid_exists(desc_pid),
            timeout=5.0,
            description="descendant exit",
        )

        c_recovered = MCPStdioClient(proj_a, isolated_env)
        try:
            c_recovered.handshake()
            mem_resp = c_recovered.call_tool(
                "write_memory",
                {"memory_name": "recovered_ok", "content": "recovered after cleanup\n"},
            )
            assert "error" not in mem_resp
            recovered_state = json.loads(state_file.read_text(encoding="utf-8"))
            assert int(recovered_state["daemon_pid"]) != old_daemon_pid
        finally:
            assert c_recovered.close_cleanly() == 0

        lock_file = state_file.parent / "daemon.lock"
        with open(lock_file, "w+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            assert mod.cleanup_stale_state(str(state_file)) is True
            assert not state_file.exists()

            # Exercise an unresolved in-flight startup spawn obligation via offline persisted state under daemon.lock.
            unresolved_state = {
                "instance_key": state["instance_key"],
                "daemon_pid": old_daemon_pid,
                "daemon_create_time": old_daemon_ct - 120.0,
                "project_root": os.path.realpath(proj_a),
                "context": "ide",
                "socket_path": sock_path,
                "shared_lsp_startup": True,
                "children": [],
                "startup_children": [],
                "pending_startup_spawns": [
                    {
                        "reservation_id": 1,
                        "daemon_pid": old_daemon_pid,
                        "daemon_create_time": old_daemon_ct - 120.0,
                    }
                ],
            }
            state_file.write_text(json.dumps(unresolved_state), encoding="utf-8")
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

        refused_unresolved = subprocess.run(
            [str(SERENA_PYTHON), str(SCRIPT_PATH), "start-mcp-server", "--context", "ide"],
            cwd=str(proj_a),
            env=isolated_env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert refused_unresolved.returncode == 2
        assert "Previous Serena startup cleanup is not verified" in refused_unresolved.stderr
        assert os.path.realpath(proj_a) in refused_unresolved.stderr
        assert str(state_file) in refused_unresolved.stderr
        surviving_unresolved = json.loads(state_file.read_text(encoding="utf-8"))
        assert len(surviving_unresolved["pending_startup_spawns"]) == 1
    finally:
        c1.terminate_forcefully()
        if desc_pid is not None and psutil.pid_exists(desc_pid):
            try:
                os.kill(desc_pid, signal.SIGKILL)
            except OSError:
                pass
        if state_file is not None and state_file.exists():
            state_file.unlink(missing_ok=True)


def test_old_reaper_does_not_remove_replacement_state(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """A delayed reaper from a departed generation never unlinks replacement state or signals unrelated processes."""
    proj_live = _create_serena_project(tmp_path / "proj_reaper_live", "proj_reaper_live")
    proj_stale = _create_serena_project(tmp_path / "proj_reaper_stale", "proj_reaper_stale")
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])

    unrelated_proc = subprocess.Popen(
        [str(SERENA_PYTHON), "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    unrelated_ct = psutil.Process(unrelated_proc.pid).create_time()
    unrelated_pgid = os.getpgid(unrelated_proc.pid)

    c_live = MCPStdioClient(proj_live, isolated_env)
    stale_state_file: Path | None = None
    try:
        c_live.handshake()
        state_files = list(state_dir.glob("*/state.json"))
        assert len(state_files) == 1
        live_state_file = state_files[0]
        live_lock_file = live_state_file.parent / "daemon.lock"
        live_state = json.loads(live_state_file.read_text(encoding="utf-8"))
        live_pid = int(live_state["daemon_pid"])
        live_sock = str(live_state["socket_path"])

        # Run a real --reaper sidecar carrying an older generation identity (even colliding with unrelated_proc.pid
        # at a stale create_time) after the replacement daemon already owns state.json and m.sock.
        read_fd, write_fd = os.pipe()
        reaper_proc = subprocess.Popen(
            [
                str(SERENA_PYTHON),
                str(SCRIPT_PATH),
                "--reaper",
                "--state-file",
                str(live_state_file),
                "--lock-file",
                str(live_lock_file),
                "--daemon-pid",
                str(unrelated_proc.pid),
                "--daemon-create-time",
                repr(unrelated_ct - 300.0),
                "--pipe-fd",
                str(read_fd),
            ],
            pass_fds=(read_fd,),
            start_new_session=True,
        )
        os.close(read_fd)
        os.close(write_fd)
        assert reaper_proc.wait(timeout=5.0) == 0

        # Replacement state, socket, daemon, and unrelated process must all remain untouched.
        assert live_state_file.exists()
        assert os.path.exists(live_sock)
        after_state = json.loads(live_state_file.read_text(encoding="utf-8"))
        assert int(after_state["daemon_pid"]) == live_pid
        assert unrelated_proc.poll() is None
        resp = c_live.call_tool("read_file", {"relative_path": "hello.txt"})
        assert "hello from proj_reaper_live" in json.dumps(resp)

        # Also verify stale daemon_pid / startup_children PID+PGID collision with mismatched create_time
        # never signals unrelated_proc during admission cleanup on another key.
        mod = _load_shared_module()
        version = mod.verify_client_fast_version()
        stale_key, _, stale_state_path, stale_sock = mod.resolve_instance_paths(
            version=version,
            context_name="ide",
            modes=(),
            real_project_root=os.path.realpath(proj_stale),
        )
        stale_state_file = Path(stale_state_path)
        stale_state_file.write_text(
            json.dumps(
                {
                    "instance_key": stale_key,
                    "daemon_pid": unrelated_proc.pid,
                    "daemon_create_time": unrelated_ct - 300.0,
                    "project_root": os.path.realpath(proj_stale),
                    "context": "ide",
                    "socket_path": stale_sock,
                    "shared_lsp_startup": True,
                    "children": [
                        {
                            "pid": unrelated_proc.pid,
                            "pgid": unrelated_pgid,
                            "create_time": unrelated_ct - 300.0,
                            "own_group": True,
                            "startup_owned": True,
                        }
                    ],
                    "startup_children": [
                        {
                            "pid": unrelated_proc.pid,
                            "pgid": unrelated_pgid,
                            "create_time": unrelated_ct - 300.0,
                            "own_group": True,
                            "startup_owned": True,
                        }
                    ],
                    "pending_startup_spawns": [],
                }
            ),
            encoding="utf-8",
        )

        refused_stale = subprocess.run(
            [str(SERENA_PYTHON), str(SCRIPT_PATH), "start-mcp-server", "--context", "ide"],
            cwd=str(proj_stale),
            env=isolated_env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert refused_stale.returncode == 2
        assert "Previous Serena startup cleanup is not verified" in refused_stale.stderr
        assert unrelated_proc.poll() is None
        assert stale_state_file.exists()
    finally:
        c_live.close_cleanly()
        if stale_state_file is not None and stale_state_file.exists():
            stale_state_file.unlink(missing_ok=True)
        if unrelated_proc.poll() is None:
            unrelated_proc.kill()
            unrelated_proc.wait(timeout=2.0)


def test_pending_startup_cleanup_scope_fence_and_failure_containment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup scope isolates child-thread startup spawns, enforces fences, and contains unverified failure cleanup."""
    mod = _load_shared_module()
    monkeypatch.setattr(subprocess.Popen, "__init__", subprocess.Popen.__init__)

    inst_dir = tmp_path / "inst_scope"
    inst_dir.mkdir(mode=0o700)
    state_path = inst_dir / "state.json"
    lock_path = inst_dir / "daemon.lock"
    sock_path = inst_dir / "m.sock"

    ctrl = mod.DaemonController(
        instance_key="scopefence000001",
        real_project_root=str(tmp_path),
        context_name="ide",
        lock_file_path=str(lock_path),
        state_file_path=str(state_path),
        socket_path=str(sock_path),
        idle_timeout=30.0,
    )
    ctrl.install_popen_hook()

    non_startup_proc: subprocess.Popen[bytes] | None = None
    startup_proc: subprocess.Popen[bytes] | None = None
    unverified_desc_pid: int | None = None
    client_peer: socket.socket | None = None
    server_peer: socket.socket | None = None
    listener_sock: socket.socket | None = None
    try:
        non_startup_proc = subprocess.Popen(
            [str(SERENA_PYTHON), "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )

        # Spawn startup process from a separate worker thread entering startup_process_scope(),
        # matching LanguageServerManager's per-language StartLSThread model.
        spawned_box: list[subprocess.Popen[bytes]] = []
        worker_err: list[BaseException] = []

        def _startup_worker() -> None:
            try:
                with ctrl.startup_process_scope():
                    proc = subprocess.Popen(
                        [str(SERENA_PYTHON), "-c", "import time; time.sleep(60)"],
                        start_new_session=True,
                    )
                    spawned_box.append(proc)
            except BaseException as exc:
                worker_err.append(exc)

        worker = threading.Thread(target=_startup_worker, daemon=True)
        worker.start()
        worker.join(timeout=5.0)
        assert not worker_err
        assert len(spawned_box) == 1
        startup_proc = spawned_box[0]

        persisted = json.loads(state_path.read_text(encoding="utf-8"))
        startup_pids = {int(c["pid"]) for c in persisted.get("startup_children", [])}
        all_pids = {int(c["pid"]) for c in persisted.get("children", [])}
        assert startup_proc.pid in startup_pids
        assert non_startup_proc.pid not in startup_pids
        assert {startup_proc.pid, non_startup_proc.pid} <= all_pids

        # Clean failure callback terminates and verifies startup_proc only, leaving non_startup_proc alive.
        assert ctrl.finish_lsp_startup_failure() is True
        assert startup_proc.poll() is not None or not psutil.pid_exists(startup_proc.pid)
        assert non_startup_proc.poll() is None

        persisted_after = json.loads(state_path.read_text(encoding="utf-8"))
        assert persisted_after.get("startup_children") == []

        # Once failure cleanup fenced startup spawns, further scoped Popen calls fail before spawning.
        blocked_marker = tmp_path / "fenced_spawn_ran"
        with pytest.raises(OSError):
            with ctrl.startup_process_scope():
                subprocess.Popen(
                    [
                        str(SERENA_PYTHON),
                        "-c",
                        f"from pathlib import Path; Path({str(blocked_marker)!r}).write_text('1')",
                    ],
                    start_new_session=True,
                )
        assert not blocked_marker.exists()

        # Unverified startup failure cleanup must return False, drop connected clients, unlink socket,
        # and retain startup_cleanup_pending state on disk.
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="srn-uv-") as short_tmp:
            inst_unverified = Path(short_tmp)
            os.chmod(inst_unverified, 0o700)
            uv_state_path = inst_unverified / "state.json"
            uv_lock_path = inst_unverified / "daemon.lock"
            uv_sock_path = inst_unverified / "m.sock"
            ctrl_uv = mod.DaemonController(
                instance_key="scopefence000003",
                real_project_root=str(tmp_path),
                context_name="ide",
                lock_file_path=str(uv_lock_path),
                state_file_path=str(uv_state_path),
                socket_path=str(uv_sock_path),
                idle_timeout=30.0,
            )
            ctrl_uv.install_popen_hook()

            listener_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener_sock.bind(str(uv_sock_path))
            listener_sock.listen(4)
            sock_st = os.lstat(uv_sock_path)
            ctrl_uv.listener_sock = listener_sock
            ctrl_uv.socket_inode = [sock_st.st_dev, sock_st.st_ino]
            server_peer, client_peer = socket.socketpair()
            assert ctrl_uv.register_client(server_peer) is True

            ready_json = tmp_path / "uv_leader_ready.json"
            exit_gate = tmp_path / "uv_leader_exit"
            leader_script = (
                "import json, os, subprocess, sys, time\n"
                "from pathlib import Path\n"
                "desc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "Path(sys.argv[1]).write_text(json.dumps({'desc_pid': desc.pid}), encoding='utf-8')\n"
                "deadline = time.monotonic() + 15.0\n"
                "while time.monotonic() < deadline and not Path(sys.argv[2]).exists():\n"
                "    time.sleep(0.02)\n"
            )
            with ctrl_uv.startup_process_scope():
                uv_leader = subprocess.Popen(
                    [str(SERENA_PYTHON), "-c", leader_script, str(ready_json), str(exit_gate)],
                    start_new_session=True,
                )
            _wait_until_condition(ready_json.exists, timeout=5.0, description="uv_leader_ready")
            unverified_desc_pid = int(json.loads(ready_json.read_text(encoding="utf-8"))["desc_pid"])
            exit_gate.write_text("1", encoding="utf-8")
            assert uv_leader.wait(timeout=5.0) == 0

            assert ctrl_uv.finish_lsp_startup_failure() is False
            assert ctrl_uv.poisoned is True
            assert not uv_sock_path.exists()
            client_peer.settimeout(2.0)
            assert client_peer.recv(16) == b""
            uv_persisted = json.loads(uv_state_path.read_text(encoding="utf-8"))
            assert uv_persisted.get("startup_cleanup_pending") is True
            assert len(uv_persisted.get("startup_children", [])) == 1
            assert psutil.pid_exists(unverified_desc_pid)

        # Inability to persist pending startup spawn obligation must prevent Popen from launching.
        bad_parent_file = tmp_path / "not_a_directory"
        bad_parent_file.write_text("blocker", encoding="utf-8")
        unpersisted_marker = tmp_path / "unpersisted_spawn_ran"
        ctrl_bad_persist = mod.DaemonController(
            instance_key="scopefence000002",
            real_project_root=str(tmp_path),
            context_name="ide",
            lock_file_path=str(lock_path),
            state_file_path=str(bad_parent_file / "state.json"),
            socket_path=str(sock_path),
            idle_timeout=30.0,
        )
        ctrl_bad_persist.install_popen_hook()
        with pytest.raises(OSError):
            with ctrl_bad_persist.startup_process_scope():
                subprocess.Popen(
                    [
                        str(SERENA_PYTHON),
                        "-c",
                        f"from pathlib import Path; Path({str(unpersisted_marker)!r}).write_text('1')",
                    ],
                    start_new_session=True,
                )
        assert not unpersisted_marker.exists()
    finally:
        for s in (client_peer, server_peer, listener_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        if unverified_desc_pid is not None and psutil.pid_exists(unverified_desc_pid):
            try:
                os.kill(unverified_desc_pid, signal.SIGKILL)
            except OSError:
                pass
        if startup_proc is not None and startup_proc.poll() is None:
            startup_proc.kill()
            startup_proc.wait(timeout=2.0)
        if non_startup_proc is not None and non_startup_proc.poll() is None:
            non_startup_proc.kill()
            non_startup_proc.wait(timeout=2.0)


def test_pending_startup_cleanup_late_reservation_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late reservation aborts/completions after finalize reconcile disk without dropping unknown or newer state."""
    import fcntl

    mod = _load_shared_module()
    monkeypatch.setattr(subprocess.Popen, "__init__", subprocess.Popen.__init__)

    class _GatedCwd(os.PathLike[str]):
        def __init__(self, target: Path, entered_ev: threading.Event, release_ev: threading.Event) -> None:
            self._target = str(target)
            self._entered = entered_ev
            self._release = release_ev

        def __fspath__(self) -> str:
            self._entered.set()
            self._release.wait(timeout=10.0)
            return self._target

    # 1. Late _abort_startup_spawn (no child spawned) after teardown_and_finalize clears own clean state on disk.
    dir_abort = tmp_path / "late_abort"
    dir_abort.mkdir(mode=0o700)
    abort_state = dir_abort / "state.json"
    abort_lock = dir_abort / "daemon.lock"
    abort_entered = threading.Event()
    abort_release = threading.Event()

    ctrl_abort = mod.DaemonController(
        instance_key="lateabort0000001",
        real_project_root=str(tmp_path),
        context_name="ide",
        lock_file_path=str(abort_lock),
        state_file_path=str(abort_state),
        socket_path=str(dir_abort / "m.sock"),
        idle_timeout=30.0,
    )
    ctrl_abort.install_popen_hook()

    abort_err: list[BaseException] = []

    def _run_late_abort() -> None:
        try:
            with ctrl_abort.startup_process_scope():
                subprocess.Popen(
                    [str(tmp_path / "does_not_exist_bin")],
                    cwd=_GatedCwd(tmp_path, abort_entered, abort_release),
                    start_new_session=True,
                )
        except BaseException as exc:
            abort_err.append(exc)

    t_abort = threading.Thread(target=_run_late_abort, daemon=True)
    t_abort.start()
    try:
        assert abort_entered.wait(timeout=5.0)
        ctrl_abort.teardown_and_finalize(spawn_wait_timeout=0.05)
        assert abort_state.exists()
        assert len(json.loads(abort_state.read_text(encoding="utf-8"))["pending_startup_spawns"]) == 1

        abort_release.set()
        t_abort.join(timeout=5.0)
        assert len(abort_err) == 1
        assert not abort_state.exists()
    finally:
        abort_release.set()
        t_abort.join(timeout=2.0)

    # 2. Late _complete_startup_spawn after teardown_and_finalize terminates late child and reconciles disk,
    #    while preserving any concurrent still-unknown obligation and never erasing a newer generation.
    dir_comp = tmp_path / "late_comp"
    dir_comp.mkdir(mode=0o700)
    comp_state = dir_comp / "state.json"
    comp_lock = dir_comp / "daemon.lock"
    kn_entered = threading.Event()
    kn_release = threading.Event()
    un_entered = threading.Event()
    un_release = threading.Event()

    ctrl_comp = mod.DaemonController(
        instance_key="latecomp00000002",
        real_project_root=str(tmp_path),
        context_name="ide",
        lock_file_path=str(comp_lock),
        state_file_path=str(comp_state),
        socket_path=str(dir_comp / "m.sock"),
        idle_timeout=30.0,
    )
    ctrl_comp.install_popen_hook()

    comp_errs: list[BaseException] = []

    def _spawn_with_gated_cwd(gated_cwd: _GatedCwd) -> None:
        try:
            with ctrl_comp.startup_process_scope():
                subprocess.Popen(
                    [str(SERENA_PYTHON), "-c", "import time; time.sleep(60)"],
                    cwd=gated_cwd,
                    start_new_session=True,
                )
        except BaseException as exc:
            comp_errs.append(exc)

    t_known = threading.Thread(
        target=_spawn_with_gated_cwd,
        args=(_GatedCwd(tmp_path, kn_entered, kn_release),),
        daemon=True,
    )
    t_unknown = threading.Thread(
        target=_spawn_with_gated_cwd,
        args=(_GatedCwd(tmp_path, un_entered, un_release),),
        daemon=True,
    )
    t_known.start()
    t_unknown.start()
    try:
        assert kn_entered.wait(timeout=5.0)
        assert un_entered.wait(timeout=5.0)

        ctrl_comp.teardown_and_finalize(spawn_wait_timeout=0.05)
        initial_disk = json.loads(comp_state.read_text(encoding="utf-8"))
        assert len(initial_disk["pending_startup_spawns"]) == 2

        # Release only the first late child: it must be terminated and removed from disk, while the
        # still-unknown second obligation MUST remain persisted on disk.
        kn_release.set()
        t_known.join(timeout=5.0)
        assert comp_state.exists()
        mid_disk = json.loads(comp_state.read_text(encoding="utf-8"))
        assert len(mid_disk["pending_startup_spawns"]) == 1
        assert mid_disk.get("startup_children") == []

        # Replace state.json under daemon.lock with a newer generation before the second late spawn finishes:
        # late reconciliation must NOT overwrite or unlink the newer generation's state.json.
        newer_payload = {
            "instance_key": "latecomp00000002",
            "daemon_pid": os.getpid() + 100000,
            "daemon_create_time": ctrl_comp.daemon_create_time + 500.0,
            "project_root": str(tmp_path),
            "context": "ide",
            "socket_path": str(dir_comp / "m.sock"),
            "shared_lsp_startup": True,
            "children": [],
            "startup_children": [],
            "pending_startup_spawns": [],
        }
        with open(comp_lock, "w+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            comp_state.write_text(json.dumps(newer_payload), encoding="utf-8")
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

        un_release.set()
        t_unknown.join(timeout=5.0)
        assert comp_state.exists()
        final_disk = json.loads(comp_state.read_text(encoding="utf-8"))
        assert int(final_disk["daemon_pid"]) == os.getpid() + 100000
    finally:
        kn_release.set()
        un_release.set()
        t_known.join(timeout=2.0)
        t_unknown.join(timeout=2.0)

    # 3. Late _complete_startup_spawn first reconciles anonymous pending_startup_spawns -> concrete
    #    startup_children identity on disk before termination finishes, then unlinks once verified gone.
    dir_disc = tmp_path / "late_discovered"
    dir_disc.mkdir(mode=0o700)
    disc_state = dir_disc / "state.json"
    disc_lock = dir_disc / "daemon.lock"
    disc_entered = threading.Event()
    disc_release = threading.Event()

    ctrl_disc = mod.DaemonController(
        instance_key="latedisc00000003",
        real_project_root=str(tmp_path),
        context_name="ide",
        lock_file_path=str(disc_lock),
        state_file_path=str(disc_state),
        socket_path=str(dir_disc / "m.sock"),
        idle_timeout=30.0,
    )
    ctrl_disc.install_popen_hook()

    def _ignore_sigterm() -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    disc_errs: list[BaseException] = []

    def _run_late_discovered() -> None:
        try:
            with ctrl_disc.startup_process_scope():
                subprocess.Popen(
                    [SLEEP_BIN, "60"],
                    cwd=_GatedCwd(tmp_path, disc_entered, disc_release),
                    start_new_session=True,
                    preexec_fn=_ignore_sigterm,
                )
        except BaseException as exc:
            disc_errs.append(exc)

    t_disc = threading.Thread(target=_run_late_discovered, daemon=True)
    t_disc.start()
    try:
        assert disc_entered.wait(timeout=5.0)
        ctrl_disc.teardown_and_finalize(spawn_wait_timeout=0.05)
        assert len(json.loads(disc_state.read_text(encoding="utf-8"))["pending_startup_spawns"]) == 1

        disc_release.set()
        # Wait until Step 1 replaces pending_startup_spawns with startup_children during the 0.4s SIGTERM grace window.
        _wait_until_condition(
            lambda: disc_state.exists()
            and json.loads(disc_state.read_text(encoding="utf-8")).get("pending_startup_spawns") == [],
            timeout=2.0,
            description="late discovered child persisted onto disk",
        )
        reconciled_mid = json.loads(disc_state.read_text(encoding="utf-8"))
        assert len(reconciled_mid["startup_children"]) == 1
        recorded_late_pid = int(reconciled_mid["startup_children"][0]["pid"])
        assert recorded_late_pid > 0

        # Once SIGKILL fallback completes (~0.4s) and verifies group exit, late reconciliation unlinks state.json.
        t_disc.join(timeout=5.0)
        assert len(disc_errs) == 1
        assert not psutil.pid_exists(recorded_late_pid)
        assert not disc_state.exists()
    finally:
        disc_release.set()
        t_disc.join(timeout=2.0)


def test_pending_startup_cleanup_reaps_verified_leader_with_orphaned_descendants(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Replacement cleanup preserves verified leader evidence before daemon kill so orphaned group members and extra children are reaped."""
    import fcntl

    mod = _load_shared_module()
    serena_home = Path(isolated_env["SERENA_HOME"])
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])

    # External LSP forks a middle child that spawns a grandchild in the same process group and exits,
    # making the grandchild an orphan (ppid == 1) inside the LSP leader's process group while the
    # leader blocks on stdin (and exits immediately on stdin EOF if daemon_pid is killed first).
    lsp_ctrl = tmp_path / "orphan_lsp_ctrl"
    lsp_ctrl.mkdir(parents=True, exist_ok=True)
    lsp_script = tmp_path / "orphan_group_lsp.py"
    lsp_script.write_text(
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "ctrl = Path(sys.argv[1])\n"
        "if not (ctrl / 'spawned_once').exists():\n"
        "    (ctrl / 'spawned_once').write_text('1', encoding='utf-8')\n"
        "    mid_code = (\n"
        "        'import json, subprocess, sys\\n'\n"
        "        'from pathlib import Path\\n'\n"
        "        'g = subprocess.Popen([sys.executable, \"-c\", \"import time; time.sleep(60)\"])\\n'\n"
        "        'Path(sys.argv[1]).write_text(json.dumps({\"orphan_pid\": g.pid}), encoding=\"utf-8\")\\n'\n"
        "    )\n"
        "    mid = subprocess.Popen([sys.executable, '-c', mid_code, str(ctrl / 'orphan.json')])\n"
        "    mid.wait(timeout=5.0)\n"
        "    info = json.loads((ctrl / 'orphan.json').read_text(encoding='utf-8'))\n"
        "    info['lsp_pid'] = os.getpid()\n"
        "    info['pgid'] = os.getpgrp()\n"
        "    (ctrl / 'ready.json').write_text(json.dumps(info), encoding='utf-8')\n"
        "while sys.stdin.buffer.read(1):\n"
        "    pass\n",
        encoding="utf-8",
    )
    _configure_isolated_python_lsp(
        serena_home,
        [str(SERENA_PYTHON), "-u", str(lsp_script), str(lsp_ctrl)],
    )
    proj = _create_python_serena_project(tmp_path / "proj_orphan_group", "proj_orphan_group")

    c1 = MCPStdioClient(proj, isolated_env)
    orphan_pid: int | None = None
    extra_child_pid: int | None = None
    sim_daemon: subprocess.Popen[bytes] | None = None
    try:
        c1.handshake()
        _wait_until_condition(
            (lsp_ctrl / "ready.json").exists,
            timeout=10.0,
            description="orphaned group member ready",
        )
        info = json.loads((lsp_ctrl / "ready.json").read_text(encoding="utf-8"))
        orphan_pid = int(info["orphan_pid"])
        leader_pgid = int(info["pgid"])
        assert os.getpgid(orphan_pid) == leader_pgid

        state = _read_single_state_file(state_dir)
        old_daemon_pid = int(state["daemon_pid"])
        sock_path = str(state["socket_path"])

        # Remove socket while daemon, leader, and orphaned group member are all still alive so
        # replacement admission runs cleanup_stale_state against the live daemon + live leader.
        os.unlink(sock_path)

        c2 = MCPStdioClient(proj, isolated_env)
        try:
            c2.handshake()
            new_state = _read_single_state_file(state_dir)
            assert int(new_state["daemon_pid"]) != old_daemon_pid
            assert not psutil.pid_exists(orphan_pid)
            assert not psutil.pid_exists(old_daemon_pid)
        finally:
            c2.terminate_forcefully()

        for sf in state_dir.glob("*/state.json"):
            assert mod.cleanup_stale_state(str(sf)) is True

        # Also verify an extra unrecorded child of the departing daemon (discovered only via
        # daemon_proc.children) is captured before daemon termination and reaped in bounded cleanup.
        sim_dir = tmp_path / "sim_extra"
        sim_dir.mkdir(mode=0o700)
        sim_state_file = sim_dir / "state.json"
        sim_lock_file = sim_dir / "daemon.lock"
        sim_ready = tmp_path / "sim_ready.json"
        sim_code = (
            "import json, os, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "extra = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
            "Path(sys.argv[1]).write_text(json.dumps({'extra_pid': extra.pid}), encoding='utf-8')\n"
            "time.sleep(60)\n"
        )
        sim_daemon = subprocess.Popen(
            [str(SERENA_PYTHON), "-c", sim_code, str(sim_ready)],
            start_new_session=True,
        )
        _wait_until_condition(sim_ready.exists, timeout=5.0, description="sim_ready")
        extra_child_pid = int(json.loads(sim_ready.read_text(encoding="utf-8"))["extra_pid"])
        sim_ct = psutil.Process(sim_daemon.pid).create_time()
        sim_state_file.write_text(
            json.dumps(
                {
                    "instance_key": "simextra00000001",
                    "daemon_pid": sim_daemon.pid,
                    "daemon_create_time": sim_ct,
                    "project_root": str(proj),
                    "context": "ide",
                    "socket_path": str(sim_dir / "m.sock"),
                    "shared_lsp_startup": True,
                    "children": [],
                    "startup_children": [],
                    "pending_startup_spawns": [],
                }
            ),
            encoding="utf-8",
        )
        with open(sim_lock_file, "w+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            assert mod.cleanup_stale_state(str(sim_state_file)) is True
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        sim_daemon.wait(timeout=2.0)
        assert not psutil.pid_exists(extra_child_pid)
        assert not sim_state_file.exists()
    finally:
        c1.terminate_forcefully()
        if sim_daemon is not None and sim_daemon.poll() is None:
            sim_daemon.kill()
            sim_daemon.wait(timeout=2.0)
        for pid in (orphan_pid, extra_child_pid):
            if pid is not None and psutil.pid_exists(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


def test_idle_shutdown_and_sigterm_legacy_unmarked_ordering(
    tmp_path: Path,
) -> None:
    """Unmarked/legacy daemons stop children before unlinking socket on SIGTERM and unlink state under daemon.lock on idle."""
    # Run an unmarked DaemonController + serve_daemon_async in a real child subprocess.
    harness = tmp_path / "legacy_daemon_harness.py"
    harness.write_text(
        "import asyncio, importlib.util, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "spec = importlib.util.spec_from_file_location('ssm', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "inst_dir = Path(sys.argv[2])\n"
        "child_log = Path(sys.argv[3])\n"
        "idle_timeout = float(sys.argv[4])\n"
        "sock_path = inst_dir / 'm.sock'\n"
        "state_path = inst_dir / 'state.json'\n"
        "ctrl = mod.DaemonController(\n"
        "    instance_key='legacyord0000001',\n"
        "    real_project_root=str(inst_dir),\n"
        "    context_name='ide',\n"
        "    lock_file_path=str(inst_dir / 'daemon.lock'),\n"
        "    state_file_path=str(state_path),\n"
        "    socket_path=str(sock_path),\n"
        "    idle_timeout=idle_timeout,\n"
        ")\n"
        "ctrl.install_popen_hook()\n"
        "child_code = (\n"
        "    'import json, os, signal, sys, time\\n'\n"
        "    'from pathlib import Path\\n'\n"
        "    'sock = Path(sys.argv[1])\\n'\n"
        "    'state = Path(sys.argv[2])\\n'\n"
        "    'out = Path(sys.argv[3])\\n'\n"
        "    'def _on_term(_s, _f):\\n'\n"
        "    '    out.write_text(json.dumps({\"sock_existed\": sock.exists(), \"state_existed\": state.exists()}), encoding=\"utf-8\")\\n'\n"
        "    '    raise SystemExit(0)\\n'\n"
        "    'signal.signal(signal.SIGTERM, _on_term)\\n'\n"
        "    'Path(str(out) + \".ready\").write_text(\"1\", encoding=\"utf-8\")\\n'\n"
        "    'time.sleep(60)\\n'\n"
        ")\n"
        "subprocess.Popen([sys.executable, '-c', child_code, str(sock_path), str(state_path), str(child_log)], start_new_session=True)\n"
        "class _DummyLowLevel:\n"
        "    def create_initialization_options(self): return {}\n"
        "    async def run(self, *_a): pass\n"
        "class _DummyServer:\n"
        "    _lowlevel_server = _DummyLowLevel()\n"
        "raise SystemExit(asyncio.run(mod.serve_daemon_async(ctrl, _DummyServer(), int(sys.argv[5]))))\n",
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="srn-leg-") as short_tmp:
        # Case 1: Unmarked SIGTERM stops children BEFORE socket unlink.
        sig_dir = Path(short_tmp) / "sig"
        sig_dir.mkdir(mode=0o700)
        sig_log = tmp_path / "sig_child.json"
        r_fd, w_fd = os.pipe()
        proc_sig = subprocess.Popen(
            [
                str(SERENA_PYTHON),
                str(harness),
                str(SCRIPT_PATH),
                str(sig_dir),
                str(sig_log),
                "30.0",
                str(w_fd),
            ],
            pass_fds=(w_fd,),
            start_new_session=True,
        )
        os.close(w_fd)
        try:
            assert os.read(r_fd, 16) == b"READY\n"
            _wait_until_condition(
                Path(f"{sig_log}.ready").exists,
                timeout=5.0,
                description="sigterm child ready",
            )
            os.kill(proc_sig.pid, signal.SIGTERM)
            assert proc_sig.wait(timeout=5.0) == 0
            sig_obs = json.loads(sig_log.read_text(encoding="utf-8"))
            assert sig_obs["sock_existed"] is True
            assert not (sig_dir / "m.sock").exists()
            assert not (sig_dir / "state.json").exists()
        finally:
            os.close(r_fd)
            if proc_sig.poll() is None:
                proc_sig.kill()
                proc_sig.wait(timeout=2.0)

        # Case 2: Unmarked idle shutdown unlinks state.json under daemon.lock BEFORE child termination runs.
        idle_dir = Path(short_tmp) / "idle"
        idle_dir.mkdir(mode=0o700)
        idle_log = tmp_path / "idle_child.json"
        r_fd2, w_fd2 = os.pipe()
        proc_idle = subprocess.Popen(
            [
                str(SERENA_PYTHON),
                str(harness),
                str(SCRIPT_PATH),
                str(idle_dir),
                str(idle_log),
                "0.25",
                str(w_fd2),
            ],
            pass_fds=(w_fd2,),
            start_new_session=True,
        )
        os.close(w_fd2)
        try:
            assert os.read(r_fd2, 16) == b"READY\n"
            _wait_until_condition(
                Path(f"{idle_log}.ready").exists,
                timeout=5.0,
                description="idle child ready",
            )
            assert proc_idle.wait(timeout=5.0) == 0
            idle_obs = json.loads(idle_log.read_text(encoding="utf-8"))
            assert idle_obs["state_existed"] is False
            assert idle_obs["sock_existed"] is False
            assert not (idle_dir / "state.json").exists()
        finally:
            os.close(r_fd2)
            if proc_idle.poll() is None:
                proc_idle.kill()
                proc_idle.wait(timeout=2.0)


def test_pending_startup_cleanup_closeout_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finalizer retains late-registered children that replaced a reservation, and strict cleanup fails closed on AccessDenied."""
    import fcntl

    mod = _load_shared_module()
    monkeypatch.setattr(subprocess.Popen, "__init__", subprocess.Popen.__init__)

    def _ignore_sigterm() -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    class _DelayedReleaseCwd(os.PathLike[str]):
        def __init__(self, target: Path, entered: threading.Event, release: threading.Event) -> None:
            self._target = str(target)
            self._entered = entered
            self._release = release

        def __fspath__(self) -> str:
            self._entered.set()
            self._release.wait(timeout=10.0)
            return self._target

    # 1. Late child replacing its reservation AFTER teardown_and_finalize took its snapshot must NOT
    #    allow _finalize_state_on_exit to unlink state.json while that late child is still alive.
    closeout_dir = tmp_path / "closeout_late"
    closeout_dir.mkdir(mode=0o700)
    closeout_state = closeout_dir / "state.json"
    closeout_lock = closeout_dir / "daemon.lock"

    ctrl = mod.DaemonController(
        instance_key="closeout00000001",
        real_project_root=str(tmp_path),
        context_name="ide",
        lock_file_path=str(closeout_lock),
        state_file_path=str(closeout_state),
        socket_path=str(closeout_dir / "m.sock"),
        idle_timeout=30.0,
    )
    ctrl.install_popen_hook()

    entered_ev = threading.Event()
    release_ev = threading.Event()
    slow_child: subprocess.Popen[bytes] | None = None
    late_errs: list[BaseException] = []

    def _late_spawner() -> None:
        try:
            with ctrl.startup_process_scope():
                subprocess.Popen(
                    [SLEEP_BIN, "60"],
                    cwd=_DelayedReleaseCwd(tmp_path, entered_ev, release_ev),
                    start_new_session=True,
                    preexec_fn=_ignore_sigterm,
                )
        except BaseException as exc:
            late_errs.append(exc)

    t_late = threading.Thread(target=_late_spawner, daemon=True)
    try:
        with ctrl.startup_process_scope():
            slow_child = subprocess.Popen(
                [SLEEP_BIN, "60"],
                start_new_session=True,
                preexec_fn=_ignore_sigterm,
            )
        t_late.start()
        assert entered_ev.wait(timeout=5.0)

        # Release the late spawn 0.08s in, while teardown_and_finalize is inside its 0.4s SIGTERM wait
        # on slow_child (after snapshot was already taken!).
        def _delayed_release() -> None:
            time.sleep(0.08)
            release_ev.set()

        threading.Thread(target=_delayed_release, daemon=True).start()
        ctrl.teardown_and_finalize(spawn_wait_timeout=0.02)

        # At the moment teardown_and_finalize returns (~0.42s), slow_child is dead, R=2 was popped,
        # and t_late's child is STILL alive in its own 0.4s SIGTERM wait: state.json MUST still exist!
        assert closeout_state.exists()
        retained_mid = json.loads(closeout_state.read_text(encoding="utf-8"))
        assert len(retained_mid.get("startup_children", [])) == 1

        # Once t_late finishes SIGKILLing its child (~0.88s), late reconciliation unlinks state.json.
        t_late.join(timeout=5.0)
        assert len(late_errs) == 1
        assert not closeout_state.exists()
    finally:
        release_ev.set()
        t_late.join(timeout=2.0)
        if slow_child is not None and slow_child.poll() is None:
            slow_child.kill()
            slow_child.wait(timeout=2.0)

    # 2. Strict marked cleanup must fail closed (not treat as absent) when psutil inspection raises AccessDenied.
    denied_dir = tmp_path / "denied_check"
    denied_dir.mkdir(mode=0o700)
    denied_state = denied_dir / "state.json"
    denied_lock = denied_dir / "daemon.lock"
    denied_target_pid = 999991
    denied_state.write_text(
        json.dumps(
            {
                "instance_key": "denied0000000001",
                "daemon_pid": os.getpid() + 200000,
                "daemon_create_time": 1000.0,
                "project_root": str(tmp_path),
                "context": "ide",
                "socket_path": str(denied_dir / "m.sock"),
                "shared_lsp_startup": True,
                "children": [
                    {
                        "pid": denied_target_pid,
                        "pgid": 1,
                        "create_time": 1000.0,
                        "own_group": False,
                        "startup_owned": True,
                    }
                ],
                "startup_children": [
                    {
                        "pid": denied_target_pid,
                        "pgid": 1,
                        "create_time": 1000.0,
                        "own_group": False,
                        "startup_owned": True,
                    }
                ],
                "pending_startup_spawns": [],
            }
        ),
        encoding="utf-8",
    )

    real_psutil_process = psutil.Process

    def _process_with_denied_target(pid: int | None = None) -> Any:
        if pid == denied_target_pid:
            raise psutil.AccessDenied(pid=denied_target_pid)
        return real_psutil_process(pid)

    monkeypatch.setattr(psutil, "Process", _process_with_denied_target)
    with open(denied_lock, "w+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        assert mod.cleanup_stale_state(str(denied_state)) is False
        assert denied_state.exists()
        surviving = json.loads(denied_state.read_text(encoding="utf-8"))
        assert len(surviving["startup_children"]) == 1
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    denied_state.unlink(missing_ok=True)


@dataclass
class _ExternalLspControl:
    """File-gated control handle for ``fixtures/fake_lsp_server.py``."""

    control_dir: Path
    language: str = "python"
    watchdog_seconds: float = 30.0

    def __post_init__(self) -> None:
        self.control_dir.mkdir(parents=True, exist_ok=True)

    @property
    def base_cmd(self) -> list[str]:
        return [
            str(SERENA_PYTHON),
            "-u",
            str(FAKE_LSP_FIXTURE),
            "--control-dir",
            str(self.control_dir),
            "--language",
            self.language,
            "--watchdog-seconds",
            str(self.watchdog_seconds),
        ]

    def hold_initialize(self) -> None:
        (self.control_dir / "release_initialize").unlink(missing_ok=True)
        (self.control_dir / "abort_initialize").unlink(missing_ok=True)
        (self.control_dir / "hold_initialize").write_text("1", encoding="utf-8")

    def unhold_initialize(self) -> None:
        (self.control_dir / "hold_initialize").unlink(missing_ok=True)
        (self.control_dir / "release_initialize").unlink(missing_ok=True)
        (self.control_dir / "abort_initialize").unlink(missing_ok=True)
        (self.control_dir / "initialize_received").unlink(missing_ok=True)

    def release_initialize(self) -> None:
        (self.control_dir / "release_initialize").write_text("1", encoding="utf-8")

    def fail_initialize(self) -> None:
        (self.control_dir / "fail_initialize").write_text("1", encoding="utf-8")

    def reset_for_held_restart(self) -> None:
        (self.control_dir / "initialize_received").unlink(missing_ok=True)
        self.hold_initialize()

    def abort(self) -> None:
        (self.control_dir / "abort_initialize").write_text("1", encoding="utf-8")

    def wait_for_initialize_received(self, timeout: float = 10.0) -> int:
        marker = self.control_dir / "initialize_received"
        _wait_until_condition(
            marker.exists,
            timeout=timeout,
            description=f"external {self.language} LSP initialize receipt",
        )
        return int(marker.read_text(encoding="utf-8").strip())

    def spawned_records(self) -> list[dict[str, Any]]:
        spawns_file = self.control_dir / "spawns.jsonl"
        if not spawns_file.exists():
            return []
        return [
            json.loads(line)
            for line in spawns_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def spawned_pids(self) -> list[int]:
        return [int(rec["pid"]) for rec in self.spawned_records()]

    def has_live_process_or_group(self) -> bool:
        for rec in self.spawned_records():
            pid = int(rec["pid"])
            pgid = int(rec["pgid"])
            if psutil.pid_exists(pid):
                try:
                    proc = psutil.Process(pid)
                    if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                        return True
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied:
                    return True
            if pgid > 0:
                try:
                    os.killpg(pgid, 0)
                    return True
                except ProcessLookupError:
                    pass
                except PermissionError:
                    return True
        return False

    def cleanup(self) -> None:
        self.abort()
        for rec in self.spawned_records():
            pid = int(rec["pid"])
            pgid = int(rec["pgid"])
            if pgid > 0:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
            if psutil.pid_exists(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


def _configure_isolated_lsps(serena_home: Path, ls_cmds: dict[str, list[str]]) -> None:
    """Write an isolated ``serena_config.yml`` with ``ls_base_cmd`` entries for each configured language."""
    serena_home.mkdir(parents=True, exist_ok=True)
    lines = [
        "projects: []",
        "web_dashboard: false",
        "gui_log_window: false",
        "agent_interface: tools",
        "trusted_project_path_patterns:",
        '  - "**"',
        "ls_specific_settings:",
    ]
    for lang, cmd in ls_cmds.items():
        lines.append(f"  {lang}:")
        lines.append(f"    ls_base_cmd: {json.dumps(cmd)}")
    (serena_home / "serena_config.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _create_lsp_serena_project(
    root: Path,
    name: str,
    *,
    languages: list[str],
    read_only_memory_patterns: list[str] | None = None,
) -> Path:
    """Create a disposable Serena project configured for one or more external language servers."""
    serena_dir = root / ".serena"
    serena_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f'project_name: "{name}"',
        "languages:",
    ]
    for lang in languages:
        lines.append(f"  - {lang}")
    lines.extend(
        [
            'encoding: "utf-8"',
            "included_optional_tools:",
            "  - read_file",
        ]
    )
    if read_only_memory_patterns:
        lines.append("read_only_memory_patterns:")
        for pattern in read_only_memory_patterns:
            lines.append(f"  - {json.dumps(pattern)}")
    (serena_dir / "project.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "app.py").write_text("def ready_symbol() -> int:\n    return 42\n", encoding="utf-8")
    if "json" in languages:
        (root / "data.json").write_text('{"ready": true}\n', encoding="utf-8")
    (root / "hello.txt").write_text(f"hello from {name}\n", encoding="utf-8")
    return root


def _extract_mcp_tool_text(resp: dict[str, Any]) -> tuple[bool, str]:
    """Return ``(is_error, text)`` from an MCP ``tools/call`` JSON-RPC response."""
    if "error" in resp:
        err = resp["error"]
        msg = err.get("message", json.dumps(err)) if isinstance(err, dict) else str(err)
        return True, str(msg)
    result = resp["result"]
    is_error = bool(result.get("isError", False))
    parts = [
        str(item.get("text", ""))
        for item in result.get("content", [])
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    return is_error, "\n".join(parts)


def _split_memory_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Separate optional YAML frontmatter metadata (such as ``updated``) from memory body text."""
    if not raw.startswith("---\n"):
        return {}, raw
    end_marker = "\n---\n"
    idx = raw.find(end_marker, 4)
    if idx < 0:
        return {}, raw
    header_block = raw[4:idx]
    body = raw[idx + len(end_marker) :]
    metadata: dict[str, str] = {}
    for line in header_block.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            metadata[key.strip()] = val.strip()
    return metadata, body


def _poll_tool_call(
    client: MCPStdioClient,
    tool_name: str,
    arguments: dict[str, Any],
    predicate: Any,
    *,
    start_req_id: int,
    timeout: float = 10.0,
    per_call_timeout: float = 3.0,
    description: str = "tool condition",
) -> tuple[bool, str]:
    """Repeatedly invoke an MCP tool until ``predicate(is_error, text)`` holds within ``timeout``."""
    deadline = time.monotonic() + timeout
    req_id = start_req_id
    last_obs: tuple[bool, str] | None = None
    while time.monotonic() < deadline:
        remaining = max(0.5, min(per_call_timeout, deadline - time.monotonic()))
        resp = client.call_tool(tool_name, arguments, req_id=req_id, timeout=remaining)
        req_id += 1
        obs = _extract_mcp_tool_text(resp)
        last_obs = obs
        if predicate(*obs):
            return obs
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {description}; last observation={last_obs!r}")


def _find_reaper_pids_for_state_file(state_file: Path) -> list[int]:
    """Locate active ``--reaper`` sidecar processes targeting ``state_file``."""
    target = str(state_file)
    pids: list[int] = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline") or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "--reaper" in cmdline and target in cmdline:
            pids.append(int(proc.info["pid"]))
    return pids


def _stage_legacy_serena_runtime(tmp_path: Path) -> Path:
    """Extract pinned legacy Serena ``src/`` read-only from this repo's git history into ``tmp_path``."""
    archive_res = subprocess.run(
        ["git", "-C", str(SERENA_REPO_ROOT), "archive", LEGACY_SERENA_REV, "src"],
        check=True,
        capture_output=True,
    )
    legacy_serena_dir = tmp_path / "legacy_serena"
    legacy_serena_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive_res.stdout), mode="r:") as tf:
        tf.extractall(legacy_serena_dir, filter="data")
    return legacy_serena_dir / "src"


def _probe_runtime_capabilities(env: dict[str, str]) -> dict[str, Any]:
    """Inspect resolved ``serena``/``solidlsp`` import paths and shared startup capability in a subprocess."""
    probe_env = env.copy()
    probe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import importlib.util, inspect, json, os, serena, solidlsp\n"
        "from serena.mcp import SerenaMCPFactory\n"
        "sig = inspect.signature(SerenaMCPFactory.create_mcp_server)\n"
        "print(json.dumps({\n"
        "    'serena_file': os.path.realpath(serena.__file__),\n"
        "    'solidlsp_file': os.path.realpath(solidlsp.__file__),\n"
        "    'version': str(getattr(serena, '__version__', '')),\n"
        "    'has_shared_startup_kwarg': 'shared_lsp_startup' in sig.parameters,\n"
        "    'has_shared_startup_module': importlib.util.find_spec('serena.lsp.shared_startup') is not None,\n"
        "}))\n"
    )
    res = subprocess.run(
        [str(SERENA_PYTHON), "-c", code],
        env=probe_env,
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    return json.loads(res.stdout.strip())


def test_shared_memory_round_trip_during_lsp_startup(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Two clients share one daemon while external LSP initialize is held, complete all six memory tools, enforce permissions, then resolve symbols on release."""
    serena_home = Path(isolated_env["SERENA_HOME"])
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])
    lsp = _ExternalLspControl(tmp_path / "lsp_round_trip", language="python")
    lsp.hold_initialize()
    _configure_isolated_lsps(serena_home, {"python": lsp.base_cmd})
    proj = _create_lsp_serena_project(
        tmp_path / "proj_round_trip",
        "proj_round_trip",
        languages=["python"],
        read_only_memory_patterns=[r"protected/.*"],
    )
    memories_dir = proj / ".serena" / "memories"

    c1 = MCPStdioClient(proj, isolated_env)
    c2 = MCPStdioClient(proj, isolated_env)
    try:
        c1.handshake(req_id=1)
        c2.handshake(req_id=2)
        lsp.wait_for_initialize_received(timeout=10.0)

        state = _read_single_state_file(state_dir)
        daemon_pid = int(state["daemon_pid"])
        assert state.get("shared_lsp_startup") is True
        assert len(lsp.spawned_pids()) == 1

        tools_c1 = set(c1.list_tools(req_id=3))
        tools_c2 = set(c2.list_tools(req_id=4))
        expected_tools = {
            "list_memories",
            "read_memory",
            "write_memory",
            "edit_memory",
            "rename_memory",
            "delete_memory",
            "get_symbols_overview",
            "read_file",
        }
        assert expected_tools.issubset(tools_c1)
        assert tools_c1 == tools_c2
        assert "activate_project" not in tools_c1
        assert "remove_project" not in tools_c1

        # LSP-dependent tool returns fast starting error while initialize remains held.
        sym_err, sym_text = _extract_mcp_tool_text(
            c1.call_tool("get_symbols_overview", {"relative_path": "app.py"}, req_id=10, timeout=3.0)
        )
        assert sym_err is True
        assert "Language servers are starting" in sym_text

        # Read-only memory patterns remain enforced during startup.
        ro_err, ro_text = _extract_mcp_tool_text(
            c1.call_tool(
                "write_memory",
                {"memory_name": "protected/secret", "content": "# Secret\nforbidden\n"},
                req_id=11,
                timeout=3.0,
            )
        )
        assert ro_err is True
        assert "read_only" in ro_text
        assert not (memories_dir / "protected" / "secret.md").exists()

        # Full six-tool memory round-trip shared across both clients during startup stall.
        w_err, w_text = _extract_mcp_tool_text(
            c1.call_tool(
                "write_memory",
                {"memory_name": "startup-note", "content": "# Note\noriginal\n"},
                req_id=12,
                timeout=3.0,
            )
        )
        assert w_err is False
        assert "startup-note" in w_text

        r1_err, r1_text = _extract_mcp_tool_text(
            c2.call_tool("read_memory", {"memory_name": "startup-note"}, req_id=13, timeout=3.0)
        )
        assert r1_err is False
        fm1, body1 = _split_memory_frontmatter(r1_text)
        assert "updated" in fm1 and fm1["updated"]
        assert body1 == "# Note\noriginal\n"

        l1_err, l1_text = _extract_mcp_tool_text(c2.call_tool("list_memories", {}, req_id=14, timeout=3.0))
        assert l1_err is False
        assert "startup-note" in l1_text

        e_err, _ = _extract_mcp_tool_text(
            c1.call_tool(
                "edit_memory",
                {
                    "memory_name": "startup-note",
                    "needle": "original",
                    "repl": "changed",
                    "mode": "literal",
                },
                req_id=15,
                timeout=3.0,
            )
        )
        assert e_err is False

        r2_err, r2_text = _extract_mcp_tool_text(
            c2.call_tool("read_memory", {"memory_name": "startup-note"}, req_id=16, timeout=3.0)
        )
        assert r2_err is False
        fm2, body2 = _split_memory_frontmatter(r2_text)
        assert "updated" in fm2 and fm2["updated"]
        assert body2 == "# Note\nchanged\n"

        ren_err, _ = _extract_mcp_tool_text(
            c1.call_tool(
                "rename_memory",
                {"old_name": "startup-note", "new_name": "renamed-note"},
                req_id=17,
                timeout=3.0,
            )
        )
        assert ren_err is False
        assert not (memories_dir / "startup-note.md").exists()
        assert (memories_dir / "renamed-note.md").exists()

        r3_err, r3_text = _extract_mcp_tool_text(
            c2.call_tool("read_memory", {"memory_name": "renamed-note"}, req_id=18, timeout=3.0)
        )
        assert r3_err is False
        _, body3 = _split_memory_frontmatter(r3_text)
        assert body3 == "# Note\nchanged\n"

        d_err, _ = _extract_mcp_tool_text(
            c2.call_tool("delete_memory", {"memory_name": "renamed-note"}, req_id=19, timeout=3.0)
        )
        assert d_err is False
        assert not (memories_dir / "renamed-note.md").exists()

        l2_err, l2_text = _extract_mcp_tool_text(c1.call_tool("list_memories", {}, req_id=20, timeout=3.0))
        assert l2_err is False
        assert "renamed-note" not in l2_text

        assert len(lsp.spawned_pids()) == 1
        assert int(_read_single_state_file(state_dir)["daemon_pid"]) == daemon_pid

        # Release the external LSP gate and confirm concrete symbol retrieval against the single server.
        lsp.release_initialize()
        _, overview_text = _poll_tool_call(
            c1,
            "get_symbols_overview",
            {"relative_path": "app.py"},
            lambda is_err, _txt: not is_err,
            start_req_id=30,
            timeout=10.0,
            description="LSP readiness after initialize release",
        )
        assert json.loads(overview_text) == {"Function": ["ready_symbol"]}
        assert len(lsp.spawned_pids()) == 1
        assert int(_read_single_state_file(state_dir)["daemon_pid"]) == daemon_pid
    finally:
        c1.close_cleanly()
        c2.close_cleanly()
        lsp.cleanup()


def test_shared_memory_reply_after_clean_lsp_failure(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Clean external LSP failure keeps the daemon alive with durable memory replies and unavailable LSP errors."""
    serena_home = Path(isolated_env["SERENA_HOME"])
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])
    lsp = _ExternalLspControl(tmp_path / "lsp_clean_fail", language="python")
    lsp.hold_initialize()
    lsp.fail_initialize()
    _configure_isolated_lsps(serena_home, {"python": lsp.base_cmd})
    proj = _create_lsp_serena_project(tmp_path / "proj_clean_fail", "proj_clean_fail", languages=["python"])
    memories_dir = proj / ".serena" / "memories"

    c1 = MCPStdioClient(proj, isolated_env)
    c2: MCPStdioClient | None = None
    try:
        c1.handshake(req_id=1)
        lsp.wait_for_initialize_received(timeout=10.0)
        daemon_pid = int(_read_single_state_file(state_dir)["daemon_pid"])

        # Commit a memory write while startup is in progress before the failure resolves.
        pre_err, _ = _extract_mcp_tool_text(
            c1.call_tool(
                "write_memory",
                {"memory_name": "pre-failure-note", "content": "# Pre\ncommitted\n"},
                req_id=10,
                timeout=3.0,
            )
        )
        assert pre_err is False

        # Release the gate so the external LSP returns its protocol error and cleans up.
        lsp.release_initialize()
        unavail_err, unavail_text = _poll_tool_call(
            c1,
            "get_symbols_overview",
            {"relative_path": "app.py"},
            lambda is_err, txt: is_err and "Language servers are unavailable" in txt,
            start_req_id=20,
            timeout=10.0,
            description="clean LSP failure unavailable error",
        )
        assert unavail_err is True
        assert "Language servers are unavailable" in unavail_text
        assert "log" in unavail_text.lower()
        assert "restart" in unavail_text.lower()

        _wait_until_condition(
            lambda: not lsp.has_live_process_or_group(),
            timeout=5.0,
            description="failed LSP process group cleanup",
        )
        assert psutil.pid_exists(daemon_pid)
        assert int(_read_single_state_file(state_dir)["daemon_pid"]) == daemon_pid

        # Earlier write survives cleanly and a post-failure write returns a confirmed reply without daemon retirement.
        pre_read_err, pre_read_text = _extract_mcp_tool_text(
            c1.call_tool("read_memory", {"memory_name": "pre-failure-note"}, req_id=40, timeout=3.0)
        )
        assert pre_read_err is False
        _, pre_body = _split_memory_frontmatter(pre_read_text)
        assert pre_body == "# Pre\ncommitted\n"

        post_err, post_reply = _extract_mcp_tool_text(
            c1.call_tool(
                "write_memory",
                {"memory_name": "post-failure-note", "content": "# Post\ndurable after failure\n"},
                req_id=41,
                timeout=3.0,
            )
        )
        assert post_err is False
        assert "post-failure-note" in post_reply
        _, disk_body = _split_memory_frontmatter(
            (memories_dir / "post-failure-note.md").read_text(encoding="utf-8")
        )
        assert disk_body == "# Post\ndurable after failure\n"

        # A second client attaches to the same live daemon, reads the durable write, and sees unavailable without restart.
        c2 = MCPStdioClient(proj, isolated_env)
        c2.handshake(req_id=50)
        assert int(_read_single_state_file(state_dir)["daemon_pid"]) == daemon_pid

        post_read_err, post_read_text = _extract_mcp_tool_text(
            c2.call_tool("read_memory", {"memory_name": "post-failure-note"}, req_id=51, timeout=3.0)
        )
        assert post_read_err is False
        _, post_body = _split_memory_frontmatter(post_read_text)
        assert post_body == "# Post\ndurable after failure\n"

        sym_err, sym_text = _extract_mcp_tool_text(
            c2.call_tool("get_symbols_overview", {"relative_path": "app.py"}, req_id=52, timeout=3.0)
        )
        assert sym_err is True
        assert "Language servers are unavailable" in sym_text
        assert len(lsp.spawned_pids()) == 1
    finally:
        if c2 is not None:
            c2.close_cleanly()
        c1.close_cleanly()
        lsp.cleanup()


def test_failed_sibling_does_not_publish_while_other_is_starting(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """When one configured LSP fails while a sibling is still initializing, state stays starting with memory working and fails cleanly with no partial stack on release."""
    serena_home = Path(isolated_env["SERENA_HOME"])
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])
    py_lsp = _ExternalLspControl(tmp_path / "lsp_sibling_py", language="python")
    json_lsp = _ExternalLspControl(tmp_path / "lsp_sibling_json", language="json")
    py_lsp.hold_initialize()
    json_lsp.fail_initialize()
    _configure_isolated_lsps(serena_home, {"python": py_lsp.base_cmd, "json": json_lsp.base_cmd})
    proj = _create_lsp_serena_project(
        tmp_path / "proj_sibling_fail",
        "proj_sibling_fail",
        languages=["python", "json"],
    )

    c1 = MCPStdioClient(proj, isolated_env)
    try:
        c1.handshake(req_id=1)
        py_lsp.wait_for_initialize_received(timeout=10.0)
        json_lsp.wait_for_initialize_received(timeout=10.0)
        daemon_pid = int(_read_single_state_file(state_dir)["daemon_pid"])

        # Wait for the failing sibling to exit while python remains held at initialize.
        _wait_until_condition(
            lambda: not json_lsp.has_live_process_or_group(),
            timeout=5.0,
            description="failing json sibling exit",
        )
        assert py_lsp.has_live_process_or_group() is True

        # While the sibling is still starting, LSP tools report starting (never unavailable or partial ready) and memory works.
        start_err, start_text = _extract_mcp_tool_text(
            c1.call_tool("get_symbols_overview", {"relative_path": "app.py"}, req_id=10, timeout=3.0)
        )
        assert start_err is True
        assert "Language servers are starting" in start_text

        m1_err, _ = _extract_mcp_tool_text(
            c1.call_tool(
                "write_memory",
                {"memory_name": "sibling-starting-note", "content": "# Group\nstill starting\n"},
                req_id=11,
                timeout=3.0,
            )
        )
        assert m1_err is False

        # Release the held python server: group init must fail overall, stop python, and publish no partial manager.
        py_lsp.release_initialize()
        unavail_err, unavail_text = _poll_tool_call(
            c1,
            "get_symbols_overview",
            {"relative_path": "app.py"},
            lambda is_err, txt: is_err and "Language servers are unavailable" in txt,
            start_req_id=20,
            timeout=10.0,
            description="group failure unavailable after sibling release",
        )
        assert unavail_err is True
        assert "Language servers are unavailable" in unavail_text

        json_err, json_text = _extract_mcp_tool_text(
            c1.call_tool("get_symbols_overview", {"relative_path": "data.json"}, req_id=40, timeout=3.0)
        )
        assert json_err is True
        assert "Language servers are unavailable" in json_text

        _wait_until_condition(
            lambda: not py_lsp.has_live_process_or_group() and not json_lsp.has_live_process_or_group(),
            timeout=5.0,
            description="both sibling LSP groups cleaned up",
        )

        # Memory remains available on the same daemon after clean group failure, with no retries.
        m2_err, _ = _extract_mcp_tool_text(
            c1.call_tool(
                "write_memory",
                {"memory_name": "sibling-failed-note", "content": "# Group\nclean failure\n"},
                req_id=41,
                timeout=3.0,
            )
        )
        assert m2_err is False
        r_err, r_text = _extract_mcp_tool_text(
            c1.call_tool("read_memory", {"memory_name": "sibling-failed-note"}, req_id=42, timeout=3.0)
        )
        assert r_err is False
        _, body = _split_memory_frontmatter(r_text)
        assert body == "# Group\nclean failure\n"
        assert int(_read_single_state_file(state_dir)["daemon_pid"]) == daemon_pid
        assert len(py_lsp.spawned_pids()) == 1
        assert len(json_lsp.spawned_pids()) == 1
    finally:
        c1.close_cleanly()
        py_lsp.cleanup()
        json_lsp.cleanup()


def test_memory_does_not_restart_exited_lsp(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """After readiness, killing only the external LSP leaves memory calls working without restarting the server."""
    serena_home = Path(isolated_env["SERENA_HOME"])
    state_dir = Path(isolated_env["SERENA_SHARED_STATE_DIR"])
    lsp = _ExternalLspControl(tmp_path / "lsp_post_ready_exit", language="python")
    _configure_isolated_lsps(serena_home, {"python": lsp.base_cmd})
    proj = _create_lsp_serena_project(tmp_path / "proj_post_ready_exit", "proj_post_ready_exit", languages=["python"])

    c1 = MCPStdioClient(proj, isolated_env)
    try:
        c1.handshake(req_id=1)
        _, overview_text = _poll_tool_call(
            c1,
            "get_symbols_overview",
            {"relative_path": "app.py"},
            lambda is_err, _txt: not is_err,
            start_req_id=10,
            timeout=10.0,
            description="initial external LSP readiness",
        )
        assert json.loads(overview_text) == {"Function": ["ready_symbol"]}

        daemon_pid = int(_read_single_state_file(state_dir)["daemon_pid"])
        pids_before = lsp.spawned_pids()
        assert len(pids_before) == 1
        ls_pid = pids_before[0]

        # Terminate only the external LSP process and wait until it has exited.
        os.kill(ls_pid, signal.SIGKILL)
        _wait_until_condition(
            lambda: not lsp.has_live_process_or_group(),
            timeout=5.0,
            description="killed external LSP process exit",
        )

        # Memory mutations and reads must succeed without triggering any LSP restart.
        w_err, _ = _extract_mcp_tool_text(
            c1.call_tool(
                "write_memory",
                {"memory_name": "after-ls-exit", "content": "# Survived\nno restart\n"},
                req_id=30,
                timeout=3.0,
            )
        )
        assert w_err is False
        r_err, r_text = _extract_mcp_tool_text(
            c1.call_tool("read_memory", {"memory_name": "after-ls-exit"}, req_id=31, timeout=3.0)
        )
        assert r_err is False
        _, body = _split_memory_frontmatter(r_text)
        assert body == "# Survived\nno restart\n"

        l_err, l_text = _extract_mcp_tool_text(c1.call_tool("list_memories", {}, req_id=32, timeout=3.0))
        assert l_err is False
        assert "after-ls-exit" in l_text
        assert int(_read_single_state_file(state_dir)["daemon_pid"]) == daemon_pid
        assert lsp.spawned_pids() == pids_before
    finally:
        assert c1.close_cleanly() == 0
        lsp.cleanup()


@pytest.mark.parametrize("shutdown_mode", ["sigterm", "idle", "fail_stop"])
def test_shared_shutdown_during_lsp_startup(
    shutdown_mode: str,
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """SIGTERM, idle exit, and memory-FIFO fail-stop during held LSP startup clean up boundedly and allow fresh same-key attach."""
    env = isolated_env.copy()
    extra_args: list[str] | None = None
    if shutdown_mode == "idle":
        env["SERENA_SHARED_IDLE_TIMEOUT"] = "0.6"
        extra_args = ["--idle-timeout", "0.6"]

    serena_home = Path(env["SERENA_HOME"])
    state_dir = Path(env["SERENA_SHARED_STATE_DIR"])
    lsp = _ExternalLspControl(tmp_path / f"lsp_shutdown_{shutdown_mode}", language="python")
    lsp.hold_initialize()
    _configure_isolated_lsps(serena_home, {"python": lsp.base_cmd})
    proj = _create_lsp_serena_project(
        tmp_path / f"proj_shutdown_{shutdown_mode}",
        f"proj_shutdown_{shutdown_mode}",
        languages=["python"],
    )
    memories_dir = proj / ".serena" / "memories"
    fifo_path = memories_dir / "blocked.md"

    c1 = MCPStdioClient(proj, env, extra_args=extra_args)
    c2: MCPStdioClient | None = None
    c_fresh: MCPStdioClient | None = None
    writer_fd: int | None = None
    try:
        c1.handshake(req_id=1)
        lsp.wait_for_initialize_received(timeout=10.0)

        state_files = list(state_dir.glob("*/state.json"))
        assert len(state_files) == 1
        state_file = state_files[0]
        state = json.loads(state_file.read_text(encoding="utf-8"))
        old_daemon_pid = int(state["daemon_pid"])
        sock_path = str(state["socket_path"])
        assert state.get("shared_lsp_startup") is True
        assert len(lsp.spawned_pids()) == 1

        start_err, start_text = _extract_mcp_tool_text(
            c1.call_tool("get_symbols_overview", {"relative_path": "app.py"}, req_id=10, timeout=3.0)
        )
        assert start_err is True
        assert "Language servers are starting" in start_text

        if shutdown_mode == "sigterm":
            os.kill(old_daemon_pid, signal.SIGTERM)
            assert c1.proc.wait(timeout=6.0) != 0
        elif shutdown_mode == "idle":
            w_err, _ = _extract_mcp_tool_text(
                c1.call_tool(
                    "write_memory",
                    {"memory_name": "before-idle", "content": "# Idle\npersisted\n"},
                    req_id=11,
                    timeout=3.0,
                )
            )
            assert w_err is False
            assert c1.close_cleanly(timeout=5.0) == 0
        elif shutdown_mode == "fail_stop":
            memories_dir.mkdir(parents=True, exist_ok=True)
            os.mkfifo(fifo_path)
            c2 = MCPStdioClient(proj, env, extra_args=extra_args)
            c2.handshake(req_id=2)
            assert int(_read_single_state_file(state_dir)["daemon_pid"]) == old_daemon_pid
            assert len(lsp.spawned_pids()) == 1

            # Block TaskExecutor inside real MemoryManager.load_memory() on the FIFO while LSP startup is held.
            c1.send_json(
                {
                    "jsonrpc": "2.0",
                    "id": 100,
                    "method": "tools/call",
                    "params": {"name": "read_memory", "arguments": {"memory_name": "blocked"}},
                }
            )
            writer_fd = _wait_until_fifo_has_reader(fifo_path, timeout=8.0)

            # Queue a second client's write behind the blocked read_memory call, then cancel + disconnect c1.
            c2.send_json(
                {
                    "jsonrpc": "2.0",
                    "id": 200,
                    "method": "tools/call",
                    "params": {
                        "name": "write_memory",
                        "arguments": {"memory_name": "must_never_land", "content": "overlap-violation\n"},
                    },
                }
            )
            time.sleep(0.15)
            c1.send_json(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": 100, "reason": "test fail-stop during startup"},
                }
            )
            c1.terminate_forcefully()

            assert c2.proc.wait(timeout=6.0) != 0
            assert not (memories_dir / "must_never_land.md").exists()
        else:
            raise AssertionError(f"Unexpected shutdown_mode: {shutdown_mode}")

        # Verify bounded daemon exit, verified state/socket cleanup, and no leaked LSP process or group.
        _wait_until_condition(
            lambda: (
                not psutil.pid_exists(old_daemon_pid)
                and not state_file.exists()
                and not os.path.exists(sock_path)
            ),
            timeout=6.0,
            description=f"{shutdown_mode} bounded daemon exit and state cleanup",
        )
        _wait_until_condition(
            lambda: not lsp.has_live_process_or_group(),
            timeout=5.0,
            description=f"{shutdown_mode} external LSP process group cleanup",
        )

        if writer_fd is not None:
            os.close(writer_fd)
            writer_fd = None
        if fifo_path.exists():
            fifo_path.unlink(missing_ok=True)
        if shutdown_mode == "fail_stop":
            assert not (memories_dir / "must_never_land.md").exists()

        # Once verified cleanup completes, a fresh attach on the same key starts cleanly and reaches ready.
        lsp.unhold_initialize()
        c_fresh = MCPStdioClient(proj, env, extra_args=extra_args)
        c_fresh.handshake(req_id=300)
        new_state = _read_single_state_file(state_dir)
        assert int(new_state["daemon_pid"]) != old_daemon_pid
        assert new_state.get("shared_lsp_startup") is True

        _, overview_text = _poll_tool_call(
            c_fresh,
            "get_symbols_overview",
            {"relative_path": "app.py"},
            lambda is_err, _txt: not is_err,
            start_req_id=310,
            timeout=10.0,
            description=f"{shutdown_mode} fresh daemon LSP readiness",
        )
        assert json.loads(overview_text) == {"Function": ["ready_symbol"]}
        assert len(lsp.spawned_pids()) == 2

        if shutdown_mode == "idle":
            r_err, r_text = _extract_mcp_tool_text(
                c_fresh.call_tool("read_memory", {"memory_name": "before-idle"}, req_id=350, timeout=3.0)
            )
            assert r_err is False
            _, body = _split_memory_frontmatter(r_text)
            assert body == "# Idle\npersisted\n"
        elif shutdown_mode == "fail_stop":
            assert not (memories_dir / "must_never_land.md").exists()
    finally:
        if writer_fd is not None:
            try:
                os.close(writer_fd)
            except OSError:
                pass
        if fifo_path.exists():
            fifo_path.unlink(missing_ok=True)
        if c_fresh is not None:
            c_fresh.close_cleanly()
        if c2 is not None:
            c2.terminate_forcefully()
        c1.terminate_forcefully()
        lsp.cleanup()


def test_existing_daemon_is_not_upgraded_on_attach(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    """Verify legacy/current capability matrix: existing legacy-runtime daemon stays un-upgraded on attach, fresh current pair opts in, standalone legacy runtime falls back, and stock fallback stays serialized."""
    mod = _load_shared_module()
    assert hasattr(mod, "resolve_shared_lsp_startup_class")
    legacy_serena_src = _stage_legacy_serena_runtime(tmp_path)

    # Compare current vs pinned-legacy Serena runtime imports and capabilities before probing.
    current_caps = _probe_runtime_capabilities(isolated_env)
    assert current_caps["serena_file"].startswith(os.path.realpath(SERENA_REPO_ROOT / "src"))
    assert current_caps["solidlsp_file"].startswith(os.path.realpath(SERENA_REPO_ROOT / "src"))
    assert current_caps["version"].startswith("2.1.")
    assert current_caps["has_shared_startup_kwarg"] is True
    assert current_caps["has_shared_startup_module"] is True

    legacy_rt_env = isolated_env.copy()
    existing_py_path = legacy_rt_env.get("PYTHONPATH", "")
    legacy_rt_env["PYTHONPATH"] = (
        f"{legacy_serena_src}{os.pathsep}{existing_py_path}" if existing_py_path else str(legacy_serena_src)
    )
    legacy_caps = _probe_runtime_capabilities(legacy_rt_env)
    assert legacy_caps["serena_file"].startswith(os.path.realpath(legacy_serena_src))
    assert legacy_caps["solidlsp_file"].startswith(os.path.realpath(legacy_serena_src))
    assert legacy_caps["version"].startswith("2.1.")
    assert legacy_caps["has_shared_startup_kwarg"] is False
    assert legacy_caps["has_shared_startup_module"] is False

    # Case 1: Current launcher + pinned legacy runtime (c83cfea5) starts an already-running legacy daemon
    # with serialized startup; attaching with the current runtime reuses the existing daemon PID without
    # upgrading; after daemon AND reaper exit, a fresh current-runtime daemon opts in.
    home_a = tmp_path / "case_a_home"
    state_dir_a = tmp_path / "case_a_state"
    env_a_legacy = legacy_rt_env.copy()
    env_a_legacy["SERENA_HOME"] = str(home_a)
    env_a_legacy["SERENA_SHARED_STATE_DIR"] = str(state_dir_a)
    env_a_current = isolated_env.copy()
    env_a_current["SERENA_HOME"] = str(home_a)
    env_a_current["SERENA_SHARED_STATE_DIR"] = str(state_dir_a)

    lsp_a = _ExternalLspControl(tmp_path / "lsp_case_a", language="python")
    lsp_a.hold_initialize()
    _configure_isolated_lsps(home_a, {"python": lsp_a.base_cmd})
    proj_a = _create_lsp_serena_project(tmp_path / "proj_case_a", "proj_case_a", languages=["python"])

    c_old: MCPStdioClient | None = None
    c_new_attach: MCPStdioClient | None = None
    c_fresh_new: MCPStdioClient | None = None
    try:
        c_old = MCPStdioClient(proj_a, env_a_legacy, script_path=SCRIPT_PATH)
        c_old.handshake(req_id=1)
        lsp_a.wait_for_initialize_received(timeout=10.0)

        state_files_a = list(state_dir_a.glob("*/state.json"))
        assert len(state_files_a) == 1
        state_file_a = state_files_a[0]
        state_a = json.loads(state_file_a.read_text(encoding="utf-8"))
        old_pid = int(state_a["daemon_pid"])
        assert not state_a.get("shared_lsp_startup")
        assert len(lsp_a.spawned_pids()) == 1

        # Existing legacy-runtime daemon follows serialized startup: memory write stays queued while held.
        c_old.send_json(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "write_memory",
                    "arguments": {"memory_name": "legacy-daemon-queued", "content": "# Old\nqueued\n"},
                },
            }
        )
        with pytest.raises(TimeoutError):
            c_old.read_message(timeout=0.5)
        assert not (proj_a / ".serena" / "memories" / "legacy-daemon-queued.md").exists()

        # Attaching a current-runtime client connects to the same old daemon PID and does not upgrade it.
        c_new_attach = MCPStdioClient(proj_a, env_a_current, script_path=SCRIPT_PATH)
        c_new_attach.handshake(req_id=2)
        state_a_after_attach = json.loads(state_file_a.read_text(encoding="utf-8"))
        assert int(state_a_after_attach["daemon_pid"]) == old_pid
        assert not state_a_after_attach.get("shared_lsp_startup")
        assert len(lsp_a.spawned_pids()) == 1

        c_new_attach.send_json(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "write_memory",
                    "arguments": {"memory_name": "attach-still-legacy", "content": "# Attach\nqueued\n"},
                },
            }
        )
        with pytest.raises(TimeoutError):
            c_new_attach.read_message(timeout=0.5)
        assert not (proj_a / ".serena" / "memories" / "attach-still-legacy.md").exists()

        # Release LSP: both queued writes finish on the same un-upgraded daemon.
        lsp_a.release_initialize()
        old_w_err, _ = _extract_mcp_tool_text(c_old.read_message(timeout=10.0))
        att_w_err, _ = _extract_mcp_tool_text(c_new_attach.read_message(timeout=10.0))
        assert old_w_err is False
        assert att_w_err is False
        assert (proj_a / ".serena" / "memories" / "legacy-daemon-queued.md").exists()
        assert (proj_a / ".serena" / "memories" / "attach-still-legacy.md").exists()
        assert int(json.loads(state_file_a.read_text(encoding="utf-8"))["daemon_pid"]) == old_pid

        assert c_old.close_cleanly() == 0
        assert c_new_attach.close_cleanly() == 0

        # Transition to a fresh daemon: stop old daemon and wait for BOTH old daemon AND its reaper
        # sidecar to exit before launching the fresh current-runtime daemon on the same key.
        old_reapers = _find_reaper_pids_for_state_file(state_file_a)
        assert len(old_reapers) >= 1
        os.kill(old_pid, signal.SIGTERM)
        _wait_until_condition(
            lambda: (
                not psutil.pid_exists(old_pid)
                and all(not psutil.pid_exists(rpid) for rpid in old_reapers)
                and not state_file_a.exists()
            ),
            timeout=6.0,
            description="legacy daemon and reaper exit before rollover",
        )
        _wait_until_condition(
            lambda: not lsp_a.has_live_process_or_group(),
            timeout=5.0,
            description="legacy daemon LSP cleanup",
        )

        # Fresh current launcher + current runtime opts in and serves memory while LSP initialize is held.
        lsp_a.reset_for_held_restart()
        c_fresh_new = MCPStdioClient(proj_a, env_a_current, script_path=SCRIPT_PATH)
        c_fresh_new.handshake(req_id=20)
        lsp_a.wait_for_initialize_received(timeout=10.0)

        fresh_state = _read_single_state_file(state_dir_a)
        assert int(fresh_state["daemon_pid"]) != old_pid
        assert fresh_state.get("shared_lsp_startup") is True

        f_w_err, _ = _extract_mcp_tool_text(
            c_fresh_new.call_tool(
                "write_memory",
                {"memory_name": "fresh-opted-in", "content": "# Fresh\nnon-blocking\n"},
                req_id=21,
                timeout=3.0,
            )
        )
        assert f_w_err is False
        f_sym_err, f_sym_text = _extract_mcp_tool_text(
            c_fresh_new.call_tool("get_symbols_overview", {"relative_path": "app.py"}, req_id=22, timeout=3.0)
        )
        assert f_sym_err is True
        assert "Language servers are starting" in f_sym_text

        lsp_a.release_initialize()
        _, f_overview = _poll_tool_call(
            c_fresh_new,
            "get_symbols_overview",
            {"relative_path": "app.py"},
            lambda is_err, _txt: not is_err,
            start_req_id=30,
            timeout=10.0,
            description="fresh new pair LSP readiness",
        )
        assert json.loads(f_overview) == {"Function": ["ready_symbol"]}
    finally:
        for cli in (c_fresh_new, c_new_attach, c_old):
            if cli is not None:
                cli.terminate_forcefully()
        if state_dir_a.exists():
            for sf in state_dir_a.glob("*/state.json"):
                mod.cleanup_stale_state(str(sf))
        lsp_a.cleanup()

    # Case 2: Old compatible runtime (c83cfea5) + new launcher -> falls back cleanly to legacy serialized path.
    env_b = legacy_rt_env.copy()
    home_b = tmp_path / "case_b_home"
    state_dir_b = tmp_path / "case_b_state"
    env_b["SERENA_HOME"] = str(home_b)
    env_b["SERENA_SHARED_STATE_DIR"] = str(state_dir_b)
    lsp_b = _ExternalLspControl(tmp_path / "lsp_case_b", language="python")
    lsp_b.hold_initialize()
    _configure_isolated_lsps(home_b, {"python": lsp_b.base_cmd})
    proj_b = _create_lsp_serena_project(tmp_path / "proj_case_b", "proj_case_b", languages=["python"])

    c_old_rt: MCPStdioClient | None = None
    try:
        c_old_rt = MCPStdioClient(proj_b, env_b, script_path=SCRIPT_PATH)
        c_old_rt.handshake(req_id=1)
        lsp_b.wait_for_initialize_received(timeout=10.0)

        state_b = _read_single_state_file(state_dir_b)
        assert not state_b.get("shared_lsp_startup")

        c_old_rt.send_json(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "write_memory",
                    "arguments": {"memory_name": "old-runtime-queued", "content": "# LegacyRT\nserialized\n"},
                },
            }
        )
        with pytest.raises(TimeoutError):
            c_old_rt.read_message(timeout=0.5)
        assert not (proj_b / ".serena" / "memories" / "old-runtime-queued.md").exists()

        lsp_b.release_initialize()
        rt_w_err, _ = _extract_mcp_tool_text(c_old_rt.read_message(timeout=10.0))
        assert rt_w_err is False
        assert (proj_b / ".serena" / "memories" / "old-runtime-queued.md").exists()
    finally:
        if c_old_rt is not None:
            c_old_rt.terminate_forcefully()
        if state_dir_b.exists():
            for sf in state_dir_b.glob("*/state.json"):
                mod.cleanup_stale_state(str(sf))
        lsp_b.cleanup()

    # Case 3: Stock unshared fallback (current runtime outside any project ancestor) retains serialized startup.
    base_stock = Path(tempfile.mkdtemp(dir="/tmp", prefix="srn-stock-e2e-"))
    empty_cwd = base_stock / "empty_cwd"
    stock_home = base_stock / "serena_home"
    stock_state = base_stock / "shared_state"
    empty_cwd.mkdir(parents=True, exist_ok=True)
    stock_home.mkdir(parents=True, exist_ok=True)
    assert mod.find_canonical_project_root(str(empty_cwd)) is None

    lsp_stock = _ExternalLspControl(tmp_path / "lsp_case_stock", language="python")
    lsp_stock.hold_initialize()
    _configure_isolated_lsps(stock_home, {"python": lsp_stock.base_cmd})
    proj_stock = _create_lsp_serena_project(tmp_path / "proj_case_stock", "proj_case_stock", languages=["python"])

    stock_env = isolated_env.copy()
    stock_env["SERENA_HOME"] = str(stock_home)
    stock_env["SERENA_SHARED_STATE_DIR"] = str(stock_state)

    c_stock: MCPStdioClient | None = None
    try:
        c_stock = MCPStdioClient(empty_cwd, stock_env, script_path=SCRIPT_PATH)
        c_stock.handshake(req_id=1)
        stock_tools = c_stock.list_tools(req_id=2)
        assert "activate_project" in stock_tools
        assert not stock_state.exists() or list(stock_state.glob("*/state.json")) == []

        act_err, _ = _extract_mcp_tool_text(
            c_stock.call_tool(
                "activate_project",
                {"project": str(proj_stock), "session": "stock-fallback-session"},
                req_id=3,
                timeout=10.0,
            )
        )
        assert act_err is False
        lsp_stock.wait_for_initialize_received(timeout=10.0)

        c_stock.send_json(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "write_memory",
                    "arguments": {"memory_name": "stock-queued", "content": "# Stock\nserialized\n"},
                },
            }
        )
        with pytest.raises(TimeoutError):
            c_stock.read_message(timeout=0.5)
        assert not (proj_stock / ".serena" / "memories" / "stock-queued.md").exists()

        lsp_stock.release_initialize()
        st_w_err, _ = _extract_mcp_tool_text(c_stock.read_message(timeout=10.0))
        assert st_w_err is False
        assert (proj_stock / ".serena" / "memories" / "stock-queued.md").exists()

        sym_err, sym_text = _extract_mcp_tool_text(
            c_stock.call_tool("get_symbols_overview", {"relative_path": "app.py"}, req_id=5, timeout=5.0)
        )
        assert sym_err is False
        assert json.loads(sym_text) == {"Function": ["ready_symbol"]}
        assert not stock_state.exists() or list(stock_state.glob("*/state.json")) == []
    finally:
        if c_stock is not None:
            c_stock.terminate_forcefully()
        lsp_stock.cleanup()
        shutil.rmtree(base_stock, ignore_errors=True)
