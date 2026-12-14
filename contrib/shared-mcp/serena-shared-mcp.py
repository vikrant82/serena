#!/usr/bin/env python3
"""Shared per-project Serena MCP multiplexer over private AF_UNIX sockets.

Provides transparent same-project sharing across MCP clients while preserving
per-canonical-worktree isolation, private local transport (0700 directory / 0600
socket), disabled web dashboard/GUI exposure, strict single-project pinning (no
``activate_project`` tool), race-free startup and idle shutdown under
``fcntl.flock``, separately grouped LSP descendant cleanup, and strict
no-overlap fail-stop containment on both task timeouts and task/request
cancellations.
"""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
import errno
import fcntl
import hashlib
import inspect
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
import threading
import time
from typing import TYPE_CHECKING, Any
import weakref

import psutil

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from mcp.shared.message import SessionMessage


MAX_UNIX_SOCKET_PATH_BYTES = 100
DEFAULT_IDLE_TIMEOUT_SECONDS = 30.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 60.0
SUPPORTED_SERENA_VERSION_PREFIX = "2.1."


class SharedSerenaError(RuntimeError):
    """Base error for fail-closed shared Serena startup or runtime violations."""


class RuntimeCompatibilityError(SharedSerenaError):
    """Raised when the installed Serena or MCP SDK internals do not match expectations."""


class SecurityValidationError(SharedSerenaError):
    """Raised when filesystem permissions, ownership, or project pinning checks fail."""


def verify_client_fast_version() -> str:
    """Fast client-shim compatibility check avoiding heavy daemon-only imports.

    Invariants:
        Enforces ``SERENA_SHARED_FORCE_INCOMPATIBLE`` and ``SUPPORTED_SERENA_VERSION_PREFIX``
        in a few milliseconds so attaching to an active daemon stays well inside tight
        idle-timeout windows. Full symbol/signature validation runs via
        :func:`verify_runtime_compatibility` whenever a new daemon is spawned.
    """
    if os.environ.get("SERENA_SHARED_FORCE_INCOMPATIBLE") == "1":
        raise RuntimeCompatibilityError(
            "Forced incompatibility via SERENA_SHARED_FORCE_INCOMPATIBLE=1"
        )
    try:
        import serena
    except Exception as exc:
        raise RuntimeCompatibilityError(f"Failed to import Serena: {exc}") from exc

    version = str(getattr(serena, "__version__", "") or serena.serena_version())
    if not version.startswith(SUPPORTED_SERENA_VERSION_PREFIX):
        raise RuntimeCompatibilityError(
            f"Unsupported Serena version {version!r}; expected {SUPPORTED_SERENA_VERSION_PREFIX}*"
        )
    return version


def verify_runtime_compatibility() -> str:
    """Validate installed Serena and MCP SDK private APIs required for safe sharing.

    Invariants:
        Must be called before starting a daemon or patching ``TaskExecutor``.
        Fails closed with :class:`RuntimeCompatibilityError` if any expected
        symbol, attribute, or method signature is missing or incompatible.

    Threading:
        Safe to call from the main thread during startup.

    Returns:
        The verified Serena package version string.
    """
    if os.environ.get("SERENA_SHARED_FORCE_INCOMPATIBLE") == "1":
        raise RuntimeCompatibilityError(
            "Forced incompatibility via SERENA_SHARED_FORCE_INCOMPATIBLE=1"
        )

    try:
        import anyio as _anyio  # noqa: F401
        import mcp.server.lowlevel.server as lowlevel_server_mod
        import mcp.server.mcpserver.tools.base as mcp_tool_base_mod
        import mcp.types as mcp_types
        import serena
        import serena.agent as serena_agent_mod
        import serena.config.serena_config as serena_config_mod
        import serena.mcp as serena_mcp_mod
        import serena.task_executor as task_executor_mod
        import serena.tools.tools_base as tools_base_mod
    except Exception as exc:
        raise RuntimeCompatibilityError(f"Failed to import Serena/MCP modules: {exc}") from exc

    version = str(getattr(serena, "__version__", "") or serena.serena_version())
    if not version.startswith(SUPPORTED_SERENA_VERSION_PREFIX):
        raise RuntimeCompatibilityError(
            f"Unsupported Serena version {version!r}; expected {SUPPORTED_SERENA_VERSION_PREFIX}*"
        )

    factory_cls = getattr(serena_mcp_mod, "SerenaMCPFactory", None)
    fast_tool_cls = getattr(serena_mcp_mod, "SerenaFastMCPTool", None)
    agent_cls = getattr(serena_agent_mod, "SerenaAgent", None)
    agent_interface_cls = getattr(serena_config_mod, "AgentInterface", None)
    executor_cls = getattr(task_executor_mod, "TaskExecutor", None)
    task_cls = getattr(executor_cls, "Task", None) if executor_cls is not None else None
    tool_cls = getattr(tools_base_mod, "Tool", None)
    lowlevel_cls = getattr(lowlevel_server_mod, "Server", None)
    base_tool_cls = getattr(mcp_tool_base_mod, "Tool", None)

    if any(
        cls is None
        for cls in (
            factory_cls,
            fast_tool_cls,
            agent_cls,
            agent_interface_cls,
            executor_cls,
            task_cls,
            tool_cls,
            lowlevel_cls,
            base_tool_cls,
        )
    ):
        raise RuntimeCompatibilityError("Missing required Serena or MCP SDK classes")

    jsonrpc_adapter = getattr(mcp_types, "jsonrpc_message_adapter", None)
    jsonrpc_msg_cls = getattr(mcp_types, "JSONRPCMessage", None)
    if jsonrpc_adapter is not None:
        if not hasattr(jsonrpc_adapter, "validate_json") or not hasattr(jsonrpc_adapter, "dump_json"):
            raise RuntimeCompatibilityError(
                "mcp.types.jsonrpc_message_adapter missing validate_json or dump_json"
            )
    elif not hasattr(jsonrpc_msg_cls, "model_validate_json"):
        raise RuntimeCompatibilityError(
            "Missing both mcp.types.jsonrpc_message_adapter and JSONRPCMessage.model_validate_json"
        )

    for cls, attr in (
        (factory_cls, "create_mcp_server"),
        (factory_cls, "_set_mcp_tools"),
        (factory_cls, "server_lifespan"),
        (fast_tool_cls, "run"),
        (agent_cls, "get_active_project"),
        (agent_cls, "is_single_project"),
        (agent_cls, "get_active_tool_names"),
        (agent_cls, "get_exposed_tool_instances"),
        (agent_cls, "issue_task"),
        (agent_cls, "on_shutdown"),
        (agent_interface_cls, "TOOLS"),
        (agent_interface_cls, "from_str"),
        (executor_cls, "_process_task_queue"),
        (executor_cls, "issue_task"),
        (task_cls, "start"),
        (task_cls, "wait_until_done"),
        (task_cls, "result"),
        (task_cls, "cancel"),
        (tool_cls, "apply_ex"),
        (lowlevel_cls, "run"),
        (lowlevel_cls, "create_initialization_options"),
    ):
        if not hasattr(cls, attr):
            raise RuntimeCompatibilityError(f"Missing required attribute {cls.__name__}.{attr}")

    create_sig = inspect.signature(factory_cls.create_mcp_server)
    for param_name in (
        "agent_interface",
        "enable_web_dashboard",
        "enable_gui_log_window",
        "open_web_dashboard",
        "tool_timeout",
    ):
        if param_name not in create_sig.parameters:
            raise RuntimeCompatibilityError(
                f"SerenaMCPFactory.create_mcp_server missing parameter {param_name!r}"
            )

    run_sig = inspect.signature(lowlevel_cls.run)
    for param_name in ("read_stream", "write_stream", "initialization_options"):
        if param_name not in run_sig.parameters:
            raise RuntimeCompatibilityError(
                f"Low-level MCP Server.run missing parameter {param_name!r}"
            )

    return version


def resolve_shared_lsp_startup_class() -> type[Any] | None:
    """Detect optional Serena shared LSP startup support separately from hard legacy checks.

    Invariants:
        - Returns ``None`` on a compatible legacy Serena runtime whose
          ``SerenaMCPFactory.create_mcp_server`` does not advertise
          ``shared_lsp_startup``.
        - Fails closed with :class:`RuntimeCompatibilityError` if the runtime
          partially advertises ``shared_lsp_startup`` without the required
          owner methods, constructor parameters, or state enum values.

    Threading:
        Safe to call from the main thread during daemon startup.
    """
    import serena.agent as serena_agent_mod
    import serena.mcp as serena_mcp_mod

    create_sig = inspect.signature(serena_mcp_mod.SerenaMCPFactory.create_mcp_server)
    if "shared_lsp_startup" not in create_sig.parameters:
        return None

    try:
        import serena.lsp.shared_startup as shared_startup_mod
    except Exception as exc:
        raise RuntimeCompatibilityError(
            f"Serena advertises shared_lsp_startup but serena.lsp.shared_startup failed to import: {exc}"
        ) from exc

    owner_cls = getattr(shared_startup_mod, "SharedLspStartup", None)
    state_cls = getattr(shared_startup_mod, "SharedLspStartupState", None)
    if owner_cls is None or state_cls is None:
        raise RuntimeCompatibilityError(
            "serena.lsp.shared_startup missing SharedLspStartup or SharedLspStartupState"
        )

    if not hasattr(serena_agent_mod.SerenaAgent, "shared_lsp_startup"):
        raise RuntimeCompatibilityError("SerenaAgent missing shared_lsp_startup attribute")

    for attr_name in ("arm", "begin_shutdown", "state"):
        if not hasattr(owner_cls, attr_name):
            raise RuntimeCompatibilityError(f"SharedLspStartup missing attribute {attr_name!r}")

    for state_member in ("STARTING", "READY", "FAILED", "STOPPING"):
        if not hasattr(state_cls, state_member):
            raise RuntimeCompatibilityError(
                f"SharedLspStartupState missing member {state_member!r}"
            )

    owner_sig = inspect.signature(owner_cls)
    for param_name in ("on_startup_failure", "startup_process_scope"):
        if param_name not in owner_sig.parameters:
            raise RuntimeCompatibilityError(
                f"SharedLspStartup missing constructor parameter {param_name!r}"
            )

    return owner_cls


def find_canonical_project_root(cwd: str, explicit_project: str | None = None) -> str | None:
    """Resolve the canonical project or git worktree root directory.

    Walks upward from ``os.path.realpath(cwd)`` looking for the nearest ancestor
    containing either ``.serena/project.yml`` (file) or ``.git`` (directory or
    git worktree pointer file).

    Invariants:
        - Subdirectories and symlinks within the same worktree resolve to the
          identical canonical ``realpath``.
        - Separate ``git worktree`` checkouts have distinct ``.git`` pointer files
          at their worktree roots and therefore resolve to distinct roots.
        - If ``explicit_project`` is provided, it is resolved directly; if it
          does not exist as a directory, it is returned raw so daemon startup
          fails closed rather than silently falling back to non-project mode.

    Args:
        cwd: Starting working directory path.
        explicit_project: Optional ``--project`` / ``--project-file`` argument.

    Returns:
        Canonical project root path, or ``None`` if outside any project/worktree.
    """
    if explicit_project is not None:
        expanded = os.path.expanduser(explicit_project)
        if os.path.isdir(expanded):
            return os.path.realpath(expanded)
        return expanded

    current = os.path.realpath(cwd)
    while True:
        serena_proj_yml = os.path.join(current, ".serena", "project.yml")
        git_marker = os.path.join(current, ".git")
        if os.path.isfile(serena_proj_yml) or os.path.exists(git_marker):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def resolve_git_worktree_main_root(project_root: str) -> str | None:
    """Return the main git checkout root when ``project_root`` is a linked git worktree.

    Returns ``None`` for normal checkouts (``.git`` is a directory), submodules,
    non-git directories, or if ``git`` resolution fails.
    """
    git_marker = os.path.join(project_root, ".git")
    if not os.path.isfile(git_marker):
        return None
    try:
        super_res = subprocess.run(
            ["git", "-C", project_root, "rev-parse", "--show-superproject-working-tree"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if super_res.returncode == 0 and super_res.stdout.strip():
            return None

        common_res = subprocess.run(
            ["git", "-C", project_root, "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if common_res.returncode != 0:
            return None
        raw_common = common_res.stdout.strip()
        if not raw_common:
            return None
        common_dir = (
            os.path.realpath(raw_common)
            if os.path.isabs(raw_common)
            else os.path.realpath(os.path.join(project_root, raw_common))
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if os.path.basename(common_dir) != ".git":
        return None
    main_root = os.path.dirname(common_dir)
    if not os.path.isdir(main_root) or main_root == os.path.realpath(project_root):
        return None
    return main_root


def seed_worktree_serena_project_config(worktree_root: str, main_root: str) -> None:
    """Seed missing ``.serena/project.yml`` in a linked worktree from the main checkout."""
    wt_serena_dir = os.path.join(worktree_root, ".serena")
    wt_project_yml = os.path.join(wt_serena_dir, "project.yml")
    main_project_yml = os.path.join(main_root, ".serena", "project.yml")
    if os.path.exists(wt_project_yml) or not os.path.isfile(main_project_yml):
        return
    os.makedirs(wt_serena_dir, exist_ok=True)
    shutil.copy2(main_project_yml, wt_project_yml)
    main_gitignore = os.path.join(main_root, ".serena", ".gitignore")
    wt_gitignore = os.path.join(wt_serena_dir, ".gitignore")
    if os.path.isfile(main_gitignore) and not os.path.exists(wt_gitignore):
        shutil.copy2(main_gitignore, wt_gitignore)


def redirect_worktree_memories_to_main(agent: Any, main_root: str) -> None:
    """Point a linked worktree's active project memory manager at the main checkout's memories."""
    active_project = agent.get_active_project()
    if active_project is None:
        return
    memory_manager = getattr(active_project, "memory_manager", None)
    if memory_manager is None or not hasattr(memory_manager, "_project_memory_dir"):
        return
    main_memories_dir = Path(main_root) / ".serena" / "memories"
    main_memories_dir.mkdir(parents=True, exist_ok=True)
    memory_manager._project_memory_dir = main_memories_dir


def ensure_private_dir(dir_path: str) -> None:
    """Create and validate a private directory with mode ``0700`` owned by current UID.

    Raises:
        SecurityValidationError: If ``dir_path`` is a symlink, not a directory,
            owned by another user, or cannot be restricted to ``0700``.
    """
    uid = os.getuid()
    path_obj = Path(dir_path)
    parent = path_obj.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(dir_path, 0o700)
    except FileExistsError:
        pass

    st = os.lstat(dir_path)
    if stat.S_ISLNK(st.st_mode):
        raise SecurityValidationError(f"Refusing symlinked private directory: {dir_path}")
    if not stat.S_ISDIR(st.st_mode):
        raise SecurityValidationError(f"Private path is not a directory: {dir_path}")
    if st.st_uid != uid:
        raise SecurityValidationError(
            f"Directory {dir_path} is owned by uid {st.st_uid}, expected {uid}"
        )
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(dir_path, 0o700)
        st = os.lstat(dir_path)
        if stat.S_IMODE(st.st_mode) != 0o700:
            raise SecurityValidationError(
                f"Directory {dir_path} permissions are {oct(stat.S_IMODE(st.st_mode))}, expected 0o700"
            )


def get_base_state_dir() -> str:
    """Return the base state directory for shared Serena locks and state files."""
    override = os.environ.get("SERENA_SHARED_STATE_DIR")
    if override and override.strip():
        return os.path.abspath(os.path.expanduser(override.strip()))
    serena_home = os.environ.get("SERENA_HOME")
    if serena_home and serena_home.strip():
        base_home = os.path.abspath(os.path.expanduser(serena_home.strip()))
    else:
        base_home = os.path.expanduser("~/.serena")
    return os.path.join(base_home, "shared")


def resolve_instance_paths(
    version: str,
    context_name: str,
    modes: tuple[str, ...],
    real_project_root: str,
    agent_interface_name: str = "tools",
) -> tuple[str, str, str, str]:
    """Compute and validate lock, state, and short AF_UNIX socket paths.

    Ensures the Unix domain socket path is at most ``MAX_UNIX_SOCKET_PATH_BYTES``
    (100 UTF-8 bytes, well within macOS ``sun_path`` 104-byte limit) and resides
    inside a verified ``0700`` directory owned by ``os.getuid()``.

    Returns:
        Tuple of ``(instance_key, lock_file_path, state_file_path, socket_path)``.
    """
    modes_str = ",".join(modes)
    normalized_iface = (agent_interface_name or "tools").lower()
    base_digest = f"{version}\0{context_name}\0{modes_str}\0{real_project_root}"
    if normalized_iface != "tools":
        base_digest = f"{base_digest}\0{normalized_iface}"
    digest_input = base_digest.encode("utf-8")
    instance_key = hashlib.sha256(digest_input).hexdigest()[:16]

    base_state_dir = get_base_state_dir()
    ensure_private_dir(base_state_dir)
    instance_dir = os.path.join(base_state_dir, instance_key)
    ensure_private_dir(instance_dir)

    lock_file_path = os.path.join(instance_dir, "daemon.lock")
    state_file_path = os.path.join(instance_dir, "state.json")
    candidate_sock = os.path.join(instance_dir, "m.sock")

    if len(candidate_sock.encode("utf-8")) <= MAX_UNIX_SOCKET_PATH_BYTES:
        socket_path = candidate_sock
    else:
        short_root = f"/tmp/srn-{os.getuid()}"
        ensure_private_dir(short_root)
        short_instance_dir = os.path.join(short_root, instance_key)
        ensure_private_dir(short_instance_dir)
        socket_path = os.path.join(short_instance_dir, "m.sock")
        if len(socket_path.encode("utf-8")) > MAX_UNIX_SOCKET_PATH_BYTES:
            raise SecurityValidationError(
                f"Socket path {socket_path!r} exceeds {MAX_UNIX_SOCKET_PATH_BYTES} bytes"
            )

    return instance_key, lock_file_path, state_file_path, socket_path


def _probe_pid_state(
    pid: int,
    expected_create_time: float | None,
    *,
    allow_zombie: bool = False,
    require_create_time: bool = False,
) -> tuple[str, psutil.Process | None]:
    """Classify ``pid`` as ``("matched", proc)``, ``("absent", None)``, or ``("denied", None)``."""
    if pid <= 0:
        return "denied", None
    if require_create_time and expected_create_time is None:
        return "denied", None
    try:
        proc = psutil.Process(pid)
        actual_ct: float | None = None
        if expected_create_time is not None:
            actual_ct = proc.create_time()
            if abs(actual_ct - expected_create_time) > 1.0:
                return "absent", None
        status = proc.status()
        if not allow_zombie and (status == psutil.STATUS_ZOMBIE or not proc.is_running()):
            return "absent", None
        return "matched", proc
    except psutil.NoSuchProcess:
        return "absent", None
    except (psutil.AccessDenied, PermissionError):
        return "denied", None
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return "absent", None
        return "denied", None


def _inspect_pid_identity(
    pid: int,
    expected_create_time: float | None,
    *,
    allow_zombie: bool = False,
    require_create_time: bool = False,
) -> psutil.Process | None:
    """Return ``psutil.Process(pid)`` when ``pid`` matches ``expected_create_time``."""
    _, proc = _probe_pid_state(
        pid,
        expected_create_time,
        allow_zombie=allow_zombie,
        require_create_time=require_create_time,
    )
    return proc


def _pid_matches_create_time(pid: int, expected_create_time: float | None) -> psutil.Process | None:
    """Return ``psutil.Process(pid)`` if alive and matching ``expected_create_time``."""
    return _inspect_pid_identity(
        pid,
        expected_create_time,
        allow_zombie=False,
        require_create_time=False,
    )


def _reap_direct_zombie(
    pid: int,
    popen_ref: weakref.ReferenceType[subprocess.Popen[Any]] | None = None,
) -> None:
    """Reap an exited direct child of this process without stealing ``Popen.returncode``."""
    if pid <= 0:
        return
    if popen_ref is not None:
        popen_obj = popen_ref()
        if popen_obj is not None:
            try:
                popen_obj.poll()
            except Exception:
                pass
            return
    try:
        proc = psutil.Process(pid)
        if proc.ppid() == os.getpid() and proc.status() == psutil.STATUS_ZOMBIE:
            os.waitpid(pid, os.WNOHANG)
    except (psutil.Error, OSError, ChildProcessError):
        pass


def _is_process_group_verified_empty(
    pgid: int,
    verified_identities: dict[int, float],
) -> bool:
    """Check without signalling whether POSIX process group ``pgid`` has no live members.

    Returns ``True`` when ``os.killpg(pgid, 0)`` reports ``ESRCH`` or when the only
    remaining kernel entries in ``pgid`` are exited zombies whose ``(pid, create_time)``
    match ``verified_identities`` (awaiting parent ``waitpid``). Never sends a signal.
    """
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return True
        return False

    for _pass in range(2):
        for cand_pid in psutil.pids():
            try:
                cand_pgid = os.getpgid(cand_pid)
            except OSError:
                continue
            if cand_pgid != pgid:
                continue
            try:
                cand_proc = psutil.Process(cand_pid)
                cand_status = cand_proc.status()
                cand_ct = cand_proc.create_time()
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                return False
            if cand_status != psutil.STATUS_ZOMBIE:
                return False
            expected_ct = verified_identities.get(cand_pid)
            if expected_ct is None or abs(cand_ct - expected_ct) > 1.0:
                return False
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return True
            return False
    return True


def _snapshot_process_group_members(
    pgid: int,
    exclude_pid: int | None,
) -> tuple[list[tuple[psutil.Process, float]], bool]:
    """Snapshot ``(proc, create_time)`` for current members of an already-verified ``pgid``.

    Returns ``(members, inspection_denied)`` so ``AccessDenied`` on a group member
    is never conflated with absence.
    """
    members: list[tuple[psutil.Process, float]] = []
    inspection_denied = False
    for cand_pid in psutil.pids():
        if exclude_pid is not None and cand_pid == exclude_pid:
            continue
        try:
            if os.getpgid(cand_pid) != pgid:
                continue
        except ProcessLookupError:
            continue
        except PermissionError:
            inspection_denied = True
            continue
        except OSError as exc:
            if exc.errno != errno.ESRCH:
                inspection_denied = True
            continue
        try:
            cand_proc = psutil.Process(cand_pid)
            cand_ct = cand_proc.create_time()
            members.append((cand_proc, cand_ct))
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, PermissionError):
            inspection_denied = True
        except (OSError, psutil.Error) as exc:
            if getattr(exc, "errno", None) != errno.ESRCH:
                inspection_denied = True
    return members, inspection_denied


def _group_still_verified_ours(pgid: int, verified_identities: dict[int, float]) -> bool:
    """Revalidate immediately before signalling that ``pgid`` still holds a verified member."""
    if pgid <= 1 or pgid == os.getpgrp():
        return False
    for v_pid, v_ct in verified_identities.items():
        state_kind, _ = _probe_pid_state(
            v_pid,
            v_ct,
            allow_zombie=True,
            require_create_time=True,
        )
        if state_kind != "matched":
            continue
        try:
            if os.getpgid(v_pid) == pgid:
                return True
        except OSError:
            continue
    return False


def _signal_verified_pid(
    pid: int,
    expected_ct: float | None,
    *,
    sigkill: bool,
    strict_verify: bool,
) -> None:
    """Revalidate ``(pid, expected_ct)`` via ``psutil`` immediately before signalling ``pid``."""
    state_kind, fresh_proc = _probe_pid_state(
        pid,
        expected_ct,
        allow_zombie=False,
        require_create_time=strict_verify,
    )
    if state_kind != "matched" or fresh_proc is None:
        return
    try:
        if sigkill:
            fresh_proc.kill()
        else:
            fresh_proc.terminate()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


class _CapturedChildTargets:
    """Pre-verified child process and process-group snapshot captured prior to signalling."""

    def __init__(
        self,
        procs_to_wait: list[psutil.Process],
        verified_pgids: set[int],
        verified_identities: dict[int, float],
        entry_snapshots: list[
            tuple[dict[str, Any], int, int | None, float | None, bool, str, bool, list[tuple[int, float]]]
        ],
    ) -> None:
        self.procs_to_wait = procs_to_wait
        self.verified_pgids = verified_pgids
        self.verified_identities = verified_identities
        self.entry_snapshots = entry_snapshots


def _merge_captured_targets(
    primary: _CapturedChildTargets,
    secondary: _CapturedChildTargets,
) -> _CapturedChildTargets:
    """Merge a follow-up child capture pass without duplicating already-captured entries."""
    seen_pids = {p.pid for p in primary.procs_to_wait}
    procs = list(primary.procs_to_wait)
    for proc in secondary.procs_to_wait:
        if proc.pid not in seen_pids:
            procs.append(proc)
            seen_pids.add(proc.pid)

    verified_pgids = set(primary.verified_pgids) | set(secondary.verified_pgids)
    verified_identities = dict(primary.verified_identities)
    verified_identities.update(secondary.verified_identities)

    seen_entries = {(snap[1], snap[3]) for snap in primary.entry_snapshots}
    snapshots = list(primary.entry_snapshots)
    for snap in secondary.entry_snapshots:
        key = (snap[1], snap[3])
        if key not in seen_entries:
            snapshots.append(snap)
            seen_entries.add(key)

    return _CapturedChildTargets(
        procs_to_wait=procs,
        verified_pgids=verified_pgids,
        verified_identities=verified_identities,
        entry_snapshots=snapshots,
    )


def _capture_verified_child_targets(
    children: list[dict[str, Any]],
    *,
    strict_verify: bool,
    exclude_pid: int | None = None,
    child_popens: dict[int, weakref.ReferenceType[subprocess.Popen[Any]]] | None = None,
) -> _CapturedChildTargets:
    """Inspect recorded children and snapshot verified live PIDs/PGIDs before signalling."""
    procs_to_wait: list[psutil.Process] = []
    verified_pgids: set[int] = set()
    verified_identities: dict[int, float] = {}
    entry_snapshots: list[
        tuple[dict[str, Any], int, int | None, float | None, bool, str, bool, list[tuple[int, float]]]
    ] = []

    caller_pgid = os.getpgrp()

    for entry in children:
        pid = int(entry.get("pid", 0))
        if exclude_pid is not None and pid == exclude_pid:
            continue
        pgid_raw = entry.get("pgid")
        pgid = int(pgid_raw) if isinstance(pgid_raw, int) else None
        ct_raw = entry.get("create_time")
        expected_ct = float(ct_raw) if isinstance(ct_raw, (int, float)) else None
        own_group = bool(
            entry.get("own_group", pgid is not None and pgid > 1 and pgid == pid)
        )

        popen_ref = child_popens.get(pid) if child_popens is not None else None
        _reap_direct_zombie(pid, popen_ref)

        leader_state, leader_any = _probe_pid_state(
            pid,
            expected_ct,
            allow_zombie=True,
            require_create_time=strict_verify,
        )
        desc_identities: list[tuple[int, float]] = []
        entry_denied = leader_state == "denied"

        if leader_state == "matched" and leader_any is not None:
            try:
                leader_ct = expected_ct if expected_ct is not None else leader_any.create_time()
            except psutil.NoSuchProcess:
                leader_ct = expected_ct
            except (psutil.AccessDenied, PermissionError):
                leader_ct = expected_ct
                entry_denied = True
            if leader_ct is not None:
                verified_identities[pid] = leader_ct

            try:
                for desc in leader_any.children(recursive=True):
                    if exclude_pid is not None and desc.pid == exclude_pid:
                        continue
                    try:
                        desc_ct = desc.create_time()
                        verified_identities[desc.pid] = desc_ct
                        desc_identities.append((desc.pid, desc_ct))
                        procs_to_wait.append(desc)
                    except psutil.NoSuchProcess:
                        continue
                    except (psutil.AccessDenied, PermissionError):
                        entry_denied = True
                        continue
            except psutil.NoSuchProcess:
                pass
            except (psutil.AccessDenied, PermissionError):
                entry_denied = True

            procs_to_wait.append(leader_any)
            if own_group and pgid is not None and pgid > 1 and pgid != caller_pgid:
                try:
                    if os.getpgid(pid) == pgid:
                        verified_pgids.add(pgid)
                        grp_members, grp_denied = _snapshot_process_group_members(
                            pgid, exclude_pid
                        )
                        if grp_denied:
                            entry_denied = True
                        for grp_proc, grp_ct in grp_members:
                            verified_identities[grp_proc.pid] = grp_ct
                            desc_identities.append((grp_proc.pid, grp_ct))
                            procs_to_wait.append(grp_proc)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    entry_denied = True
                except OSError as exc:
                    if exc.errno != errno.ESRCH:
                        entry_denied = True

            entry_snapshots.append(
                (entry, pid, pgid, expected_ct, own_group, "matched", entry_denied, desc_identities)
            )
        else:
            entry_snapshots.append(
                (entry, pid, pgid, expected_ct, own_group, leader_state, entry_denied, desc_identities)
            )

    return _CapturedChildTargets(
        procs_to_wait=procs_to_wait,
        verified_pgids=verified_pgids,
        verified_identities=verified_identities,
        entry_snapshots=entry_snapshots,
    )


def _execute_captured_termination_and_verify(
    captured: _CapturedChildTargets,
    *,
    strict_verify: bool,
    child_popens: dict[int, weakref.ReferenceType[subprocess.Popen[Any]]] | None = None,
) -> tuple[set[int], list[dict[str, Any]], bool]:
    """Terminate pre-verified targets within a finite bound and verify cleanup."""
    procs_to_wait = captured.procs_to_wait
    verified_pgids = captured.verified_pgids
    verified_identities = captured.verified_identities
    entry_snapshots = captured.entry_snapshots
    caller_pgid = os.getpgrp()

    for pgid in verified_pgids:
        if (not strict_verify and pgid > 1 and pgid != caller_pgid) or _group_still_verified_ours(
            pgid, verified_identities
        ):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass

    for proc in procs_to_wait:
        _signal_verified_pid(
            proc.pid,
            verified_identities.get(proc.pid),
            sigkill=False,
            strict_verify=strict_verify,
        )

    if procs_to_wait or verified_pgids:
        non_zombies = []
        for proc in procs_to_wait:
            try:
                if proc.status() != psutil.STATUS_ZOMBIE and proc.is_running():
                    non_zombies.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        _, alive = psutil.wait_procs(non_zombies, timeout=0.4) if non_zombies else ([], [])
        if child_popens is not None:
            for pid, popen_ref in list(child_popens.items()):
                _reap_direct_zombie(pid, popen_ref)

        for pgid in list(verified_pgids):
            if _is_process_group_verified_empty(pgid, verified_identities):
                continue
            if _group_still_verified_ours(pgid, verified_identities):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass

        for proc in alive:
            _signal_verified_pid(
                proc.pid,
                verified_identities.get(proc.pid),
                sigkill=True,
                strict_verify=strict_verify,
            )

        kill_deadline = time.monotonic() + 0.4
        if alive:
            psutil.wait_procs(alive, timeout=max(0.05, kill_deadline - time.monotonic()))
        while time.monotonic() < kill_deadline:
            if child_popens is not None:
                for pid, popen_ref in list(child_popens.items()):
                    _reap_direct_zombie(pid, popen_ref)
            if all(_is_process_group_verified_empty(pg, verified_identities) for pg in verified_pgids):
                break
            time.sleep(0.02)

    verified_gone_pids: set[int] = set()
    remaining_unverified: list[dict[str, Any]] = []

    for (
        entry,
        pid,
        pgid,
        expected_ct,
        own_group,
        initial_leader_state,
        entry_denied,
        desc_identities,
    ) in entry_snapshots:
        popen_ref = child_popens.get(pid) if child_popens is not None else None
        _reap_direct_zombie(pid, popen_ref)

        if not strict_verify:
            verified_gone_pids.add(pid)
            continue

        if pid <= 0 or expected_ct is None or entry_denied or initial_leader_state == "denied":
            remaining_unverified.append(entry)
            continue

        if initial_leader_state != "matched":
            if own_group:
                if pgid is not None and pgid > 1 and _is_process_group_verified_empty(pgid, verified_identities):
                    verified_gone_pids.add(pid)
                else:
                    remaining_unverified.append(entry)
            else:
                verified_gone_pids.add(pid)
            continue

        post_leader_state, _ = _probe_pid_state(
            pid,
            expected_ct,
            allow_zombie=False,
            require_create_time=True,
        )
        desc_all_absent = all(
            _probe_pid_state(d_pid, d_ct, allow_zombie=False, require_create_time=True)[0]
            == "absent"
            for d_pid, d_ct in desc_identities
        )
        group_clean = True
        if own_group:
            if pgid is None or pgid <= 1:
                group_clean = False
            elif pgid != caller_pgid:
                group_clean = _is_process_group_verified_empty(pgid, verified_identities)

        if post_leader_state == "absent" and desc_all_absent and group_clean:
            verified_gone_pids.add(pid)
        else:
            remaining_unverified.append(entry)

    return verified_gone_pids, remaining_unverified, len(remaining_unverified) == 0


def _terminate_and_verify_children(
    children: list[dict[str, Any]],
    *,
    strict_verify: bool,
    exclude_pid: int | None = None,
    child_popens: dict[int, weakref.ReferenceType[subprocess.Popen[Any]]] | None = None,
) -> tuple[set[int], list[dict[str, Any]], bool]:
    """Terminate verified recorded children/groups and report verified vs. unverified cleanup.

    Invariants:
        - Never signals a PID or process group unless at least one recorded
          ``(pid, create_time)`` proves ownership of that process/group.
        - Under ``strict_verify=True``, a missing or recycled group leader does
          not prove its process group is empty: the group must be verified empty
          without signalling it, otherwise the entry remains unverified.
    """
    captured = _capture_verified_child_targets(
        children,
        strict_verify=strict_verify,
        exclude_pid=exclude_pid,
        child_popens=child_popens,
    )
    return _execute_captured_termination_and_verify(
        captured,
        strict_verify=strict_verify,
        child_popens=child_popens,
    )


def terminate_recorded_children(children: list[dict[str, Any]], exclude_pid: int | None = None) -> None:
    """Terminate and kill all verified recorded child processes and their process groups.

    Handles separately grouped descendants (such as ``solidlsp`` language servers
    started with ``start_new_session=True`` where ``pgid == pid``) by validating
    process creation timestamps before signalling.
    """
    _terminate_and_verify_children(
        children,
        strict_verify=False,
        exclude_pid=exclude_pid,
    )


def _state_matches_identity(state: dict[str, Any], identity: tuple[int, float]) -> bool:
    """Return whether ``state`` belongs to ``(daemon_pid, daemon_create_time)``."""
    try:
        state_pid = int(state.get("daemon_pid", 0))
    except (TypeError, ValueError):
        return False
    state_ct = state.get("daemon_create_time")
    if not isinstance(state_ct, (int, float)):
        return False
    return state_pid == identity[0] and abs(float(state_ct) - float(identity[1])) <= 1e-3


def _write_json_atomic(file_path: str, payload: dict[str, Any]) -> None:
    """Atomically write ``payload`` as UTF-8 JSON to ``file_path`` with mode ``0600``."""
    tmp_path = f"{file_path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
            f.flush()
        os.replace(tmp_path, file_path)
    except OSError:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _unlink_socket_if_matching(socket_path: Any, socket_inode: Any = None) -> None:
    """Unlink ``socket_path`` only when its ``(st_dev, st_ino)`` matches ``socket_inode`` if provided."""
    if not isinstance(socket_path, str) or not socket_path:
        return
    try:
        if isinstance(socket_inode, list) and len(socket_inode) == 2:
            st = os.lstat(socket_path)
            if [st.st_dev, st.st_ino] != [int(socket_inode[0]), int(socket_inode[1])]:
                return
        os.unlink(socket_path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _merge_recorded_child_entries(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge ``startup_children`` and ``children`` preserving startup ownership metadata."""
    merged: dict[tuple[int, Any], dict[str, Any]] = {}
    for entry in state.get("children") or []:
        if not isinstance(entry, dict):
            continue
        key = (int(entry.get("pid", 0)), entry.get("create_time"))
        merged[key] = dict(entry)
    for entry in state.get("startup_children") or []:
        if not isinstance(entry, dict):
            continue
        key = (int(entry.get("pid", 0)), entry.get("create_time"))
        combined = dict(merged.get(key, {}))
        combined.update(entry)
        combined["startup_owned"] = True
        merged[key] = combined
    return list(merged.values())


def _acquire_instance_lock_bounded(lock_file_path: str, timeout: float = 0.3) -> int | None:
    """Acquire ``LOCK_EX`` on ``lock_file_path`` via bounded non-blocking retries.

    Must be called outside ``DaemonController._lock`` so disk lock contention never
    blocks threads holding the controller lock.
    """
    try:
        lock_fd = os.open(lock_file_path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        return None

    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock_fd
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)

    try:
        os.close(lock_fd)
    except OSError:
        pass
    return None


def _release_instance_lock(lock_fd: int | None) -> None:
    """Release and close an instance lock file descriptor."""
    if lock_fd is None:
        return
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(lock_fd)
    except OSError:
        pass


def cleanup_stale_state(
    state_file_path: str,
    *,
    expected_daemon_identity: tuple[int, float] | None = None,
) -> bool:
    """Clean up a crashed or stale daemon, its recorded children, and its socket.

    Invariants:
        - Must be called while holding ``LOCK_EX`` on ``daemon.lock`` for admission or
          reaper cleanup.
        - When ``expected_daemon_identity`` is provided (e.g. by the crash reaper),
          returns ``True`` without touching any process, socket, or ``state.json`` if
          the current state file belongs to a different generation.
        - Captures verified child and group identities before terminating a live
          departing daemon, then refreshes persisted obligations and rechecks
          identities before signalling children or groups.
        - Retains legacy state cleanup behavior for unmarked ``state.json`` files, and
          returns ``False`` (retaining ``state.json`` with remaining obligations) when
          marked ``shared_lsp_startup`` cleanup cannot be verified.
    """
    try:
        with open(state_file_path, encoding="utf-8") as f:
            state = json.load(f)
    except FileNotFoundError:
        return True
    except (json.JSONDecodeError, OSError):
        if expected_daemon_identity is not None:
            return False
        try:
            os.unlink(state_file_path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            return False

    if not isinstance(state, dict):
        if expected_daemon_identity is not None:
            return False
        try:
            os.unlink(state_file_path)
            return True
        except OSError:
            return False

    if expected_daemon_identity is not None and not _state_matches_identity(
        state, expected_daemon_identity
    ):
        return True

    daemon_pid = int(state.get("daemon_pid", 0))
    daemon_ct_raw = state.get("daemon_create_time")
    daemon_ct = float(daemon_ct_raw) if isinstance(daemon_ct_raw, (int, float)) else None
    departing_identity: tuple[int, float] | None = (
        (daemon_pid, daemon_ct) if (daemon_pid > 0 and daemon_ct is not None) else None
    )

    is_marked = bool(
        state.get("shared_lsp_startup")
        or state.get("startup_cleanup_pending")
        or state.get("pending_startup_spawns")
    )

    socket_path = state.get("socket_path")
    socket_inode = state.get("socket_inode")
    reaper_pid_raw = state.get("reaper_pid")
    reaper_pid = int(reaper_pid_raw) if isinstance(reaper_pid_raw, int) else None
    pending_spawns = list(state.get("pending_startup_spawns") or [])
    combined_children = _merge_recorded_child_entries(state)

    daemon_state_before, daemon_proc = _probe_pid_state(
        daemon_pid,
        daemon_ct,
        allow_zombie=False,
        require_create_time=is_marked,
    )
    daemon_inspection_denied = is_marked and daemon_state_before == "denied"

    if daemon_state_before == "matched" and daemon_proc is not None and daemon_pid != os.getpid():
        existing_pids = {int(entry.get("pid", 0)) for entry in combined_children}
        startup_pgids = {
            int(entry["pgid"])
            for entry in combined_children
            if entry.get("startup_owned")
            and isinstance(entry.get("pgid"), int)
            and int(entry["pgid"]) > 1
            and int(entry["pgid"]) != os.getpgrp()
        }
        try:
            for desc in daemon_proc.children(recursive=True):
                if desc.pid == os.getpid() or desc.pid == reaper_pid:
                    continue
                if desc.pid in existing_pids:
                    continue
                try:
                    desc_pgid = os.getpgid(desc.pid)
                except OSError:
                    desc_pgid = desc.pid
                try:
                    desc_ct = desc.create_time()
                except psutil.NoSuchProcess:
                    continue
                except (psutil.AccessDenied, PermissionError):
                    daemon_inspection_denied = True
                    continue
                own_grp = desc_pgid > 1 and desc_pgid == desc.pid and desc_pgid != os.getpgrp()
                combined_children.append(
                    {
                        "pid": desc.pid,
                        "pgid": desc_pgid,
                        "create_time": desc_ct,
                        "own_group": own_grp,
                        "startup_owned": desc_pgid in startup_pgids,
                    }
                )
                existing_pids.add(desc.pid)
        except psutil.NoSuchProcess:
            pass
        except (psutil.AccessDenied, PermissionError):
            daemon_inspection_denied = True

        # Capture verified leader/group identities BEFORE terminating daemon_proc (never using
        # bare SIGSTOP from an attaching shim) so pipe-EOF cannot erase group evidence.
        captured_targets = _capture_verified_child_targets(
            combined_children,
            strict_verify=is_marked,
            exclude_pid=os.getpid(),
        )

        _signal_verified_pid(
            daemon_pid,
            daemon_ct,
            sigkill=True,
            strict_verify=is_marked,
        )
        try:
            daemon_proc.wait(timeout=0.5)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
            pass

        # Re-read state.json after daemon termination so any reservation or child persisted in the
        # final instant before daemon death is merged into verification rather than lost.
        try:
            with open(state_file_path, encoding="utf-8") as f:
                refreshed = json.load(f)
            if isinstance(refreshed, dict) and (
                departing_identity is None
                or _state_matches_identity(refreshed, departing_identity)
            ):
                is_marked = is_marked or bool(
                    refreshed.get("shared_lsp_startup")
                    or refreshed.get("startup_cleanup_pending")
                    or refreshed.get("pending_startup_spawns")
                )
                seen_res_ids = {
                    r.get("reservation_id") for r in pending_spawns if isinstance(r, dict)
                }
                for r_item in refreshed.get("pending_startup_spawns") or []:
                    if isinstance(r_item, dict) and r_item.get("reservation_id") not in seen_res_ids:
                        pending_spawns.append(r_item)
                        seen_res_ids.add(r_item.get("reservation_id"))
                extra_refreshed = [
                    c
                    for c in _merge_recorded_child_entries(refreshed)
                    if int(c.get("pid", 0)) not in existing_pids
                ]
                if extra_refreshed:
                    extra_captured = _capture_verified_child_targets(
                        extra_refreshed,
                        strict_verify=is_marked,
                        exclude_pid=os.getpid(),
                    )
                    captured_targets = _merge_captured_targets(captured_targets, extra_captured)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
    else:
        captured_targets = _capture_verified_child_targets(
            combined_children,
            strict_verify=is_marked,
            exclude_pid=os.getpid(),
        )

    daemon_verified_gone = not daemon_inspection_denied
    if is_marked:
        if daemon_pid <= 0 or daemon_ct is None:
            daemon_verified_gone = False
        elif daemon_pid != os.getpid():
            post_daemon_state, _ = _probe_pid_state(
                daemon_pid,
                daemon_ct,
                allow_zombie=False,
                require_create_time=True,
            )
            if post_daemon_state != "absent":
                daemon_verified_gone = False

    _, remaining_children, children_verified = _execute_captured_termination_and_verify(
        captured_targets,
        strict_verify=is_marked,
    )

    _unlink_socket_if_matching(socket_path, socket_inode)

    cleanup_verified = (not is_marked) or (
        daemon_verified_gone and children_verified and len(pending_spawns) == 0
    )

    try:
        with open(state_file_path, encoding="utf-8") as f:
            latest_state = json.load(f)
    except FileNotFoundError:
        return cleanup_verified
    except (json.JSONDecodeError, OSError):
        return False if is_marked else True

    if (
        isinstance(latest_state, dict)
        and departing_identity is not None
        and not _state_matches_identity(latest_state, departing_identity)
    ):
        return True

    if cleanup_verified:
        try:
            os.unlink(state_file_path)
        except FileNotFoundError:
            pass
        except OSError:
            return False if is_marked else True
        return True

    retained_state = dict(state)
    retained_state["shared_lsp_startup"] = True
    retained_state["startup_cleanup_pending"] = True
    retained_state["children"] = remaining_children
    retained_state["startup_children"] = [
        entry for entry in remaining_children if entry.get("startup_owned", True)
    ]
    retained_state["pending_startup_spawns"] = pending_spawns
    try:
        _write_json_atomic(state_file_path, retained_state)
    except OSError:
        pass
    return False


def run_reaper_sidecar(
    state_file_path: str,
    pipe_fd: int,
    *,
    lock_file_path: str | None = None,
    expected_daemon_identity: tuple[int, float] | None = None,
) -> int:
    """Block until the daemon lifelink pipe closes, then reap that generation under ``daemon.lock``.

    Because the write end of ``pipe_fd`` is held exclusively by the daemon process
    with ``O_CLOEXEC`` enabled, kernel pipe closure is immediate even if the
    daemon is terminated via ``SIGKILL``. Supplies ``expected_daemon_identity`` so a
    delayed reaper never unlinks or signals a replacement generation.
    """
    try:
        while True:
            try:
                chunk = os.read(pipe_fd, 64)
                if not chunk:
                    break
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                break
    finally:
        try:
            os.close(pipe_fd)
        except OSError:
            pass

    if not state_file_path:
        return 0

    resolved_lock_path = lock_file_path or os.path.join(
        os.path.dirname(state_file_path), "daemon.lock"
    )
    lock_parent = os.path.dirname(resolved_lock_path)
    if resolved_lock_path and os.path.isdir(lock_parent):
        try:
            lock_fd = os.open(resolved_lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError:
            cleanup_stale_state(
                state_file_path,
                expected_daemon_identity=expected_daemon_identity,
            )
            return 0
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            cleanup_stale_state(
                state_file_path,
                expected_daemon_identity=expected_daemon_identity,
            )
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass
    else:
        cleanup_stale_state(
            state_file_path,
            expected_daemon_identity=expected_daemon_identity,
        )
    return 0


class DaemonController:
    """Manages shared Serena daemon state, child tracking, and fail-stop containment.

    Invariants:
        - Once ``poisoned`` is set, no new client connections are accepted and no
          further queued ``TaskExecutor`` tasks are started.
        - Startup subprocess spawns inside :meth:`startup_process_scope` persist a
          generation-bound pending obligation in ``state.json`` before ``Popen``
          runs, fence cleanly against shutdown/fail-stop/failure cleanup, and stay
          distinct from the reaper sidecar and non-startup child processes.
        - ``trigger_fail_stop`` performs immediate non-blocking containment
          (fencing startup publication/spawns, unlinking the socket, closing the
          listener, cancelling queued futures, closing active client sockets, and
          reaping verified child process groups while retaining unverified marked
          state) without blocking on ``agent.on_shutdown()``.

    Threading:
        Internal state is guarded by ``self._lock`` (never held across ``Popen`` or
        child process waits) and is safe to access from ``TaskExecutor`` threads,
        startup worker threads, the asyncio event loop thread, and the ``Popen`` hook.
    """

    def __init__(
        self,
        instance_key: str,
        real_project_root: str,
        context_name: str,
        lock_file_path: str,
        state_file_path: str,
        socket_path: str,
        idle_timeout: float,
    ) -> None:
        self.instance_key = instance_key
        self.real_project_root = real_project_root
        self.context_name = context_name
        self.lock_file_path = lock_file_path
        self.state_file_path = state_file_path
        self.socket_path = socket_path
        self.idle_timeout = idle_timeout

        self._lock = threading.RLock()
        self._spawn_cond = threading.Condition(self._lock)
        self._startup_scope_tls = threading.local()
        self._reaper_spawn_tls = threading.local()

        self.poisoned = False
        self.fail_stop_reason: str | None = None
        self.shutting_down = False
        self.active_clients = 0
        self.last_activity_monotonic = time.monotonic()
        self.client_sockets: set[socket.socket] = set()
        self.listener_sock: socket.socket | None = None
        self.socket_inode: list[int] | None = None
        self._socket_unlinked = False
        self._state_finalized = False

        self.agent: Any = None
        self.shared_lsp_startup: Any = None
        self._shared_lsp_startup_enabled = False
        self._startup_spawn_fenced = False
        self._startup_cleanup_unverified = False
        self._next_spawn_reservation_id = 1
        self._pending_startup_spawns: dict[int, dict[str, Any]] = {}

        self.recorded_children: dict[int, dict[str, Any]] = {}
        self.startup_children: dict[int, dict[str, Any]] = {}
        self._verified_gone_pids: set[int] = set()
        self._resolved_reservation_ids: set[int] = set()
        self._child_popens: dict[int, weakref.ReferenceType[subprocess.Popen[Any]]] = {}
        self.reaper_pid: int | None = None
        self._reaper_write_fd: int | None = None
        self._event_loop: Any = None
        self._stop_event: Any = None

        try:
            self.daemon_create_time = psutil.Process(os.getpid()).create_time()
        except Exception:
            self.daemon_create_time = time.time()

    @contextmanager
    def startup_process_scope(self) -> Iterator[None]:
        """Mark subprocess spawns in the calling thread as startup-owned and restore on exit."""
        prev = bool(getattr(self._startup_scope_tls, "active", False))
        self._startup_scope_tls.active = True
        try:
            yield
        finally:
            self._startup_scope_tls.active = prev

    def _in_startup_process_scope(self) -> bool:
        return bool(getattr(self._startup_scope_tls, "active", False))

    def enable_shared_lsp_startup(self, startup_owner: Any) -> None:
        """Enable marked shared LSP startup tracking and persist generation state before ``arm()``."""
        with self._lock:
            self.shared_lsp_startup = startup_owner
            self._shared_lsp_startup_enabled = True
            self._write_state_unlocked(raise_on_error=True)

    def has_shared_lsp_startup(self) -> bool:
        """Return whether this daemon session uses marked shared LSP startup ownership."""
        with self._lock:
            return self.shared_lsp_startup is not None or self._shared_lsp_startup_enabled

    def begin_shutdown_fence(self) -> None:
        """Fence startup publication and further startup spawns before teardown."""
        with self._lock:
            self.shutting_down = True
            self._startup_spawn_fenced = True
            owner = self.shared_lsp_startup
            self._spawn_cond.notify_all()
        if owner is not None:
            owner.begin_shutdown()

    def _reserve_startup_spawn(self) -> int:
        """Reserve and persist a generation-bound startup spawn obligation prior to ``Popen``."""
        with self._lock:
            if self.poisoned or self.shutting_down or self._startup_spawn_fenced:
                raise OSError(
                    errno.ECANCELED,
                    "Shared Serena startup subprocess spawn refused after shutdown/failure fence",
                )
            self._shared_lsp_startup_enabled = True
            reservation_id = self._next_spawn_reservation_id
            self._next_spawn_reservation_id += 1
            self._pending_startup_spawns[reservation_id] = {
                "reservation_id": reservation_id,
                "daemon_pid": os.getpid(),
                "daemon_create_time": self.daemon_create_time,
                "thread_ident": threading.get_ident(),
            }
            try:
                self._write_state_unlocked(raise_on_error=True)
            except OSError:
                self._pending_startup_spawns.pop(reservation_id, None)
                self._spawn_cond.notify_all()
                raise
            return reservation_id

    def _has_inflight_startup_spawns_unlocked(self) -> bool:
        return any(
            not entry.get("unresolved") for entry in self._pending_startup_spawns.values()
        )

    def _merge_unverified_obligations_unlocked(
        self,
        disk_state: dict[str, Any] | None,
        extra_children: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Merge unverified children and pending reservations across disk and RAM under ``_lock``."""
        pending_by_id: dict[Any, dict[str, Any]] = {}
        if isinstance(disk_state, dict):
            for item in disk_state.get("pending_startup_spawns") or []:
                if not isinstance(item, dict):
                    continue
                rid = item.get("reservation_id")
                if isinstance(rid, int) and rid in self._resolved_reservation_ids:
                    continue
                pending_by_id[rid] = dict(item)
        for rid, mem_item in self._pending_startup_spawns.items():
            if rid in self._resolved_reservation_ids:
                continue
            pending_by_id[rid] = dict(mem_item)

        children_by_pid: dict[int, dict[str, Any]] = {}
        if isinstance(disk_state, dict):
            for child_entry in _merge_recorded_child_entries(disk_state):
                c_pid = int(child_entry.get("pid", 0))
                if c_pid in self._verified_gone_pids:
                    continue
                children_by_pid[c_pid] = dict(child_entry)
        for child_entry in self.recorded_children.values():
            c_pid = int(child_entry.get("pid", 0))
            if c_pid in self._verified_gone_pids:
                continue
            merged = dict(children_by_pid.get(c_pid, {}))
            merged.update(child_entry)
            children_by_pid[c_pid] = merged
        for child_entry in self.startup_children.values():
            c_pid = int(child_entry.get("pid", 0))
            if c_pid in self._verified_gone_pids:
                continue
            merged = dict(children_by_pid.get(c_pid, {}))
            merged.update(child_entry)
            merged["startup_owned"] = True
            children_by_pid[c_pid] = merged
        if extra_children is not None:
            for child_entry in extra_children:
                c_pid = int(child_entry.get("pid", 0))
                if c_pid in self._verified_gone_pids:
                    continue
                merged = dict(children_by_pid.get(c_pid, {}))
                merged.update(child_entry)
                children_by_pid[c_pid] = merged

        return list(children_by_pid.values()), list(pending_by_id.values())

    def _reconcile_late_disk_state(
        self,
        *,
        resolved_reservation_id: int | None = None,
        added_child: dict[str, Any] | None = None,
        verified_gone_pids: set[int] | None = None,
        allow_unlink_if_clean: bool = False,
    ) -> None:
        """Reconcile late startup reservation/child updates onto our generation's ``state.json``.

        Acquires ``daemon.lock`` via bounded non-blocking retries outside ``self._lock``
        and checks ``(daemon_pid, daemon_create_time)`` before modifying or unlinking
        ``state.json`` so a newer generation or concurrent unknown obligation is never
        erased.
        """
        lock_fd = _acquire_instance_lock_bounded(self.lock_file_path, timeout=0.3)
        if lock_fd is None:
            return

        my_identity = (os.getpid(), self.daemon_create_time)
        try:
            with self._lock:
                if resolved_reservation_id is not None:
                    self._resolved_reservation_ids.add(resolved_reservation_id)
                if verified_gone_pids:
                    self._verified_gone_pids.update(verified_gone_pids)

                try:
                    with open(self.state_file_path, encoding="utf-8") as f:
                        disk_state = json.load(f)
                except (FileNotFoundError, json.JSONDecodeError, OSError):
                    return

                if not isinstance(disk_state, dict) or not _state_matches_identity(
                    disk_state, my_identity
                ):
                    return

                extra = [added_child] if added_child is not None else None
                disk_children, disk_pending = self._merge_unverified_obligations_unlocked(
                    disk_state,
                    extra_children=extra,
                )
                disk_startup_children = [
                    entry for entry in disk_children if entry.get("startup_owned", True)
                ]

                if (
                    allow_unlink_if_clean
                    and self._state_finalized
                    and not disk_pending
                    and not disk_children
                    and not disk_startup_children
                    and not self._startup_cleanup_unverified
                ):
                    try:
                        os.unlink(self.state_file_path)
                    except OSError:
                        pass
                    return

                updated_state = dict(disk_state)
                updated_state["shared_lsp_startup"] = True
                updated_state["children"] = disk_children
                updated_state["startup_children"] = disk_startup_children
                updated_state["pending_startup_spawns"] = disk_pending
                if self._state_finalized or disk_state.get("startup_cleanup_pending"):
                    updated_state["startup_cleanup_pending"] = True
                try:
                    _write_json_atomic(self.state_file_path, updated_state)
                except OSError:
                    pass
        finally:
            _release_instance_lock(lock_fd)

    def _abort_startup_spawn(
        self,
        reservation_id: int,
        popen_obj: subprocess.Popen[Any] | None,
    ) -> None:
        """Handle an exception raised inside ``Popen.__init__`` for a reserved startup spawn."""
        if popen_obj is not None:
            self._complete_startup_spawn(reservation_id, popen_obj, force_terminate=True)
            return

        with self._lock:
            is_late = self._state_finalized or self.shutting_down or self.poisoned
            saved = self._pending_startup_spawns.pop(reservation_id, None)
            if not is_late:
                try:
                    self._write_state_unlocked(raise_on_error=True)
                    self._resolved_reservation_ids.add(reservation_id)
                except OSError:
                    if saved is not None:
                        self._pending_startup_spawns[reservation_id] = saved
                finally:
                    self._spawn_cond.notify_all()
                return
            self._resolved_reservation_ids.add(reservation_id)
            self._spawn_cond.notify_all()

        self._reconcile_late_disk_state(
            resolved_reservation_id=reservation_id,
            allow_unlink_if_clean=True,
        )

    def _complete_startup_spawn(
        self,
        reservation_id: int,
        popen_obj: subprocess.Popen[Any],
        *,
        force_terminate: bool = False,
    ) -> None:
        """Complete startup spawn registration with verified identity or terminate if fenced."""
        pid = getattr(popen_obj, "pid", None)
        if not isinstance(pid, int) or pid <= 0:
            with self._lock:
                rec = self._pending_startup_spawns.setdefault(
                    reservation_id,
                    {
                        "reservation_id": reservation_id,
                        "daemon_pid": os.getpid(),
                        "daemon_create_time": self.daemon_create_time,
                        "thread_ident": threading.get_ident(),
                    },
                )
                rec["unresolved"] = True
                self._startup_cleanup_unverified = True
                is_late = self._state_finalized or self.shutting_down or self.poisoned
                if not is_late:
                    self._write_state_unlocked(raise_on_error=False)
                self._spawn_cond.notify_all()
            if is_late:
                self._reconcile_late_disk_state(allow_unlink_if_clean=False)
            raise OSError(errno.ESRCH, "Startup subprocess completed without a valid PID")

        proc = _inspect_pid_identity(pid, None, allow_zombie=True, require_create_time=False)
        create_time: float | None = None
        if proc is not None:
            try:
                create_time = proc.create_time()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                create_time = None

        if create_time is None:
            try:
                popen_obj.kill()
            except Exception:
                pass
            with self._lock:
                rec = self._pending_startup_spawns.setdefault(
                    reservation_id,
                    {
                        "reservation_id": reservation_id,
                        "daemon_pid": os.getpid(),
                        "daemon_create_time": self.daemon_create_time,
                        "thread_ident": threading.get_ident(),
                    },
                )
                rec["unresolved"] = True
                self._startup_cleanup_unverified = True
                is_late = self._state_finalized or self.shutting_down or self.poisoned
                if not is_late:
                    self._write_state_unlocked(raise_on_error=False)
                self._spawn_cond.notify_all()
            if is_late:
                self._reconcile_late_disk_state(allow_unlink_if_clean=False)
            raise OSError(errno.ESRCH, f"Unable to verify creation identity for startup PID {pid}")

        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = pid
        own_group = pgid > 1 and pgid == pid and pgid != os.getpgrp()

        entry = {
            "pid": pid,
            "pgid": pgid,
            "create_time": create_time,
            "own_group": own_group,
            "startup_owned": True,
        }
        popen_ref = weakref.ref(popen_obj)

        with self._lock:
            self._verified_gone_pids.discard(pid)
            self.recorded_children[pid] = entry
            self.startup_children[pid] = entry
            self._child_popens[pid] = popen_ref
            saved_reservation = self._pending_startup_spawns.pop(reservation_id, None)
            is_late = self._state_finalized or self.shutting_down or self.poisoned
            fenced = force_terminate or is_late or self._startup_spawn_fenced
            if not is_late:
                try:
                    self._write_state_unlocked(raise_on_error=True)
                    self._resolved_reservation_ids.add(reservation_id)
                except OSError:
                    if saved_reservation is not None:
                        self._pending_startup_spawns[reservation_id] = saved_reservation
                    fenced = True
            else:
                self._resolved_reservation_ids.add(reservation_id)
            self._spawn_cond.notify_all()

        if is_late:
            self._reconcile_late_disk_state(
                resolved_reservation_id=reservation_id,
                added_child=entry,
                allow_unlink_if_clean=False,
            )

        if fenced:
            verified_gone, _, _ = _terminate_and_verify_children(
                [entry],
                strict_verify=True,
                exclude_pid=os.getpid(),
                child_popens={pid: popen_ref},
            )
            child_is_gone = pid in verified_gone
            with self._lock:
                if child_is_gone:
                    self._verified_gone_pids.add(pid)
                    self.startup_children.pop(pid, None)
                    self.recorded_children.pop(pid, None)
                    self._child_popens.pop(pid, None)
                now_late = self._state_finalized or self.shutting_down or self.poisoned
                if child_is_gone and not now_late:
                    self._write_state_unlocked(raise_on_error=False)
            if now_late and child_is_gone:
                self._reconcile_late_disk_state(
                    resolved_reservation_id=reservation_id,
                    verified_gone_pids={pid},
                    allow_unlink_if_clean=True,
                )
            if not force_terminate:
                raise OSError(
                    errno.ECANCELED,
                    "Startup subprocess spawned across shutdown/failure fence; terminated",
                )

    def finish_lsp_startup_failure(self) -> bool:
        """Verify cleanup of startup-owned processes on LSP init failure, or enter containment.

        Invariants:
            - Terminates and verifies only startup-owned processes (preserving the
              reaper sidecar and non-startup child processes).
            - Returns ``True`` only when no in-flight startup spawns remain and all
              startup-owned children and their process groups are verified gone.
            - On unverified cleanup, retains marked ``state.json`` evidence and enters
              existing fail-stop containment to close client admission immediately.
        """
        with self._lock:
            if self.poisoned or self.shutting_down:
                return False
            self._startup_spawn_fenced = True
            deadline = time.monotonic() + 0.5
            while self._has_inflight_startup_spawns_unlocked():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._spawn_cond.wait(timeout=remaining)
            has_pending = bool(self._pending_startup_spawns)
            startup_entries = list(self.startup_children.values())
            popens = dict(self._child_popens)

        verified_gone_pids, _, children_verified = _terminate_and_verify_children(
            startup_entries,
            strict_verify=True,
            exclude_pid=os.getpid(),
            child_popens=popens,
        )

        with self._lock:
            self._verified_gone_pids.update(verified_gone_pids)
            for gone_pid in verified_gone_pids:
                self.startup_children.pop(gone_pid, None)
                self.recorded_children.pop(gone_pid, None)
                self._child_popens.pop(gone_pid, None)

            if (
                not self.poisoned
                and not self.shutting_down
                and not has_pending
                and not self._pending_startup_spawns
                and not self._startup_cleanup_unverified
                and children_verified
                and not self.startup_children
            ):
                try:
                    self._write_state_unlocked(raise_on_error=True)
                    return True
                except OSError:
                    pass

            self._write_state_unlocked(
                raise_on_error=False,
                startup_cleanup_pending=True,
            )

        self._contain_daemon(
            "Unverified LSP startup failure cleanup; entering containment",
            exit_immediately=False,
        )
        return False

    def install_popen_hook(self) -> None:
        """Hook ``subprocess.Popen.__init__`` to fence and record spawned child process groups."""
        current_init = subprocess.Popen.__init__
        if getattr(current_init, "_serena_shared_hooked", False):
            current_init._serena_shared_controller = self  # type: ignore[attr-defined]
            return

        orig_init = current_init

        def hooked_init(popen_self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
            active_ctrl: DaemonController = hooked_init._serena_shared_controller  # type: ignore[attr-defined]
            if bool(getattr(active_ctrl._reaper_spawn_tls, "active", False)):
                orig_init(popen_self, *args, **kwargs)
                return

            if active_ctrl._in_startup_process_scope():
                reservation_id = active_ctrl._reserve_startup_spawn()
                try:
                    orig_init(popen_self, *args, **kwargs)
                except BaseException:
                    pid_on_err = getattr(popen_self, "pid", None)
                    rc_on_err = getattr(popen_self, "returncode", None)
                    unreaped_popen: subprocess.Popen[Any] | None = None
                    if isinstance(pid_on_err, int) and pid_on_err > 0:
                        if rc_on_err is None:
                            unreaped_popen = popen_self
                        elif bool(kwargs.get("start_new_session")) and not _is_process_group_verified_empty(
                            pid_on_err, {}
                        ):
                            unreaped_popen = popen_self
                    active_ctrl._abort_startup_spawn(reservation_id, unreaped_popen)
                    raise
                active_ctrl._complete_startup_spawn(reservation_id, popen_self)
                return

            orig_init(popen_self, *args, **kwargs)
            pid = getattr(popen_self, "pid", None)
            if isinstance(pid, int) and pid > 0 and pid != active_ctrl.reaper_pid:
                active_ctrl.record_child_process(pid, popen_obj=popen_self)

        hooked_init._serena_shared_hooked = True  # type: ignore[attr-defined]
        hooked_init._serena_shared_controller = self  # type: ignore[attr-defined]
        subprocess.Popen.__init__ = hooked_init  # type: ignore[method-assign]

    def start_reaper_sidecar(self) -> None:
        """Spawn the lifelink pipe reaper process bound to this daemon's ``(pid, create_time)``."""
        read_fd, write_fd = os.pipe()
        os.set_inheritable(write_fd, False)
        self._reaper_write_fd = write_fd
        self._reaper_spawn_tls.active = True
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--reaper",
                    "--state-file",
                    self.state_file_path,
                    "--lock-file",
                    self.lock_file_path,
                    "--daemon-pid",
                    str(os.getpid()),
                    "--daemon-create-time",
                    repr(self.daemon_create_time),
                    "--pipe-fd",
                    str(read_fd),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(read_fd,),
                start_new_session=True,
            )
        finally:
            self._reaper_spawn_tls.active = False
        os.close(read_fd)
        with self._lock:
            self.reaper_pid = proc.pid
            self.recorded_children.pop(proc.pid, None)
            self.startup_children.pop(proc.pid, None)

    def record_child_process(
        self,
        pid: int,
        *,
        popen_obj: subprocess.Popen[Any] | None = None,
    ) -> None:
        """Record a non-startup child process PID, PGID, and creation timestamp in ``state.json``."""
        proc = _inspect_pid_identity(pid, None, allow_zombie=True, require_create_time=False)
        if proc is None:
            return
        try:
            create_time = proc.create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = pid
        own_group = pgid > 1 and pgid == pid and pgid != os.getpgrp()

        with self._lock:
            if pid == self.reaper_pid:
                return
            existing = self.recorded_children.get(pid)
            startup_owned = bool(existing and existing.get("startup_owned"))
            entry = {
                "pid": pid,
                "pgid": pgid,
                "create_time": create_time,
                "own_group": own_group,
                "startup_owned": startup_owned,
            }
            self.recorded_children[pid] = entry
            if startup_owned:
                self.startup_children[pid] = entry
            if popen_obj is not None:
                self._child_popens[pid] = weakref.ref(popen_obj)
            if not self.poisoned and not self.shutting_down and not self._state_finalized:
                self._write_state_unlocked(raise_on_error=False)

    def _collect_all_children_unlocked(self) -> list[dict[str, Any]]:
        """Collect all recorded children plus any current psutil descendants without clearing pending spawns."""
        startup_pgids = {
            int(entry["pgid"])
            for entry in self.startup_children.values()
            if isinstance(entry.get("pgid"), int)
            and int(entry["pgid"]) > 1
            and int(entry["pgid"]) != os.getpgrp()
        }
        try:
            me = psutil.Process(os.getpid())
            for desc in me.children(recursive=True):
                if desc.pid == self.reaper_pid:
                    continue
                if desc.pid not in self.recorded_children:
                    try:
                        pgid = os.getpgid(desc.pid)
                    except OSError:
                        pgid = desc.pid
                    try:
                        ct = desc.create_time()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                    own_group = pgid > 1 and pgid == desc.pid and pgid != os.getpgrp()
                    is_startup_desc = pgid in startup_pgids
                    entry = {
                        "pid": desc.pid,
                        "pgid": pgid,
                        "create_time": ct,
                        "own_group": own_group,
                        "startup_owned": is_startup_desc,
                    }
                    self.recorded_children[desc.pid] = entry
                    if is_startup_desc:
                        self.startup_children[desc.pid] = entry
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return list(self.recorded_children.values())

    def write_state(self) -> None:
        """Atomically persist daemon metadata and tracked child processes to ``state.json``."""
        with self._lock:
            if self.poisoned or self.shutting_down or self._state_finalized:
                return
            self._write_state_unlocked(raise_on_error=False)

    def _build_state_payload_unlocked(
        self,
        *,
        children_override: list[dict[str, Any]] | None = None,
        startup_children_override: list[dict[str, Any]] | None = None,
        startup_cleanup_pending: bool = False,
    ) -> dict[str, Any]:
        children = (
            children_override
            if children_override is not None
            else self._collect_all_children_unlocked()
        )
        payload: dict[str, Any] = {
            "instance_key": self.instance_key,
            "daemon_pid": os.getpid(),
            "daemon_create_time": self.daemon_create_time,
            "project_root": self.real_project_root,
            "context": self.context_name,
            "socket_path": self.socket_path,
            "children": children,
        }
        if self.socket_inode is not None:
            payload["socket_inode"] = list(self.socket_inode)
        if self.reaper_pid is not None:
            payload["reaper_pid"] = self.reaper_pid
        if self.shared_lsp_startup is not None or self._shared_lsp_startup_enabled:
            startup_list = (
                startup_children_override
                if startup_children_override is not None
                else list(self.startup_children.values())
            )
            payload["shared_lsp_startup"] = True
            payload["startup_children"] = startup_list
            payload["pending_startup_spawns"] = list(self._pending_startup_spawns.values())
            if startup_cleanup_pending or self._startup_cleanup_unverified:
                payload["startup_cleanup_pending"] = True
        return payload

    def _write_state_unlocked(
        self,
        *,
        raise_on_error: bool = False,
        startup_cleanup_pending: bool = False,
    ) -> None:
        payload = self._build_state_payload_unlocked(
            startup_cleanup_pending=startup_cleanup_pending
        )
        try:
            _write_json_atomic(self.state_file_path, payload)
        except OSError:
            if raise_on_error:
                raise

    def unlink_own_socket_and_close_listener(self) -> None:
        """Idempotently unlink this daemon's socket inode and close ``listener_sock``."""
        with self._lock:
            listener = self.listener_sock
            self.listener_sock = None
            should_unlink = not self._socket_unlinked
            self._socket_unlinked = True
            sock_inode = self.socket_inode

        if should_unlink:
            _unlink_socket_if_matching(self.socket_path, sock_inode)

        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass

    def close_active_clients(self) -> None:
        """Immediately shut down and close all connected client sockets."""
        with self._lock:
            clients = list(self.client_sockets)
            self.client_sockets.clear()
        for client_sock in clients:
            try:
                client_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                client_sock.close()
            except OSError:
                pass

    def unlink_own_state_under_held_lock(self) -> None:
        """Unlink ``state.json`` for unmarked idle shutdown when caller already holds ``daemon.lock``."""
        my_identity = (os.getpid(), self.daemon_create_time)
        with self._lock:
            self._state_finalized = True
            try:
                with open(self.state_file_path, encoding="utf-8") as f:
                    disk_state = json.load(f)
            except FileNotFoundError:
                return
            except (json.JSONDecodeError, OSError):
                disk_state = None

            if isinstance(disk_state, dict) and not _state_matches_identity(
                disk_state, my_identity
            ):
                return
            try:
                os.unlink(self.state_file_path)
            except OSError:
                pass

    def _finalize_state_on_exit(
        self,
        remaining_children: list[dict[str, Any]],
        cleanup_verified: bool,
    ) -> None:
        """Finalize ``state.json`` under bounded ``daemon.lock`` validating our generation.

        Merges any late-registered children and unresolved reservations from both
        RAM and ``disk_state`` under the generation lock, requiring proof of absence
        (``_verified_gone_pids``) rather than relying solely on the pre-teardown
        snapshot before unlinking ``state.json``.
        """
        my_identity = (os.getpid(), self.daemon_create_time)
        lock_fd = _acquire_instance_lock_bounded(self.lock_file_path, timeout=0.3)
        if lock_fd is None:
            return

        try:
            with self._lock:
                self._state_finalized = True
                try:
                    with open(self.state_file_path, encoding="utf-8") as f:
                        disk_state = json.load(f)
                except FileNotFoundError:
                    return
                except (json.JSONDecodeError, OSError):
                    disk_state = None

                if isinstance(disk_state, dict) and not _state_matches_identity(
                    disk_state, my_identity
                ):
                    return

                is_marked = self.shared_lsp_startup is not None or self._shared_lsp_startup_enabled
                if not is_marked:
                    try:
                        os.unlink(self.state_file_path)
                    except OSError:
                        pass
                    return

                merged_children, merged_pending = self._merge_unverified_obligations_unlocked(
                    disk_state if isinstance(disk_state, dict) else None,
                    extra_children=remaining_children,
                )
                can_unlink = (
                    cleanup_verified
                    and not merged_children
                    and not merged_pending
                    and not self._startup_cleanup_unverified
                )
                if can_unlink:
                    try:
                        os.unlink(self.state_file_path)
                    except OSError:
                        pass
                else:
                    retained = self._build_state_payload_unlocked(
                        children_override=merged_children,
                        startup_children_override=[
                            entry
                            for entry in merged_children
                            if entry.get("startup_owned", True)
                        ],
                        startup_cleanup_pending=True,
                    )
                    retained["pending_startup_spawns"] = merged_pending
                    try:
                        _write_json_atomic(self.state_file_path, retained)
                    except OSError:
                        pass
        finally:
            _release_instance_lock(lock_fd)

    def teardown_and_finalize(self, *, spawn_wait_timeout: float = 0.5) -> None:
        """Fence startup, terminate recorded children within a finite bound, and finalize state.

        Preserves baseline unmarked/legacy SIGTERM ordering (stopping children prior
        to socket unlink) while keeping early socket removal and retained state
        ownership on marked ``shared_lsp_startup`` sessions.
        """
        is_marked = self.has_shared_lsp_startup()
        if is_marked:
            self.begin_shutdown_fence()
            self.unlink_own_socket_and_close_listener()
        else:
            with self._lock:
                self.shutting_down = True

        with self._lock:
            if is_marked and self._state_finalized:
                return
            if is_marked:
                deadline = time.monotonic() + spawn_wait_timeout
                while self._has_inflight_startup_spawns_unlocked():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._spawn_cond.wait(timeout=remaining)
                is_marked = self.shared_lsp_startup is not None or self._shared_lsp_startup_enabled
            children = self._collect_all_children_unlocked()
            popens = dict(self._child_popens)

        verified_gone_pids, remaining_children, children_verified = _terminate_and_verify_children(
            children,
            strict_verify=is_marked,
            exclude_pid=os.getpid(),
            child_popens=popens,
        )
        with self._lock:
            self._verified_gone_pids.update(verified_gone_pids)
            for gone_pid in verified_gone_pids:
                self.recorded_children.pop(gone_pid, None)
                self.startup_children.pop(gone_pid, None)
                self._child_popens.pop(gone_pid, None)

        if not is_marked:
            self.unlink_own_socket_and_close_listener()

        self._finalize_state_on_exit(remaining_children, children_verified)

    def register_client(self, sock: socket.socket) -> bool:
        """Register an accepted client socket if the daemon is healthy."""
        with self._lock:
            if self.poisoned or self.shutting_down:
                return False
            self.active_clients += 1
            self.last_activity_monotonic = time.monotonic()
            self.client_sockets.add(sock)
            return True

    def unregister_client(self, sock: socket.socket) -> None:
        """Unregister a disconnected client socket and update idle activity timestamp."""
        with self._lock:
            self.client_sockets.discard(sock)
            if self.active_clients > 0:
                self.active_clients -= 1
            self.last_activity_monotonic = time.monotonic()

    def _contain_daemon(self, reason: str, *, exit_immediately: bool) -> None:
        """Execute immediate non-blocking containment of clients, queue, and child groups."""
        with self._lock:
            if self.poisoned:
                return
            self.poisoned = True
            self._startup_spawn_fenced = True
            self.fail_stop_reason = reason
            owner = self.shared_lsp_startup
            loop = self._event_loop
            stop_ev = self._stop_event
            self._spawn_cond.notify_all()

        if owner is not None:
            owner.begin_shutdown()

        sys.stderr.write(f"[serena-shared-mcp] FAIL-STOP containment triggered: {reason}\n")
        sys.stderr.flush()

        # 1. Prevent any new client from connecting.
        self.unlink_own_socket_and_close_listener()

        # 2. Cancel all queued (not-yet-started) tasks in TaskExecutor so waiting callers wake.
        agent = self.agent
        if agent is not None:
            executor = getattr(agent, "_task_executor", None)
            if executor is not None:
                lock = getattr(executor, "_task_executor_lock", None)
                queue = getattr(executor, "_task_executor_queue", None)
                if lock is not None and isinstance(queue, list):
                    with lock:
                        queued_tasks = list(queue)
                        queue.clear()
                    for queued in queued_tasks:
                        try:
                            queued.cancel()
                        except Exception:
                            pass

        # 3. Drop all active client connections immediately so clients fail closed.
        self.close_active_clients()

        # 4. Terminate recorded child process groups without calling blocking agent.on_shutdown().
        self.teardown_and_finalize(spawn_wait_timeout=0.15)

        if exit_immediately:
            os._exit(1)

        if loop is not None and stop_ev is not None:
            try:
                loop.call_soon_threadsafe(stop_ev.set)
            except RuntimeError:
                pass

    def trigger_fail_stop(self, reason: str) -> None:
        """Execute immediate non-blocking containment and terminate the daemon."""
        self._contain_daemon(reason, exit_immediately=True)


_ACTIVE_TOOL_TASKS: dict[int, list[Any]] = {}
_ACTIVE_TOOL_TASKS_LOCK = threading.Lock()


def install_strict_task_executor_guards(controller: DaemonController) -> None:
    """Harden ``TaskExecutor`` and ``SerenaFastMCPTool`` against timeout/cancellation overlap.

    Stock Serena's ``Task.wait_until_done()`` returns ``False`` on ``TimeoutError``
    and ``True`` on ``CancelledError`` while the underlying worker thread is still
    executing ``self._function()``. This guard tracks actual thread execution start
    and completion via :class:`threading.Event` instances and guarantees that:
    1. A task cancelled before its worker thread starts never runs ``_function()``.
    2. If ``wait_until_done()`` exits (due to timeout OR cancellation) while the
       worker thread has started and has not finished, the executor NEVER pops or
       starts the next queued task, and instead triggers immediate non-blocking
       fail-stop containment.
    3. If an MCP tool coroutine is cancelled (e.g., client disconnect or
       ``notifications/cancelled``), the issued ``TaskExecutor.Task`` is cancelled
       immediately so ``wait_until_done()`` wakes and contains the daemon.
    """
    import serena.agent as serena_agent_mod
    import serena.mcp as serena_mcp_mod
    import serena.task_executor as task_executor_mod
    from sensai.util.logging import LogTime

    executor_cls = task_executor_mod.TaskExecutor
    task_cls = executor_cls.Task
    log = task_executor_mod.log

    orig_task_init = task_cls.__init__

    def guarded_task_init(
        self: Any,
        function: Callable[[], Any],
        name: str,
        logged: bool = True,
        timeout: float | None = None,
    ) -> None:
        orig_task_init(self, function=function, name=name, logged=logged, timeout=timeout)
        self._state_lock = threading.Lock()
        self._started_execution = threading.Event()
        self._finished_execution = threading.Event()

    def guarded_task_start(self: Any) -> None:
        def run_task() -> None:
            with self._state_lock:
                if self.future.done() or controller.poisoned:
                    self._finished_execution.set()
                    if self.logged:
                        log.info(
                            f"Task {self.name} was already completed/cancelled; skipping execution"
                        )
                    return
                self._started_execution.set()

            try:
                with LogTime(self.name, logger=log, enabled=self.logged):
                    result = self._function()
                    if not self.future.done():
                        self.future.set_result(result)
            except BaseException as exc:
                if not self.future.done():
                    if isinstance(exc, Exception):
                        log.error(f"Error during execution of {self.name}: {exc}", exc_info=exc)
                    self.future.set_exception(exc)
            finally:
                self._finished_execution.set()

        thread = threading.Thread(target=run_task, name=self.name, daemon=True)
        thread.start()

    def guarded_task_cancel(self: Any) -> None:
        with self._state_lock:
            self.future.cancel()

    def guarded_process_task_queue(self: Any) -> None:
        last_running_task: Any = None
        while not controller.poisoned and not controller.shutting_down:
            if (
                last_running_task is not None
                and last_running_task._started_execution.is_set()
                and not last_running_task._finished_execution.is_set()
            ):
                controller.trigger_fail_stop(
                    f"Previous task {last_running_task.name} still running; refusing overlap"
                )
                return

            task: Any = None
            with self._task_executor_lock:
                if len(self._task_executor_queue) > 0:
                    task = self._task_executor_queue.pop(0)
            if task is None:
                time.sleep(0.02)
                continue

            with task._state_lock:
                if task.future.done():
                    task._finished_execution.set()
                    continue

            with self._task_executor_lock:
                self._task_executor_current_task = task
            if task.logged:
                log.info("Starting execution of %s", task.name)

            last_running_task = task
            task.start()

            is_done = task.wait_until_done()
            was_cancelled = task.future.cancelled()
            started = task._started_execution.is_set()
            finished = task._finished_execution.is_set()
            if started and not finished:
                finished = task._finished_execution.wait(timeout=0.05)

            if not is_done or (started and not finished) or (was_cancelled and started and not finished):
                reason = (
                    f"Task {task.name} uncontained after wait_until_done "
                    f"(is_done={is_done}, cancelled={was_cancelled}, "
                    f"started={started}, finished={finished})"
                )
                controller.trigger_fail_stop(reason)
                return

            # Refresh recorded children in state.json after each completed task (e.g. LSP starts).
            controller.write_state()

            with self._task_executor_lock:
                self._task_executor_current_task = None
                if task.logged:
                    self._task_executor_last_executed_task_info = self.TaskInfo.from_task(
                        task, is_running=False
                    )

            if self._task_completion_callback is not None:
                try:
                    self._task_completion_callback()
                except Exception as exc:
                    log.error(
                        f"Error in task completion callback after executing {task.name}: {exc}",
                        exc_info=exc,
                    )

    task_cls.__init__ = guarded_task_init  # type: ignore[method-assign]
    task_cls.start = guarded_task_start  # type: ignore[method-assign]
    task_cls.cancel = guarded_task_cancel  # type: ignore[method-assign]
    executor_cls._process_task_queue = guarded_process_task_queue  # type: ignore[method-assign]

    # Hook SerenaAgent.issue_task to associate issued tasks with any active MCP tool call thread.
    orig_issue_task = serena_agent_mod.SerenaAgent.issue_task

    def tracked_issue_task(self: Any, *args: Any, **kwargs: Any) -> Any:
        task_obj = orig_issue_task(self, *args, **kwargs)
        tid = threading.get_ident()
        with _ACTIVE_TOOL_TASKS_LOCK:
            bucket = _ACTIVE_TOOL_TASKS.get(tid)
            if bucket is not None:
                bucket.append(task_obj)
        return task_obj

    serena_agent_mod.SerenaAgent.issue_task = tracked_issue_task  # type: ignore[method-assign]

    # Override SerenaFastMCPTool.run so async cancellation (client disconnect or
    # notifications/cancelled) abandons the sync waiter thread and cancels the
    # underlying TaskExecutor.Task immediately.
    fast_tool_cls = serena_mcp_mod.SerenaFastMCPTool
    import anyio
    from mcp.server.mcpserver.exceptions import (
        ResourceError,
        ToolError,
        UnexpectedResourceError,
        UnexpectedToolError,
    )
    from mcp.shared.exceptions import MCPError
    from pydantic import ValidationError

    async def cancellable_tool_run(
        self: Any,
        arguments: dict[str, Any],
        context: Any,
        convert_result: bool = False,
    ) -> Any:
        for param_alias, param_name in self._param_aliases.items():
            if param_alias in arguments and param_name not in arguments:
                arguments[param_name] = arguments.pop(param_alias)

        try:
            validated = self.fn_metadata.validate_arguments(arguments)
        except ValidationError as exc:
            raise ToolError(f"Error executing tool {self.name}: {exc}") from exc
        except MCPError:
            raise
        except Exception as exc:
            raise UnexpectedToolError(f"Error executing tool {self.name}") from exc

        pass_directly: dict[str, Any] = {}
        if self.context_kwarg is not None:
            pass_directly[self.context_kwarg] = context
        call_kwargs = validated | pass_directly

        issued_tasks: list[Any] = []

        def invoke_sync() -> Any:
            tid = threading.get_ident()
            with _ACTIVE_TOOL_TASKS_LOCK:
                _ACTIVE_TOOL_TASKS[tid] = issued_tasks
            try:
                return self.fn(**call_kwargs)
            finally:
                with _ACTIVE_TOOL_TASKS_LOCK:
                    _ACTIVE_TOOL_TASKS.pop(tid, None)

        def _retire_if_lsm_poisoned() -> None:
            if getattr(controller, "has_shared_lsp_startup", lambda: False)():
                return
            agent = controller.agent
            active_proj = agent.get_active_project() if agent is not None else None
            if (
                active_proj is not None
                and getattr(active_proj, "_language_server_manager_init_error", None) is not None
            ):
                controller.trigger_fail_stop(
                    "Language server manager initialization failed; retiring poisoned daemon"
                )

        try:
            result = await anyio.to_thread.run_sync(
                invoke_sync,
                abandon_on_cancel=True,
            )
            if convert_result:
                result = self.fn_metadata.convert_result(result)
            _retire_if_lsm_poisoned()
            return result
        except MCPError:
            _retire_if_lsm_poisoned()
            raise
        except (UnexpectedToolError, UnexpectedResourceError) as exc:
            _retire_if_lsm_poisoned()
            raise UnexpectedToolError(f"Error executing tool {self.name}: {exc}") from exc
        except (ToolError, ResourceError) as exc:
            _retire_if_lsm_poisoned()
            raise ToolError(f"Error executing tool {self.name}: {exc}") from exc
        except Exception as exc:
            _retire_if_lsm_poisoned()
            raise UnexpectedToolError(f"Error executing tool {self.name}") from exc
        except BaseException:
            # CancelledError (from client disconnect or MCP cancellation notification)
            for task_obj in list(issued_tasks):
                try:
                    task_obj.cancel()
                except Exception:
                    pass
            raise

    fast_tool_cls.run = cancellable_tool_run  # type: ignore[method-assign]


def validate_and_freeze_mcp_server(
    factory: Any,
    mcp_server: Any,
    real_project_root: str,
) -> None:
    """Validate project pinning, single-project mode, disabled activation, and no dashboard.

    Populates the MCP tool manager once and replaces the low-level server lifespan
    with a no-op context manager so concurrent client connects/disconnects do not
    re-populate or clear ``mcp_server._tool_manager._tools`` or shut down the shared
    :class:`SerenaAgent`.

    Raises:
        SecurityValidationError: If any security or pinning invariant is violated.
    """
    agent = getattr(factory, "agent", None)
    if agent is None:
        raise SecurityValidationError("SerenaAgent failed to initialize")

    activation_err = getattr(agent, "_project_activation_error", None)
    if activation_err is not None:
        raise SecurityValidationError(f"Project activation failed: {activation_err}")

    active_project = agent.get_active_project()
    if active_project is None:
        raise SecurityValidationError("No active project after startup activation")

    lsm_init_err = getattr(active_project, "_language_server_manager_init_error", None)
    if lsm_init_err is not None:
        raise SecurityValidationError(
            f"Language server manager initialization failed: {lsm_init_err}"
        )

    actual_root = os.path.realpath(str(active_project.project_root))
    if actual_root != real_project_root:
        raise SecurityValidationError(
            f"Active project root mismatch: actual {actual_root!r} != expected {real_project_root!r}"
        )

    if not agent.is_single_project() or not getattr(agent, "_is_single_project", False):
        raise SecurityValidationError(
            f"Agent is not in single-project mode (context={factory.context.name!r})"
        )

    if getattr(agent, "_dashboard_manager", None) is not None:
        raise SecurityValidationError("Web dashboard manager must be disabled in shared mode")

    if getattr(agent, "_gui_log_viewer", None) is not None:
        raise SecurityValidationError("GUI log viewer must be disabled in shared mode")

    if bool(getattr(agent.serena_config, "web_dashboard", False)):
        raise SecurityValidationError("serena_config.web_dashboard remained True")

    openai_compatible = factory.context.name in ["chatgpt", "codex", "oaicompat-agent"]
    agent_context = agent.get_context()
    factory._set_mcp_tools(
        mcp_server,
        openai_tool_compatible=openai_compatible,
        structured_output=agent_context.structured_tool_output,
    )

    active_tool_names = set(agent.get_active_tool_names())
    exposed_tool_names = set(mcp_server._tool_manager._tools.keys())
    forbidden_tools = {"activate_project", "remove_project", "switch_modes"} & (
        active_tool_names | exposed_tool_names
    )
    if "activate_project" in active_tool_names or "activate_project" in exposed_tool_names:
        raise SecurityValidationError(
            f"Forbidden project switching tool exposed: {sorted(forbidden_tools)}"
        )
    if "remove_project" in active_tool_names or "remove_project" in exposed_tool_names:
        raise SecurityValidationError("Forbidden remove_project tool exposed")

    @asynccontextmanager
    async def shared_session_lifespan(_server: Any) -> AsyncIterator[dict[str, Any]]:
        yield {}

    mcp_server._lowlevel_server.lifespan = shared_session_lifespan


def _parse_jsonrpc_message(line_text: str) -> Any:
    """Deserialize an inbound MCP JSON-RPC message line across MCP SDK 1.x and 2.x.

    Invariants:
        Uses ``mcp.types.jsonrpc_message_adapter`` when present (MCP SDK >= 2.0,
        where ``JSONRPCMessage`` is a ``types.UnionType``) and falls back to
        ``JSONRPCMessage.model_validate_json`` on MCP SDK 1.x.

    Threading:
        Stateless and safe for concurrent calls on the asyncio event loop.

    Raises:
        ValidationError: If ``line_text`` is not a valid JSON-RPC 2.0 frame.
    """
    import mcp.types as mcp_types

    adapter = getattr(mcp_types, "jsonrpc_message_adapter", None)
    if adapter is not None:
        return adapter.validate_json(line_text, by_name=False)
    return mcp_types.JSONRPCMessage.model_validate_json(line_text)


def _dump_jsonrpc_message(message: Any) -> bytes:
    """Serialize an outbound MCP JSON-RPC message to UTF-8 bytes without trailing newline.

    Invariants:
        Preserves JSON-RPC field aliases and omits ``None`` fields across both
        Pydantic ``BaseModel`` message instances and ``TypeAdapter`` unions.
    """
    model_dump_json = getattr(message, "model_dump_json", None)
    if callable(model_dump_json):
        return model_dump_json(by_alias=True, exclude_none=True).encode("utf-8")
    import mcp.types as mcp_types

    adapter = getattr(mcp_types, "jsonrpc_message_adapter", None)
    if adapter is not None:
        return adapter.dump_json(message, by_alias=True, exclude_none=True)
    raise RuntimeCompatibilityError("Unable to serialize outbound MCP JSONRPCMessage")


async def handle_client_connection(
    client_sock: socket.socket,
    mcp_server: Any,
    controller: DaemonController,
) -> None:
    """Serve a single MCP client session over an accepted ``AF_UNIX`` socket.

    Uses raw byte buffering split on ``b"\\n"`` prior to UTF-8 decoding so that
    arbitrarily split or coalesced multi-byte Unicode JSON-RPC frames are decoded
    without corruption. Runs an independent low-level MCP session per client.
    """
    import anyio
    import asyncio
    from mcp.shared.message import SessionMessage

    if not controller.register_client(client_sock):
        try:
            client_sock.close()
        except OSError:
            pass
        return

    client_sock.setblocking(False)
    read_stream_writer: MemoryObjectSendStream[SessionMessage | Exception]
    read_stream: MemoryObjectReceiveStream[SessionMessage | Exception]
    write_stream: MemoryObjectSendStream[SessionMessage]
    write_stream_reader: MemoryObjectReceiveStream[SessionMessage]

    read_stream_writer, read_stream = anyio.create_memory_object_stream(0)
    write_stream, write_stream_reader = anyio.create_memory_object_stream(0)

    loop = asyncio.get_running_loop()

    async def socket_reader() -> None:
        buf = bytearray()
        try:
            while not controller.poisoned:
                data = await loop.sock_recv(client_sock, 65536)
                if not data:
                    break
                buf.extend(data)
                while True:
                    nl_idx = buf.find(b"\n")
                    if nl_idx < 0:
                        break
                    raw_line = bytes(buf[:nl_idx])
                    del buf[: nl_idx + 1]
                    if raw_line.endswith(b"\r"):
                        raw_line = raw_line[:-1]
                    if not raw_line.strip():
                        continue
                    try:
                        line_text = raw_line.decode("utf-8")
                        msg = _parse_jsonrpc_message(line_text)
                        await read_stream_writer.send(SessionMessage(message=msg))
                    except Exception as exc:
                        await read_stream_writer.send(exc)
            # Process any trailing non-empty frame on clean EOF.
            if buf.strip() and not controller.poisoned:
                raw_line = bytes(buf)
                if raw_line.endswith(b"\r"):
                    raw_line = raw_line[:-1]
                try:
                    line_text = raw_line.decode("utf-8")
                    msg = _parse_jsonrpc_message(line_text)
                    await read_stream_writer.send(SessionMessage(message=msg))
                except Exception as exc:
                    await read_stream_writer.send(exc)
        except BaseException:
            pass
        finally:
            await read_stream_writer.aclose()

    writer_done = anyio.Event()

    async def socket_writer() -> None:
        try:
            async with write_stream_reader:
                async for session_message in write_stream_reader:
                    if controller.poisoned:
                        break
                    payload = _dump_jsonrpc_message(session_message.message) + b"\n"
                    await loop.sock_sendall(client_sock, payload)
        except BaseException:
            pass
        finally:
            writer_done.set()
            try:
                client_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                client_sock.close()
            except OSError:
                pass

    init_options = mcp_server._lowlevel_server.create_initialization_options()

    try:
        async with (
            read_stream,
            write_stream,
            anyio.create_task_group() as tg,
        ):
            tg.start_soon(socket_reader)
            tg.start_soon(socket_writer)
            try:
                await mcp_server._lowlevel_server.run(
                    read_stream,
                    write_stream,
                    init_options,
                )
            finally:
                await write_stream.aclose()
                with anyio.move_on_after(1.0):
                    await writer_done.wait()
                tg.cancel_scope.cancel()
    except BaseException:
        pass
    finally:
        controller.unregister_client(client_sock)
        try:
            client_sock.close()
        except OSError:
            pass


async def serve_daemon_async(
    controller: DaemonController,
    mcp_server: Any,
    ready_pipe_fd: int | None,
) -> int:
    """Run the async ``AF_UNIX`` listener loop and race-free idle shutdown monitor."""
    import anyio
    import asyncio

    loop = asyncio.get_running_loop()

    try:
        os.unlink(controller.socket_path)
    except FileNotFoundError:
        pass

    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.setblocking(False)
    old_umask = os.umask(0o077)
    try:
        listener.bind(controller.socket_path)
    finally:
        os.umask(old_umask)
    os.chmod(controller.socket_path, 0o600)
    sock_st = os.lstat(controller.socket_path)
    listener.listen(64)

    stop_event = asyncio.Event()
    with controller._lock:
        controller.listener_sock = listener
        controller.socket_inode = [sock_st.st_dev, sock_st.st_ino]
        controller._event_loop = loop
        controller._stop_event = stop_event
    controller.write_state()

    if ready_pipe_fd is not None:
        try:
            os.write(ready_pipe_fd, b"READY\n")
        except OSError:
            pass
        finally:
            try:
                os.close(ready_pipe_fd)
            except OSError:
                pass

    def _on_signal() -> None:
        if controller.has_shared_lsp_startup():
            controller.begin_shutdown_fence()
            controller.unlink_own_socket_and_close_listener()
            controller.close_active_clients()
        else:
            controller.shutting_down = True
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _on_signal)
        except NotImplementedError:
            pass

    async with anyio.create_task_group() as tg:

        async def accept_loop() -> None:
            while not controller.poisoned and not controller.shutting_down:
                try:
                    client_sock, _ = await loop.sock_accept(listener)
                except asyncio.CancelledError:
                    break
                except OSError:
                    if controller.poisoned or controller.shutting_down:
                        break
                    await asyncio.sleep(0.02)
                    continue
                tg.start_soon(handle_client_connection, client_sock, mcp_server, controller)

        async def idle_monitor() -> None:
            while not controller.poisoned and not controller.shutting_down:
                await asyncio.sleep(min(0.1, max(0.02, controller.idle_timeout / 4.0)))
                if controller.poisoned or controller.shutting_down:
                    break
                with controller._lock:
                    if controller.active_clients > 0:
                        continue
                    idle_elapsed = time.monotonic() - controller.last_activity_monotonic
                    if idle_elapsed < controller.idle_timeout:
                        continue

                # Acquire exclusive daemon.lock non-blocking to coordinate race-free
                # idle shutdown against any concurrently attaching client.
                lock_fd = os.open(controller.lock_file_path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        continue

                    try:
                        should_stop = False
                        is_marked_idle = False
                        with controller._lock:
                            if controller.active_clients > 0:
                                continue
                            idle_elapsed = time.monotonic() - controller.last_activity_monotonic
                            if idle_elapsed < controller.idle_timeout:
                                continue
                            # Check kernel accept queue for any client that connected before lock.
                            readable, _, _ = select.select([listener], [], [], 0.0)
                            if readable:
                                continue
                            controller.shutting_down = True
                            is_marked_idle = (
                                controller.shared_lsp_startup is not None
                                or controller._shared_lsp_startup_enabled
                            )
                            if is_marked_idle:
                                controller._startup_spawn_fenced = True
                                controller._spawn_cond.notify_all()
                            should_stop = True

                        if should_stop:
                            if is_marked_idle:
                                controller.begin_shutdown_fence()
                                controller.unlink_own_socket_and_close_listener()
                            else:
                                controller.unlink_own_socket_and_close_listener()
                                controller.unlink_own_state_under_held_lock()
                            stop_event.set()
                            break
                    finally:
                        try:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                finally:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass

        tg.start_soon(accept_loop)
        tg.start_soon(idle_monitor)
        await stop_event.wait()
        tg.cancel_scope.cancel()

    controller.teardown_and_finalize()
    return 1 if controller.poisoned else 0


def _parse_cli_options(argv: list[str]) -> dict[str, Any]:
    """Parse relevant Serena MCP CLI flags while preserving passthrough arguments."""
    args = list(argv)
    if args and args[0] == "start-mcp-server":
        args = args[1:]

    context_name = "ide"
    explicit_project: str | None = None
    modes: list[str] = []
    tool_timeout: float | None = None
    log_level: str | None = None
    language_backend: str | None = None
    agent_interface: str | None = None
    idle_timeout = float(
        os.environ.get("SERENA_SHARED_IDLE_TIMEOUT", str(DEFAULT_IDLE_TIMEOUT_SECONDS))
    )

    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--context", "-c") and i + 1 < len(args):
            context_name = args[i + 1]
            i += 2
        elif arg.startswith("--context="):
            context_name = arg.split("=", 1)[1]
            i += 1
        elif arg in ("--project", "--project-file") and i + 1 < len(args):
            explicit_project = args[i + 1]
            i += 2
        elif arg.startswith("--project=") or arg.startswith("--project-file="):
            explicit_project = arg.split("=", 1)[1]
            i += 1
        elif arg in ("--mode", "--modes", "-m") and i + 1 < len(args):
            modes.append(args[i + 1])
            i += 2
        elif arg.startswith("--mode=") or arg.startswith("--modes="):
            modes.append(arg.split("=", 1)[1])
            i += 1
        elif arg == "--tool-timeout" and i + 1 < len(args):
            tool_timeout = float(args[i + 1])
            i += 2
        elif arg.startswith("--tool-timeout="):
            tool_timeout = float(arg.split("=", 1)[1])
            i += 1
        elif arg == "--log-level" and i + 1 < len(args):
            log_level = args[i + 1]
            i += 2
        elif arg.startswith("--log-level="):
            log_level = arg.split("=", 1)[1]
            i += 1
        elif arg == "--language-backend" and i + 1 < len(args):
            language_backend = args[i + 1]
            i += 2
        elif arg.startswith("--language-backend="):
            language_backend = arg.split("=", 1)[1]
            i += 1
        elif arg == "--agent-interface" and i + 1 < len(args):
            agent_interface = args[i + 1]
            i += 2
        elif arg.startswith("--agent-interface="):
            agent_interface = arg.split("=", 1)[1]
            i += 1
        elif arg == "--idle-timeout" and i + 1 < len(args):
            idle_timeout = float(args[i + 1])
            i += 2
        elif arg.startswith("--idle-timeout="):
            idle_timeout = float(arg.split("=", 1)[1])
            i += 1
        else:
            i += 1

    return {
        "raw_args": args,
        "context_name": context_name,
        "explicit_project": explicit_project,
        "modes": tuple(modes),
        "tool_timeout": tool_timeout,
        "log_level": log_level,
        "language_backend": language_backend,
        "agent_interface": agent_interface,
        "idle_timeout": idle_timeout,
    }


def run_daemon_process(
    real_project_root: str,
    context_name: str,
    modes: tuple[str, ...],
    tool_timeout: float | None,
    log_level: str | None,
    language_backend_str: str | None,
    idle_timeout: float,
    ready_pipe_fd: int | None,
    agent_interface_str: str | None = None,
) -> int:
    """Entry point for the shared per-project Serena daemon process."""
    controller: DaemonController | None = None
    requested_startup_owner: Any = None
    try:
        version = verify_runtime_compatibility()
        shared_lsp_startup_cls = resolve_shared_lsp_startup_class()
        instance_key, lock_file_path, state_file_path, socket_path = resolve_instance_paths(
            version=version,
            context_name=context_name,
            modes=modes,
            real_project_root=real_project_root,
            agent_interface_name=agent_interface_str or "tools",
        )

        if not os.path.isdir(real_project_root):
            raise SecurityValidationError(
                f"Project root directory does not exist: {real_project_root!r}"
            )

        controller = DaemonController(
            instance_key=instance_key,
            real_project_root=real_project_root,
            context_name=context_name,
            lock_file_path=lock_file_path,
            state_file_path=state_file_path,
            socket_path=socket_path,
            idle_timeout=idle_timeout,
        )
        controller.install_popen_hook()
        controller.start_reaper_sidecar()
        install_strict_task_executor_guards(controller)

        from serena.config.serena_config import AgentInterface, ModeSelectionDefinition
        from serena.language_backend import LanguageBackendRegistry
        from serena.mcp import SerenaMCPFactory

        worktree_main_root = resolve_git_worktree_main_root(real_project_root)
        if worktree_main_root is not None:
            seed_worktree_serena_project_config(real_project_root, worktree_main_root)

        factory = SerenaMCPFactory(
            transport="sse",
            context=context_name,
            project=real_project_root,
        )
        mode_def = ModeSelectionDefinition(default_modes=modes) if modes else None
        resolved_backend = (
            LanguageBackendRegistry.get_instance().resolve(language_backend_str)
            if language_backend_str
            else None
        )
        resolved_interface = (
            AgentInterface.from_str(agent_interface_str)
            if agent_interface_str
            else AgentInterface.TOOLS
        )

        create_kwargs: dict[str, Any] = {
            "mode_selection_def": mode_def,
            "language_backend": resolved_backend,
            "agent_interface": resolved_interface,
            "enable_web_dashboard": False,
            "enable_gui_log_window": False,
            "open_web_dashboard": False,
            "log_level": log_level,
            "tool_timeout": tool_timeout,
        }
        if shared_lsp_startup_cls is not None:
            requested_startup_owner = shared_lsp_startup_cls(
                on_startup_failure=controller.finish_lsp_startup_failure,
                startup_process_scope=controller.startup_process_scope,
            )
            create_kwargs["shared_lsp_startup"] = requested_startup_owner

        mcp_server = factory.create_mcp_server(**create_kwargs)
        controller.agent = factory.agent
        if worktree_main_root is not None and controller.agent is not None:
            redirect_worktree_memories_to_main(controller.agent, worktree_main_root)
        validate_and_freeze_mcp_server(factory, mcp_server, real_project_root)

        effective_startup_owner = (
            getattr(controller.agent, "shared_lsp_startup", None)
            if controller.agent is not None
            else None
        )
        if (
            requested_startup_owner is not None
            and effective_startup_owner is requested_startup_owner
        ):
            controller.enable_shared_lsp_startup(effective_startup_owner)
            effective_startup_owner.arm()

        import asyncio

        return asyncio.run(serve_daemon_async(controller, mcp_server, ready_pipe_fd))
    except BaseException as exc:
        if requested_startup_owner is not None:
            try:
                requested_startup_owner.begin_shutdown()
            except Exception:
                pass
        if controller is not None:
            try:
                controller.teardown_and_finalize(spawn_wait_timeout=0.15)
            except Exception:
                pass
        err_msg = f"ERROR: {exc.__class__.__name__}: {exc}\n"
        sys.stderr.write(f"[serena-shared-mcp] Daemon startup failed: {err_msg}")
        sys.stderr.flush()
        if ready_pipe_fd is not None:
            try:
                os.write(ready_pipe_fd, err_msg.encode("utf-8", errors="replace"))
            except OSError:
                pass
            try:
                os.close(ready_pipe_fd)
            except OSError:
                pass
        return 1


def _try_connect_unix(socket_path: str) -> socket.socket | None:
    """Attempt to connect to an existing ``AF_UNIX`` socket."""
    if not os.path.exists(socket_path):
        return None
    try:
        st = os.lstat(socket_path)
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
            return None
    except OSError:
        return None

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(2.0)
        sock.connect(socket_path)
        sock.settimeout(None)
        return sock
    except OSError:
        try:
            sock.close()
        except OSError:
            pass
        return None


def connect_or_spawn_daemon(
    version: str,
    real_project_root: str,
    options: dict[str, Any],
) -> socket.socket:
    """Connect to the active project daemon or race-safely spawn a new one under ``LOCK_EX``.

    Invariants:
        - Holds ``fcntl.flock(lock_fd, LOCK_EX)`` across stale recovery, daemon
          spawn, readiness wait, and initial ``sock.connect(socket_path)``.
        - Because ``sock.connect`` completes before releasing ``LOCK_EX``, the
          daemon is guaranteed to have a connected client before any idle shutdown
          check or competing client can observe the lock.
    """
    _, lock_file_path, state_file_path, socket_path = resolve_instance_paths(
        version=version,
        context_name=options["context_name"],
        modes=options["modes"],
        real_project_root=real_project_root,
        agent_interface_name=options.get("agent_interface") or "tools",
    )

    lock_fd = os.open(lock_file_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        sock = _try_connect_unix(socket_path)
        if sock is not None:
            return sock

        verify_runtime_compatibility()

        # Any existing state is stale or crashed; clean it and its grouped children first.
        if not cleanup_stale_state(state_file_path):
            raise SharedSerenaError(
                f"Previous Serena startup cleanup is not verified for project {real_project_root!r} "
                f"(state file: {state_file_path})"
            )

        read_fd, write_fd = os.pipe()
        daemon_cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--daemon-serve",
            "--real-project-root",
            real_project_root,
            "--ready-pipe-fd",
            str(write_fd),
            "--context",
            options["context_name"],
            "--idle-timeout",
            str(options["idle_timeout"]),
        ]
        for mode_item in options["modes"]:
            daemon_cmd.extend(["--mode", mode_item])
        if options["tool_timeout"] is not None:
            daemon_cmd.extend(["--tool-timeout", str(options["tool_timeout"])])
        if options["log_level"] is not None:
            daemon_cmd.extend(["--log-level", str(options["log_level"])])
        if options["language_backend"] is not None:
            daemon_cmd.extend(["--language-backend", str(options["language_backend"])])
        if options.get("agent_interface") is not None:
            daemon_cmd.extend(["--agent-interface", str(options["agent_interface"])])

        try:
            proc = subprocess.Popen(
                daemon_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=sys.stderr,
                pass_fds=(write_fd,),
                start_new_session=True,
            )
        finally:
            os.close(write_fd)

        buf = bytearray()
        deadline = time.monotonic() + DEFAULT_STARTUP_TIMEOUT_SECONDS
        try:
            while time.monotonic() < deadline:
                remaining = max(0.05, deadline - time.monotonic())
                readable, _, _ = select.select([read_fd], [], [], min(0.5, remaining))
                if not readable:
                    if proc.poll() is not None:
                        break
                    continue
                chunk = os.read(read_fd, 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in buf:
                    break
        finally:
            os.close(read_fd)

        status_line = buf.decode("utf-8", errors="replace").strip()
        if status_line != "READY":
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            cleanup_stale_state(state_file_path)
            raise SharedSerenaError(
                f"Shared Serena daemon failed to start: {status_line or 'EOF before READY'}"
            )

        sock = _try_connect_unix(socket_path)
        if sock is None:
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            cleanup_stale_state(state_file_path)
            raise SharedSerenaError("Shared Serena daemon reported READY but socket connect failed")

        return sock
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(lock_fd)
        except OSError:
            pass


def bridge_stdio_to_socket(sock: socket.socket) -> int:
    """Pump raw bytes between client ``stdin``/``stdout`` and the connected daemon socket.

    Invariants:
        - Single-shot connection: NEVER reconnects or replays interrupted writes.
        - If the daemon socket closes while client ``stdin`` is still open (e.g.,
          daemon crash or fail-stop containment), immediately returns non-zero (1).
        - If client ``stdin`` reaches clean EOF first, half-closes the socket write
          side, drains any pending response bytes briefly, and returns 0.
    """
    stdin_fd = sys.stdin.fileno()
    stdout_fd = sys.stdout.fileno()
    sock_fd = sock.fileno()

    stdin_open = True
    stdin_eof_time: float | None = None

    try:
        while True:
            watch_fds = [sock_fd]
            if stdin_open:
                watch_fds.append(stdin_fd)

            timeout = 5.0 if stdin_eof_time is not None else None
            try:
                readable, _, _ = select.select(watch_fds, [], [], timeout)
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                return 1

            if not readable and stdin_eof_time is not None:
                return 0

            if sock_fd in readable:
                try:
                    data = os.read(sock_fd, 65536)
                except OSError:
                    data = b""
                if not data:
                    # Daemon closed connection.
                    if stdin_open:
                        sys.stderr.write(
                            "[serena-shared-mcp] Daemon disconnected while client session active\n"
                        )
                        sys.stderr.flush()
                        return 1
                    return 0
                view = memoryview(data)
                while view:
                    written = os.write(stdout_fd, view)
                    view = view[written:]

            if stdin_open and stdin_fd in readable:
                try:
                    chunk = os.read(stdin_fd, 65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    stdin_open = False
                    stdin_eof_time = time.monotonic()
                    try:
                        sock.shutdown(socket.SHUT_WR)
                    except OSError:
                        return 0
                else:
                    try:
                        sock.sendall(chunk)
                    except OSError:
                        sys.stderr.write(
                            "[serena-shared-mcp] Failed writing to daemon socket; aborting without replay\n"
                        )
                        sys.stderr.flush()
                        return 1
    finally:
        try:
            sock.close()
        except OSError:
            pass


def exec_stock_serena_fallback(raw_args: list[str]) -> int:
    """Fallback to stock unshared Serena when invoked outside any project/worktree."""
    serena_bin = (os.environ.get("SERENA_STOCK_BIN") or "").strip()
    if serena_bin:
        exec_path = serena_bin
        cmd = [serena_bin, "start-mcp-server"]
    else:
        exec_path = sys.executable
        cmd = [
            sys.executable,
            "-c",
            "from serena.cli import top_level; top_level()",
            "start-mcp-server",
        ]
    has_dashboard_flag = any(a.startswith("--enable-web-dashboard") for a in raw_args)
    has_open_flag = any(a.startswith("--open-web-dashboard") for a in raw_args)
    has_gui_flag = any(a.startswith("--enable-gui-log-window") for a in raw_args)
    has_agent_interface_flag = any(
        a == "--agent-interface" or a.startswith("--agent-interface=") for a in raw_args
    )
    if not has_dashboard_flag:
        cmd.extend(["--enable-web-dashboard", "false"])
    if not has_open_flag:
        cmd.extend(["--open-web-dashboard", "false"])
    if not has_gui_flag:
        cmd.extend(["--enable-gui-log-window", "false"])
    if not has_agent_interface_flag:
        cmd.extend(["--agent-interface", "tools"])
    cmd.extend(raw_args)
    os.execv(exec_path, cmd)
    return 1


def main(argv: list[str] | None = None) -> int:
    """CLI dispatcher for client shim, shared daemon, and crash reaper modes."""
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] == "--reaper":
        state_file = ""
        lock_file: str | None = None
        daemon_pid: int | None = None
        daemon_create_time: float | None = None
        pipe_fd = -1
        i = 1
        while i < len(args):
            if args[i] == "--state-file" and i + 1 < len(args):
                state_file = args[i + 1]
                i += 2
            elif args[i] == "--lock-file" and i + 1 < len(args):
                lock_file = args[i + 1]
                i += 2
            elif args[i] == "--daemon-pid" and i + 1 < len(args):
                daemon_pid = int(args[i + 1])
                i += 2
            elif args[i] == "--daemon-create-time" and i + 1 < len(args):
                daemon_create_time = float(args[i + 1])
                i += 2
            elif args[i] == "--pipe-fd" and i + 1 < len(args):
                pipe_fd = int(args[i + 1])
                i += 2
            else:
                i += 1
        expected_identity = (
            (daemon_pid, daemon_create_time)
            if daemon_pid is not None and daemon_create_time is not None
            else None
        )
        return run_reaper_sidecar(
            state_file,
            pipe_fd,
            lock_file_path=lock_file,
            expected_daemon_identity=expected_identity,
        )

    if args and args[0] == "--daemon-serve":
        real_project_root = ""
        ready_pipe_fd: int | None = None
        rest: list[str] = []
        i = 1
        while i < len(args):
            if args[i] == "--real-project-root" and i + 1 < len(args):
                real_project_root = args[i + 1]
                i += 2
            elif args[i] == "--ready-pipe-fd" and i + 1 < len(args):
                ready_pipe_fd = int(args[i + 1])
                i += 2
            else:
                rest.append(args[i])
                i += 1
        opts = _parse_cli_options(rest)
        return run_daemon_process(
            real_project_root=real_project_root,
            context_name=opts["context_name"],
            modes=opts["modes"],
            tool_timeout=opts["tool_timeout"],
            log_level=opts["log_level"],
            language_backend_str=opts["language_backend"],
            idle_timeout=opts["idle_timeout"],
            ready_pipe_fd=ready_pipe_fd,
            agent_interface_str=opts["agent_interface"],
        )

    try:
        version = verify_client_fast_version()
        opts = _parse_cli_options(args)
        real_project_root = find_canonical_project_root(
            os.getcwd(), explicit_project=opts["explicit_project"]
        )
        if real_project_root is None:
            return exec_stock_serena_fallback(opts["raw_args"])

        sock = connect_or_spawn_daemon(version, real_project_root, opts)
        return bridge_stdio_to_socket(sock)
    except SharedSerenaError as exc:
        sys.stderr.write(f"[serena-shared-mcp] {exc}\n")
        sys.stderr.flush()
        return 2
    except Exception as exc:
        sys.stderr.write(f"[serena-shared-mcp] Unexpected failure: {exc}\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
