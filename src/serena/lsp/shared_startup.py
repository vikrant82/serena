# SPDX-License-Identifier: GPL-3.0-or-later
"""
Shared language-server startup lifecycle owner and pre-enqueue tool gating for pinned
single-project ``tools``-interface Serena sessions.

Tool-surface inventory for opted-in shared startup mode:
- Independent memory tools (``INDEPENDENT_MEMORY_TOOL_NAMES``): ``list_memories``,
  ``read_memory``, ``write_memory``, ``edit_memory``, ``rename_memory``, ``delete_memory``.
  Body and post-call hooks are independent of ``LanguageServerManager``; allowed in
  ``STARTING`` and ``FAILED`` (blocked in ``STOPPING``) and skip ``save_all_caches()`` even
  after ``READY`` so dead language servers are never restarted by memory operations.
- Narrow empty-project filesystem exemption (``EMPTY_PROJECT_FILESYSTEM_TOOL_NAMES``):
  ``read_file``, ``create_text_file``, ``list_dir``, ``find_file``, ``search_for_pattern``
  have no LSP dependency when ``project_config.language_servers`` is settled empty and
  per-edit diagnostics are disabled, avoiding an early readiness race while preserving
  serialized activation on ``TaskExecutor``.
- Lifecycle restart path: ``restart_language_server`` recreates ``LanguageServerManager`` and
  requires ``READY``.
- Direct symbolic LSP read/edit paths: ``find_declaration``, ``find_implementations``,
  ``find_incoming_calls``, ``find_outgoing_calls``, ``find_referencing_symbols``,
  ``find_symbol``, ``get_diagnostics_for_file``, ``get_diagnostics_for_symbol``,
  ``get_hover_info``, ``get_symbols_overview``, ``insert_after_symbol``,
  ``insert_before_symbol``, ``rename_symbol``, ``replace_symbol_body``,
  ``safe_delete_symbol`` directly access ``LanguageServerManager`` and require ``READY``.
- Mixed, editor, project/config, and cache-hook paths (e.g. ``replace_content``,
  ``replace_lines``, ``delete_lines``, ``insert_at_line``, ``replace_in_files``,
  ``execute_shell_command``, ``onboarding``, ``initial_instructions``, ``serena_info``,
  ``open_dashboard``, ``query_project``, ``list_queryable_projects``, and non-empty-project
  file tools) touch ``LanguageServerCodeEditor``, ``DiagnosticsContext``, project/config
  state, or the post-tool ``save_all_caches()`` hook (which iterates via
  ``_ensure_functional_ls``) and default fail-closed to requiring ``READY``.
"""

import logging
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from serena.project import Project

log = logging.getLogger(__name__)

INDEPENDENT_MEMORY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "list_memories",
        "read_memory",
        "write_memory",
        "edit_memory",
        "rename_memory",
        "delete_memory",
    }
)

EMPTY_PROJECT_FILESYSTEM_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file",
        "create_text_file",
        "list_dir",
        "find_file",
        "search_for_pattern",
    }
)


class SharedLspStartupState(Enum):
    """Lifecycle states of an opted-in shared language-server startup owner."""

    STARTING = "starting"
    READY = "ready"
    FAILED = "failed"
    STOPPING = "stopping"


class SharedLspStartup:
    """
    Coordinates one-shot language-server initialization outside ``TaskExecutor`` for a pinned
    single-project shared Serena daemon using the ``tools`` interface.

    Invariants:
    - Starts at most one startup worker once both :meth:`submit` and :meth:`arm` have completed,
      regardless of call order.
    - Publishes the ``LanguageServerManager`` on the pinned ``Project`` only if all configured
      language servers start and :meth:`begin_shutdown` has not been called.
    - Transitions to :attr:`SharedLspStartupState.FAILED` only when startup fails before shutdown
      and ``on_startup_failure`` returns ``True``; ``False`` or callback failure transitions to
      :attr:`SharedLspStartupState.STOPPING` so unguarded follow-on work is never licensed.
    Threading:
    - Internal state transitions are guarded by ``_lock``, which is never held across language
      server creation/shutdown, thread joins, or ``on_startup_failure``.
    Error behavior:
    - Raises ``ValueError`` from :meth:`submit` if handed a different project instance than the
      already-submitted pinned project.
    """

    STARTING_MESSAGE_FRAGMENT = "Language servers are starting"
    UNAVAILABLE_MESSAGE_FRAGMENT = "Language servers are unavailable"

    def __init__(
        self,
        *,
        on_startup_failure: Callable[[], bool],
        startup_process_scope: Callable[[], AbstractContextManager[None]],
    ) -> None:
        """
        :param on_startup_failure: callback invoked outside the owner lock after startup fails; must
            return ``True`` only when startup-owned process cleanup is verified
        :param startup_process_scope: factory returning a per-thread context manager entered around
            startup manager construction, per-language startup threads, and startup group cleanup
        """
        self._on_startup_failure = on_startup_failure
        self._startup_process_scope = startup_process_scope
        self._lock = threading.Lock()
        self._state = SharedLspStartupState.STARTING
        self._project: Project | None = None
        self._armed = False
        self._worker_started = False
        self._init_error: Exception | None = None

    @property
    def state(self) -> SharedLspStartupState:
        """Current lifecycle state of the shared language-server startup."""
        with self._lock:
            return self._state

    def submit(self, project: "Project") -> None:
        """
        Hand off the pinned project from the serialized activation task.

        :param project: the pinned project whose activation command has completed
        """
        # record the pinned project and check whether startup can launch now
        should_start = False
        with self._lock:
            if self._state == SharedLspStartupState.STOPPING:
                return
            if self._project is not None:
                if self._project is not project:
                    raise ValueError("SharedLspStartup cannot be submitted a different project")
                return
            self._project = project
            if self._armed and not self._worker_started and self._state == SharedLspStartupState.STARTING:
                self._worker_started = True
                should_start = True

        # launch startup outside the state lock once both submit and arm have completed
        if should_start:
            self._launch_startup(project)

    def arm(self) -> None:
        """Mark launcher pinning and worktree memory setup complete; idempotent."""
        # mark armed and check whether a submitted project is waiting to start
        project: Project | None = None
        should_start = False
        with self._lock:
            if self._state == SharedLspStartupState.STOPPING:
                return
            self._armed = True
            if self._project is not None and not self._worker_started and self._state == SharedLspStartupState.STARTING:
                self._worker_started = True
                project = self._project
                should_start = True

        # launch startup outside the state lock once both submit and arm have completed
        if should_start and project is not None:
            self._launch_startup(project)

    def begin_shutdown(self) -> None:
        """Invalidate manager publication and block further startup or restart work."""
        with self._lock:
            self._state = SharedLspStartupState.STOPPING

    def pre_enqueue_readiness_error(
        self,
        tool_name: str,
        *,
        active_project: "Project | None",
        diagnostics_enabled: bool = False,
        log_instructions_getter: Callable[[], str] | None = None,
    ) -> str | None:
        """
        Evaluate whether ``tool_name`` may enqueue onto ``TaskExecutor`` from a single atomic
        state snapshot, returning ``None`` when allowed or the formatted readiness/availability
        error for that exact snapshot when gated.

        :param tool_name: registered snake_case tool name
        :param active_project: currently active project, if any
        :param diagnostics_enabled: whether per-edit LSP diagnostics capture is enabled on the tool
        :param log_instructions_getter: optional lazy provider for Serena log inspection guidance
        :return: ``None`` if the call may be issued to ``TaskExecutor``, or the error message string
        """
        with self._lock:
            current_state = self._state
            init_error = self._init_error
            pinned_name = (
                active_project.project_name
                if active_project is not None
                else (self._project.project_name if self._project is not None else None)
            )

        if current_state == SharedLspStartupState.READY:
            return None
        if current_state == SharedLspStartupState.STOPPING:
            log_instructions = log_instructions_getter() if log_instructions_getter is not None else None
            return self._format_snapshot_error(
                state=current_state,
                init_error=init_error,
                pinned_name=pinned_name,
                log_instructions=log_instructions,
            )
        if tool_name in INDEPENDENT_MEMORY_TOOL_NAMES:
            return None
        if (
            current_state == SharedLspStartupState.STARTING
            and not diagnostics_enabled
            and tool_name in EMPTY_PROJECT_FILESYSTEM_TOOL_NAMES
            and active_project is not None
            and len(active_project.project_config.language_servers) == 0
        ):
            return None

        log_instructions = (
            log_instructions_getter() if log_instructions_getter is not None and current_state != SharedLspStartupState.STARTING else None
        )
        return self._format_snapshot_error(
            state=current_state,
            init_error=init_error,
            pinned_name=pinned_name,
            log_instructions=log_instructions,
        )

    def non_ready_error(
        self,
        *,
        project_name: str | None = None,
        log_instructions_getter: Callable[[], str] | None = None,
    ) -> str | None:
        """
        Sample a single atomic state snapshot and return ``None`` when ``READY``, or a formatted
        readiness/availability error for that snapshot when ``STARTING``, ``FAILED``, or ``STOPPING``.

        :param project_name: optional name of the pinned project
        :param log_instructions_getter: optional lazy provider for Serena log inspection guidance
        :return: ``None`` when ``READY``, otherwise the formatted error string
        """
        with self._lock:
            current_state = self._state
            init_error = self._init_error
            pinned_name = project_name or (self._project.project_name if self._project is not None else None)

        if current_state == SharedLspStartupState.READY:
            return None

        log_instructions = (
            log_instructions_getter() if log_instructions_getter is not None and current_state != SharedLspStartupState.STARTING else None
        )
        return self._format_snapshot_error(
            state=current_state,
            init_error=init_error,
            pinned_name=pinned_name,
            log_instructions=log_instructions,
        )

    @staticmethod
    def bypasses_cache_save_hook(tool_name: str) -> bool:
        """
        :param tool_name: registered snake_case tool name
        :return: whether the tool skips post-call ``save_all_caches()`` in opted-in mode
        """
        return tool_name in INDEPENDENT_MEMORY_TOOL_NAMES

    def _format_snapshot_error(
        self,
        *,
        state: SharedLspStartupState,
        init_error: Exception | None,
        pinned_name: str | None,
        log_instructions: str | None = None,
    ) -> str:
        if state == SharedLspStartupState.READY:
            raise ValueError("Cannot format a non-ready error for SharedLspStartupState.READY")

        project_clause = f" for project '{pinned_name}'" if pinned_name else ""
        if state == SharedLspStartupState.STARTING:
            return f"{self.STARTING_MESSAGE_FRAGMENT}{project_clause}; retry once initialization completes."

        parts = [f"{self.UNAVAILABLE_MESSAGE_FRAGMENT}{project_clause}."]
        if state == SharedLspStartupState.STOPPING:
            parts.append("Serena is shutting down or containing an unverified startup failure.")
        elif init_error is not None:
            parts.append(f"Initialization error: {init_error}")
        if log_instructions:
            parts.append(f"Check the logs ({log_instructions}) and restart the affected Serena daemon.")
        else:
            parts.append("Check the logs and restart the affected Serena daemon.")
        return " ".join(parts)

    def _launch_startup(self, project: "Project") -> None:
        # publish an explicitly empty project immediately without spawning background LS workers
        if len(project.project_config.language_servers) == 0:
            self._run_startup(project)
            return

        worker = threading.Thread(
            target=self._run_startup,
            args=(project,),
            name=f"SharedLspStartup[{project.project_name}]",
            daemon=True,
        )
        worker.start()

    def _run_startup(self, project: "Project") -> None:
        # abort early if shutdown began before the worker started executing
        with self._lock:
            if self._state == SharedLspStartupState.STOPPING:
                return

        # construct and start the unpublished language server manager outside the state lock
        try:
            manager = project.build_language_server_manager(
                startup_process_scope=self._startup_process_scope,
            )
        except Exception as exc:
            log.error(
                "Shared language server startup failed for project '%s': %s",
                project.project_name,
                exc,
                exc_info=exc,
            )
            self._handle_startup_failure(project, exc)
            return

        # serialize final publication against begin_shutdown without holding the lock across stop_all
        stop_late_manager = False
        with self._lock:
            if self._state == SharedLspStartupState.STOPPING:
                stop_late_manager = True
            else:
                project.publish_language_server_manager(manager)
                self._init_error = None
                self._state = SharedLspStartupState.READY

        if stop_late_manager:
            with self._startup_process_scope():
                manager.stop_all(save_cache=False)
            return

        project.notify_language_server_state_changed()

    def _handle_startup_failure(self, project: "Project", exc: Exception) -> None:
        # record the startup error if shutdown has not already superseded startup
        with self._lock:
            if self._state == SharedLspStartupState.STOPPING:
                return
            self._init_error = exc
            project.record_language_server_manager_init_error(exc)

        # verify startup-owned process cleanup outside the owner lock
        cleanup_verified = False
        try:
            cleanup_verified = bool(self._on_startup_failure())
        except Exception as callback_exc:
            log.error(
                "Shared LSP startup failure callback raised an exception: %s",
                callback_exc,
                exc_info=callback_exc,
            )
            cleanup_verified = False

        # transition to FAILED only on verified cleanup; otherwise enter STOPPING to block follow-on work
        notify_listeners = False
        with self._lock:
            if self._state != SharedLspStartupState.STOPPING:
                if cleanup_verified:
                    self._state = SharedLspStartupState.FAILED
                    notify_listeners = True
                else:
                    self._state = SharedLspStartupState.STOPPING

        if notify_listeners:
            project.notify_language_server_state_changed()
