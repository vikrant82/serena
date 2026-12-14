# SPDX-License-Identifier: GPL-3.0-or-later
"""
The implementation of memory operations (and onboarding, which creates the initial memories).
"""

import logging
import platform
from typing import TYPE_CHECKING, Literal

from serena.memories.memory_manager import MemoryManager, MemoryQueryResult
from serena.tools import (
    DeleteMemoryTool,
    EditMemoryTool,
    ListMemoriesTool,
    OnboardingTool,
    ReadMemoryTool,
    RenameMemoryTool,
    WriteMemoryTool,
)

from ..facade import FacadeApi, facade_method
from ..representable import Renderer, RepresentableViaRenderer

if TYPE_CHECKING:
    from serena.agent import SerenaAgent

log = logging.getLogger(__name__)


class MemoryList(RepresentableViaRenderer):
    """
    The available memories: `memories` (writable) and `read_only_memories` (e.g. global memories), each a list of names.
    """

    def __init__(self, memories_list: MemoryManager.MemoriesList | MemoryQueryResult, renderer: "MemoryListRenderer"):
        """
        :param memories_list: the list of memories
        :param renderer: the renderer to use for representing the list
        """
        super().__init__(renderer)
        self.memories_list_ = memories_list

    @property
    def memories(self) -> list[str]:
        return sorted(self.memories_list_.memories)

    @property
    def read_only_memories(self) -> list[str]:
        return sorted(self.memories_list_.read_only_memories)


class MemoryListRenderer(Renderer[MemoryList]):
    def render(self, obj: MemoryList) -> str:
        if isinstance(obj.memories_list_, MemoryQueryResult):
            return obj.memories_list_.rendered
        return self._limit_length(self._to_json(obj.memories_list_.to_dict()))


class MemoryApi(FacadeApi):
    def __init__(self, agent: "SerenaAgent") -> None:
        super().__init__(
            agent,
            name="mem",
            description="project memories, i.e. persistent notes for future tasks",
        )

    def _get_memory_manager(self) -> MemoryManager:
        return self._get_project().memory_manager

    @facade_method(corresponding_tool=ListMemoriesTool)
    def list_memories(
        self,
        topic: str = "",
        query: str = "",
        include_headings: bool = False,
        sort_by: Literal["auto", "updated", "name", "size"] = "auto",
        limit: int = 30,
    ) -> MemoryList:
        """Lists memories with optional topic, boolean query, metadata, and heading outlines."""
        result = self._get_memory_manager().query_memories(topic, query, include_headings, sort_by, limit)
        return MemoryList(result, MemoryListRenderer(self._agent, -1))

    @facade_method(corresponding_tool=ReadMemoryTool)
    def read_memory(self, memory_name: str, section: str = "") -> str:
        """Reads a memory raw, as an outline, or as an exact heading/line section."""
        return self._get_memory_manager().read_memory(memory_name, section=section)

    @facade_method(can_edit=True, corresponding_tool=WriteMemoryTool)
    def write_memory(
        self,
        memory_name: str,
        content: str,
        max_chars: int = -1,
        tags: list[str] | None = None,
        description: str | None = None,
    ) -> str:
        """
        Writes information (about the active project) to a memory.

        The name should be meaningful and can include "/" to organize into topics.
        If explicitly instructed, use the "global/" prefix for writing a memory that is shared across projects.
        References to other memories should be inside backticks and prefixed with mem:,
        e.g., `mem:auth`.

        :param memory_name: the memory name
        :param content: the memory content (utf-8-encoded markdown)
        :param max_chars: the maximum content length; -1 for the configured default
        :return: a message indicating the result
        """
        if max_chars == -1:
            max_chars = self._agent.serena_config.default_max_tool_answer_chars
        return self._get_memory_manager().save_memory(
            memory_name,
            content,
            is_tool_context=True,
            max_chars=max_chars,
            tags=tags,
            description=description,
        )

    @facade_method(can_edit=True, corresponding_tool=EditMemoryTool)
    def edit_memory(
        self,
        memory_name: str,
        needle: str = "",
        repl: str = "",
        mode: Literal["literal", "regex", "section", "append"] = "literal",
        allow_multiple_occurrences: bool = False,
        tags: list[str] | None = None,
        description: str | None = None,
        edits: list[dict[str, object]] | None = None,
    ) -> str:
        """
        Edit a memory via single needle/repl, atomic multi-hunk edits list, and/or tags/description update.
        """
        return self._get_memory_manager().edit_memory(
            memory_name,
            needle,
            repl,
            mode,
            allow_multiple_occurrences,
            is_tool_context=True,
            regex_multiline=True,
            tags=tags,
            description=description,
            edits=edits,
        )

    @facade_method(can_edit=True, corresponding_tool=RenameMemoryTool)
    def rename_memory(self, old_name: str, new_name: str) -> str:
        """
        Renames or moves a memory; use "/" in the name to organize into topics.
        The "global" topic should only be used if explicitly instructed.
        References to other memories that are marked with the `mem:` prefix will be updated accordingly.
        References in read-only memories are not affected.

        :param old_name: the current name of the memory
        :param new_name: the new name of the memory
        :return: a message indicating the result
        """
        renaming_message, n_references_updated = self._get_memory_manager().rename_memory_and_propagate_references(
            old_name, new_name, is_tool_context=True
        )
        if n_references_updated > 0:
            log.info(f"Updated {n_references_updated} references to memory {old_name} to {new_name}")
        return renaming_message

    @facade_method(can_edit=True, corresponding_tool=DeleteMemoryTool)
    def delete_memory(self, memory_name: str) -> str:
        """
        Deletes a memory; only call this if instructed explicitly or permission was granted by the user.

        :param memory_name: the name of the memory
        :return: a message indicating the result
        """
        return self._get_memory_manager().delete_memory(memory_name, is_tool_context=True)

    @facade_method(corresponding_tool=OnboardingTool, can_edit=True)
    def onboarding(self) -> str:
        """
        Provides the instructions for performing onboarding (identifying the project structure and essential tasks,
        e.g. for testing or building, and recording the findings in memories).
        Call this if onboarding was not performed yet, at most once per conversation.

        :return: the instructions on how to create the onboarding information
        """
        # seed the project-local memory-maintenance memory (or detect a global override) so
        # the prompt can point the agent at the conventions before it writes anything
        memory_maintenance_name = self._get_memory_manager().ensure_memory_maintenance_memory()
        return self._agent.prompt_factory.create_onboarding_prompt(
            system=platform.system(), memory_maintenance_name=memory_maintenance_name
        )
