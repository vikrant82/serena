# SPDX-License-Identifier: GPL-3.0-or-later

from typing import TYPE_CHECKING, Literal, TypedDict, cast

from serena.tools import Tool, ToolMarkerCanEdit

if TYPE_CHECKING:
    from serena.repl.api.mem_api import MemoryApi


class MemoryEditSpec(TypedDict, total=False):
    needle: str
    repl: str
    mode: Literal["literal", "regex", "section", "append"]
    allow_multiple_occurrences: bool


class MemoryApiMixin:
    """
    Mixin for tools which delegate to the memory API.
    The API is imported locally, since the API module refers to the tools (as corresponding tools).
    """

    def _api(self) -> "MemoryApi":
        from serena.repl.api.mem_api import MemoryApi

        tool = cast(Tool, cast(object, self))
        return MemoryApi(tool.agent)


class WriteMemoryTool(Tool, ToolMarkerCanEdit, MemoryApiMixin):
    """Writes a UTF-8 Markdown memory."""

    def apply(
        self,
        memory_name: str,
        content: str,
        max_chars: int = -1,
        tags: list[str] | None = None,
        description: str | None = None,
    ) -> str:
        """
        Write a Markdown memory.

        :param memory_name: memory path (e.g. topic/name)
        :param content: UTF-8 Markdown content
        :param max_chars: optional char ceiling (-1 for default)
        :param tags: optional normalized tags
        :param description: optional summary (<=120 chars)
        """
        return self._api().write_memory(memory_name, content, max_chars, tags, description)


class ReadMemoryTool(Tool, MemoryApiMixin):
    """
    Reads the content of a memory file.
    """

    def apply(self, memory_name: str, section: str = "") -> str:
        """Reads a memory, optionally selecting a heading, line range, outline, or full content."""
        return self._api().read_memory(memory_name, section)


class ListMemoriesTool(Tool, MemoryApiMixin):
    """
    Lists available memories.
    """

    def apply(
        self,
        topic: str = "",
        query: str = "",
        include_headings: bool = False,
        sort_by: Literal["auto", "updated", "name", "size"] = "auto",
        limit: int = 30,
    ) -> str:
        """Lists available memories with optional query, sorting, headings, and a limit."""
        return self._api().list_memories(topic, query, include_headings, sort_by, limit).represent()


class DeleteMemoryTool(Tool, ToolMarkerCanEdit, MemoryApiMixin):
    """Deletes a memory file."""

    def apply(self, memory_name: str) -> str:
        """Delete a memory when explicitly instructed."""
        return self._api().delete_memory(memory_name)


class RenameMemoryTool(Tool, ToolMarkerCanEdit, MemoryApiMixin):
    """Renames or moves a memory and updates `mem:` links."""

    def apply(self, old_name: str, new_name: str) -> str:
        """Rename or move a memory, cascading hub leaves and updating `mem:` links."""
        return self._api().rename_memory(old_name, new_name)


class EditMemoryTool(Tool, ToolMarkerCanEdit, MemoryApiMixin):
    """Edits a memory's content and/or metadata."""

    def apply(
        self,
        memory_name: str,
        needle: str = "",
        repl: str = "",
        mode: Literal["literal", "regex", "section", "append"] = "literal",
        allow_multiple_occurrences: bool = False,
        edits: list[MemoryEditSpec] | None = None,
        tags: list[str] | None = None,
        description: str | None = None,
    ) -> str:
        """
        Edit a memory via single needle/repl, atomic multi-hunk edits list, and/or metadata update.

        :param memory_name: memory name
        :param needle: literal text, regex, or section heading ("" for EOF append or metadata-only)
        :param repl: replacement or appended text (verbatim)
        :param mode: "literal", "regex", "section", or "append"
        :param allow_multiple_occurrences: allow multiple literal/regex matches
        :param edits: optional atomic list of {needle, repl, mode?, allow_multiple_occurrences?}
        :param tags: replace list, [], or ["+add", "-drop"]
        :param description: short summary (<=120 chars)
        """
        return self._api().edit_memory(
            memory_name, needle, repl, mode, allow_multiple_occurrences, tags, description, cast(list[dict[str, object]] | None, edits)
        )
