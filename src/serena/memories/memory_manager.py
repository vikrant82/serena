# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import os
import re
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from serena.config.serena_config import (
    SerenaPaths,
)
from serena.constants import SERENA_FILE_ENCODING
from serena.util.file_system import write_file_atomic
from serena.util.text_utils import ContentReplacer

from .memory_metadata import (
    MAX_DESCRIPTION_CHARS,
    MemoryFrontmatter,
    MemoryQueryDoc,
    est_tokens,
    evaluate_memory_query,
    extract_headings,
    format_tokens,
    format_updated_timestamp,
    is_doc_orphan,
    is_doc_over_cap,
    is_doc_stale,
    normalize_tags,
    parse_frontmatter,
    parse_updated_timestamp,
    render_memory_outline,
    resolve_heading_span,
    serialize_frontmatter,
)
from .memory_reference_analysis import (
    MEMORY_REF_PREFIX,
    AutofixReport,
    MemoryReferenceAnalyzer,
    ReferentialIntegrityReport,
    iter_referenced_names_in_content,
)

log = logging.getLogger(__name__)


@dataclass
class MemoryQueryResult:
    memories: list[str]
    read_only_memories: list[str]
    rendered: str


def _extract_section_lines(content: str, title: str) -> list[str]:
    headings = [heading for heading in extract_headings(content) if heading.title.casefold() == title.casefold()]
    if len(headings) != 1:
        return []
    heading = headings[0]
    return content.splitlines()[heading.start_line : heading.end_line]


class MemoryManager:
    GLOBAL_TOPIC = "global"
    _global_memory_dir = SerenaPaths().global_memories_path
    _MEMORY_REF_PREFIX = MEMORY_REF_PREFIX

    def __init__(
        self,
        serena_data_folder: str | Path | None,
        read_only_memory_patterns: Sequence[str] = (),
        ignored_memory_patterns: Sequence[str] = (),
    ):
        """
        :param serena_data_folder: the absolute path to the project's .serena data folder
        :param read_only_memory_patterns: whether to allow writing global memories in tool execution contexts
        :param ignored_memory_patterns: regex patterns for memories to completely exclude from listing, reading, and writing.
            Matching memories will not appear in list_memories or activate_project output and cannot be accessed
            via read_memory or write_memory. Use read_file on the raw path to access ignored memory files.
        """
        self._project_memory_dir: Path | None = None
        if serena_data_folder is not None:
            self._project_memory_dir = Path(serena_data_folder) / "memories"
            self._project_memory_dir.mkdir(parents=True, exist_ok=True)
        self._encoding = SERENA_FILE_ENCODING
        self._read_only_memory_patterns = [re.compile(pattern) for pattern in set(read_only_memory_patterns)]
        self._ignored_memory_patterns = [re.compile(pattern) for pattern in set(ignored_memory_patterns)]
        self._query_cache_signature: tuple[object, ...] | None = None
        self._query_cache_docs: list[MemoryQueryDoc] = []
        self._query_cache_leaves_by_hub: dict[str, tuple[str, ...]] = {}

    def _invalidate_query_cache(self) -> None:
        self._query_cache_signature = None
        self._query_cache_docs = []
        self._query_cache_leaves_by_hub = {}

    def _is_read_only_memory(self, name: str) -> bool:
        for pattern in self._read_only_memory_patterns:
            if pattern.fullmatch(name):
                return True
        return False

    def _is_ignored_memory(self, name: str) -> bool:
        for pattern in self._ignored_memory_patterns:
            if pattern.fullmatch(name):
                return True
        return False

    def _check_not_ignored(self, name: str) -> None:
        if self._is_ignored_memory(name):
            raise ValueError(
                f"Memory '{name}' matches an ignored_memory_patterns pattern and cannot be accessed. "
                f"Use the read_file tool on the raw file path instead."
            )

    def _is_global(self, name: str) -> bool:
        return name == self.GLOBAL_TOPIC or name.startswith(self.GLOBAL_TOPIC + "/")

    @classmethod
    def _sanitize_name(cls, name: str) -> str:
        """Corrects the name for common mistakes made by LLMs (``mem:`` prefix, ``.md`` suffix, OS-specific separators)."""
        name = name.removeprefix(cls._MEMORY_REF_PREFIX)
        if name.endswith(".md"):
            name = name[:-3]
        return name.replace(os.sep, "/")

    @classmethod
    def _add_reference_prefix(cls, name: str) -> str:
        name = cls._sanitize_name(name)
        return cls._MEMORY_REF_PREFIX + name

    MEMORY_MAINTENANCE_NAME: str = "memory_maintenance"
    _MEMORY_MAINTENANCE_TEMPLATE_PATH: Path = SerenaPaths().get_resource_path("memory_maintenance.md")

    def ensure_memory_maintenance_memory(self) -> str:
        """
        Ensures a memory describing how memories should be maintained exists for this project,
        and returns the name to reference it by.

        Precedence:

        1. If a global copy exists at ``global/memory_maintenance``, return that name; no
           project copy is created (the global version takes precedence).
        2. Else if a project copy already exists, return its name unchanged.
        3. Else seed a project copy from the package-shipped template and return that name.

        Existing memory files are never overwritten; users may have customized them. To
        refresh from the shipped template, delete the existing memory first.

        :return: the bare name to reference the maintenance memory by (without the ``mem:``
            prefix); either ``"global/memory_maintenance"`` or ``"memory_maintenance"``.
        :raises FileNotFoundError: if the shipped template is missing on disk.
        :raises AssertionError: if this manager has no associated project directory.
        """
        global_name = f"{self.GLOBAL_TOPIC}/{self.MEMORY_MAINTENANCE_NAME}"
        if self.get_memory_file_path(global_name).exists():
            return global_name
        if self.get_memory_file_path(self.MEMORY_MAINTENANCE_NAME).exists():
            return self.MEMORY_MAINTENANCE_NAME

        # seed a project copy from the shipped template
        template_path = self._MEMORY_MAINTENANCE_TEMPLATE_PATH
        if not template_path.exists():
            raise FileNotFoundError(f"Memory maintenance template not found at {template_path}")
        content = template_path.read_text(encoding=self._encoding)
        self.save_memory(self.MEMORY_MAINTENANCE_NAME, content, is_tool_context=False)
        return self.MEMORY_MAINTENANCE_NAME

    def rename_references_to_memory(self, content: str, old_name: str, new_name: str) -> tuple[str, int]:
        r"""
        Replaces all occurrences of a memory reference (e.g. ``mem:foo``) in ``content`` with
        the reference to ``new_name``.

        Matches only references whose name is exactly ``old_name``: the match must not be
        embedded in a longer memory name. A memory name consists of the character class
        ``[A-Za-z0-9_\\-/]`` (alphanumerics, underscore, hyphen, slash for topic separation),
        which determines the boundary of the match. The surrounding delimiters (backticks,
        quotes, parentheses, whitespace, etc.) are intentionally unconstrained.

        :param content: the text to search through
        :param old_name: the memory name being renamed away from (without the ``mem:`` prefix)
        :param new_name: the memory name being renamed to (without the ``mem:`` prefix)
        :return: a tuple of (updated content, number of replacements made)
        """
        # define the character class that constitutes a memory name; matches inside such a run are not real references
        name_char = r"[A-Za-z0-9_\-/]"
        ref_old = self._add_reference_prefix(old_name)
        ref_new = self._add_reference_prefix(new_name)

        # build a pattern that anchors the reference on both sides so it cannot be embedded inside a longer name
        pattern = rf"(?<!{name_char}){re.escape(ref_old)}(?!{name_char})"

        # use a callable replacement to avoid backreference interpretation of characters in ref_new
        return re.subn(pattern, lambda _m: ref_new, content)

    def _resolve_memory_path(self, base_dir: Path, parts: Sequence[str]) -> Path:
        """
        Builds the ``*.md`` path for ``parts`` under ``base_dir``, creating any parent
        subdirectories, and guarantees the result stays inside ``base_dir``.

        The containment check is a defense-in-depth backstop for :meth:`get_memory_file_path`'s
        up-front segment validation: even if a crafted name slipped through, the built path must
        never escape the memories sandbox (which would let an agent read/write/delete arbitrary
        files). The check runs *before* any directory is created, so a rejected name cannot leave
        stray directories behind either. It is deliberately *lexical* (``normpath``, no symlink
        resolution): directory symlinks placed inside the memories folder are a supported way to
        share memories (e.g. a monorepo symlinking each submodule's memory dir), and those must
        keep resolving to their targets at I/O time.
        """
        filename = f"{parts[-1]}.md"
        subdir = base_dir if len(parts) == 1 else base_dir.joinpath(*parts[:-1])
        candidate = subdir / filename
        base_norm = Path(os.path.normpath(base_dir))
        if not Path(os.path.normpath(candidate)).is_relative_to(base_norm):
            raise ValueError(f"Memory name resolves outside the memories directory. Got: {'/'.join(parts)}")
        subdir.mkdir(parents=True, exist_ok=True)
        return candidate

    def get_memory_file_path(self, name: str) -> Path:
        name = self._sanitize_name(name)
        parts = name.split("/")

        if ".." in parts:
            raise ValueError(f"Memory name cannot contain '..' segments. Got: {name}")

        # Reject absolute names and empty path segments: pathlib discards the base directory when
        # joined with an absolute path (e.g. "/etc/cron.d/backdoor" would reset to "/etc/cron.d"),
        # letting a memory name escape the sandbox. A leading "/" produces an empty first segment.
        if os.path.isabs(name) or "" in parts:
            raise ValueError(f"Memory name cannot be absolute or contain empty path segments. Got: {name}")

        if self._is_global(name):
            if name == self.GLOBAL_TOPIC:
                raise ValueError(
                    f'Bare "{self.GLOBAL_TOPIC}" is not a valid memory name. Use "{self.GLOBAL_TOPIC}/<name>" to address a global memory.'
                )
            # Strip "global/" prefix and resolve against global dir
            sub_name = name[len(self.GLOBAL_TOPIC) + 1 :]
            return self._resolve_memory_path(self._global_memory_dir, sub_name.split("/"))

        # Project-local memory
        assert self._project_memory_dir is not None, "Project dir was not passed at initialization"
        return self._resolve_memory_path(self._project_memory_dir, parts)

    def _check_write_access(self, name: str, is_tool_context: bool) -> None:
        # in tool context, memories can be read-only
        if is_tool_context and self._is_read_only_memory(name):
            raise PermissionError(f"Attempted to write to read_only memory: '{name}')")

    READ_OUTLINE_CEILING_BYTES = 8_192

    def load_memory(self, name: str) -> str:
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        memory_file_path = self.get_memory_file_path(name)
        if not memory_file_path.exists():
            raise FileNotFoundError(f"Memory named '{name}' not found")
        with open(memory_file_path, encoding=self._encoding, newline="") as f:
            return f.read()

    def read_memory(self, name: str, section: str = "") -> str:
        name = self._sanitize_name(name)
        raw = self.load_memory(name)
        selector = section.strip()
        if not selector and len(raw.encode("utf-8")) <= self.READ_OUTLINE_CEILING_BYTES:
            return raw
        path = self.get_memory_file_path(name)
        fm, _, _ = parse_frontmatter(raw)
        if not selector or selector.casefold() == "outline" or selector.casefold() == "full":
            if selector.casefold() == "full":
                return raw
            child_dir = path.with_suffix("")
            leaves = []
            if child_dir.is_dir():
                for leaf_name, child in self._iter_non_ignored_child_leaves(name, child_dir):
                    leaves.append((leaf_name, child.stat().st_size))
            return render_memory_outline(
                name,
                raw,
                fm,
                fallback_mtime=path.stat().st_mtime,
                child_leaves=sorted(leaves),
                ceiling_hint=not selector,
            )

        line_match = re.fullmatch(r"L?(\d+)(?:\s*-\s*L?(\d+))?", selector, re.IGNORECASE)
        lines = raw.splitlines(keepends=True)
        total_lines = len(lines)
        if line_match:
            start = int(line_match.group(1))
            end = int(line_match.group(2) or start)
            end = min(end, total_lines)
            if start < 1 or start > end or total_lines == 0:
                raise ValueError(f"Line range {selector!r} is outside the 1..{total_lines} memory range")
            return f"[L{start}-L{end} of {total_lines}]\n" + "".join(lines[start - 1 : end])

        heading = resolve_heading_span(extract_headings(raw), selector)
        return f"[L{heading.start_line}-L{heading.end_line} of {total_lines}]\n" + "".join(lines[heading.start_line - 1 : heading.end_line])

    @staticmethod
    def _suggested_leaves(name: str, content: str) -> str:
        suggestions = []
        for heading in extract_headings(content)[:3]:
            slug = re.sub(r"[^a-z0-9]+", "-", heading.title.lower()).strip("-") or "section"
            suggestions.append(f"{name}/{slug}")
        return ", ".join(suggestions) or f"{name}/details"

    def _classify_caps(self, name: str) -> tuple[int, int]:
        if name.removeprefix("global/").startswith("_archive/"):
            return 0, 0
        if name in {"core", "global/core"}:
            return 4096, 6144
        child_dir = self.get_memory_file_path(name).with_suffix("")
        if child_dir.is_dir() and any(self._iter_non_ignored_child_leaves(name, child_dir)):
            return 6144, 12_288
        return 8192, 20_480

    def _prepare_tool_content(
        self,
        name: str,
        content: str,
        tags: Sequence[str] | None,
        description: str | None,
    ) -> str:
        supplied_fm, body, _ = parse_frontmatter(content)
        path = self.get_memory_file_path(name)
        existing_fm = parse_frontmatter(self.load_memory(name))[0] if path.exists() else MemoryFrontmatter()
        chosen_description = supplied_fm.description if supplied_fm.has_description else existing_fm.description
        if description is not None:
            chosen_description = " ".join(description.split())
        if len(chosen_description) > MAX_DESCRIPTION_CHARS:
            raise ValueError(f"Memory description exceeds {MAX_DESCRIPTION_CHARS} characters")
        base_tags = supplied_fm.tags if supplied_fm.has_tags else existing_fm.tags
        chosen_tags = normalize_tags(base_tags, tags)
        extra = supplied_fm.extra or existing_fm.extra
        return serialize_frontmatter(MemoryFrontmatter(chosen_description, chosen_tags, format_updated_timestamp(), extra), body)

    def _enforce_write_caps(self, name: str, serialized: str, old_body_bytes: int, max_chars: int, is_tool_context: bool) -> list[str]:
        if max_chars > 0 and len(serialized) > max_chars:
            raise ValueError(f"Content for {name} is too long. Max length is {max_chars} characters.")
        if not is_tool_context:
            return []
        _, body, _ = parse_frontmatter(serialized)
        body_bytes = len(body.encode("utf-8"))
        soft_cap, hard_cap = self._classify_caps(name)
        if hard_cap and body_bytes > hard_cap:
            if not (old_body_bytes > hard_cap and body_bytes <= old_body_bytes):
                heading_lines = "\n".join(f"{h.raw_heading} · {format_tokens(h.tokens)}" for h in extract_headings(serialized)[:5])
                ratchet_detail = (
                    f" The stored body is {old_body_bytes} bytes; an already oversized body cannot increase in size."
                    if old_body_bytes > hard_cap
                    else ""
                )
                raise ValueError(
                    f"Memory {name} body is {body_bytes} bytes ({format_tokens(est_tokens(body_bytes))}); hard cap is "
                    f"{hard_cap} bytes.{ratchet_detail} Heading sizes:\n{heading_lines}\nSuggested leaves: {self._suggested_leaves(name, serialized)}"
                )
        warnings = []
        if hard_cap and body_bytes > hard_cap and old_body_bytes > hard_cap and body_bytes <= old_body_bytes:
            warnings.append(f"legacy ratchet: {body_bytes} B remains above {hard_cap} B hard cap")
        if soft_cap and body_bytes > soft_cap:
            warnings.append(f"soft cap exceeded: {body_bytes} B > {soft_cap} B")
        return warnings

    def save_memory(
        self,
        name: str,
        content: str,
        is_tool_context: bool,
        tags: Sequence[str] | None = None,
        description: str | None = None,
        max_chars: int = -1,
    ) -> str:
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        self._check_write_access(name, is_tool_context)
        path = self.get_memory_file_path(name)
        old_body_bytes = len(parse_frontmatter(self.load_memory(name))[1].encode("utf-8")) if path.exists() else 0
        serialized = self._prepare_tool_content(name, content, tags, description) if is_tool_context else content
        warnings = self._enforce_write_caps(name, serialized, old_body_bytes, max_chars, is_tool_context)
        write_file_atomic(str(path), serialized, encoding=self._encoding)
        self._invalidate_query_cache()
        if is_tool_context:
            existing = set(self.list_memories().get_full_list())
            unresolved = sorted(
                ref
                for ref in self._referenced_names(serialized)
                if ref not in existing and not ref.endswith(("-", "/", "*")) and "<" not in ref
            )
            if unresolved:
                warnings.append("unresolved references: " + ", ".join(f"mem:{ref}" for ref in unresolved))
            fm, body, _ = parse_frontmatter(serialized)
            active = _extract_section_lines(body, "Active work")
            bullets = [line for line in active if re.match(r"^- ", line)]
            if name.removeprefix("global/") == "core" and (len(bullets) > 6 or any(len(line) > 300 for line in bullets)):
                warnings.append("core Active work needs pruning (more than 6 bullets or a bullet over 300 characters)")
            child_dir = path.with_suffix("")
            leaves = list(self._iter_non_ignored_child_leaves(name, child_dir)) if child_dir.is_dir() else []
            if leaves:
                if not fm.description:
                    warnings.append("hub description is missing")
                references = set(self._referenced_names(serialized))
                for leaf_name, _ in sorted(leaves):
                    if leaf_name not in references:
                        warnings.append(f"hub leaf unlinked: mem:{leaf_name}")
        suffix = f" Warnings: {'; '.join(warnings)}" if warnings else ""
        return f"Memory {name} written.{suffix}"

    @staticmethod
    def _referenced_names(content: str) -> list[str]:
        from .memory_reference_analysis import iter_referenced_names_in_content

        _, body, _ = parse_frontmatter(content)
        return list(iter_referenced_names_in_content(body))

    class MemoriesList:
        def __init__(self) -> None:
            self.memories: list[str] = []
            self.read_only_memories: list[str] = []

        def __len__(self) -> int:
            return len(self.memories) + len(self.read_only_memories)

        def add(self, memory_name: str, is_read_only: bool) -> None:
            if is_read_only:
                self.read_only_memories.append(memory_name)
            else:
                self.memories.append(memory_name)

        def extend(self, other: "MemoryManager.MemoriesList") -> None:
            self.memories.extend(other.memories)
            self.read_only_memories.extend(other.read_only_memories)

        def to_dict(self) -> dict[str, list[str]]:
            result = {}
            if self.memories:
                result["memories"] = sorted(self.memories)
            if self.read_only_memories:
                result["read_only_memories"] = sorted(self.read_only_memories)
            return result

        def get_full_list(self) -> list[str]:
            return sorted(self.memories + self.read_only_memories)

    @staticmethod
    def _iter_memory_files(search_dir: Path) -> Iterator[Path]:
        """Yields every ``*.md`` file under ``search_dir``, descending into symlinked directories.

        Directory symlinks must be followed so that memories shared via symlink are discovered
        (e.g. a monorepo whose ``.serena/memories`` folder symlinks each submodule's memory
        directory, making them addressable as ``<submodule>/<name>``). ``Path.rglob`` only
        follows symlinked directories from Python 3.13 onwards, via ``recurse_symlinks``; on
        3.11/3.12 it silently skips them, so we fall back to ``os.walk(followlinks=True)`` there.
        ``rglob`` is preferred when available as it is faster than ``os.walk``.
        """
        for root, _dirs, files in os.walk(search_dir, followlinks=True):
            for filename in files:
                if filename.endswith(".md"):
                    yield Path(root) / filename

    def _iter_non_ignored_child_leaves(self, name: str, child_dir: Path) -> Iterator[tuple[str, Path]]:
        for child in self._iter_memory_files(child_dir):
            rel = child.relative_to(child_dir).with_suffix("").as_posix()
            leaf_name = f"{name}/{rel}"
            if not self._is_ignored_memory(leaf_name):
                yield leaf_name, child

    def _list_memories(self, search_dir: Path, base_dir: Path, prefix: str = "") -> MemoriesList:
        result = self.MemoriesList()
        if not search_dir.exists():
            return result
        for md_file in self._iter_memory_files(search_dir):
            rel = str(md_file.relative_to(base_dir).with_suffix("")).replace(os.sep, "/")
            memory_name = prefix + rel
            if self._is_ignored_memory(memory_name):
                continue
            result.add(memory_name, is_read_only=self._is_read_only_memory(memory_name))
        return result

    def list_global_memories(self, subtopic: str = "") -> MemoriesList:
        base = self._global_memory_dir
        if not subtopic:
            return self._list_memories(base, base, self.GLOBAL_TOPIC + "/")
        result = self.MemoriesList()
        sanitized = self._sanitize_name(subtopic).rstrip("/")
        hub = base / (sanitized + ".md")
        if hub.exists() and not self._is_ignored_memory(f"global/{sanitized}"):
            result.add(f"global/{sanitized}", self._is_read_only_memory(f"global/{sanitized}"))
        result.extend(self._list_memories(base / sanitized.replace("/", os.sep), base, self.GLOBAL_TOPIC + "/"))
        return result

    def list_project_memories(self, topic: str = "") -> MemoriesList:
        assert self._project_memory_dir is not None, "Project dir was not passed at initialization"
        base = self._project_memory_dir
        if not topic:
            return self._list_memories(base, base)
        sanitized = self._sanitize_name(topic).rstrip("/")
        result = self.MemoriesList()
        hub = base / (sanitized + ".md")
        if hub.exists() and not self._is_ignored_memory(sanitized):
            result.add(sanitized, self._is_read_only_memory(sanitized))
        result.extend(self._list_memories(base / sanitized.replace("/", os.sep), base))
        return result

    def list_memories(self, topic: str = "") -> MemoriesList:
        """
        Lists all memories, optionally filtered by topic.
        If the topic is omitted, both global and project-specific memories are returned.
        """
        memories: MemoryManager.MemoriesList

        if topic:
            if self._is_global(topic):
                topic_parts = topic.split("/")
                subtopic = "/".join(topic_parts[1:])
                memories = self.list_global_memories(subtopic=subtopic)
            else:
                memories = self.list_project_memories(topic=topic)
        else:
            memories = self.list_project_memories()
            memories.extend(self.list_global_memories())

        return memories

    def _query_docs(self, names: Sequence[str], read_only: set[str]) -> tuple[list[MemoryQueryDoc], dict[str, tuple[str, ...]]]:
        refs_by_target: dict[str, int] = {}
        referenced_by_core: set[str] = set()
        raw_by_name = {name: self.load_memory(name) for name in names}
        parsed_by_name = {name: parse_frontmatter(raw) for name, raw in raw_by_name.items()}
        for source, (_, body, _) in parsed_by_name.items():
            for target in set(iter_referenced_names_in_content(body)):
                refs_by_target[target] = refs_by_target.get(target, 0) + 1
                if source in {"core", "global/core"}:
                    referenced_by_core.add(target)

        names_set = set(names)
        leaves_by_hub_lists: dict[str, list[str]] = {}
        ancestors_by_leaf: dict[str, tuple[str, ...]] = {}
        for name in names:
            ancestors = []
            parts = name.split("/")
            for index in range(1, len(parts)):
                ancestor = "/".join(parts[:index])
                if ancestor in names_set:
                    ancestors.append(ancestor)
                    leaves_by_hub_lists.setdefault(ancestor, []).append(name)
            ancestors_by_leaf[name] = tuple(ancestors)

        docs = []
        for name in names:
            path = self.get_memory_file_path(name)
            raw = raw_by_name[name]
            fm, body, body_start = parsed_by_name[name]
            stat = path.stat()
            updated_epoch = parse_updated_timestamp(fm.updated) or stat.st_mtime
            byte_len = len(raw.encode("utf-8"))
            body_byte_len = len(body.encode("utf-8"))
            _, hard_cap = self._classify_caps(name)
            docs.append(
                MemoryQueryDoc(
                    name=name,
                    raw=raw,
                    body=body,
                    body_start_line=body_start,
                    body_byte_len=body_byte_len,
                    hard_cap=hard_cap,
                    frontmatter=fm,
                    headings=tuple(extract_headings(raw, body_start)),
                    byte_len=byte_len,
                    tokens=est_tokens(byte_len),
                    updated_epoch=updated_epoch,
                    updated_str=format_updated_timestamp(updated_epoch),
                    is_read_only=name in read_only,
                    is_archived=name.startswith(("_archive/", "global/_archive/")),
                    is_hub=name in leaves_by_hub_lists,
                    is_leaf=bool(ancestors_by_leaf[name]),
                    in_degree=refs_by_target.get(name, 0),
                    linked_from_core=name in referenced_by_core,
                )
            )
        leaves_by_hub = {hub: tuple(sorted(leaves)) for hub, leaves in leaves_by_hub_lists.items()}
        return docs, leaves_by_hub

    def _query_corpus(self, memories: "MemoryManager.MemoriesList") -> tuple[list[MemoryQueryDoc], dict[str, tuple[str, ...]]]:
        names = memories.get_full_list()
        file_sigs = []
        for name in names:
            stat = self._candidate_memory_path(name).stat()
            file_sigs.append((name, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_size))
        signature: tuple[object, ...] = (
            str(self._project_memory_dir),
            str(self._global_memory_dir),
            tuple(sorted(memories.read_only_memories)),
            tuple(file_sigs),
        )
        if signature != self._query_cache_signature:
            self._query_cache_docs, self._query_cache_leaves_by_hub = self._query_docs(names, set(memories.read_only_memories))
            self._query_cache_signature = signature
        return self._query_cache_docs, self._query_cache_leaves_by_hub

    def query_memories(
        self,
        topic: str = "",
        query: str = "",
        include_headings: bool = False,
        sort_by: Literal["auto", "updated", "name", "size"] = "auto",
        limit: int = 30,
    ) -> MemoryQueryResult:
        if sort_by not in {"auto", "updated", "name", "size"}:
            raise ValueError(f"Unknown memory sort: {sort_by}")
        normalized_topic = self._sanitize_name(topic).rstrip("/") if topic else ""
        full_list = self.list_memories("")
        all_docs, leaves_by_hub = self._query_corpus(full_list)
        docs = [
            doc for doc in all_docs if not normalized_topic or doc.name == normalized_topic or doc.name.startswith(normalized_topic + "/")
        ]
        matches_by_name = {}
        mentions_archived = False
        if query.strip():
            matches, mentions_archived = evaluate_memory_query(docs, query)
            matches_by_name = {match.doc.name: match for match in matches}
            docs = [match.doc for match in matches]

        archived_count = sum(doc.is_archived for doc in docs)
        docs = [doc for doc in docs if not doc.is_archived or bool(normalized_topic) or mentions_archived]
        hidden_archive_count = archived_count if not normalized_topic and not mentions_archived else 0
        if not query.strip():
            hubs = set(leaves_by_hub)
            collapsed = []
            for doc in docs:
                ancestors = [
                    "/".join(doc.name.split("/")[:index])
                    for index in range(1, len(doc.name.split("/")))
                    if "/".join(doc.name.split("/")[:index]) in hubs
                ]
                if not ancestors:
                    collapsed.append(doc)
                    continue
                nearest_hub = ancestors[-1]
                if normalized_topic == nearest_hub or normalized_topic.startswith(nearest_hub + "/"):
                    collapsed.append(doc)
            docs = collapsed

        if sort_by == "name":
            docs.sort(key=lambda doc: doc.name)
        elif sort_by == "size":
            docs.sort(key=lambda doc: (-doc.byte_len, doc.name))
        elif query.strip() and sort_by == "auto":
            docs.sort(key=lambda doc: (-matches_by_name[doc.name].score, -doc.updated_epoch, doc.name))
        else:
            docs.sort(key=lambda doc: (-doc.updated_epoch, doc.name))
            if not normalized_topic and not query.strip() and sort_by in {"auto", "updated"}:
                docs.sort(key=lambda doc: 0 if doc.name == "core" else 1)

        total = len(docs)
        shown = docs if limit <= 0 else docs[:limit]
        lines = [f"({hidden_archive_count} archived hidden)"] if hidden_archive_count else []
        now = time.time()
        all_docs_by_name = {doc.name: doc for doc in all_docs}
        for doc in shown:
            flags = " [RO]" if doc.is_read_only else ""
            if is_doc_stale(doc, now):
                flags += " ⚠stale"
            if is_doc_orphan(doc):
                flags += " ⚠orphan"
            if is_doc_over_cap(doc):
                flags += " ⚠over-cap"
            child_names = [other.name for other in shown if other.name.startswith(doc.name + "/")]
            leaf_summary = ""
            if not query.strip() and doc.is_hub and not child_names:
                leaves = [all_docs_by_name[name] for name in leaves_by_hub.get(doc.name, ())]
                leaf_summary = f" (+{len(leaves)} leaves {format_tokens(sum(leaf.tokens for leaf in leaves))})"
            tags = f" | [{', '.join(doc.frontmatter.tags)}]" if doc.frontmatter.tags else ""
            description = f" — {doc.frontmatter.description}" if doc.frontmatter.description else ""
            lines.append(
                f"{doc.name}{flags} | {doc.updated_str} | {format_tokens(doc.tokens)}{leaf_summary} | ←{doc.in_degree}{tags}{description}"
            )
            if include_headings:
                lines.extend(f"  [L{h.start_line}-L{h.end_line} · {format_tokens(h.tokens)}] {h.raw_heading}" for h in doc.headings)
            elif query.strip() and doc.name in matches_by_name:
                match = matches_by_name[doc.name]
                hits = [f"  [L{h.start_line}-L{h.end_line} · {format_tokens(h.tokens)}] {h.raw_heading}" for h in match.matched_headings]
                hits.extend(f"  [L{line}] {snippet}" for line, snippet in match.snippets)
                lines.extend(hits[:3])
        if total > len(shown):
            lines.append(f"... +{total - len(shown)} more memories (pass a narrower topic/query or higher limit)")
        memories = sorted(doc.name for doc in shown if not doc.is_read_only)
        read_only_memories = sorted(doc.name for doc in shown if doc.is_read_only)
        return MemoryQueryResult(memories, read_only_memories, "\n".join(lines))

    def delete_memory(self, name: str, is_tool_context: bool) -> str:
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        self._check_write_access(name, is_tool_context)
        memory_file_path = self.get_memory_file_path(name)
        if not memory_file_path.exists():
            return f"Memory {name} not found."
        if is_tool_context:
            child_dir = memory_file_path.with_suffix("")
            children = (
                sorted(leaf_name for leaf_name, _ in self._iter_non_ignored_child_leaves(name, child_dir)) if child_dir.is_dir() else []
            )
            if children:
                raise ValueError(
                    f"Memory {name} has child leaves: {', '.join(children)}. Archive the hub with rename_memory or delete leaves first."
                )
        memory_file_path.unlink()
        self._invalidate_query_cache()
        return f"Memory {name} deleted."

    def _candidate_memory_path(self, name: str) -> Path:
        name = self._sanitize_name(name)
        parts = name.split("/")
        if ".." in parts:
            raise ValueError(f"Memory name cannot contain '..' segments. Got: {name}")
        if os.path.isabs(name) or "" in parts:
            raise ValueError(f"Memory name cannot be absolute or contain empty path segments. Got: {name}")
        if self._is_global(name):
            if name == self.GLOBAL_TOPIC:
                raise ValueError(f'Bare "{self.GLOBAL_TOPIC}" is not a valid memory name. Use "{self.GLOBAL_TOPIC}/<name>".')
            base = self._global_memory_dir
            parts = parts[1:]
        else:
            assert self._project_memory_dir is not None, "Project dir was not passed at initialization"
            base = self._project_memory_dir
        return base.joinpath(*parts[:-1], f"{parts[-1]}.md")

    def _check_destination_ancestors(self, name: str) -> None:
        parts = name.split("/")
        if self._is_global(name):
            base = self._global_memory_dir
            parts = parts[1:]
        else:
            assert self._project_memory_dir is not None, "Project dir was not passed at initialization"
            base = self._project_memory_dir
        ancestor = base
        for part in parts[:-1]:
            ancestor /= part
            if os.path.lexists(ancestor) and not ancestor.is_dir():
                raise ValueError(f"Memory destination {name!r} has a regular-file ancestor or broken symlink: {ancestor}")

    def move_memory(self, old_name: str, new_name: str, is_tool_context: bool) -> str:
        """
        Rename or move a memory file.
        Moving between global and project scope (e.g. "global/foo" -> "bar") is supported.
        """
        old_name = self._sanitize_name(old_name)
        new_name = self._sanitize_name(new_name)
        self._check_not_ignored(old_name)
        self._check_not_ignored(new_name)
        self._check_write_access(old_name, is_tool_context)
        self._check_write_access(new_name, is_tool_context)
        self._check_destination_ancestors(new_name)

        old_path = self.get_memory_file_path(old_name)
        new_path = self.get_memory_file_path(new_name)

        if not old_path.exists():
            raise FileNotFoundError(f"Memory {old_name} not found.")
        if os.path.lexists(new_path):
            raise FileExistsError(f"Memory {new_name} already exists.")

        new_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(old_path, new_path)
        self._invalidate_query_cache()

        return f"Memory renamed from {old_name} to {new_name}."

    def rename_memory_and_propagate_references(self, old_name: str, new_name: str, is_tool_context: bool) -> tuple[str, int]:
        old_name = self._sanitize_name(old_name)
        new_name = self._sanitize_name(new_name)
        old_path = self.get_memory_file_path(old_name)
        if not old_path.exists():
            raise FileNotFoundError(f"Memory {old_name} not found.")
        old_dir = old_path.with_suffix("")
        leaves = list(self._iter_non_ignored_child_leaves(old_name, old_dir)) if old_dir.is_dir() else []

        moved_sources = [(old_name, old_path)] + leaves
        destination_names = []
        for source_name, _ in moved_sources:
            relative = source_name[len(old_name) :].lstrip("/")
            destination_name = new_name + (f"/{relative}" if relative else "")
            self._check_not_ignored(source_name)
            self._check_write_access(source_name, is_tool_context)
            self._check_not_ignored(destination_name)
            self._check_write_access(destination_name, is_tool_context)
            self._candidate_memory_path(destination_name)
            self._check_destination_ancestors(destination_name)
            destination_names.append(destination_name)

        moved_targets = [(destination_name, self._candidate_memory_path(destination_name)) for destination_name in destination_names]
        collisions = [destination for _, destination in moved_targets if os.path.lexists(destination)]
        if collisions:
            raise FileExistsError("Rename target collision(s): " + ", ".join(str(path) for path in collisions))

        new_path = moved_targets[0][1]
        self._invalidate_query_cache()
        new_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(old_path, new_path)
        for (_, _source_path), (_, destination) in zip(moved_sources[1:], moved_targets[1:], strict=True):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(_source_path, destination)
        if old_dir.exists():
            for directory, _, _ in os.walk(old_dir, topdown=False):
                try:
                    Path(directory).rmdir()
                except OSError:
                    pass

        moved_names = {source: destination for (source, _), (destination, _) in zip(moved_sources, moved_targets, strict=True)}
        moved_paths = {path for _, path in moved_targets}
        name_char = r"[A-Za-z0-9_\-/]"
        patterns = [
            (re.compile(rf"(?<!{name_char}){re.escape('mem:' + old)}(?!{name_char})"), "mem:" + new)
            for old, new in sorted(moved_names.items(), key=lambda item: -len(item[0]))
        ]

        total_updates = 0
        for moved_name, moved_path in moved_targets:
            raw = moved_path.read_text(encoding=self._encoding)
            fm, body, _ = parse_frontmatter(raw)
            updated_body = body
            count = 0
            for pattern, replacement in patterns:
                updated_body, replacements = pattern.subn(lambda _m, value=replacement: value, updated_body)
                count += replacements
            updated = serialize_frontmatter(MemoryFrontmatter(fm.description, fm.tags, format_updated_timestamp(), fm.extra), updated_body)
            write_file_atomic(str(moved_path), updated, encoding=self._encoding)
            total_updates += count

        memories_list = self.list_memories()
        target_names = sorted(memories_list.memories) if is_tool_context else memories_list.get_full_list()
        for memory_name in target_names:
            path = self.get_memory_file_path(memory_name)
            if path in moved_paths:
                continue
            stat = path.stat()
            content = self.load_memory(memory_name)
            updated = content
            count = 0
            for pattern, replacement in patterns:
                updated, replacements = pattern.subn(lambda _m, value=replacement: value, updated)
                count += replacements
            if count:
                write_file_atomic(str(path), updated, encoding=self._encoding)
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                total_updates += count
            else:
                try:
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                except OSError:
                    pass
        self._invalidate_query_cache()
        ref_note = f" (updated {total_updates} ref{'s' if total_updates != 1 else ''})" if total_updates > 0 else ""
        return f"Memory renamed from {old_name} to {new_name}{ref_note}.", total_updates

    @staticmethod
    def _apply_single_edit(
        current: str,
        needle: str,
        repl: str,
        mode: Literal["literal", "regex", "section", "append"],
        allow_multiple_occurrences: bool,
        regex_multiline: bool,
    ) -> str:
        fm, body, _ = parse_frontmatter(current)
        newline = "\r\n" if "\r\n" in current else "\n"
        if mode in {"literal", "regex"}:
            if not needle:
                raise ValueError("needle must not be empty")
            replacer = ContentReplacer(
                mode=cast(Literal["literal", "regex"], mode),
                allow_multiple_occurrences=allow_multiple_occurrences,
                regex_multiline=regex_multiline,
            )
            updated_body = replacer.replace(body, needle, repl)
            return serialize_frontmatter(fm, updated_body)
        if mode == "section":
            heading = resolve_heading_span(extract_headings(current), needle)
            lines = current.splitlines(keepends=True)
            replacement = repl.replace("\r\n", "\n").replace("\r", "\n")
            if not replacement.endswith("\n"):
                replacement += "\n"
            replacement = replacement.replace("\n", newline)
            if repl.lstrip().startswith("#"):
                lines[heading.start_line - 1 : heading.end_line] = [replacement]
            else:
                heading_index = heading.start_line - 1
                if lines[heading_index] and not lines[heading_index].endswith(("\n", "\r")):
                    lines[heading_index] += newline
                lines[heading.start_line : heading.end_line] = [replacement]
            return "".join(lines)
        if mode == "append":
            if needle:
                heading = resolve_heading_span(extract_headings(current), needle)
                lines = current.splitlines(keepends=True)
                insert = heading.end_line
                prefix = "" if insert == 0 or lines[insert - 1].endswith(("\n", "\r")) else "\n"
                replacement = repl.replace("\r\n", "\n").replace("\r", "\n")
                addition = prefix + replacement
                if replacement and not replacement.endswith("\n"):
                    addition += "\n"
                lines.insert(insert, addition.replace("\n", newline))
                return "".join(lines)
            separator = (
                ""
                if not current or current.endswith(("\n\n", "\r\n\r\n"))
                else (newline if current.endswith(("\n", "\r")) else newline + newline)
            )
            replacement = repl.replace("\r\n", "\n").replace("\r", "\n")
            updated = current + separator + replacement.replace("\n", newline)
            if replacement and not replacement.endswith("\n"):
                updated += newline
            return updated
        raise ValueError(f"Unknown edit mode: {mode}")

    def edit_memory(
        self,
        name: str,
        needle: str = "",
        repl: str = "",
        mode: Literal["literal", "regex", "section", "append"] = "literal",
        allow_multiple_occurrences: bool = False,
        is_tool_context: bool = True,
        regex_multiline: bool = True,
        tags: Sequence[str] | None = None,
        description: str | None = None,
        edits: Sequence[dict[str, object]] | None = None,
    ) -> str:
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        self._check_write_access(name, is_tool_context)
        path = self.get_memory_file_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Memory {name} not found.")
        original = self.load_memory(name)

        if edits is not None:
            if needle != "" or repl != "":
                raise ValueError("Specify either needle/repl or edits, not both")
            if not edits:
                if tags is not None or description is not None:
                    return self.save_memory(name, original, is_tool_context, tags=tags, description=description)
                raise ValueError("edits must not be empty")
            allowed_keys = {"needle", "repl", "mode", "allow_multiple_occurrences"}
            current = original
            for idx, item in enumerate(edits):
                if not isinstance(item, dict):
                    raise ValueError(f"Edit #{idx + 1} must be an object")
                unknown_keys = sorted(set(item) - allowed_keys)
                if unknown_keys:
                    raise ValueError(f"Edit #{idx + 1} has unknown key(s): {', '.join(unknown_keys)}")
                if "repl" not in item:
                    raise ValueError(f"Edit #{idx + 1} missing required 'repl' key")
                e_mode = item.get("mode", mode)
                if not isinstance(e_mode, str) or e_mode not in {"literal", "regex", "section", "append"}:
                    raise ValueError(f"Edit #{idx + 1} has unknown mode: {e_mode!r}")
                if e_mode != "append" and "needle" not in item:
                    raise ValueError(f"Edit #{idx + 1} missing required 'needle' key for mode {e_mode!r}")
                e_needle = item.get("needle", "")
                e_repl = item["repl"]
                e_multi = item.get("allow_multiple_occurrences", allow_multiple_occurrences)
                if not isinstance(e_needle, str) or not isinstance(e_repl, str):
                    raise ValueError(f"Edit #{idx + 1} needle and repl must be strings")
                if not isinstance(e_multi, bool):
                    raise ValueError(f"Edit #{idx + 1} allow_multiple_occurrences must be a boolean")
                current = self._apply_single_edit(
                    current,
                    e_needle,
                    e_repl,
                    cast(Literal["literal", "regex", "section", "append"], e_mode),
                    e_multi,
                    regex_multiline,
                )
            return self.save_memory(name, current, is_tool_context, tags=tags, description=description)

        if needle == "" and repl == "" and (tags is not None or description is not None):
            return self.save_memory(name, original, is_tool_context, tags=tags, description=description)
        updated = self._apply_single_edit(original, needle, repl, mode, allow_multiple_occurrences, regex_multiline)
        return self.save_memory(name, updated, is_tool_context, tags=tags, description=description)

    def validate_referential_integrity(
        self, include_unmarked: bool = True, include_fuzzy_matching: bool = True, include_archived: bool = False
    ) -> ReferentialIntegrityReport:
        """
        Validates referential integrity across this manager's memories.

        Thin wrapper around :meth:`MemoryReferenceAnalyzer.validate_referential_integrity`;
        see that method for the full description of behavior and parameters.
        """
        return MemoryReferenceAnalyzer(self).validate_referential_integrity(
            include_unmarked=include_unmarked,
            include_fuzzy_matching=include_fuzzy_matching,
            include_archived=include_archived,
        )

    def auto_prefix_bare_references(
        self,
        include_flat_names: bool = False,
        include_read_only: bool = False,
        include_global: bool = False,
        dry_run: bool = False,
    ) -> AutofixReport:
        """
        Rewrites bare occurrences of existing memory names to include the ``mem:`` prefix.

        Thin wrapper around :meth:`MemoryReferenceAnalyzer.auto_prefix_bare_references`;
        see that method for the full description of behavior and parameters.
        """
        return MemoryReferenceAnalyzer(self).auto_prefix_bare_references(
            include_flat_names=include_flat_names,
            include_read_only=include_read_only,
            include_global=include_global,
            dry_run=dry_run,
        )
