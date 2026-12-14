# SPDX-License-Identifier: GPL-3.0-or-later
"""Metadata, Markdown-outline, and query helpers for Serena memories."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

MAX_DESCRIPTION_CHARS = 120


@dataclass(frozen=True)
class MemoryFrontmatter:
    description: str = ""
    tags: tuple[str, ...] = ()
    updated: str = ""
    extra: tuple[tuple[str, str], ...] = ()
    has_description: bool = False
    has_tags: bool = False


@dataclass(frozen=True)
class HeadingSpan:
    level: int
    raw_heading: str
    title: str
    start_line: int
    end_line: int
    byte_len: int
    tokens: int


def est_tokens(byte_len: int) -> int:
    return 0 if byte_len <= 0 else max(1, (byte_len + 3) // 4)


def format_tokens(tokens: int) -> str:
    if tokens < 1000:
        return f"~{tokens}t"
    return f"~{tokens / 1000:.1f}kt"


def format_updated_timestamp(epoch_seconds: float | None = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch_seconds))


def parse_updated_timestamp(value: str) -> float | None:
    try:
        return time.mktime(datetime.strptime(value.strip(), "%Y-%m-%d %H:%M").timetuple())  # noqa: DTZ007
    except (TypeError, ValueError):
        return None


def _normalize_tag(tag: str) -> str:
    normalized = tag.strip().lower()
    pattern = r"[a-z0-9][a-z0-9_-]*"
    if not re.fullmatch(pattern, normalized):
        raise ValueError(f"Invalid memory tag: {tag!r}. After trimming and lowercasing, use {pattern} (e.g. 'patch-2-45').")
    return normalized


def normalize_tags(existing: Sequence[str], spec: Sequence[str] | None) -> tuple[str, ...]:
    if spec is None:
        return tuple(sorted({_normalize_tag(tag) for tag in existing}))
    values = list(spec)
    if values and all(value.startswith(("+", "-")) for value in values):
        tags = set(_normalize_tag(tag) for tag in existing)
        for value in values:
            tag = _normalize_tag(value[1:])
            if value[0] == "+":
                tags.add(tag)
            else:
                tags.discard(tag)
        return tuple(sorted(tags))
    if any(value.startswith(("+", "-")) for value in values) or values == [""]:
        if values == [""]:
            return ()
        raise ValueError("Tag updates must either all use '+'/'-' prefixes or none may use them")
    return tuple(sorted({_normalize_tag(tag) for tag in values}))


def _parse_tags(value: str) -> tuple[str, ...]:
    stripped = _strip_unquoted_comment(value).strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    if not stripped:
        return ()
    parts = [part.strip().strip("'\"") for part in stripped.split(",") if part.strip()]
    return normalize_tags((), parts)


def _strip_unquoted_comment(value: str) -> str:
    quote = ""
    escaped = False
    for index, char in enumerate(value):
        if quote:
            if char == quote and not escaped:
                quote = ""
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
        elif char in {"'", '"'}:
            quote = char
        elif char == "#":
            return value[:index]
    return value


def _parse_description(value: str) -> str:
    stripped = _strip_unquoted_comment(value).strip()
    if stripped.startswith('"'):
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            decoded = stripped
        if isinstance(decoded, str):
            stripped = decoded
    elif len(stripped) >= 2 and stripped[0] == stripped[-1] == "'":
        stripped = stripped[1:-1]
    return " ".join(stripped.split())


def parse_frontmatter(raw: str) -> tuple[MemoryFrontmatter, str, int]:
    lines = raw.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        return MemoryFrontmatter(), raw, 1

    entries: list[tuple[str, str]] = []
    closing = -1
    for index, line in enumerate(lines[1:25], start=1):
        text = line.rstrip("\r\n")
        if text == "---":
            closing = index
            break
        if not text.strip() or text.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"([a-z_][a-z0-9_]*):\s*(.*)", text)
        if match is None:
            return MemoryFrontmatter(), raw, 1
        entries.append((match.group(1), match.group(2).strip()))
    if closing < 0:
        return MemoryFrontmatter(), raw, 1

    values = dict(entries)
    description = _parse_description(values.get("description", ""))
    tags = _parse_tags(values.get("tags", ""))
    updated = _strip_unquoted_comment(values.get("updated", "")).strip()
    extra = tuple((key, _strip_unquoted_comment(value).strip()) for key, value in entries if key not in {"description", "tags", "updated"})
    body = "".join(lines[closing + 1 :])
    return (
        MemoryFrontmatter(
            description,
            tags,
            updated,
            extra,
            has_description="description" in values,
            has_tags="tags" in values,
        ),
        body,
        closing + 2,
    )


def serialize_frontmatter(fm: MemoryFrontmatter, body: str) -> str:
    if not fm.description and not fm.tags and not fm.updated and not fm.extra:
        return body
    lines = ["---"]
    if fm.description:
        lines.append(f"description: {json.dumps(' '.join(fm.description.split()))}")
    if fm.tags:
        lines.append(f"tags: [{', '.join(fm.tags)}]")
    if fm.updated:
        lines.append(f"updated: {fm.updated}")
    lines.extend(f"{key}: {value}" for key, value in fm.extra)
    lines.append("---")
    if len(lines) > 25:
        raise ValueError(f"Memory frontmatter exceeds 25-line limit ({len(lines)} lines)")
    nl = "\r\n" if "\r\n" in body else "\n"
    return nl.join(lines) + nl + body


def extract_headings(raw: str, body_start_line: int | None = None) -> list[HeadingSpan]:
    lines = raw.splitlines(keepends=True)
    if body_start_line is None:
        _, _, body_start = parse_frontmatter(raw)
    else:
        body_start = body_start_line
    start_index = body_start - 1 if body_start > 1 else 0
    headings: list[tuple[int, str, str, int]] = []
    fence_char = ""
    fence_len = 0
    for index in range(start_index, len(lines)):
        text = lines[index].rstrip("\r\n")
        if fence_char:
            closing = re.fullmatch(rf" {{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*", text)
            if closing:
                fence_char, fence_len = "", 0
            continue
        fence = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", text)
        if fence:
            marker, info = fence.groups()
            if marker[0] != "`" or "`" not in info:
                fence_char, fence_len = marker[0], len(marker)
                continue
        match = re.match(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$", text)
        if match:
            headings.append((len(match.group(1)), match.group(2).strip(), text.strip(), index + 1))

    spans: list[HeadingSpan] = []
    for position, (level, title, raw_heading, start_line) in enumerate(headings):
        end_line = len(lines) or 1
        for next_level, _, _, next_start in headings[position + 1 :]:
            if next_level <= level:
                end_line = next_start - 1
                break
        while end_line > start_line and not lines[end_line - 1].strip():
            end_line -= 1
        byte_len = len("".join(lines[start_line - 1 : end_line]).encode("utf-8"))
        spans.append(HeadingSpan(level, raw_heading, title, start_line, end_line, byte_len, est_tokens(byte_len)))
    return spans


def _heading_paths(headings: Sequence[HeadingSpan]) -> list[str]:
    stack: list[tuple[int, str]] = []
    paths: list[str] = []
    for heading in headings:
        stack = [(level, title) for level, title in stack if level < heading.level]
        stack.append((heading.level, heading.title))
        paths.append(" / ".join(title for _, title in stack))
    return paths


def resolve_heading_span(headings: Sequence[HeadingSpan], selector: str) -> HeadingSpan:
    query = re.sub(r"^#+\s*", "", selector.strip()).casefold()
    paths = _heading_paths(headings)
    exact = [heading for heading, path in zip(headings, paths, strict=False) if query in {heading.title.casefold(), path.casefold()}]
    matches = exact or [heading for heading in headings if query in heading.title.casefold()]
    if len(matches) == 1:
        return matches[0]
    candidates = "\n".join(f"[L{h.start_line}-L{h.end_line} · {format_tokens(h.tokens)}] {h.raw_heading}" for h in matches or headings)
    kind = "Ambiguous" if matches else "Missing"
    raise ValueError(f"{kind} memory section {selector!r}. Available sections:\n{candidates}")


def render_memory_outline(
    memory_name: str,
    raw: str,
    fm: MemoryFrontmatter,
    fallback_mtime: float | None = None,
    child_leaves: Sequence[tuple[str, int]] = (),
    ceiling_hint: bool = False,
) -> str:
    headings = extract_headings(raw)
    line_count = len(raw.splitlines())
    token_label = format_tokens(est_tokens(len(raw.encode("utf-8"))))
    lines = [f'<memory-outline source="serena" memory="{memory_name}" lines={line_count} tokens="{token_label}">']
    if fm.description:
        lines.append(f"description: {fm.description}")
    if fm.tags or fm.updated:
        updated = fm.updated or (format_updated_timestamp(fallback_mtime) if fallback_mtime is not None else "")
        metadata = f"tags: [{', '.join(fm.tags)}]" if fm.tags else ""
        if updated:
            metadata += (" | " if metadata else "") + f"updated: {updated}"
        if metadata:
            lines.append(metadata)
    lines.extend(f"[L{h.start_line}-L{h.end_line} · {format_tokens(h.tokens)}] {h.raw_heading}" for h in headings)
    for leaf_name, byte_len in child_leaves:
        lines.append(f"leaf: mem:{leaf_name} ({format_tokens(est_tokens(byte_len))})")
    lines.append("</memory-outline>")
    if ceiling_hint:
        lines.append(
            '(Memory exceeds 8KB (~2kt) default read ceiling; call read_memory with section="<heading or Lstart-Lend>" '
            'for a targeted slice, or section="full" if the entire file is required.)'
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class MemoryQueryDoc:
    name: str
    raw: str
    body: str
    frontmatter: MemoryFrontmatter
    headings: tuple[HeadingSpan, ...]
    byte_len: int
    tokens: int
    updated_epoch: float
    updated_str: str
    is_read_only: bool
    is_archived: bool
    is_hub: bool
    is_leaf: bool
    in_degree: int
    linked_from_core: bool
    body_start_line: int = 1
    body_byte_len: int | None = None
    hard_cap: int = 0


def is_doc_orphan(doc: MemoryQueryDoc) -> bool:
    return not doc.is_archived and doc.name.removeprefix("global/") not in {"core", "memory_maintenance"} and doc.in_degree == 0


def is_doc_stale(doc: MemoryQueryDoc, now: float) -> bool:
    return (
        not doc.is_archived
        and (doc.name.startswith("handoff/") or doc.name.startswith("global/handoff/"))
        and doc.linked_from_core
        and now - doc.updated_epoch > 14 * 86400
    )


def is_doc_over_cap(doc: MemoryQueryDoc) -> bool:
    if doc.is_archived or doc.hard_cap <= 0:
        return False
    measured = len(doc.body.encode("utf-8")) if doc.body_byte_len is None else doc.body_byte_len
    return measured > doc.hard_cap


@dataclass(frozen=True)
class QueryMatch:
    doc: MemoryQueryDoc
    score: float
    matched_headings: tuple[HeadingSpan, ...]
    snippets: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str = ""
    qualifier: str = ""
    ignore_case: bool = False


def _read_quoted(query: str, start: int) -> tuple[str, int]:
    end = query.find('"', start + 1)
    if end < 0:
        raise ValueError("Unclosed quoted phrase in memory query")
    return query[start + 1 : end], end + 1


def _read_regex(query: str, start: int) -> tuple[str, bool, int]:
    end = start + 1
    escaped = False
    while end < len(query):
        char = query[end]
        if char == "/" and not escaped:
            pattern = query[start + 1 : end]
            end += 1
            if end < len(query) and query[end] == "i":
                end += 1
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid /regex/ in memory query: {exc}") from exc
            return pattern, True, end
        escaped = char == "\\" and not escaped
        if char != "\\":
            escaped = False
        end += 1
    raise ValueError("Unclosed /regex/ in memory query")


def _tokenize(query: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    qualifiers = ("heading", "tag", "name", "since", "before", "h", "is")
    while i < len(query):
        if query[i].isspace():
            i += 1
            continue
        if query[i] == "(":
            tokens.append(_Token("LPAREN"))
            i += 1
            continue
        if query[i] == ")":
            tokens.append(_Token("RPAREN"))
            i += 1
            continue
        if query[i] == '"':
            value, i = _read_quoted(query, i)
            tokens.append(_Token("TERM", value))
            continue
        if query[i] == "/":
            value, ignore_case, i = _read_regex(query, i)
            tokens.append(_Token("REGEX", value, ignore_case=ignore_case))
            continue
        if query[i] == "-":
            if i + 1 >= len(query) or query[i + 1].isspace():
                raise ValueError("Expected a term after '-'")
            tokens.append(_Token("NOT"))
            i += 1
            continue

        qualifier = ""
        value_start = i
        lowered = query[i:].lower()
        for candidate in qualifiers:
            prefix = candidate + ":"
            if lowered.startswith(prefix):
                qualifier = candidate
                value_start = i + len(prefix)
                break
        if not qualifier and query[i] == "#":
            qualifier = "tag"
            value_start = i + 1

        if qualifier and value_start < len(query) and query[value_start] == "/":
            value, ignore_case, i = _read_regex(query, value_start)
            tokens.append(_Token("REGEX", value, qualifier, ignore_case))
            continue
        if qualifier and value_start < len(query) and query[value_start] == '"':
            value, i = _read_quoted(query, value_start)
            tokens.append(_Token("TERM", value, qualifier))
            continue
        if qualifier:
            end = value_start
            while end < len(query) and not query[end].isspace() and query[end] not in "()":
                end += 1
            if end == value_start:
                raise ValueError(f"Expected a value after {qualifier}:")
            tokens.append(_Token("TERM", query[value_start:end], qualifier))
            i = end
            continue

        end = i
        while end < len(query) and not query[end].isspace() and query[end] not in "()":
            end += 1
        value = query[i:end]
        upper = value.upper()
        if upper in {"AND", "OR", "NOT"}:
            tokens.append(_Token(upper))
        else:
            tokens.append(_Token("TERM", value))
        i = end
    return tokens


class _QueryParser:
    def __init__(self, tokens: Sequence[_Token]):
        self.tokens = tokens
        self.index = 0

    def parse(self) -> tuple[str, object]:
        if not self.tokens:
            raise ValueError("Memory query is empty")
        result = self._or()
        if self.index != len(self.tokens):
            raise ValueError("Unmatched parenthesis in memory query")
        return result

    def _or(self) -> tuple[str, object]:
        result = self._and()
        while self._accept("OR"):
            result = ("OR", (result, self._and()))
        return result

    def _and(self) -> tuple[str, object]:
        result = self._unary()
        while self.index < len(self.tokens) and self.tokens[self.index].kind not in {"OR", "RPAREN"}:
            self._accept("AND")
            result = ("AND", (result, self._unary()))
        return result

    def _unary(self) -> tuple[str, object]:
        if self._accept("NOT"):
            return ("NOT", self._unary())
        if self._accept("LPAREN"):
            result = self._or()
            if not self._accept("RPAREN"):
                raise ValueError("Unmatched parenthesis in memory query")
            return result
        if self.index >= len(self.tokens):
            raise ValueError("Expected a term in memory query")
        token = self.tokens[self.index]
        if token.kind not in {"TERM", "REGEX"}:
            raise ValueError(f"Unexpected {token.kind} in memory query")
        self.index += 1
        return ("TERM", (token.value, token.kind == "REGEX", token.qualifier, token.ignore_case))

    def _accept(self, kind: str) -> bool:
        if self.index < len(self.tokens) and self.tokens[self.index].kind == kind:
            self.index += 1
            return True
        return False


def _contains(value: str, needle: str, regex: bool, ignore_case: bool = False) -> bool:
    if regex:
        try:
            return re.search(needle, value, re.IGNORECASE if ignore_case else 0) is not None
        except re.error as exc:
            raise ValueError(f"Invalid query regex: {exc}") from exc
    return needle.casefold() in value.casefold()


def _match_strength(value: str, needle: str, regex: bool, ignore_case: bool = False) -> float:
    if not _contains(value, needle, regex, ignore_case):
        return 0.0
    if regex or not needle:
        return 1.0
    if re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", value, re.IGNORECASE) is not None:
        return 1.0
    return 0.4


def _trim_snippet(line: str, max_chars: int = 100) -> str:
    stripped = line.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[: max_chars - 1].rstrip() + "…"


def _evaluate_term(doc: MemoryQueryDoc, term: tuple[str, bool, str, bool], now: float) -> QueryMatch | None:
    value, explicit_regex, qualifier, ignore_case = term
    matched_headings: list[HeadingSpan] = []
    snippets: list[tuple[int, str]] = []
    score = 0.0
    if qualifier == "tag":
        ok = (
            any(_contains(tag, value, True, ignore_case) for tag in doc.frontmatter.tags)
            if explicit_regex
            else any(tag.casefold() == value.casefold() for tag in doc.frontmatter.tags)
        )
    elif qualifier in {"h", "heading"}:
        matched_headings = [h for h in doc.headings if _contains(h.title, value, explicit_regex, ignore_case)]
        ok = bool(matched_headings)
    elif qualifier == "name":
        ok = _contains(doc.name, value, explicit_regex, ignore_case)
    elif qualifier in {"since", "before"}:
        match = re.fullmatch(r"(\d+)([hdw])", value, re.IGNORECASE)
        if match:
            unit = {"h": 3600, "d": 86400, "w": 604800}[match.group(2).lower()]
            threshold = now - int(match.group(1)) * unit
        else:
            try:
                threshold = time.mktime(datetime.strptime(value, "%Y-%m-%d").timetuple())  # noqa: DTZ007
            except ValueError as exc:
                raise ValueError(f"Invalid {qualifier}: value {value!r}") from exc
        ok = doc.updated_epoch >= threshold if qualifier == "since" else doc.updated_epoch < threshold
    elif qualifier == "is":
        flags = {
            "archived": doc.is_archived,
            "hub": doc.is_hub,
            "leaf": doc.is_leaf,
            "orphan": is_doc_orphan(doc),
            "stale": is_doc_stale(doc, now),
            "untagged": not doc.frontmatter.tags,
            "over-cap": is_doc_over_cap(doc),
        }
        flag_key = value.casefold()
        if flag_key not in flags:
            raise ValueError(f"Unknown is: qualifier {value!r}")
        ok = flags[flag_key]
    else:
        needle = value
        score += 4.0 * _match_strength(doc.name, needle, explicit_regex, ignore_case)
        tag_strength = max((_match_strength(tag, needle, explicit_regex, ignore_case) for tag in doc.frontmatter.tags), default=0.0)
        score += 3.0 * tag_strength
        score += 2.5 * _match_strength(doc.frontmatter.description, needle, explicit_regex, ignore_case)
        heading_hits = [(h, _match_strength(h.title, needle, explicit_regex, ignore_case)) for h in doc.headings]
        heading_hits = sorted(
            ((h, strength) for h, strength in heading_hits if strength > 0),
            key=lambda item: (-item[1], item[0].start_line),
        )
        if heading_hits:
            score += 2.5 * heading_hits[0][1]
            matched_headings.extend(h for h, _ in heading_hits[:2])
        matched_heading_lines = {h.start_line for h, _ in heading_hits}
        body_hits = 0
        best_body_strength = 0.0
        for line_number, line in enumerate(doc.body.splitlines(), start=doc.body_start_line):
            strength = _match_strength(line, needle, explicit_regex, ignore_case)
            if strength > 0:
                body_hits += 1
                if strength > best_body_strength:
                    best_body_strength = strength
                if line_number not in matched_heading_lines and len(snippets) < 2:
                    snippets.append((line_number, _trim_snippet(line)))
        if body_hits:
            score += (1.0 + 0.2 * min(body_hits - 1, 5)) * best_body_strength
        ok = score > 0
    return QueryMatch(doc, score, tuple(matched_headings[:2]), tuple(snippets[:2])) if ok else None


def _merge_matches(left: QueryMatch | None, right: QueryMatch | None) -> QueryMatch | None:
    if left is None or right is None:
        return None
    headings = tuple(dict.fromkeys((*left.matched_headings, *right.matched_headings)))[:2]
    snippets = tuple(dict.fromkeys((*left.snippets, *right.snippets)))[:2]
    return QueryMatch(left.doc, left.score + right.score, headings, snippets)


def _evaluate_ast(doc: MemoryQueryDoc, ast: tuple[str, object], now: float) -> QueryMatch | None:
    op, value = ast
    if op == "TERM":
        return _evaluate_term(doc, value, now)  # type: ignore[arg-type]
    if op == "NOT":
        return QueryMatch(doc, 0.0, (), ()) if _evaluate_ast(doc, value, now) is None else None  # type: ignore[arg-type]
    left_ast, right_ast = value  # type: ignore[misc]
    left = _evaluate_ast(doc, left_ast, now)
    right = _evaluate_ast(doc, right_ast, now)
    if op == "AND":
        return _merge_matches(left, right)
    if left is None:
        return right
    if right is None:
        return left
    return _merge_matches_for_or(left, right)


def _merge_matches_for_or(left: QueryMatch, right: QueryMatch) -> QueryMatch:
    return QueryMatch(
        left.doc,
        left.score + right.score,
        tuple(dict.fromkeys((*left.matched_headings, *right.matched_headings)))[:2],
        tuple(dict.fromkeys((*left.snippets, *right.snippets)))[:2],
    )


def evaluate_memory_query(docs: Sequence[MemoryQueryDoc], query: str, now_epoch: float | None = None) -> tuple[list[QueryMatch], bool]:
    tokens = _tokenize(query)
    ast = _QueryParser(tokens).parse()
    now = time.time() if now_epoch is None else now_epoch
    mentions_archived = any(token.kind == "TERM" and token.qualifier == "is" and token.value.casefold() == "archived" for token in tokens)
    matches = [match for doc in docs if (match := _evaluate_ast(doc, ast, now)) is not None]
    return matches, mentions_archived
