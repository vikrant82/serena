import time

import pytest

from serena.memories.memory_metadata import (
    MemoryFrontmatter,
    MemoryQueryDoc,
    est_tokens,
    evaluate_memory_query,
    extract_headings,
    normalize_tags,
    parse_frontmatter,
    resolve_heading_span,
    serialize_frontmatter,
)


def _doc(
    name: str,
    raw: str,
    *,
    tags: tuple[str, ...] = (),
    description: str = "",
    updated_epoch: float = 0.0,
    in_degree: int = 0,
    linked_from_core: bool = False,
    is_hub: bool = False,
    is_leaf: bool = False,
) -> MemoryQueryDoc:
    fm, body, body_start_line = parse_frontmatter(raw)
    if tags or description:
        fm = MemoryFrontmatter(description, tags, fm.updated, fm.extra)
    return MemoryQueryDoc(
        name=name,
        raw=raw,
        body=body,
        frontmatter=fm,
        headings=tuple(extract_headings(raw, body_start_line)),
        byte_len=len(raw.encode()),
        tokens=est_tokens(len(raw.encode())),
        updated_epoch=updated_epoch,
        updated_str="2026-01-01 00:00",
        is_read_only=False,
        is_archived=name.startswith("_archive/"),
        is_hub=is_hub,
        is_leaf=is_leaf,
        in_degree=in_degree,
        linked_from_core=linked_from_core,
        body_start_line=body_start_line,
    )


def test_parse_frontmatter_ignores_body_horizontal_rules_and_non_kv_blocks() -> None:
    body_rule = "# Intro\n\n---\n\ntext"
    _, body, start = parse_frontmatter(body_rule)
    assert body == body_rule
    assert start == 1

    invalid = "---\nplain prose\n---\n# Real\n"
    fm, body, start = parse_frontmatter(invalid)
    assert fm == MemoryFrontmatter()
    assert body == invalid
    assert start == 1


def test_normalize_tags_supports_replace_clear_and_deltas_and_rejects_bad_chars() -> None:
    assert normalize_tags(("old",), None) == ("old",)
    assert normalize_tags(("old",), []) == ()
    assert normalize_tags(("old", "peer"), ["+DCP", "-old"]) == ("dcp", "peer")
    assert normalize_tags(("old",), ["z", "A"]) == ("a", "z")
    with pytest.raises(ValueError, match="Invalid memory tag"):
        normalize_tags((), ["bad tag"])


def test_invalid_memory_tag_explains_allowed_pattern() -> None:
    with pytest.raises(ValueError) as exc_info:
        normalize_tags((), ["patch-2.45"])

    message = str(exc_info.value)
    assert "'patch-2.45'" in message
    assert "[a-z0-9][a-z0-9_-]*" in message
    assert "patch-2-45" in message


def test_extract_headings_ignores_fenced_comments_and_preserves_crlf_lines() -> None:
    raw = (
        "---\r\ndescription: sample\r\n---\r\n"
        "# Top\r\n"
        "```bash\r\n# not a heading\r\n```\r\n"
        "## Open Loops\r\nwork\r\n"
        "~~~\r\n# also ignored\r\n~~~\r\n"
        "## Next\r\nvalue"
    )
    headings = extract_headings(raw)
    assert [(h.title, h.start_line, h.end_line) for h in headings] == [
        ("Top", 4, 14),
        ("Open Loops", 8, 12),
        ("Next", 13, 14),
    ]
    assert raw.splitlines()[7] == "## Open Loops"


def test_resolve_heading_span_prefers_exact_and_lists_ambiguous_outline() -> None:
    headings = extract_headings("# Top\n\n## Summary\na\n\n## Other\n\n## Summary\nb\n")
    assert resolve_heading_span(headings, "Other").title == "Other"
    assert resolve_heading_span(headings, "Top").title == "Top"
    with pytest.raises(ValueError) as exc_info:
        resolve_heading_span(headings, "Summary")
    assert "[L3-L4 · ~4t] ## Summary" in str(exc_info.value)
    assert "[L8-L9 · ~4t] ## Summary" in str(exc_info.value)


def test_boolean_query_precedence_qualifiers_and_malformed_syntax() -> None:
    now = time.mktime(time.strptime("2026-01-10 00:00", "%Y-%m-%d %H:%M"))
    dcp = _doc("notes/dcp", "## Prune\ncache", tags=("dcp",), description="prune cache", updated_epoch=now - 3600)
    peer = _doc("handoff/peer", "## Send\npeer send", tags=("peer",), linked_from_core=True, updated_epoch=now - 15 * 86400)
    legacy = _doc("legacy", "# Legacy\nprune", tags=("dcp",), in_degree=0)
    archived = _doc("_archive/old", "# Old\npeer", tags=("peer",))

    assert [m.doc.name for m in evaluate_memory_query([dcp, peer], "tag:dcp prune OR tag:peer send", now)[0]] == [
        "notes/dcp",
        "handoff/peer",
    ]
    assert [m.doc.name for m in evaluate_memory_query([dcp, peer, legacy], "(dcp OR peer) -legacy", now)[0]] == [
        "notes/dcp",
        "handoff/peer",
    ]
    assert evaluate_memory_query([dcp], 'h:"Prune"', now)[0][0].doc.name == "notes/dcp"
    assert evaluate_memory_query([dcp], "since:24h", now)[0][0].doc.name == "notes/dcp"
    assert evaluate_memory_query([legacy], "is:orphan", now)[0][0].doc.name == "legacy"
    assert evaluate_memory_query([peer], "is:stale", now)[0][0].doc.name == "handoff/peer"
    matches, mentions = evaluate_memory_query([archived], "is:archived", now)
    assert matches[0].doc.name == "_archive/old"
    assert mentions

    for invalid in ['"unclosed', "(dcp OR peer", "tag:dcp AND ("]:
        with pytest.raises(ValueError):
            evaluate_memory_query([dcp], invalid, now)


def test_frontmatter_tracks_explicit_empty_values_and_json_safe_description() -> None:
    raw = '---\ndescription: "quotes: # and \\"marks\\""\ntags: [dcp, peer,]\n---\n# Body\n'
    fm, body, _ = parse_frontmatter(raw)
    assert fm.description == 'quotes: # and "marks"'
    assert fm.tags == ("dcp", "peer")
    assert fm.has_description and fm.has_tags
    assert body == "# Body\n"

    empty = parse_frontmatter("---\ndescription:\ntags: []\n---\nbody")[0]
    assert empty.has_description and empty.has_tags
    assert empty.description == "" and empty.tags == ()

    serialized = serialize_frontmatter(MemoryFrontmatter('A: "quoted" # value'), "body")
    assert parse_frontmatter(serialized)[0].description == 'A: "quoted" # value'


def test_frontmatter_closing_delimiter_enforces_25_line_window_and_crlf_headers() -> None:
    at_limit = "---\n" + "".join(f"extra_{index}: value\n" for index in range(23)) + "---\nbody\n"
    fm, body, start = parse_frontmatter(at_limit)
    assert len(fm.extra) == 23
    assert body == "body\n"
    assert start == 26

    past_limit = "---\n" + "".join(f"extra_{index}: value\n" for index in range(24)) + "---\nbody\n"
    fm_past, body_past, start_past = parse_frontmatter(past_limit)
    assert fm_past == MemoryFrontmatter()
    assert body_past == past_limit
    assert start_past == 1

    with pytest.raises(ValueError, match="25-line limit"):
        serialize_frontmatter(
            MemoryFrontmatter("desc", ("tag",), "2026-12-03 04:00", tuple((f"k{i}", "v") for i in range(22))),
            "body\n",
        )

    crlf_serialized = serialize_frontmatter(MemoryFrontmatter("desc", ("dcp",), "2026-12-03 04:00"), "# Title\r\nbody\r\n")
    assert "\n" not in crlf_serialized.replace("\r\n", "")
    assert parse_frontmatter(crlf_serialized)[1] == "# Title\r\nbody\r\n"


def test_frontmatter_trailing_unquoted_comments_are_removed_but_hash_in_json_is_kept() -> None:
    fm, _, _ = parse_frontmatter("---\ndescription: plain # comment\ntags: [dcp,] # comment\n---\n")
    assert fm.description == "plain"
    assert fm.tags == ("dcp",)
    quoted, _, _ = parse_frontmatter('---\ndescription: "keep # hash"\n---\n')
    assert quoted.description == "keep # hash"


def test_fence_closes_only_on_matching_bare_commonmark_fence() -> None:
    raw = "# Top\n```python\n# hidden\n```trailing\n# still hidden\n```\n# Visible\n"
    assert [(heading.title, heading.start_line) for heading in extract_headings(raw)] == [("Top", 1), ("Visible", 7)]


def test_query_tokenizer_preserves_quoted_booleans_and_supports_spaced_case_insensitive_regex() -> None:
    docs = [
        _doc("alpha", "# Title\nMixed Case phrase i/foo", tags=("dcp",)),
        _doc("beta", "# Other\nplain", tags=("dcp-extra",)),
    ]
    assert [m.doc.name for m in evaluate_memory_query(docs, "tag:dcp")[0]] == ["alpha"]
    assert [m.doc.name for m in evaluate_memory_query(docs, "/case phrase/i")[0]] == ["alpha"]
    assert [m.doc.name for m in evaluate_memory_query(docs, "tag:/DCP-EX/i")[0]] == ["beta"]
    assert [m.doc.name for m in evaluate_memory_query(docs, '"AND"')[0]] == []
    assert [m.doc.name for m in evaluate_memory_query(docs, "h:/title/i")[0]] == ["alpha"]
    assert [m.doc.name for m in evaluate_memory_query(docs, "h:/title/")[0]] == ["alpha"]
    assert [m.doc.name for m in evaluate_memory_query(docs, "/CASE PHRASE/")[0]] == ["alpha"]
    assert [m.doc.name for m in evaluate_memory_query(docs, r"/i\/foo/")[0]] == ["alpha"]
    assert [m.doc.name for m in evaluate_memory_query(docs, "-tag:dcp")[0]] == ["beta"]
    assert evaluate_memory_query(docs, '"tag:dcp"')[0] == []


@pytest.mark.parametrize("query", ["AND alpha", "alpha OR", "OR", "alpha AND"])
def test_query_rejects_leading_or_trailing_boolean_operators(query: str) -> None:
    with pytest.raises(ValueError):
        evaluate_memory_query([_doc("alpha", "body")], query)


def test_query_skips_duplicate_heading_line_in_snippets_and_trims_to_100_chars() -> None:
    long_line = "superpowers " + ("word " * 30)
    doc = _doc("workflow/sp", f"# Superpowers Refresh\n{long_line}\nsecond superpowers line")
    matches, _ = evaluate_memory_query([doc], "superpowers")
    assert len(matches) == 1
    match = matches[0]
    assert [h.start_line for h in match.matched_headings] == [1]
    assert [ln for ln, _ in match.snippets] == [2, 3]
    assert len(match.snippets[0][1]) <= 100
    assert match.snippets[0][1].endswith("…")


def test_query_ranks_whole_word_match_above_substring_match() -> None:
    exact_doc = _doc("notes/exact", "# Notes\nThis enforces the cap strictly.")
    substr_doc = _doc("notes/substr", "# Notes\nThis describes capability tuning.")
    matches, _ = evaluate_memory_query([substr_doc, exact_doc], "cap")
    by_name = {m.doc.name: m.score for m in matches}
    assert set(by_name) == {"notes/exact", "notes/substr"}
    assert by_name["notes/exact"] > by_name["notes/substr"]


def test_query_sorts_headings_by_strength_and_dedups_all_matching_headings() -> None:
    doc = _doc(
        "notes/caps",
        "# Capability Overview\n\n## Capacity Limits\nintro\n\n## Hard Cap\nbody enforces cap\n",
    )
    matches, _ = evaluate_memory_query([doc], "cap")
    assert len(matches) == 1
    match = matches[0]
    assert match.matched_headings[0].title == "Hard Cap"
    assert len(match.matched_headings) == 2
    assert [ln for ln, _ in match.snippets] == [7]
