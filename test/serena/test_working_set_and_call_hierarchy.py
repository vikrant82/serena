"""Behavioral tests for working-set buffer pinning, cross-file lsp_json diagnostics,
call hierarchy tools (find_incoming_calls, find_outgoing_calls), and get_hover_info.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter, sleep

import pytest

from serena.agent import SerenaAgent
from serena.config.context_mode import SerenaAgentContext
from serena.mcp import SerenaFastMCPTool
from serena.symbol import LanguageServerSymbolRetriever
from serena.tools import (
    FindIncomingCallsTool,
    FindOutgoingCallsTool,
    GetDiagnosticsForFileTool,
    GetHoverInfoTool,
    ReplaceSymbolBodyTool,
)
from test.conftest import create_default_serena_config

pytestmark = pytest.mark.python


def _write_python_project(root: Path, name: str = "variant-b1-test") -> Path:
    """Create a real Python project configured for Pyright LSP analysis."""
    root.mkdir(parents=True, exist_ok=True)
    serena_dir = root / ".serena"
    serena_dir.mkdir(exist_ok=True)
    (serena_dir / "project.yml").write_text(
        f"project_name: {name}\nlanguage_servers: [python]\nencoding: utf-8\n",
        encoding="utf-8",
    )
    (root / "callee.py").write_text(
        "def compute_total(price: int, tax: int) -> int:\n"
        '    """Compute sum of price and tax."""\n'
        "    subtotal = price + tax\n"
        "    # Line index 3 in callee.py\n"
        "    callee_line_4_sentinel = 0\n"
        "    return subtotal + callee_line_4_sentinel\n",
        encoding="utf-8",
    )
    (root / "import_only.py").write_text(
        "from callee import compute_total\n",
        encoding="utf-8",
    )
    (root / "caller.py").write_text(
        "from callee import compute_total\n"
        "\n"
        "class Checkout:\n"
        "    def finalize(self) -> int:\n"
        "        return compute_total(100, 15)\n"
        "\n"
        "def standalone_order() -> int:\n"
        "    return compute_total(50, 5)\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Project Notes\n\nPlain markdown file.\n", encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def readonly_ide_agent(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SerenaAgent]:
    """Start a real SerenaAgent in ``ide`` context against a temporary Python project."""
    root = _write_python_project(tmp_path_factory.mktemp("readonly_proj").resolve())
    config = create_default_serena_config()
    context = SerenaAgentContext.load("ide")
    agent = SerenaAgent(project=str(root), serena_config=config, context=context)
    try:
        agent.execute_task(lambda: None)
        yield agent
    finally:
        agent.on_shutdown()


@pytest.fixture
def mutable_ide_project(tmp_path: Path) -> Iterator[tuple[Path, SerenaAgent]]:
    """Start an isolated SerenaAgent in ``ide`` context for stateful buffer/file-mutation tests."""
    root = _write_python_project((tmp_path / "proj").resolve(), name="mutable-b1-test")
    config = create_default_serena_config()
    context = SerenaAgentContext.load("ide")
    agent = SerenaAgent(project=str(root), serena_config=config, context=context)
    try:
        agent.execute_task(lambda: None)
        yield root, agent
    finally:
        agent.on_shutdown()


def test_ide_context_enables_symbolic_pull_and_diagnostics_tools_by_default(
    readonly_ide_agent: SerenaAgent,
) -> None:
    """All three new symbolic pull tools and get_diagnostics_for_file are active in ide context without optional flags."""
    active_names = set(readonly_ide_agent.get_active_tool_names())
    expected_tools = {
        "get_diagnostics_for_file",
        "find_incoming_calls",
        "find_outgoing_calls",
        "get_hover_info",
    }
    assert expected_tools <= active_names


def test_find_incoming_calls_by_name_path_and_coordinates_excludes_imports(
    readonly_ide_agent: SerenaAgent,
) -> None:
    """find_incoming_calls returns enclosing caller symbols with 0-based/1-based lines, snippets, and excludes pure imports."""
    tool = readonly_ide_agent.get_tool(FindIncomingCallsTool)

    by_name = json.loads(readonly_ide_agent.execute_task(lambda: tool.apply(relative_path="callee.py", name_path="compute_total")))
    by_pos = json.loads(readonly_ide_agent.execute_task(lambda: tool.apply(relative_path="callee.py", line=0, column=4)))

    assert by_name == by_pos
    by_symbol = {entry["from_symbol"]: entry for entry in by_name}
    assert set(by_symbol.keys()) == {"Checkout/finalize", "standalone_order"}
    assert all(entry["relative_path"] != "import_only.py" for entry in by_name)

    finalize_caller = by_symbol["Checkout/finalize"]
    assert finalize_caller == {
        "from_symbol": "Checkout/finalize",
        "kind": "Method",
        "relative_path": "caller.py",
        "symbol_line": 3,
        "symbol_line_1based": 4,
        "call_sites": [
            {
                "line": 4,
                "line_1based": 5,
                "column": 15,
                "snippet": "return compute_total(100, 15)",
            }
        ],
    }

    standalone_caller = by_symbol["standalone_order"]
    assert standalone_caller == {
        "from_symbol": "standalone_order",
        "kind": "Function",
        "relative_path": "caller.py",
        "symbol_line": 6,
        "symbol_line_1based": 7,
        "call_sites": [
            {
                "line": 7,
                "line_1based": 8,
                "column": 11,
                "snippet": "return compute_total(50, 5)",
            }
        ],
    }


def test_find_outgoing_calls_by_name_path_and_coordinates(
    readonly_ide_agent: SerenaAgent,
) -> None:
    """find_outgoing_calls resolves callees and caller-file call-site snippets identically by name_path and (line, column)."""
    tool = readonly_ide_agent.get_tool(FindOutgoingCallsTool)

    by_name = json.loads(readonly_ide_agent.execute_task(lambda: tool.apply(relative_path="caller.py", name_path="Checkout/finalize")))
    by_pos = json.loads(readonly_ide_agent.execute_task(lambda: tool.apply(relative_path="caller.py", line=3, column=8)))

    expected = [
        {
            "to_symbol": "compute_total",
            "kind": "Function",
            "relative_path": "callee.py",
            "symbol_line": 0,
            "symbol_line_1based": 1,
            "call_sites": [
                {
                    "line": 4,
                    "line_1based": 5,
                    "column": 15,
                    "snippet": "return compute_total(100, 15)",
                }
            ],
        }
    ]
    assert by_name == expected
    assert by_pos == expected


def test_call_hierarchy_mcp_tool_descriptions_advertise_1based_lines_and_snippets(
    readonly_ide_agent: SerenaAgent,
) -> None:
    """MCP tool descriptions for find_incoming_calls and find_outgoing_calls advertise 1-based lines and inline snippets."""
    incoming_mcp = SerenaFastMCPTool(
        readonly_ide_agent.get_tool(FindIncomingCallsTool),
        openai_tool_compatible=False,
        structured_output=None,
    )
    outgoing_mcp = SerenaFastMCPTool(
        readonly_ide_agent.get_tool(FindOutgoingCallsTool),
        openai_tool_compatible=False,
        structured_output=None,
    )

    for desc in (incoming_mcp.description or "", outgoing_mcp.description or ""):
        assert "symbol_line" in desc
        assert "symbol_line_1based" in desc
        assert "line_1based" in desc
        assert "snippet" in desc


def test_call_hierarchy_excludes_ignored_local_and_worktrees_paths(
    tmp_path: Path,
) -> None:
    """Global and per-project ignored_paths (.local/, .worktrees/) exclude callers and callees in scratch worktrees."""
    root = _write_python_project((tmp_path / "ignored_wt_proj").resolve(), name="ignored-wt-test")
    (root / ".serena" / "project.yml").write_text(
        'project_name: ignored-wt-test\nlanguage_servers: [python]\nencoding: utf-8\nignored_paths:\n- ".worktrees/"\n',
        encoding="utf-8",
    )

    # Real non-ignored helper at non-zero symbol_line (line 2 -> 1-based 3)
    (root / "real_helper.py").write_text(
        "# Helper module header\n\ndef apply_fee(amount: int) -> int:\n    return amount + 3\n",
        encoding="utf-8",
    )

    # Scratch worktree copies under .local/ and .worktrees/ that Pyright scans unless Serena filters them
    local_wt = root / ".local" / "worktrees" / "scratch"
    local_wt.mkdir(parents=True)
    (local_wt / "__init__.py").write_text("", encoding="utf-8")
    (local_wt / "scratch_mod.py").write_text(
        "from callee import compute_total\n\ndef local_helper(val: int) -> int:\n    return compute_total(val, 1)\n",
        encoding="utf-8",
    )

    dot_wt = root / ".worktrees" / "feat"
    dot_wt.mkdir(parents=True)
    (dot_wt / "__init__.py").write_text("", encoding="utf-8")
    (dot_wt / "wt_mod.py").write_text(
        "from callee import compute_total\n\ndef worktree_helper(val: int) -> int:\n    return compute_total(val, 2)\n",
        encoding="utf-8",
    )

    (root / "pyrightconfig.json").write_text(
        json.dumps({"extraPaths": [".local/worktrees/scratch", ".worktrees/feat"]}),
        encoding="utf-8",
    )

    (root / "orchestrator.py").write_text(
        "from callee import compute_total\n"
        "from real_helper import apply_fee\n"
        "from scratch_mod import local_helper\n"
        "from wt_mod import worktree_helper\n"
        "\n"
        "def run_pipeline() -> int:\n"
        "    base = compute_total(10, 2)\n"
        "    ignored_a = local_helper(base)\n"
        "    ignored_b = worktree_helper(ignored_a)\n"
        "    return apply_fee(ignored_b)\n",
        encoding="utf-8",
    )

    config = create_default_serena_config()
    config.ignored_paths = [".local/"]
    context = SerenaAgentContext.load("ide")
    agent = SerenaAgent(project=str(root), serena_config=config, context=context)
    try:
        agent.execute_task(lambda: None)
        project = agent.get_active_project_or_raise()
        assert project.is_ignored_path(".local/worktrees/scratch/scratch_mod.py") is True
        assert project.is_ignored_path(".worktrees/feat/wt_mod.py") is True
        assert project.is_ignored_path("real_helper.py") is False

        incoming_tool = agent.get_tool(FindIncomingCallsTool)
        outgoing_tool = agent.get_tool(FindOutgoingCallsTool)

        incoming = json.loads(agent.execute_task(lambda: incoming_tool.apply(relative_path="callee.py", name_path="compute_total")))
        caller_paths = {entry["relative_path"] for entry in incoming}
        assert caller_paths == {"caller.py", "orchestrator.py"}
        assert all(not p.startswith((".local/", ".worktrees/")) for p in caller_paths if p is not None)

        outgoing = json.loads(agent.execute_task(lambda: outgoing_tool.apply(relative_path="orchestrator.py", name_path="run_pipeline")))
        outgoing_by_sym = {entry["to_symbol"]: entry for entry in outgoing}
        assert set(outgoing_by_sym.keys()) == {"compute_total", "apply_fee"}
        assert outgoing_by_sym["apply_fee"] == {
            "to_symbol": "apply_fee",
            "kind": "Function",
            "relative_path": "real_helper.py",
            "symbol_line": 2,
            "symbol_line_1based": 3,
            "call_sites": [
                {
                    "line": 9,
                    "line_1based": 10,
                    "column": 11,
                    "snippet": "return apply_fee(ignored_b)",
                }
            ],
        }
    finally:
        agent.on_shutdown()


def test_call_hierarchy_snippet_truncates_at_200_chars_and_falls_back_when_file_missing(
    mutable_ide_project: tuple[Path, SerenaAgent],
) -> None:
    """Call-site snippets strip whitespace, cap at 200 characters, and return '' gracefully if the source file is unreadable."""
    root, agent = mutable_ide_project
    padding = "x" * 220
    call_line = f"    return compute_total(10, 20)  # {padding}"
    (root / "long_caller.py").write_text(
        f"from callee import compute_total\n\ndef invoke_with_long_comment() -> int:\n{call_line}\n",
        encoding="utf-8",
    )

    incoming_tool = agent.get_tool(FindIncomingCallsTool)
    incoming = json.loads(agent.execute_task(lambda: incoming_tool.apply(relative_path="callee.py", name_path="compute_total")))
    by_sym = {entry["from_symbol"]: entry for entry in incoming}
    long_entry = by_sym["invoke_with_long_comment"]
    expected_truncated = call_line.strip()[:200]
    assert len(expected_truncated) == 200
    assert long_entry == {
        "from_symbol": "invoke_with_long_comment",
        "kind": "Function",
        "relative_path": "long_caller.py",
        "symbol_line": 2,
        "symbol_line_1based": 3,
        "call_sites": [
            {
                "line": 3,
                "line_1based": 4,
                "column": 11,
                "snippet": expected_truncated,
            }
        ],
    }

    # Pin long_caller.py in the LS buffer so Pyright still reports the incoming call after the disk file is removed,
    # then query LanguageServerSymbolRetriever directly before filesystem sync to verify graceful "" snippet fallback.
    diag_tool = agent.get_tool(GetDiagnosticsForFileTool)
    agent.execute_task(lambda: diag_tool.apply(relative_path="long_caller.py", warm_only=True))
    (root / "long_caller.py").unlink()

    def query_without_fs_sync() -> list[dict]:
        retriever = LanguageServerSymbolRetriever(agent.get_active_project_or_raise())
        return retriever.find_incoming_calls("callee.py", name_path="compute_total")

    unreadable_entries = agent.execute_task(query_without_fs_sync)
    unreadable_by_sym = {entry["from_symbol"]: entry for entry in unreadable_entries}
    assert unreadable_by_sym["invoke_with_long_comment"]["call_sites"] == [
        {
            "line": 3,
            "line_1based": 4,
            "column": 11,
            "snippet": "",
        }
    ]


def test_get_hover_info_by_name_path_and_coordinates(
    readonly_ide_agent: SerenaAgent,
) -> None:
    """get_hover_info returns signature and docstring markdown by both name_path and 0-based (line, column)."""
    tool = readonly_ide_agent.get_tool(GetHoverInfoTool)

    hover_by_name = readonly_ide_agent.execute_task(lambda: tool.apply(relative_path="callee.py", name_path="compute_total"))
    hover_by_pos = readonly_ide_agent.execute_task(lambda: tool.apply(relative_path="callee.py", line=0, column=4))

    assert hover_by_name == hover_by_pos
    assert "def compute_total(" in hover_by_name
    assert "price: int" in hover_by_name
    assert "tax: int" in hover_by_name
    assert ") -> int" in hover_by_name
    assert "Compute sum of price and tax." in hover_by_name

    blank_hover = readonly_ide_agent.execute_task(lambda: tool.apply(relative_path="caller.py", line=1, column=0))
    assert blank_hover == ""


def test_symbolic_pull_tools_require_name_path_or_line_and_column(
    readonly_ide_agent: SerenaAgent,
) -> None:
    """Calling find_incoming_calls, find_outgoing_calls, or get_hover_info without position selectors raises ValueError."""
    for tool_cls in (FindIncomingCallsTool, FindOutgoingCallsTool, GetHoverInfoTool):
        tool = readonly_ide_agent.get_tool(tool_cls)
        with pytest.raises(ValueError, match="Must provide either 'name_path' or both 0-based 'line' and 'column'"):
            readonly_ide_agent.execute_task(lambda t=tool: t.apply(relative_path="callee.py"))
        with pytest.raises(ValueError, match="Must provide either 'name_path' or both 0-based 'line' and 'column'"):
            readonly_ide_agent.execute_task(lambda t=tool: t.apply(relative_path="callee.py", line=0))


def test_get_diagnostics_for_unsupported_extension_returns_empty_without_error(
    readonly_ide_agent: SerenaAgent,
) -> None:
    """Unsupported file extensions (.md) return empty payloads cleanly in both grouped and lsp_json formats."""
    diag_tool = readonly_ide_agent.get_tool(GetDiagnosticsForFileTool)

    grouped_raw = readonly_ide_agent.execute_task(lambda: diag_tool.apply(relative_path="README.md", output_format="grouped"))
    assert grouped_raw == "{}"

    lsp_json_raw = readonly_ide_agent.execute_task(lambda: diag_tool.apply(relative_path="README.md", output_format="lsp_json"))
    assert json.loads(lsp_json_raw) == {
        "file": "README.md",
        "diagnostics": [],
        "others": [],
    }


def test_pin_open_file_preserves_buffer_and_evicts_lru_at_capacity(
    mutable_ide_project: tuple[Path, SerenaAgent],
) -> None:
    """pin_open_file keeps ref_count >= 1 across open_file exits, updates MRU order, and evicts LRU entries."""
    root, agent = mutable_ide_project
    (root / "extra.py").write_text("VALUE = 1\n", encoding="utf-8")

    def exercise_pinning() -> tuple[list[str], bool, int, list[str], bool]:
        ls = agent.get_language_server_manager_or_raise().get_suitable_language_server("callee.py")
        assert ls is not None

        ls.pin_open_file("callee.py", max_pinned=2)
        with ls.open_file("callee.py"):
            pass
        _, callee_uri = ls._resolve_buffer_path_and_uri("callee.py")
        still_open_after_with = callee_uri in ls.open_file_buffers and ls.open_file_buffers[callee_uri]._is_open_in_ls
        ref_after_with = ls.open_file_buffers[callee_uri].ref_count

        ls.pin_open_file("caller.py", max_pinned=2)
        # Re-touch callee.py so callee.py becomes MRU and caller.py becomes LRU
        ls.pin_open_file("callee.py", max_pinned=2)
        order_before_evict = ls.get_pinned_files()

        # Pinning a 3rd file at max_pinned=2 must evict LRU ("caller.py")
        ls.pin_open_file("extra.py", max_pinned=2)
        order_after_evict = ls.get_pinned_files()
        _, caller_uri = ls._resolve_buffer_path_and_uri("caller.py")
        caller_evicted = caller_uri not in ls.open_file_buffers

        ls.unpin_open_file("callee.py")
        assert callee_uri not in ls.open_file_buffers
        return order_before_evict, still_open_after_with, ref_after_with, order_after_evict, caller_evicted

    before_evict, still_open, ref_count, after_evict, caller_evicted = agent.execute_task(exercise_pinning)
    assert still_open is True
    assert ref_count == 1
    assert before_evict == ["callee.py", "caller.py"]
    assert after_evict == ["extra.py", "callee.py"]
    assert caller_evicted is True


def test_lsp_json_diagnostics_tracks_external_edits_warm_pinning_cross_file_others_and_deleted(
    mutable_ide_project: tuple[Path, SerenaAgent],
) -> None:
    """lsp_json mode catches external disk edits, preserves cross-file errors on warmed callers, and clears deleted files."""
    root, agent = mutable_ide_project
    diag_tool = agent.get_tool(GetDiagnosticsForFileTool)

    # 1. Warm-pin caller.py without waiting on diagnostics
    warm_res = agent.execute_task(lambda: diag_tool.apply(relative_path="caller.py", warm_only=True))
    assert warm_res == "{}"

    pinned_after_warm = agent.execute_task(
        lambda: agent.get_language_server_manager_or_raise().get_suitable_language_server("caller.py").get_pinned_files()  # type: ignore[union-attr]
    )
    assert "caller.py" in pinned_after_warm

    # 2. Clean callee.py in lsp_json mode
    clean_res = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    assert clean_res == {"file": "callee.py", "diagnostics": [], "others": []}

    # 3. External disk edit introducing a type error in callee.py itself
    (root / "callee.py").write_text(
        'def compute_total(price: int, tax: int) -> int:\n    return "invalid-int"\n',
        encoding="utf-8",
    )
    broken_self = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    assert broken_self["file"] == "callee.py"
    assert len(broken_self["diagnostics"]) >= 1
    first_diag = broken_self["diagnostics"][0]
    assert first_diag["severity"] == 1
    assert first_diag["range"]["start"]["line"] == 1
    assert "invalid-int" in first_diag["message"] and "int" in first_diag["message"]

    # Line-range filter on target file excludes line-1 diagnostic when end_line=0
    filtered_out = json.loads(
        agent.execute_task(
            lambda: diag_tool.apply(
                relative_path="callee.py",
                start_line=0,
                end_line=0,
                output_format="lsp_json",
            )
        )
    )
    assert filtered_out["diagnostics"] == []

    # 4. External disk edit making callee.py valid while breaking pinned caller.py's 2-arg call sites
    (root / "callee.py").write_text(
        "def compute_total(price: int) -> int:\n    return price\n",
        encoding="utf-8",
    )
    cross_file = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    assert cross_file["file"] == "callee.py"
    assert cross_file["diagnostics"] == []
    others_by_file = {entry["file"]: entry["diagnostics"] for entry in cross_file["others"]}
    assert "caller.py" in others_by_file
    caller_errors = others_by_file["caller.py"]
    assert len(caller_errors) == 2
    assert all(d["severity"] == 1 for d in caller_errors)
    error_lines = sorted(d["range"]["start"]["line"] for d in caller_errors)
    assert error_lines == [4, 7]

    # 5. Delete caller.py on disk and notify deleted=True: unpins/closes buffer and clears cross-file errors
    (root / "caller.py").unlink()
    deleted_res = agent.execute_task(lambda: diag_tool.apply(relative_path="caller.py", deleted=True))
    assert deleted_res == "{}"

    after_delete = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    assert after_delete == {"file": "callee.py", "diagnostics": [], "others": []}

    # 6. keep_open=False does not pin unpinned files, and others caps at <= 5 broken pinned files
    (root / "transient.py").write_text("TRANSIENT = 42\n", encoding="utf-8")
    agent.execute_task(lambda: diag_tool.apply(relative_path="transient.py", keep_open=False, output_format="lsp_json"))
    pinned_after_transient = agent.execute_task(
        lambda: agent.get_language_server_manager_or_raise().get_suitable_language_server("transient.py").get_pinned_files()  # type: ignore[union-attr]
    )
    assert "transient.py" not in pinned_after_transient

    for idx in range(6):
        broken_peer = f"broken_peer_{idx}.py"
        (root / broken_peer).write_text(
            f"from callee import compute_total\nBAD_{idx}: int = compute_total(1, 2)\n",
            encoding="utf-8",
        )
        agent.execute_task(lambda rel=broken_peer: diag_tool.apply(relative_path=rel, warm_only=True))

    capped_others = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    assert len(capped_others["others"]) == 5
    assert all(d["severity"] == 1 for other_entry in capped_others["others"] for d in other_entry["diagnostics"])


def test_replace_symbol_body_on_pinned_files_reports_errors_without_duplicate_did_change_or_stall(
    mutable_ide_project: tuple[Path, SerenaAgent],
) -> None:
    """replace_symbol_body followed by get_diagnostics_for_file(lsp_json) preserves target and cross-file errors fast."""
    _, agent = mutable_ide_project
    diag_tool = agent.get_tool(GetDiagnosticsForFileTool)
    replace_tool = agent.get_tool(ReplaceSymbolBodyTool)

    # Pin both caller.py and callee.py before symbolic edits
    agent.execute_task(lambda: diag_tool.apply(relative_path="caller.py", warm_only=True))
    initial_callee = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    assert initial_callee == {"file": "callee.py", "diagnostics": [], "others": []}

    # 1. Immediate get_diagnostics_for_file right after replace_symbol_body breaking signature + return type
    agent.execute_task(
        lambda: replace_tool.apply(
            name_path="compute_total",
            relative_path="callee.py",
            body='def compute_total(price: int) -> int:\n    return "broken-body"\n',
        )
    )
    t0 = perf_counter()
    immediate_res = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    immediate_elapsed = perf_counter() - t0

    assert immediate_elapsed < 2.0
    assert immediate_res["file"] == "callee.py"
    assert len(immediate_res["diagnostics"]) == 1
    assert immediate_res["diagnostics"][0]["severity"] == 1
    assert immediate_res["diagnostics"][0]["range"]["start"]["line"] == 1
    assert "broken-body" in immediate_res["diagnostics"][0]["message"]

    others_by_file = {entry["file"]: entry["diagnostics"] for entry in immediate_res["others"]}
    assert "caller.py" in others_by_file
    assert sorted(d["range"]["start"]["line"] for d in others_by_file["caller.py"]) == [4, 7]

    # 2. Second symbolic edit where Pyright already published before get_diagnostics_for_file runs:
    # verify _open_in_ls does not send a redundant didChange (buffer version stays unchanged) or drop cached errors.
    def get_callee_gen() -> int:
        ls = agent.get_language_server_manager_or_raise().get_suitable_language_server("callee.py")
        assert ls is not None
        return ls.get_published_diagnostics_generation("callee.py")

    def get_callee_buffer_version() -> int:
        ls = agent.get_language_server_manager_or_raise().get_suitable_language_server("callee.py")
        assert ls is not None
        return next(fb.version for uri, fb in ls.open_file_buffers.items() if uri.endswith("/callee.py"))

    gen_before_second = agent.execute_task(get_callee_gen)
    agent.execute_task(
        lambda: replace_tool.apply(
            name_path="compute_total",
            relative_path="callee.py",
            body='def compute_total(price: int) -> int:\n    return "second-broken"\n',
        )
    )

    deadline = perf_counter() + 3.0
    current_gen = gen_before_second
    while perf_counter() < deadline:
        current_gen = agent.execute_task(get_callee_gen)
        if current_gen > gen_before_second:
            break
        sleep(0.02)
    assert current_gen > gen_before_second

    version_before_diag = agent.execute_task(get_callee_buffer_version)

    t1 = perf_counter()
    post_publish_res = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    post_publish_elapsed = perf_counter() - t1

    version_after_diag = agent.execute_task(get_callee_buffer_version)

    assert version_after_diag == version_before_diag
    assert post_publish_elapsed < 1.5
    assert len(post_publish_res["diagnostics"]) == 1
    assert "second-broken" in post_publish_res["diagnostics"][0]["message"]


def test_pinned_external_edit_publishing_during_fs_sync_returns_error_without_stalling(
    mutable_ide_project: tuple[Path, SerenaAgent],
) -> None:
    """When a push LS publishes diagnostics for a pinned file during ls_sync_file_system_changes, errors are not lost."""
    root, agent = mutable_ide_project
    diag_tool = agent.get_tool(GetDiagnosticsForFileTool)

    clean = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    assert clean == {"file": "callee.py", "diagnostics": [], "others": []}

    # Externally break pinned callee.py and add new_helper.py so ls_sync_file_system_changes
    # resyncs callee.py first and then opens/closes new_helper.py before request_working_set_file_diagnostics starts.
    (root / "callee.py").write_text(
        'def compute_total(price: int, tax: int) -> int:\n    return "sync-race-error"\n',
        encoding="utf-8",
    )
    for idx in range(3):
        (root / f"new_helper_{idx}.py").write_text(f"HELPER_{idx} = {idx}\n", encoding="utf-8")

    t0 = perf_counter()
    res = json.loads(agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json")))
    elapsed = perf_counter() - t0

    assert elapsed < 2.0
    assert len(res["diagnostics"]) == 1
    assert res["diagnostics"][0]["severity"] == 1
    assert "sync-race-error" in res["diagnostics"][0]["message"]


def test_lsp_json_diagnostics_truncates_to_valid_json_under_max_answer_chars(
    mutable_ide_project: tuple[Path, SerenaAgent],
) -> None:
    """lsp_json output stays valid parseable JSON without prose prefixes when max_answer_chars truncates output."""
    root, agent = mutable_ide_project
    diag_tool = agent.get_tool(GetDiagnosticsForFileTool)

    # Pin caller.py and break callee.py signature + add 4 undefined-name errors (~240 chars for 1 item)
    agent.execute_task(lambda: diag_tool.apply(relative_path="caller.py", warm_only=True))
    (root / "callee.py").write_text(
        "def compute_total(price: int) -> int:\n    _ = a\n    _ = b\n    _ = c\n    _ = d\n    return price\n",
        encoding="utf-8",
    )

    unbounded_raw = agent.execute_task(lambda: diag_tool.apply(relative_path="callee.py", output_format="lsp_json"))
    unbounded = json.loads(unbounded_raw)
    assert len(unbounded["diagnostics"]) == 4
    assert len(unbounded["others"]) == 1

    # 1. max_answer_chars=250: drops `others` and slices `diagnostics` to fit <= 250 chars as valid JSON
    truncated_250_raw = agent.execute_task(
        lambda: diag_tool.apply(
            relative_path="callee.py",
            output_format="lsp_json",
            max_answer_chars=250,
        )
    )
    assert len(truncated_250_raw) <= 250
    assert "The answer is too long" not in truncated_250_raw
    truncated_250 = json.loads(truncated_250_raw)
    assert truncated_250["file"] == "callee.py"
    assert truncated_250["others"] == []
    assert 1 <= len(truncated_250["diagnostics"]) < 4
    assert truncated_250["diagnostics"] == unbounded["diagnostics"][: len(truncated_250["diagnostics"])]

    # 2. Intermediate budget fitting all target diagnostics once `others` is dropped
    no_others_len = len(json.dumps({"file": "callee.py", "diagnostics": unbounded["diagnostics"], "others": []}))
    assert no_others_len < len(unbounded_raw)
    drop_others_raw = agent.execute_task(
        lambda: diag_tool.apply(
            relative_path="callee.py",
            output_format="lsp_json",
            max_answer_chars=no_others_len,
        )
    )
    assert len(drop_others_raw) <= no_others_len
    assert json.loads(drop_others_raw) == {
        "file": "callee.py",
        "diagnostics": unbounded["diagnostics"],
        "others": [],
    }

    # 3. Tiny budget where not even 1 diagnostic item fits falls back to empty diagnostics JSON
    tiny_raw = agent.execute_task(
        lambda: diag_tool.apply(
            relative_path="callee.py",
            output_format="lsp_json",
            max_answer_chars=80,
        )
    )
    assert json.loads(tiny_raw) == {
        "file": "callee.py",
        "diagnostics": [],
        "others": [],
    }
