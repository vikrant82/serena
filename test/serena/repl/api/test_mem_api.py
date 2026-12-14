"""
Tests for the memory facade API.
"""

from pathlib import Path

import pytest

from serena.agent import SerenaAgent
from serena.config.serena_config import SerenaConfig
from serena.memories.memory_metadata import parse_frontmatter
from serena.repl.api.mem_api import MemoryApi
from serena.repl.facade import ApiScope, Facade
from serena.tools import EditMemoryTool, ListMemoriesTool, ReadMemoryTool, WriteMemoryTool


@pytest.fixture
def agent(tmp_path: Path):
    config = SerenaConfig(gui_log_window=False, web_dashboard=False, default_max_tool_answer_chars=10000)
    result = SerenaAgent(project=str(tmp_path), serena_config=config)
    try:
        yield result
    finally:
        result.on_shutdown()


@pytest.fixture
def api(agent: SerenaAgent) -> MemoryApi:
    return MemoryApi(agent)


def test_facade_exposes_memory_operations(api: MemoryApi) -> None:
    facade = Facade.from_api(api, ApiScope())
    assert facade.name == "mem"
    assert set(facade.enabled_method_names) == {
        "list_memories",
        "read_memory",
        "write_memory",
        "edit_memory",
        "rename_memory",
        "delete_memory",
        "onboarding",
    }
    assert {name for name in facade.enabled_method_names if facade.get_method(name).info.can_edit} == {
        "write_memory",
        "edit_memory",
        "rename_memory",
        "delete_memory",
        "onboarding",
    }


def test_memory_lifecycle(api: MemoryApi) -> None:
    api.write_memory("topic/first", "# First\nhello")
    api.write_memory("second", "see `mem:topic/first`")

    memory_list = api.list_memories()
    assert {"second", "topic/first"} <= set(memory_list.memories)
    assert api.list_memories("topic").memories == ["topic/first"]
    rendered = memory_list.represent()
    assert "topic/first |" in rendered and "~" in rendered

    assert parse_frontmatter(api.read_memory("topic/first"))[1] == "# First\nhello"
    api.edit_memory("topic/first", "hello", "world", mode="literal")
    assert parse_frontmatter(api.read_memory("topic/first"))[1] == "# First\nworld"
    api.rename_memory("topic/first", "topic/renamed")
    assert "mem:topic/renamed" in api.read_memory("second")
    api.delete_memory("second")
    assert "second" not in api.list_memories().memories
    assert api.list_memories("topic").memories == ["topic/renamed"]


def test_write_memory_rejects_overlong_content(api: MemoryApi) -> None:
    with pytest.raises(ValueError, match="too long"):
        api.write_memory("big", "x" * 100, max_chars=10)


def test_tools_delegate_v2_memory_contract(agent: SerenaAgent) -> None:
    writer = WriteMemoryTool(agent)
    reader = ReadMemoryTool(agent)
    editor = EditMemoryTool(agent)
    lister = ListMemoriesTool(agent)

    writer.apply("hub", "# Hub\n\n## Work\nold\n\n## Notes\nfirst", tags=["DCP"], description="A useful hub")
    listing = lister.apply(query="tag:dcp", include_headings=True)
    assert "hub ⚠orphan |" in listing and "## Work" in listing and "A useful hub" in listing
    assert reader.apply("hub", section="Work").startswith("[L8-L9")

    editor.apply(
        "hub",
        edits=[
            {"needle": "Work", "repl": "new", "mode": "section"},
            {"needle": "first", "repl": "second", "mode": "literal"},
            {"needle": "", "repl": "tail", "mode": "append"},
        ],
    )
    assert reader.apply("hub", section="Work").endswith("## Work\nnew\n")
    full = reader.apply("hub", section="full")
    assert "second" in full and full.endswith("tail\n")


def test_memory_tool_mcp_schemas_preserve_array_items(agent: SerenaAgent) -> None:
    from serena.mcp import SerenaMCPFactory

    write_schema = SerenaMCPFactory.make_mcp_tool(WriteMemoryTool(agent)).parameters
    assert write_schema["properties"]["tags"]["type"] == "array"
    assert write_schema["properties"]["tags"]["items"] == {"type": "string"}
    assert "max_chars" in write_schema["properties"]

    edit_schema = SerenaMCPFactory.make_mcp_tool(EditMemoryTool(agent)).parameters
    assert edit_schema["properties"]["tags"]["type"] == "array"
    assert edit_schema["properties"]["tags"]["items"] == {"type": "string"}
    assert edit_schema["properties"]["edits"]["type"] == "array"
    assert "items" in edit_schema["properties"]["edits"]
    spec = edit_schema["$defs"]["MemoryEditSpec"]
    assert {"needle", "repl", "mode", "allow_multiple_occurrences"} <= set(spec["properties"])
