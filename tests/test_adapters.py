"""Tests for tool adapters."""

import pytest

from awb.adapters.base import ToolAdapter, ToolResult
from awb.adapters.registry import get_adapter, list_adapters


class TestToolResult:
    def test_default_values(self):
        r = ToolResult(success=True)
        assert r.success is True
        assert r.raw_output == ""
        assert r.stream_events == []
        assert r.exit_code == 0

    def test_custom_values(self):
        r = ToolResult(success=False, exit_code=1, raw_output="error")
        assert r.success is False
        assert r.exit_code == 1


class TestRegistry:
    def test_list_adapters_returns_all(self):
        adapters = list_adapters()
        assert len(adapters) >= 2
        names = [a[0] for a in adapters]
        assert "claude-code-vanilla" in names
        assert "claude-code-custom" in names

    def test_get_known_adapter(self):
        adapter = get_adapter("claude-code-vanilla")
        assert isinstance(adapter, ToolAdapter)
        assert adapter.name == "claude-code-vanilla"

    def test_get_unknown_adapter_raises(self):
        with pytest.raises(ValueError, match="Unknown adapter"):
            get_adapter("nonexistent-tool")


class TestClaudeCodeVanilla:
    def test_adapter_properties(self):
        adapter = get_adapter("claude-code-vanilla")
        assert adapter.name == "claude-code-vanilla"
        assert "Vanilla" in adapter.display_name

    def test_config_hash_is_stable(self):
        adapter = get_adapter("claude-code-vanilla")
        h1 = adapter.get_config_hash()
        h2 = adapter.get_config_hash()
        assert h1 == h2


class TestClaudeCodeCustom:
    def test_adapter_properties(self):
        adapter = get_adapter("claude-code-custom")
        assert adapter.name == "claude-code-custom"
        assert "Custom" in adapter.display_name


def test_gemini_adapter_registered():
    from awb.adapters.registry import _FALLBACK

    assert "gemini-cli" in _FALLBACK


def test_codex_adapter_registered():
    from awb.adapters.registry import _FALLBACK

    assert "codex-cli" in _FALLBACK


def test_opencode_adapter_registered():
    from awb.adapters.registry import _FALLBACK

    assert "opencode" in _FALLBACK


def test_windsurf_adapter_registered():
    from awb.adapters.registry import _FALLBACK

    assert "windsurf" in _FALLBACK


def test_copilot_adapter_registered():
    from awb.adapters.registry import _FALLBACK

    assert "copilot" in _FALLBACK


def test_gemini_config_hash_deterministic():
    from awb.adapters.gemini_cli import GeminiCliAdapter

    adapter = GeminiCliAdapter()
    assert adapter.get_config_hash() == adapter.get_config_hash()


def test_codex_config_hash_deterministic():
    from awb.adapters.codex_cli import CodexCliAdapter

    adapter = CodexCliAdapter()
    assert adapter.get_config_hash() == adapter.get_config_hash()


def test_opencode_config_hash_deterministic():
    from awb.adapters.opencode import OpenCodeAdapter

    adapter = OpenCodeAdapter()
    assert adapter.get_config_hash() == adapter.get_config_hash()


def test_opencode_command_uses_noninteractive_json_mode():
    from awb.adapters.opencode import OpenCodeAdapter

    adapter = OpenCodeAdapter()
    cmd = adapter._get_cmd("fix the bug", max_turns=5)
    assert cmd == [
        "opencode",
        "run",
        "--format",
        "json",
        "--dangerously-skip-permissions",
        "fix the bug",
    ]


def test_opencode_normalizes_step_finish_and_result_events():
    from awb.adapters.opencode import OpenCodeAdapter

    adapter = OpenCodeAdapter()
    events = adapter._normalize_event(
        {
            "type": "message.part.updated",
            "properties": {
                "part": {
                    "type": "step-finish",
                    "cost": 0.012,
                    "tokens": {
                        "input": 10,
                        "output": 5,
                        "cache": {"read": 3, "write": 2},
                    },
                }
            },
        },
        set(),
    )
    assert events == [
        {
            "type": "assistant",
            "message": {
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_read_input_tokens": 3,
                    "cache_creation_input_tokens": 2,
                },
                "content": [],
            },
            "cost_usd": 0.012,
        }
    ]

    result = adapter._normalize_event(
        {
            "type": "message.updated",
            "properties": {
                "info": {
                    "role": "assistant",
                    "providerID": "anthropic",
                    "modelID": "claude-sonnet-4",
                    "cost": 0.02,
                    "tokens": {
                        "input": 20,
                        "output": 8,
                        "cache": {"read": 4, "write": 1},
                    },
                }
            },
        },
        set(),
    )
    assert result == [
        {
            "type": "result",
            "usage": {
                "input_tokens": 20,
                "output_tokens": 8,
                "cache_read_input_tokens": 4,
                "cache_creation_input_tokens": 1,
            },
            "total_cost_usd": 0.02,
            "model": "anthropic/claude-sonnet-4",
        }
    ]


def test_opencode_deduplicates_tool_events_by_call_id():
    from awb.adapters.opencode import OpenCodeAdapter

    adapter = OpenCodeAdapter()
    seen: set[str] = set()
    raw = {
        "type": "message.part.updated",
        "properties": {"part": {"type": "tool", "callID": "call_1", "tool": "bash"}},
    }
    assert adapter._normalize_event(raw, seen) == [{"type": "tool_use", "name": "bash"}]
    assert adapter._normalize_event(raw, seen) == []


def test_on_event_signature_is_callable_typed():
    """ToolAdapter.execute(on_event=...) must be a Callable, not bare object."""
    import inspect

    from awb.adapters.base import StreamEventCallback, ToolAdapter

    sig = inspect.signature(ToolAdapter.execute)
    on_event_param = sig.parameters["on_event"]
    annotation_str = str(on_event_param.annotation)
    assert "Callable" in annotation_str or "StreamEventCallback" in annotation_str, (
        f"on_event still typed as {annotation_str!r} — expected Callable or StreamEventCallback"
    )
    # Sanity: the alias itself exists and points at a Callable
    assert "Callable" in str(StreamEventCallback)
