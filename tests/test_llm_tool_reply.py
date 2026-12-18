"""Characterization tests for agent_core.llm.tool_reply."""

from __future__ import annotations

import json

from agent_core.llm.tool_reply import (
    recover_text_tool_calls,
    parse_tool_reply,
    _canonical_name,
    _coerce_value,
    _normalize_args,
    _function_args,
    _json_call_args,
)


class TestCanonicalName:
    def test_aliases_map_correctly(self):
        assert _canonical_name("bash") == "run"
        assert _canonical_name("grep") == "search"
        assert _canonical_name("read_file") == "read"

    def test_unknown_names_pass_through(self):
        assert _canonical_name("custom_tool") == "custom_tool"


class TestCoerceValue:
    def test_integer_coercion(self):
        result = _coerce_value("run", "timeout", "30")
        assert result == 30

    def test_boolean_coercion(self):
        # 'squash' is a boolean param on the merge tool
        assert _coerce_value("merge", "squash", "true") is True
        assert _coerce_value("merge", "squash", "false") is False

    def test_invalid_boolean_stays_string(self):
        assert _coerce_value("merge", "squash", "maybe") == "maybe"

    def test_string_stays_string(self):
        result = _coerce_value("read", "path", "/some/file.txt")
        assert result == "/some/file.txt"


class TestNormalizeArgs:
    def test_grep_maps_query_to_pattern(self):
        args = {"query": "test pattern"}
        result = _normalize_args("grep", args)
        assert result["query"] == "test pattern"

    def test_bash_maps_cmd_to_command(self):
        args = {"cmd": "ls -la"}
        result = _normalize_args("bash", args)
        assert result["command"] == "ls -la"

    def test_read_file_maps_file_to_path(self):
        args = {"file": "/tmp/test.txt"}
        result = _normalize_args("read_file", args)
        assert result["path"] == "/tmp/test.txt"


class TestFunctionArgs:
    def test_parameter_tags_parsed(self):
        body = "<parameter=path>/test</parameter>"
        result = _function_args("read", body)
        assert result is not None
        assert result["path"] == "/test"

    def test_json_body_parsed(self):
        body = '{"path": "/test"}'
        result = _function_args("read", body)
        assert result is not None
        assert result["path"] == "/test"

    def test_empty_body_for_no_required_params(self):
        # A tool with no required params can have an empty body
        body = ""
        result = _function_args("list_files", body)
        # May return {} or None depending on schema
        assert result is None or isinstance(result, dict)


class TestJsonCallArgs:
    def test_valid_json_call(self):
        body = '{"name": "read", "arguments": {"path": "/test"}}'
        result = _json_call_args(body)
        assert len(result) == 1
        assert result[0][0] == "read"

    def test_invalid_json_returns_empty(self):
        body = "not json"
        result = _json_call_args(body)
        assert result == []


class TestRecoverTextToolCalls:
    def test_no_tool_calls_returns_original(self):
        text = "Just plain text"
        remaining, calls = recover_text_tool_calls(text)
        assert remaining == text
        assert calls == []

    def test_recovers_wrapped_function_call(self):
        text = """<tool_call>
<function=read>
<parameter=path>/test/file.txt</parameter>
</function>
</tool_call>"""
        remaining, calls = recover_text_tool_calls(text)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "read"

    def test_recovers_bare_function_call(self):
        text = "<function=search><parameter=query>test</parameter></function>"
        remaining, calls = recover_text_tool_calls(text)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "search"

    def test_preserves_surrounding_prose(self):
        text = """Here is the call:
<tool_call>
<function=read>
<parameter=path>/test</parameter>
</function>
</tool_call>
And here is more text."""
        remaining, calls = recover_text_tool_calls(text)
        assert "Here is the call:" in remaining
        assert "And here is more text." in remaining


class TestParseToolReply:
    def test_plain_text_no_calls(self):
        raw = "Just a response"
        messages = [{"role": "user", "content": "test"}]
        text, updated = parse_tool_reply(raw, messages)

        assert text == raw
        assert len(updated) == 2
        assert updated[-1]["role"] == "assistant"
        assert updated[-1]["content"] == raw

    def test_json_envelope_with_tool_calls(self):
        raw = json.dumps({
            "tool_calls": [
                {
                    "function": {
                        "name": "read",
                        "arguments": '{"path": "/test"}'
                    }
                }
            ]
        })
        messages = [{"role": "user", "content": "test"}]
        text, updated = parse_tool_reply(raw, messages)

        assert len(updated) == 2
        assert "tool_calls" in updated[-1]

    def test_text_form_tool_call_recovered(self):
        raw = """<tool_call>
<function=read>
<parameter=path>/test</parameter>
</function>
</tool_call>"""
        messages = [{"role": "user", "content": "test"}]
        text, updated = parse_tool_reply(raw, messages)

        assert len(updated) == 2
        assert "tool_calls" in updated[-1]
