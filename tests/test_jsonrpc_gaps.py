"""Edge-case tests for agent_core.mcp.jsonrpc — the branches the main suite misses.

Covers: make_error_response, is_response, bytes input to parse_message,
non-dict error in result_of, and the JsonRpcError string representation.
"""

from __future__ import annotations

import pytest

from agent_core.mcp import jsonrpc


class TestMakeErrorResponse:
    def test_envelope_shape(self) -> None:
        resp = jsonrpc.make_error_response(42, -32601, "Method not found")
        assert resp == {
            "jsonrpc": "2.0",
            "id": 42,
            "error": {"code": -32601, "message": "Method not found"},
        }

    def test_string_id_preserved(self) -> None:
        resp = jsonrpc.make_error_response("abc-123", -32600, "Invalid request")
        assert resp["id"] == "abc-123"

    def test_null_id_preserved(self) -> None:
        resp = jsonrpc.make_error_response(None, -32700, "Parse error")
        assert resp["id"] is None


class TestIsResponse:
    def test_true_for_reply_with_id_no_method(self) -> None:
        assert jsonrpc.is_response({"jsonrpc": "2.0", "id": 1, "result": {}})

    def test_false_for_request_with_method_and_id(self) -> None:
        assert not jsonrpc.is_response(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        )

    def test_false_for_notification_no_id(self) -> None:
        assert not jsonrpc.is_response({"jsonrpc": "2.0", "method": "notifications/x"})


class TestParseMessageBytes:
    def test_bytes_input_decoded_and_parsed(self) -> None:
        raw = b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
        msg = jsonrpc.parse_message(raw)
        assert msg["result"] == {"ok": True}

    def test_invalid_utf8_bytes_raises_parse_error(self) -> None:
        with pytest.raises(jsonrpc.JsonRpcError) as ei:
            jsonrpc.parse_message(b"\xff\xfe")
        assert ei.value.code == jsonrpc.PARSE_ERROR


class TestResultOfEdgeCases:
    def test_non_dict_error_coerced_to_string_message(self) -> None:
        msg = {"jsonrpc": "2.0", "id": 1, "error": "something went wrong"}
        with pytest.raises(jsonrpc.JsonRpcError) as ei:
            jsonrpc.result_of(msg)
        assert ei.value.code == jsonrpc.INTERNAL_ERROR
        assert "something went wrong" in ei.value.message

    def test_response_with_neither_result_nor_error_raises(self) -> None:
        msg = {"jsonrpc": "2.0", "id": 1}
        with pytest.raises(jsonrpc.JsonRpcError) as ei:
            jsonrpc.result_of(msg)
        assert ei.value.code == jsonrpc.INVALID_REQUEST

    def test_result_extracted_successfully(self) -> None:
        msg = {"jsonrpc": "2.0", "id": 1, "result": [1, 2, 3]}
        assert jsonrpc.result_of(msg) == [1, 2, 3]


class TestJsonRpcErrorRepr:
    def test_str_includes_code_and_message(self) -> None:
        err = jsonrpc.JsonRpcError(-32601, "not found", data={"hint": "check spelling"})
        assert "-32601" in str(err)
        assert "not found" in str(err)
        assert err.data == {"hint": "check spelling"}


class TestMakeRequestParams:
    def test_params_omitted_when_none(self) -> None:
        req = jsonrpc.make_request("tools/list")
        assert "params" not in req

    def test_explicit_req_id_overrides_auto(self) -> None:
        req = jsonrpc.make_request("ping", req_id=999)
        assert req["id"] == 999
