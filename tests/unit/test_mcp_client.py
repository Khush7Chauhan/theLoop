import json
import sys
import textwrap
import time

import pytest
from pydantic import ValidationError

from the_loop.mcp import (
    McpCallResult,
    McpConfig,
    McpConfigError,
    McpProtocolError,
    McpServerConfig,
    McpTimeoutError,
    McpToolSpec,
    StdioMcpClient,
    format_mcp_call_result,
    load_mcp_config,
    mcp_tool_to_openai_schema,
    namespaced_tool_name,
    parse_namespaced_tool_name,
)


def _server_script(tmp_path, source):
    script = tmp_path / "fake_mcp_server.py"
    script.write_text(textwrap.dedent(source), encoding="utf-8")
    return script


def _config(script, *args, **kwargs):
    return McpServerConfig(
        name="fake",
        command=sys.executable,
        args=[str(script), *args],
        **kwargs,
    )


@pytest.mark.parametrize("name", ["bad name", "foo__bar", ""])
def test_mcp_server_name_rejects_invalid_values(name):
    with pytest.raises(ValidationError):
        McpServerConfig(name=name, command="python")


@pytest.mark.parametrize("timeout_s", [0, -1, 300.1])
def test_mcp_server_timeout_is_bounded(timeout_s):
    with pytest.raises(ValidationError):
        McpServerConfig(name="server", command="python", timeout_s=timeout_s)


def test_mcp_config_loads_and_rejects_duplicate_names(tmp_path):
    config_path = tmp_path / "mcp.json"
    config_path.write_text(
        json.dumps({"servers": [{"name": "local", "command": "python"}]}),
        encoding="utf-8",
    )

    config = load_mcp_config(config_path)
    assert config.servers[0].name == "local"
    assert config.servers[0].timeout_s == 30.0

    with pytest.raises(ValidationError, match="duplicate"):
        McpConfig(
            servers=[
                McpServerConfig(name="local", command="python"),
                McpServerConfig(name="local", command="python"),
            ]
        )


@pytest.mark.parametrize("contents", ["{", "not json"])
def test_load_mcp_config_rejects_corrupt_json(tmp_path, contents):
    config_path = tmp_path / "broken.json"
    config_path.write_text(contents, encoding="utf-8")
    with pytest.raises(McpConfigError, match="valid JSON"):
        load_mcp_config(config_path)


def test_load_mcp_config_rejects_missing_file(tmp_path):
    with pytest.raises(McpConfigError, match="Could not read"):
        load_mcp_config(tmp_path / "missing.json")


def test_namespaced_tool_names_round_trip_with_tool_delimiters():
    full_name = namespaced_tool_name("server", "tool__with__parts")
    assert full_name == "mcp__server__tool__with__parts"
    assert parse_namespaced_tool_name(full_name) == ("server", "tool__with__parts")
    assert parse_namespaced_tool_name("other__tool") is None
    assert parse_namespaced_tool_name("mcp__server") is None


def test_mcp_tool_to_openai_schema_normalizes_input_schema_without_mutating():
    original_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
    }
    tool = McpToolSpec(
        server_name="local",
        name="count",
        input_schema=original_schema,
    )
    converted = mcp_tool_to_openai_schema(tool)

    assert converted == {
        "type": "function",
        "function": {
            "name": "mcp__local__count",
            "description": "",
            "parameters": {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
        },
    }
    assert "$schema" in original_schema

    no_params = mcp_tool_to_openai_schema(
        McpToolSpec(
            server_name="local",
            name="noop",
            input_schema={"type": "object", "additionalProperties": False},
        )
    )
    assert no_params["function"]["parameters"] == {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    }


def test_format_mcp_call_result_safely_formats_blocks_and_truncates():
    result = format_mcp_call_result(
        {
            "content": [
                {"type": "text", "text": "hello"},
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": "c2VjcmV0LWJhc2U2NA==",
                },
                {
                    "type": "resource_link",
                    "uri": "file:///notes",
                    "description": "notes",
                },
            ]
        }
    )
    assert result.text == (
        "hello\n[image: image/png, 13 bytes]\n"
        "[resource_link: file:///notes] notes"
    )
    assert "c2VjcmV0" not in result.text

    structured = format_mcp_call_result(
        {"content": [], "structuredContent": {"answer": 42}}
    )
    assert structured.text == '{"answer":42}'
    assert structured.structured_content == {"answer": 42}

    failed = format_mcp_call_result(
        {"isError": True, "content": [{"type": "text", "text": "failed"}]}
    )
    assert failed.ok is False
    assert failed.is_error is True

    truncated = format_mcp_call_result(
        {"content": [{"type": "text", "text": "a" * 40}]},
        max_chars=24,
    )
    assert truncated.truncated is True
    assert len(truncated.text) == 24
    assert truncated.text.startswith("a" * 9)
    assert truncated.text.endswith("\n...[truncated]")


def test_format_mcp_call_result_formats_resource_and_audio():
    result = format_mcp_call_result(
        {
            "content": [
                {
                    "type": "resource",
                    "resource": {"uri": "file:///data", "text": "summary"},
                },
                {"type": "audio", "mimeType": "audio/wav", "data": "AQIDBA=="},
            ]
        }
    )
    assert result.text == "[resource: file:///data] summary\n[audio: audio/wav, 4 bytes]"


def test_stdio_client_full_lifecycle_and_interleaved_notification(tmp_path):
    script = _server_script(
        tmp_path,
        """
        import json, sys
        def send(value):
            print(json.dumps(value), flush=True)
        print("verbose startup log " * 100, file=sys.stderr, flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            method = request["method"]
            if method == "notifications/initialized":
                continue
            if method == "initialize":
                send({"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
                send({"jsonrpc": "2.0", "id": request["id"], "result": {}})
            elif method == "tools/list":
                send({"jsonrpc": "2.0", "id": request["id"], "result": {
                    "tools": [{"name": "echo", "description": "Echo", "inputSchema": {
                        "type": "object", "properties": {"value": {"type": "string"}}
                    }}]
                }})
            elif method == "tools/call":
                send({"jsonrpc": "2.0", "id": request["id"], "result": {
                    "content": [{"type": "text", "text": request["params"]["arguments"]["value"]}]
                }})
        """,
    )
    client = StdioMcpClient(_config(script))
    with client:
        tools = client.list_tools()
        assert tools == [
            McpToolSpec(
                server_name="fake",
                name="echo",
                description="Echo",
                input_schema={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                },
            )
        ]
        result = client.call_tool("echo", {"value": "hello"})
        assert result == McpCallResult(ok=True, text="hello")
    assert client._process is not None
    assert client._process.poll() == 0
    client.close()


def test_stdio_client_tool_error_is_returned_as_result(tmp_path):
    script = _server_script(
        tmp_path,
        """
        import json, sys
        for line in sys.stdin:
            request = json.loads(line)
            if request["method"] == "initialize":
                result = {}
            elif request["method"] == "notifications/initialized":
                continue
            else:
                result = {"isError": True, "content": [{"type": "text", "text": "tool failed"}]}
            if "id" in request:
                print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
        """,
    )
    with StdioMcpClient(_config(script)) as client:
        result = client.call_tool("broken")
    assert result.ok is False
    assert result.is_error is True
    assert result.text == "tool failed"


def test_stdio_client_json_rpc_error_raises_protocol_error(tmp_path):
    script = _server_script(
        tmp_path,
        """
        import json, sys
        for line in sys.stdin:
            request = json.loads(line)
            if request["method"] == "initialize":
                response = {"jsonrpc": "2.0", "id": request["id"], "result": {}}
            elif request["method"] == "notifications/initialized":
                continue
            else:
                response = {"jsonrpc": "2.0", "id": request["id"],
                            "error": {"code": -32602, "message": "bad params"}}
            print(json.dumps(response), flush=True)
        """,
    )
    with StdioMcpClient(_config(script)) as client:
        with pytest.raises(McpProtocolError, match="-32602"):
            client.list_tools()


def test_stdio_client_timeout_terminates_server(tmp_path):
    script = _server_script(
        tmp_path,
        """
        import json, sys, time
        for line in sys.stdin:
            request = json.loads(line)
            if request["method"] == "initialize":
                print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {}}), flush=True)
            elif request["method"] == "notifications/initialized":
                continue
            else:
                time.sleep(5)
        """,
    )
    client = StdioMcpClient(_config(script, timeout_s=5.0))
    client.start()
    started = time.monotonic()
    with pytest.raises(McpTimeoutError):
        client.call_tool("slow", {}, timeout_s=0.3)
    assert time.monotonic() - started < 2
    client.close()
    assert client._process is not None
    assert client._process.poll() is not None


@pytest.mark.parametrize("mode", ["malformed", "crash"])
def test_stdio_client_crash_or_malformed_stdout_includes_stderr(tmp_path, mode):
    script = _server_script(
        tmp_path,
        """
        import json, sys, time
        mode = sys.argv[1]
        for line in sys.stdin:
            request = json.loads(line)
            if request["method"] == "initialize":
                print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {}}), flush=True)
            elif request["method"] == "notifications/initialized":
                continue
            else:
                print("server diagnostic", file=sys.stderr, flush=True)
                time.sleep(0.05)
                if mode == "malformed":
                    print("{invalid json", flush=True)
                sys.exit(1)
        """,
    )
    client = StdioMcpClient(_config(script, mode))
    with client:
        with pytest.raises(McpProtocolError, match="server diagnostic"):
            client.list_tools()


@pytest.mark.parametrize("explicit", [False, True])
def test_stdio_client_does_not_leak_unapproved_environment(tmp_path, monkeypatch, explicit):
    script = _server_script(
        tmp_path,
        """
        import json, os, sys
        for line in sys.stdin:
            request = json.loads(line)
            if request["method"] == "initialize":
                result = {}
            elif request["method"] == "notifications/initialized":
                continue
            else:
                result = {"content": [{"type": "text",
                    "text": os.environ.get("OPENAI_API_KEY", "<missing>")}]}
            if "id" in request:
                print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
        """,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "secret-test-key")
    env = {"OPENAI_API_KEY": "secret-test-key"} if explicit else {}
    with StdioMcpClient(_config(script, env=env)) as client:
        result = client.call_tool("read-env")
    assert result.text == ("secret-test-key" if explicit else "<missing>")
