from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from the_loop.agent import Agent
from the_loop.config import RunConfig, load_policy_file
from the_loop.llm.client import LLMResponse, ToolCall
from the_loop.mcp import McpConfig, McpServerConfig, McpToolRegistry, load_mcp_config
from the_loop.observability.events import EventLogger
from the_loop.observability.replay import build_replay, format_replay, load_trace
from the_loop.policy import PolicyEngine
from the_loop.tools.base import ToolResult

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_ROOT = REPOSITORY_ROOT / "tests" / "fixtures"
SERVER_SCRIPT = FIXTURES_ROOT / "mcp_docs_server.py"
MCP_CONFIG_FIXTURE = FIXTURES_ROOT / "mcp_config.example.json"
POLICY_FIXTURE = FIXTURES_ROOT / "policy_mcp.example.json"


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = iter(responses)

    def complete(self, messages, tools=None, tool_choice="auto"):
        return next(self.responses)


class EmptyBuiltInRegistry:
    def tool_schemas(self):
        return []

    def execute(self, call):
        raise AssertionError("Only MCP tools should be called in this test")


def _response(*, content=None, tool_calls=None):
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1,
    )


def _call(name: str, arguments: dict, call_id: str) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(arguments))


def _server_config(root: Path) -> McpServerConfig:
    return McpServerConfig(
        name="docs",
        command=sys.executable,
        args=[str(SERVER_SCRIPT), "--root", str(root)],
        timeout_s=5.0,
    )


def _registered_names(registry: McpToolRegistry) -> set[str]:
    return {
        schema["function"]["name"]
        for schema in registry.openai_tool_schemas()
    }


def test_reference_fixtures_load_with_existing_schemas():
    config = load_mcp_config(MCP_CONFIG_FIXTURE)
    policy = load_policy_file(POLICY_FIXTURE)

    assert len(config.servers) == 1
    assert config.servers[0].name == "docs"
    assert config.servers[0].allowed_tools == ["list_docs", "search_docs", "read_doc"]
    assert "mcp__docs__*" in policy["allow"]["tools"]
    assert ".loop/**" in policy["deny"]["paths"]


def test_live_server_registry_agent_policy_and_replay(tmp_path, monkeypatch):
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    (docs_root / "zeta.md").write_text("other page\n", encoding="utf-8")
    (docs_root / "alpha.md").write_text(
        "# Local docs\nThe loop is offline.\n", encoding="utf-8"
    )
    server_config = _server_config(docs_root)

    denied_registry = McpToolRegistry(
        McpConfig(servers=[server_config]),
        PolicyEngine(),
    ).start()
    denied_client = denied_registry._clients["docs"]
    denied_calls = []
    call_tool = denied_client.call_tool

    def record_denied_dispatch(*args, **kwargs):
        denied_calls.append((args, kwargs))
        return call_tool(*args, **kwargs)

    monkeypatch.setattr(denied_client, "call_tool", record_denied_dispatch)
    assert {tool.name for tool in denied_registry.list_tools()} == {
        "list_docs",
        "search_docs",
        "read_doc",
    }
    assert _registered_names(denied_registry) == {
        "mcp__docs__list_docs",
        "mcp__docs__search_docs",
        "mcp__docs__read_doc",
    }
    denied, decision = denied_registry.execute("mcp__docs__list_docs")
    denied_process = denied_registry._clients["docs"]._process
    assert denied.ok is False
    assert denied.error_type == "denied"
    assert decision.reason == "mcp_default_deny"
    assert denied_calls == []
    assert denied_process.poll() is None
    denied_registry.close()
    assert denied_process.returncode == 0

    policy = load_policy_file(POLICY_FIXTURE)
    registry = McpToolRegistry(
        McpConfig(servers=[server_config]),
        PolicyEngine(policy),
    ).start()
    assert _registered_names(registry) == {
        "mcp__docs__list_docs",
        "mcp__docs__search_docs",
        "mcp__docs__read_doc",
    }

    traversal, _ = registry.execute(
        "mcp__docs__read_doc",
        {"path": "../README.md"},
    )
    assert isinstance(traversal, ToolResult)
    assert traversal.ok is False
    assert traversal.error_type == "mcp_tool_error"
    assert "inside" in traversal.message
    process = registry._clients["docs"]._process
    assert process.poll() is None

    run_dir = tmp_path / "run"
    trace_path = run_dir / "trace.jsonl"
    logger = EventLogger(trace_path)
    llm = ScriptedLLM(
        [
            _response(
                tool_calls=[
                    _call("mcp__docs__list_docs", {}, "list"),
                ]
            ),
            _response(
                tool_calls=[
                    _call(
                        "mcp__docs__read_doc",
                        {"path": "alpha.md"},
                        "read",
                    )
                ]
            ),
            _response(content="Resolved."),
        ]
    )
    config = RunConfig(
        task="List and read the local documentation",
        workspace=tmp_path,
        max_turns=5,
        mcp_manifest_hash=registry.manifest_hash(),
    )
    agent = Agent(
        llm_client=llm,
        tool_registry=EmptyBuiltInRegistry(),
        event_logger=logger,
        config=config,
        trace_path=str(trace_path),
        mcp_registry=registry,
    )
    try:
        summary = agent.run(config.task)
    finally:
        logger.close()
        registry.close()

    assert summary.status == "resolved"
    assert process.returncode == 0
    events, skipped = load_trace(trace_path)
    replay = build_replay(events, trace_path=str(trace_path), skipped_lines=skipped)
    rendered = format_replay(replay)
    assert skipped == 0
    assert "mcp__docs__list_docs" in rendered
    assert "mcp__docs__read_doc" in rendered
    assert "alpha.md" in rendered
    assert "The loop is offline." in rendered
    assert "status: resolved" in rendered


def test_reference_server_json_rpc_discovery_errors_and_eof(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2026-07-28"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "server/discover"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "list_docs", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "not/a/method"},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "missing"}},
        {"jsonrpc": "2.0", "id": 6, "method": "initialize",
         "params": {"protocolVersion": 7}},
    ]
    completed = subprocess.run(
        [sys.executable, str(SERVER_SCRIPT), "--root", str(root)],
        input="".join(json.dumps(request) + "\n" for request in requests),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=5.0,
        check=False,
    )

    assert completed.returncode == 0
    responses = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [response["id"] for response in responses] == [1, 2, 3, 4, 5, 6]
    assert responses[0]["result"]["protocolVersion"] == "2026-07-28"
    assert responses[1]["result"]["protocolVersions"] == [
        "2026-07-28",
        "2025-11-25",
    ]
    assert responses[2]["result"]["structuredContent"] == {"paths": []}
    assert responses[2]["result"]["content"][0]["type"] == "text"
    assert responses[2]["result"]["resultType"] == "complete"
    assert responses[3]["error"]["code"] == -32601
    assert responses[4]["error"]["code"] == -32602
    assert responses[5]["error"]["code"] == -32602
