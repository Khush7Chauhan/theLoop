from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace

import pytest

from the_loop import cli
from the_loop.agent import Agent
from the_loop.config import RunConfig
from the_loop.llm.client import LLMResponse, ToolCall
from the_loop.mcp import (
    McpCallResult,
    McpConfig,
    McpServerConfig,
    McpToolRegistry,
    McpToolSpec,
)
from the_loop.observability.events import EventLogger
from the_loop.observability.replay import build_replay, format_replay, load_trace
from the_loop.policy import PolicyEngine
from the_loop.state.checkpoint import CheckpointError, CheckpointStore
from the_loop.tools.base import ToolResult


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.seen_tools = []

    def complete(self, messages, tools=None, tool_choice="auto"):
        self.seen_tools.append(copy.deepcopy(tools or []))
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item


class FakeBuiltInRegistry:
    def tool_schemas(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]

    def execute(self, call):
        from the_loop.tools.registry import ToolOutcome

        return ToolOutcome(
            tool="read_file",
            ok=True,
            payload={"ok": True, "tool": "read_file", "result": "text"},
            decision="allow",
        )


class FakeMcpClient:
    def __init__(self, config, call_result=None):
        self.config = config
        self.call_result = call_result or McpCallResult(ok=True, text="allowed output")
        self.calls = []
        self.closed = False

    def start(self):
        return self

    def list_tools(self):
        return [McpToolSpec(server_name="docs", name="search", description="Search docs")]

    def call_tool(self, name, arguments, *, max_chars):
        self.calls.append((name, arguments, max_chars))
        return self.call_result

    def close(self):
        self.closed = True


def mcp_registry(tmp_path, policy=None, call_result=None):
    server = McpServerConfig(name="docs", command=sys.executable, allowed_tools=["search"])
    client = FakeMcpClient(server, call_result=call_result)
    registry = McpToolRegistry(
        McpConfig(servers=[server]),
        PolicyEngine(policy or {}),
        client_factory=lambda _: client,
    ).start()
    return registry, client


def response(content=None, tool_calls=None):
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        prompt_tokens=5,
        completion_tokens=3,
        latency_ms=1,
    )


def call(name="mcp__docs__search", call_id="mcp-call-1"):
    return ToolCall(id=call_id, name=name, arguments='{"query":"loop"}')


def run_agent(tmp_path, llm, registry, *, features=(), checkpoint_dir=None, config=None):
    run_dir = tmp_path / "run"
    trace = run_dir / "trace.jsonl"
    logger = EventLogger(trace)
    config = config or RunConfig(
        task="search docs",
        workspace=tmp_path,
        features=frozenset(features),
        checkpoint_dir=checkpoint_dir,
        mcp_manifest_hash=registry.manifest_hash(),
        max_turns=8,
    )
    agent = Agent(
        llm_client=llm,
        tool_registry=FakeBuiltInRegistry(),
        event_logger=logger,
        config=config,
        trace_path=str(trace),
        mcp_registry=registry,
    )
    try:
        summary = agent.run(config.task)
    finally:
        logger.close()
    events = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    return agent, summary, trace, events


def test_mcp_config_hash_invariance_and_manifest_secret_exclusion(tmp_path):
    base = RunConfig(task="task", workspace=tmp_path)
    assert base.config_hash() == replace(
        base, mcp_config_path=tmp_path / "mcp.json"
    ).config_hash()

    with_secret_a = McpServerConfig(
        name="docs", command="python", env={"TOKEN": "one"}
    )
    with_secret_b = with_secret_a.model_copy(update={"env": {"TOKEN": "two"}})
    registry_a = McpToolRegistry(McpConfig(servers=[with_secret_a]))
    registry_b = McpToolRegistry(McpConfig(servers=[with_secret_b]))

    a = replace(base, mcp_manifest_hash=registry_a.manifest_hash())
    b = replace(base, mcp_manifest_hash=registry_b.manifest_hash())
    assert a.config_hash() != base.config_hash()
    assert a.config_hash() == b.config_hash()


def test_allowed_mcp_call_emits_structured_events(tmp_path):
    policy = {"allow": {"tools": ["mcp__docs__search"]}}
    registry, client = mcp_registry(tmp_path, policy)
    llm = ScriptedLLM(
        [response(tool_calls=[call()]), response(content="Resolved.")]
    )

    agent, summary, trace, events = run_agent(tmp_path, llm, registry)

    assert summary.status == "resolved"
    assert client.calls == [("search", {"query": "loop"}, 16000)]
    assert any(e["type"] == "policy_decision" and e["decision"] == "allow" for e in events)
    result_events = [e for e in events if e["type"] == "tool_result"]
    assert result_events and result_events[0]["ok"] is True
    assert "mcp__docs__search" in json.dumps(llm.seen_tools)


def test_denied_mcp_call_never_invokes_subprocess(tmp_path):
    registry, client = mcp_registry(tmp_path)
    llm = ScriptedLLM([response(tool_calls=[call()]), response(content="Stopped.")])

    _, summary, _, events = run_agent(tmp_path, llm, registry)

    assert client.calls == []
    assert summary.status == "resolved"
    assert any(e["type"] == "policy_decision" and e["decision"] == "deny" for e in events)
    denied = [e for e in events if e["type"] == "tool_result" and e["ok"] is False]
    assert denied and denied[0]["error_type"] == "denied"


def test_loop_guard_nudges_then_aborts_repeated_mcp_failure(tmp_path):
    policy = {"allow": {"tools": ["mcp__docs__search"]}}
    registry, _ = mcp_registry(
        tmp_path,
        policy,
        McpCallResult(ok=False, text="failure", is_error=True),
    )
    llm = ScriptedLLM(
        [
            response(tool_calls=[call(call_id="1")]),
            response(tool_calls=[call(call_id="2")]),
            response(tool_calls=[call(call_id="3")]),
            response(content="Stopped."),
        ]
    )
    _, _, _, events = run_agent(tmp_path, llm, registry, features={"loop_guard"})
    assert any(e["type"] == "loop_guard_nudge" for e in events)
    assert any(e["type"] == "loop_guard_abort" for e in events)


def test_mcp_call_does_not_trigger_test_feedback(tmp_path):
    policy = {"allow": {"tools": ["mcp__docs__search"]}}
    registry, _ = mcp_registry(tmp_path, policy)
    llm = ScriptedLLM([response(tool_calls=[call()]), response(content="Done.")])
    _, _, _, events = run_agent(tmp_path, llm, registry, features={"test_feedback"})
    assert not any(e["type"] == "test_feedback_nudge" for e in events)


def test_compression_compacts_mcp_output_without_changing_checkpoint_messages(tmp_path):
    policy = {"allow": {"tools": ["mcp__docs__search"]}}
    verbose = "x" * 5000
    registry, _ = mcp_registry(
        tmp_path,
        policy,
        McpCallResult(ok=True, text=verbose),
    )
    llm = ScriptedLLM(
        [
            response(tool_calls=[call(call_id="first")]),
            response(tool_calls=[call(call_id="second")]),
            response(tool_calls=[call(call_id="third")]),
            response(content="Done."),
        ]
    )
    agent, _, _, events = run_agent(
        tmp_path,
        llm,
        registry,
        features={"compression"},
        checkpoint_dir=tmp_path / "compression-cp",
    )

    assert any(e["type"] == "context_compressed" for e in events)
    tool_messages = [message for message in agent.messages if message["role"] == "tool"]
    assert len(tool_messages) == 3
    assert all(len(message["content"]) > 300 for message in tool_messages)
    assert any(message["tool_call_id"] == "first" for message in tool_messages)
    assert any(message["tool_call_id"] == "second" for message in tool_messages)
    assert any(message["tool_call_id"] == "third" for message in tool_messages)


def test_checkpoint_drift_and_replay(tmp_path):
    policy = {"allow": {"tools": ["mcp__docs__search"]}}
    registry, _ = mcp_registry(tmp_path, policy)
    checkpoint_dir = tmp_path / "checkpoints"
    llm = ScriptedLLM([response(tool_calls=[call()])])
    midrun_config = RunConfig(
        task="search docs",
        workspace=tmp_path,
        checkpoint_dir=checkpoint_dir,
        mcp_manifest_hash=registry.manifest_hash(),
        max_tool_calls=1,
        max_turns=8,
    )
    agent, summary, trace, events = run_agent(
        tmp_path,
        llm,
        registry,
        checkpoint_dir=checkpoint_dir,
        config=midrun_config,
    )
    assert summary.status == "budget_exceeded"
    checkpoint_files = list(checkpoint_dir.glob("*.json"))
    assert checkpoint_files
    checkpoint = CheckpointStore(checkpoint_dir).load(checkpoint_files[0])
    assert checkpoint.config_hash == agent.config.config_hash()

    no_mcp_config = replace(
        RunConfig(
            task="search docs",
            workspace=tmp_path,
            checkpoint_dir=checkpoint_dir,
        ),
        mcp_manifest_hash=None,
    )
    resumed_llm = ScriptedLLM([response(content="Done.")])
    resume_trace = tmp_path / "resume" / "trace.jsonl"
    resume_logger = EventLogger(resume_trace)
    resumed_agent = Agent(
        llm_client=resumed_llm,
        tool_registry=FakeBuiltInRegistry(),
        event_logger=resume_logger,
        config=no_mcp_config,
        trace_path=str(resume_trace),
        checkpoint_store=CheckpointStore(checkpoint_dir),
    )
    with pytest.raises(CheckpointError, match="differs from current configuration"):
        resumed_agent.run(resume_from=checkpoint)
    resume_logger.close()
    events_by_type = [e["type"] for e in events]
    assert "tool_result" in events_by_type
    loaded, skipped = load_trace(trace)
    replay = build_replay(loaded, trace_path=str(trace), skipped_lines=skipped)
    rendered = format_replay(replay)
    assert "mcp__docs__search" in rendered
    assert "Policy denials" not in rendered


def test_replay_renders_denial_cleanly(tmp_path):
    registry, _ = mcp_registry(tmp_path)
    llm = ScriptedLLM([response(tool_calls=[call()]), response(content="Done.")])
    _, _, trace, _ = run_agent(tmp_path, llm, registry)
    loaded, skipped = load_trace(trace)
    replay = build_replay(loaded, trace_path=str(trace), skipped_lines=skipped)
    rendered = format_replay(replay)
    assert "mcp__docs__search" in rendered
    assert replay.policy_denials == 1


def test_cli_mcp_config_error_is_clear_and_nonzero(tmp_path, monkeypatch, capsys):
    from the_loop.mcp.config import McpConfigError

    def fail_load(_path):
        raise McpConfigError("bad MCP configuration")

    monkeypatch.setattr(cli, "load_mcp_config", fail_load)
    exit_code = cli.main(
        ["task", "--workspace", str(tmp_path), "--mcp-config", str(tmp_path / "missing.json")]
    )

    assert exit_code == 3
    assert "mcp config error" in capsys.readouterr().err


def test_cli_closes_mcp_registry_when_agent_raises(tmp_path, monkeypatch):
    mcp_config = McpConfig(servers=[
        McpServerConfig(name="docs", command=sys.executable)
    ])
    fake_registry = type(
        "FakeRegistry",
        (),
        {
            "manifest_hash": lambda self: "a" * 64,
            "close": lambda self: setattr(self, "closed", True),
        },
    )()
    fake_registry.closed = False

    config = RunConfig(
        task="task",
        workspace=tmp_path,
        output_dir=tmp_path / "output",
        mcp_config_path=tmp_path / "mcp.json",
    )
    monkeypatch.setattr(cli, "load_config", lambda _argv: config)
    monkeypatch.setattr(cli, "load_mcp_config", lambda _path: mcp_config)

    class StartingRegistry:
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            return fake_registry

    monkeypatch.setattr(cli, "McpToolRegistry", StartingRegistry)
    monkeypatch.setattr(
        cli,
        "Agent",
        lambda **_kwargs: type(
            "RaisingAgent",
            (),
            {"run": lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom"))},
        )(),
    )

    exit_code = cli.main(["task", "--mcp-config", str(tmp_path / "mcp.json")])

    assert exit_code == 1
    assert fake_registry.closed is True
