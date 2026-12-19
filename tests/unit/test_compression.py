import copy
import json

from the_loop import cli
from the_loop.config import SUPPORTED_FEATURES
from the_loop.features.compression import ContextCompressor
from the_loop.llm.client import LLMResponse, ToolCall
from the_loop.tools.registry import ToolOutcome


def test_compression_is_an_allowed_feature():
    assert "compression" in SUPPORTED_FEATURES


def test_below_minimum_total_chars_is_unchanged():
    original = [
        {"role": "system", "content": "system"},
        {"role": "tool", "tool_call_id": "call_1", "content": "x" * 500},
    ]

    result = ContextCompressor().compress(original)

    assert result.compressed_count == 0
    assert result.chars_after == result.chars_before
    assert result.messages == original


def test_preserves_non_tool_messages_pairing_and_recent_tools():
    old = "old output " * 100
    recent_1 = "recent one " * 100
    recent_2 = "recent two " * 100
    original = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_old", "type": "function"}],
        },
        {"role": "tool", "tool_call_id": "call_old", "name": "old", "content": old},
        {"role": "tool", "tool_call_id": "call_1", "name": "recent", "content": recent_1},
        {"role": "tool", "tool_call_id": "call_2", "name": "recent", "content": recent_2},
    ]

    result = ContextCompressor(
        keep_recent_tool_messages=2,
        min_total_chars=400,
        max_stale_tool_chars=300,
    ).compress(original)

    assert result.compressed_count == 1
    assert result.messages[0] == original[0]
    assert result.messages[1] == original[1]
    assert result.messages[2] == original[2]
    assert result.messages[4] == original[4]
    assert result.messages[5] == original[5]
    assert result.messages[3]["tool_call_id"] == "call_old"


def test_compacts_json_and_preserves_metadata():
    content = json.dumps(
        {
            "ok": True,
            "error_type": None,
            "exit_code": 0,
            "retryable": False,
            "duration_ms": 42,
            "output": "stdout-" * 100,
            "stderr": "stderr-" * 100,
        }
    )
    original = [
        {"role": "user", "content": "task"},
        {"role": "tool", "tool_call_id": "call_1", "content": content},
    ]

    result = ContextCompressor(
        keep_recent_tool_messages=0,
        min_total_chars=100,
        max_stale_tool_chars=300,
    ).compress(original)

    compacted = json.loads(result.messages[1]["content"])
    assert compacted["ok"] is True
    assert compacted["error_type"] is None
    assert compacted["exit_code"] == 0
    assert compacted["retryable"] is False
    assert compacted["duration_ms"] == 42
    assert "[compressed " in compacted["output"]
    assert "[compressed " in compacted["stderr"]
    assert result.compressed_count == 1
    assert result.chars_after < result.chars_before


def test_compacts_plain_text_and_does_not_mutate_input():
    plain = "A" * 500 + " middle " + "Z" * 500
    original = [
        {"role": "user", "content": "task"},
        {"role": "tool", "tool_call_id": "call_1", "content": plain},
    ]
    snapshot = copy.deepcopy(original)

    result = ContextCompressor(
        keep_recent_tool_messages=0,
        min_total_chars=100,
        max_stale_tool_chars=300,
    ).compress(original)

    compacted = result.messages[1]["content"]
    assert "[compressed " in compacted
    assert result.compressed_count == 1
    assert result.chars_after < result.chars_before
    assert original == snapshot
    assert result.messages is not original
    assert result.messages[1] is not original[1]


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.seen_messages = []

    def complete(self, messages, tools=None, tool_choice="auto"):
        self.seen_messages.append(copy.deepcopy(messages))
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return item


def response(*, content=None, tool_calls=None):
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1,
    )


def tool_call(call_id):
    return ToolCall(
        id=call_id,
        name="run_shell",
        arguments=json.dumps({"command": "echo verbose"}),
    )


def run_agent(monkeypatch, tmp_path, features, script):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    fake = ScriptedLLM(script)
    monkeypatch.setenv("LOOP_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(cli, "LLMClient", lambda config: fake)

    def execute(_self, call):
        return ToolOutcome(
            tool="run_shell",
            ok=True,
            payload={
                "ok": True,
                "exit_code": 0,
                "retryable": False,
                "duration_ms": 3,
                "output": "verbose output " * 300,
            },
            decision="allow",
            exit_code=0,
        )

    monkeypatch.setattr(
        "the_loop.tools.registry.ToolRegistry.execute",
        execute,
    )

    args = [
        "do the task",
        "--workspace",
        str(workspace),
        "--headless",
        "--output-dir",
        str(run_dir),
    ]
    if features:
        args.extend(["--features", features])

    code = cli.main(args)
    events = [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return code, events, fake


def test_agent_baseline_sends_old_tool_output_verbatim(monkeypatch, tmp_path):
    code, events, fake = run_agent(
        monkeypatch,
        tmp_path,
        "",
        [
            response(tool_calls=[tool_call("call_1")]),
            response(tool_calls=[tool_call("call_2")]),
            response(tool_calls=[tool_call("call_3")]),
            response(content="Done."),
        ],
    )

    later = fake.seen_messages[-1]
    tool_messages = [message for message in later if message["role"] == "tool"]
    assert code == 0
    assert len(tool_messages) == 3
    assert "verbose output " in tool_messages[0]["content"]
    assert not any(event["type"] == "context_compressed" for event in events)


def test_agent_compression_compacts_old_tools_and_preserves_recent(monkeypatch, tmp_path):
    code, events, fake = run_agent(
        monkeypatch,
        tmp_path,
        "compression",
        [
            response(tool_calls=[tool_call("call_1")]),
            response(tool_calls=[tool_call("call_2")]),
            response(tool_calls=[tool_call("call_3")]),
            response(content="Done."),
        ],
    )

    later = fake.seen_messages[-1]
    tool_messages = [message for message in later if message["role"] == "tool"]
    assert code == 0
    assert "[compressed " in tool_messages[0]["content"]
    assert "verbose output " in tool_messages[-1]["content"]
    assert [message["tool_call_id"] for message in tool_messages] == [
        "call_1",
        "call_2",
        "call_3",
    ]
    assert any(event["type"] == "context_compressed" for event in events)


def test_compression_composes_with_loop_guard_and_test_feedback(monkeypatch, tmp_path):
    code, events, fake = run_agent(
        monkeypatch,
        tmp_path,
        "loop_guard,test_feedback,compression",
        [
            response(tool_calls=[tool_call("call_1")]),
            response(tool_calls=[tool_call("call_2")]),
            response(tool_calls=[tool_call("call_3")]),
            response(content="Done."),
        ],
    )

    assert code == 0
    assert fake.calls == 4
    assert any(event["type"] == "context_compressed" for event in events)
