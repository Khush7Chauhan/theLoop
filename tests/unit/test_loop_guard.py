import json

from the_loop import cli
from the_loop.llm.client import LLMResponse, ToolCall
from the_loop.tools.base import ToolResult


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.seen_messages = []

    def complete(self, messages, tools=None, tool_choice="auto"):
        self.seen_messages.append(list(messages))
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item


def response(*, content=None, tool_calls=None):
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1,
    )


def tool_call(name="write_file", arguments=None, call_id="call_1"):
    return ToolCall(
        id=call_id,
        name=name,
        arguments=json.dumps(arguments or {"path": "src/main.py", "content": "x"}),
    )


def run_headless(monkeypatch, tmp_path, script, extra_args=()):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    fake = ScriptedLLM(script)

    monkeypatch.setenv("LOOP_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(cli, "LLMClient", lambda config: fake)
    monkeypatch.setattr("builtins.input", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("headless mode must never prompt")
    ))

    code = cli.main(
        [
            "do the task",
            "--workspace",
            str(workspace),
            "--headless",
            "--output-dir",
            str(run_dir),
            *extra_args,
        ]
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return code, summary, events, fake


def test_loop_guard_canonical_args():
    from the_loop.features.loop_guard import LoopGuard

    guard = LoopGuard()
    failed = ToolResult.failure("permission", "denied")

    assert guard.record("write_file", {"a": 1, "b": 2}, failed).action == "continue"
    decision = guard.record("write_file", {"b": 2, "a": 1}, failed)
    assert decision.action == "nudge"
    assert decision.reason == "non_retryable_repeat"


def test_loop_guard_identical_failure_nudge_then_abort():
    from the_loop.features.loop_guard import LoopGuard

    guard = LoopGuard()
    failed = ToolResult.failure("permission", "denied")
    args = {"path": "x"}

    assert guard.record("write_file", args, failed).action == "continue"
    assert guard.record("write_file", args, failed).action == "nudge"
    assert guard.record("write_file", args, failed).action == "abort"


def test_loop_guard_success_resets_consecutive_errors():
    from the_loop.features.loop_guard import LoopGuard

    guard = LoopGuard()
    failed = ToolResult.failure("not_found", "missing", retryable=True)
    success = ToolResult.success()

    guard.record("edit_file", {"path": "a"}, failed)
    guard.record("edit_file", {"path": "b"}, failed)
    assert guard.record("list_dir", {"path": "."}, success).action == "continue"
    assert guard.record("edit_file", {"path": "c"}, failed).action == "continue"


def test_loop_guard_three_distinct_errors_nudge_then_abort():
    from the_loop.features.loop_guard import LoopGuard

    guard = LoopGuard()
    failed = ToolResult.failure("not_found", "missing", retryable=True)

    assert guard.record("one", {"a": 1}, failed).action == "continue"
    assert guard.record("two", {"b": 2}, failed).action == "continue"
    assert guard.record("three", {"c": 3}, failed).action == "nudge"
    assert guard.record("four", {"d": 4}, failed).action == "abort"


def test_baseline_loop_hits_max_turns(monkeypatch, tmp_path):
    call = tool_call()
    code, summary, events, _fake = run_headless(
        monkeypatch,
        tmp_path,
        [response(tool_calls=[call])] ,
        extra_args=("--max-turns", "3"),
    )

    assert code == 2
    assert summary["status"] == "budget_exceeded"
    assert summary["turns"] == 3
    assert not any(event["type"].startswith("loop_guard_") for event in events)


def test_loop_guard_recovery_nudge(monkeypatch, tmp_path):
    denied_call_1 = tool_call(call_id="call_1")
    denied_call_2 = tool_call(call_id="call_2")
    code, summary, events, fake = run_headless(
        monkeypatch,
        tmp_path,
        [
            response(tool_calls=[denied_call_1]),
            response(tool_calls=[denied_call_2]),
            response(content="Recovered."),
        ],
        extra_args=("--features", "loop_guard", "--max-turns", "4"),
    )

    assert code == 0
    assert summary["status"] == "resolved"
    assert any(event["type"] == "loop_guard_nudge" for event in events)
    nudge_seen = any(
        message["role"] == "user"
        and "[Loop guard]" in str(message["content"])
        for message in fake.seen_messages[2]
    )
    assert nudge_seen


def test_loop_guard_abort(monkeypatch, tmp_path):
    denied_call_1 = tool_call(call_id="call_1")
    denied_call_2 = tool_call(call_id="call_2")
    denied_call_3 = tool_call(call_id="call_3")
    code, summary, events, _fake = run_headless(
        monkeypatch,
        tmp_path,
        [
            response(tool_calls=[denied_call_1]),
            response(tool_calls=[denied_call_2]),
            response(tool_calls=[denied_call_3]),
        ],
        extra_args=("--features", "loop_guard", "--max-turns", "8"),
    )

    assert code == 1
    assert summary["status"] == "gave_up"
    assert summary["turns"] == 3
    assert summary["turns"] < 8
    assert any(event["type"] == "loop_guard_abort" for event in events)
