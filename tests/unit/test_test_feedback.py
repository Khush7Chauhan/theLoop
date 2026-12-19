import json

from the_loop import cli
from the_loop.llm.client import LLMResponse, ToolCall
from the_loop.tools.base import ToolResult
from the_loop.tools.registry import ToolOutcome


def test_read_only_completion_is_allowed():
    from the_loop.features.test_feedback import TestFeedbackGate

    assert TestFeedbackGate().check_completion().action == "allow_finish"


def test_successful_edit_nudges_for_tests():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate()
    gate.record_tool("edit_file", ToolResult.success())

    decision = gate.check_completion()
    assert decision.action == "nudge"
    assert decision.reason == "untested_edits"


def test_failed_edit_does_not_mark_files_dirty():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate()
    gate.record_tool("edit_file", ToolResult.failure("permission", "denied"))

    assert gate.dirty is False
    assert gate.check_completion().action == "allow_finish"


def test_passing_tests_clear_dirty_edits():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate()
    gate.record_tool("edit_file", ToolResult.success())
    gate.record_tool("run_tests", ToolResult(ok=True, exit_code=0))

    assert gate.dirty is False
    assert gate.last_test_passed is True
    assert gate.check_completion().action == "allow_finish"


def test_edit_after_passing_tests_is_dirty_again():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate()
    gate.record_tool("edit_file", ToolResult.success())
    gate.record_tool("run_tests", ToolResult(ok=True, exit_code=0))
    gate.record_tool("edit_file", ToolResult.success())

    assert gate.dirty is True
    decision = gate.check_completion()
    assert decision.action == "nudge"
    assert decision.reason == "untested_edits"


def test_failing_tests_nudge_to_inspect_and_rerun():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate()
    gate.record_tool("edit_file", ToolResult.success())
    gate.record_tool("run_tests", ToolResult(ok=False, exit_code=1))

    decision = gate.check_completion()
    assert decision.action == "nudge"
    assert decision.reason == "failing_tests"


def test_denied_tests_bypass_the_gate():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate()
    gate.record_tool("edit_file", ToolResult.success())
    gate.record_tool("run_tests", ToolResult.failure("denied", "blocked"))

    decision = gate.check_completion()
    assert gate.tests_blocked is True
    assert decision.action == "allow_finish"
    assert decision.reason == "tests_blocked"


def test_registry_policy_denial_does_not_trap_the_gate():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate()
    gate.record_tool(
        "run_tests",
        ToolOutcome(
            tool="run_tests",
            ok=False,
            payload={},
            decision="deny",
            error_type="permission",
        ),
    )

    decision = gate.check_completion()
    assert gate.tests_blocked is True
    assert decision.action == "allow_finish"
    assert decision.reason == "tests_blocked"


def test_gate_allows_finish_after_max_nudges():
    from the_loop.features.test_feedback import TestFeedbackGate

    gate = TestFeedbackGate(max_nudges=1)
    gate.record_tool("edit_file", ToolResult.success())

    assert gate.check_completion().action == "nudge"
    decision = gate.check_completion()
    assert decision.action == "allow_finish"
    assert decision.reason == "max_nudges_reached"


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.seen_messages = []

    def complete(self, messages, tools=None, tool_choice="auto"):
        self.seen_messages.append(list(messages))
        item = self.script[self.calls]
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


def tool_call(name, call_id):
    return ToolCall(
        id=call_id,
        name=name,
        arguments=json.dumps({"path": "src/main.py", "content": "updated"}),
    )


def run_agent(monkeypatch, tmp_path, script, features):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = tmp_path / "run"
    fake = ScriptedLLM(script)
    monkeypatch.setenv("LOOP_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(cli, "LLMClient", lambda config: fake)

    def execute(call):
        name = call.name
        return ToolOutcome(
            tool=name,
            ok=True,
            payload={"ok": True, "tool": name},
            decision="allow",
            exit_code=0 if name == "run_tests" else None,
        )

    monkeypatch.setattr("the_loop.tools.registry.ToolRegistry.execute", lambda _, call: execute(call))
    code = cli.main(
        [
            "do the task",
            "--workspace",
            str(workspace),
            "--headless",
            "--output-dir",
            str(run_dir),
            "--features",
            features,
        ]
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return code, summary, events, fake


def test_agent_baseline_finishes_without_running_tests(monkeypatch, tmp_path):
    code, summary, _events, fake = run_agent(
        monkeypatch,
        tmp_path,
        [
            response(tool_calls=[tool_call("edit_file", "edit")]),
            response(content="Done."),
        ],
        "",
    )

    assert code == 0
    assert summary["status"] == "resolved"
    assert summary["turns"] == 2
    assert summary["tool_calls"] == 1
    assert fake.calls == 2


def test_agent_test_feedback_nudges_and_runs_tests(monkeypatch, tmp_path):
    code, summary, events, fake = run_agent(
        monkeypatch,
        tmp_path,
        [
            response(tool_calls=[tool_call("edit_file", "edit")]),
            response(content="Done."),
            response(tool_calls=[tool_call("run_tests", "tests")]),
            response(content="Done."),
        ],
        "test_feedback",
    )

    assert code == 0
    assert summary["status"] == "resolved"
    assert summary["turns"] == 4
    assert any(event["type"] == "test_feedback_nudge" for event in events)
    nudge_seen = any(
        message["role"] == "user"
        and "run_tests" in str(message["content"])
        for message in fake.seen_messages[2]
    )
    assert nudge_seen


def test_test_feedback_composes_with_loop_guard(monkeypatch, tmp_path):
    code, summary, events, _fake = run_agent(
        monkeypatch,
        tmp_path,
        [
            response(tool_calls=[tool_call("edit_file", "edit")]),
            response(content="Done."),
            response(tool_calls=[tool_call("run_tests", "tests")]),
            response(content="Done."),
        ],
        "loop_guard,test_feedback",
    )

    assert code == 0
    assert summary["status"] == "resolved"
    assert any(event["type"] == "test_feedback_nudge" for event in events)
    assert not any(event["type"].startswith("loop_guard_abort") for event in events)
