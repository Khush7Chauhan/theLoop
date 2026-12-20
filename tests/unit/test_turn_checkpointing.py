from __future__ import annotations

import copy
import json
from dataclasses import replace

from the_loop.agent import Agent
from the_loop.config import RunConfig
from the_loop.features.loop_guard import LoopGuard
from the_loop.features.test_feedback import TestFeedbackGate as FeedbackGate
from the_loop.llm.client import LLMResponse, ToolCall
from the_loop.observability.events import EventLogger
from the_loop.state.checkpoint import CheckpointStore, validate_messages_balanced
from the_loop.tools.base import ToolResult
from the_loop.tools.registry import ToolOutcome


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.seen_messages = []

    def complete(self, messages, tools=None, tool_choice="auto"):
        self.seen_messages.append(copy.deepcopy(messages))
        item = self.script[self.calls]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item


class ToolRegistry:
    def __init__(self, execute=None):
        self._execute = execute or self._successful_tool

    @staticmethod
    def _successful_tool(call):
        return ToolOutcome(
            tool=call.name,
            ok=True,
            payload={"output": "tool output"},
            decision="allow",
        )

    def tool_schemas(self):
        return []

    def execute(self, call):
        return self._execute(call)


def response(*, content=None, tool_calls=None, prompt_tokens=1, completion_tokens=1):
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=1,
    )


def tool_call(name="list_dir", arguments="{}", call_id="call_1"):
    return ToolCall(id=call_id, name=name, arguments=arguments)


def run_agent(tmp_path, script, *, features=(), checkpoint_dir=None, execute=None,
              max_turns=8, max_tokens=None):
    run_dir = tmp_path / "run-123"
    trace_path = run_dir / "trace.jsonl"
    logger = EventLogger(trace_path)
    config = RunConfig(
        task="complete the task",
        workspace=tmp_path,
        features=frozenset(features),
        checkpoint_dir=checkpoint_dir,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )
    llm = ScriptedLLM(script)
    agent = Agent(
        llm_client=llm,
        tool_registry=ToolRegistry(execute),
        event_logger=logger,
        config=config,
        trace_path=str(trace_path),
    )
    try:
        summary = agent.run(config.task)
    finally:
        logger.close()
    events = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summary, events, llm


def test_loop_guard_state_round_trip_preserves_strikes_and_nudge():
    failed = ToolResult.failure("not_found", "missing", retryable=True)
    guard = LoopGuard()

    assert guard.record("read_file", {"path": "missing"}, failed).action == "continue"
    assert guard.record("read_file", {"path": "missing"}, failed).action == "nudge"

    state = json.loads(json.dumps(guard.to_state()))
    restored = LoopGuard.from_state(state)

    assert restored.record("read_file", {"path": "missing"}, failed).action == "abort"


def test_test_feedback_state_round_trip_preserves_gate_and_nudge_budget():
    gate = FeedbackGate()
    gate.record_tool("edit_file", ToolResult.success())
    gate.record_tool("run_tests", ToolResult(ok=False, exit_code=1))
    assert gate.check_completion().action == "nudge"

    restored = FeedbackGate.from_state(
        json.loads(json.dumps(gate.to_state()))
    )

    assert restored.dirty is False
    assert restored.last_test_passed is False
    assert restored.tests_blocked is False
    assert restored.nudges_used == 1
    assert restored.check_completion().action == "nudge"
    assert restored.nudges_used == 2
    assert restored.check_completion().reason == "max_nudges_reached"


def test_checkpoints_are_saved_at_turn_boundaries_and_match_summary(tmp_path):
    checkpoint_dir = tmp_path / "cp"
    summary, events, _llm = run_agent(
        tmp_path,
        [
            response(tool_calls=[tool_call()], prompt_tokens=10, completion_tokens=5),
            response(content="Done.", prompt_tokens=20, completion_tokens=7),
        ],
        checkpoint_dir=checkpoint_dir,
    )

    saves = [event for event in events if event["type"] == "checkpoint_saved"]
    assert [(event["status"], event["turn"]) for event in saves] == [
        ("in_progress", 1),
        ("in_progress", 2),
        ("resolved", 2),
    ]
    run_id = saves[0]["run_id"]
    checkpoint_path = checkpoint_dir / f"{run_id}.json"
    checkpoint = CheckpointStore(checkpoint_dir).load(run_id)

    assert checkpoint_path.exists()
    assert saves[-1]["path"] == str(checkpoint_path)
    assert checkpoint.status == "resolved"
    assert checkpoint.turn == summary.turns == 2
    assert checkpoint.tool_calls_used == summary.tool_calls == 1
    assert checkpoint.prompt_tokens == summary.prompt_tokens == 30
    assert checkpoint.completion_tokens == summary.completion_tokens == 12
    assert checkpoint.total_tokens == 42
    assert checkpoint.estimated_cost_usd == summary.estimated_cost_usd


def test_turn_two_llm_exception_keeps_last_completed_turn_balanced(tmp_path):
    checkpoint_dir = tmp_path / "cp"
    summary, events, _llm = run_agent(
        tmp_path,
        [
            response(
                tool_calls=[tool_call()],
                prompt_tokens=5,
                completion_tokens=2,
            ),
            RuntimeError("model failed"),
        ],
        checkpoint_dir=checkpoint_dir,
    )

    checkpoint = CheckpointStore(checkpoint_dir).load("run-123")
    saves = [event for event in events if event["type"] == "checkpoint_saved"]

    assert [(event["status"], event["turn"]) for event in saves] == [
        ("in_progress", 1),
        ("error", 2),
    ]
    assert summary.status == checkpoint.status == "error"
    assert checkpoint.turn == summary.turns == 2
    assert checkpoint.tool_calls_used == summary.tool_calls == 1
    assert checkpoint.prompt_tokens == summary.prompt_tokens == 5
    assert checkpoint.completion_tokens == summary.completion_tokens == 2
    assert any(message.get("role") == "tool" for message in checkpoint.messages)
    validate_messages_balanced(checkpoint.messages)


def test_budget_checkpoint_has_exact_counts_and_balanced_tool_batch(tmp_path):
    checkpoint_dir = tmp_path / "cp"
    summary, _events, _llm = run_agent(
        tmp_path,
        [
            response(
                tool_calls=[tool_call()],
                prompt_tokens=7,
                completion_tokens=3,
            )
        ],
        checkpoint_dir=checkpoint_dir,
        max_tokens=10,
    )

    checkpoint = CheckpointStore(checkpoint_dir).load("run-123")

    assert summary.status == checkpoint.status == "budget_exceeded"
    assert checkpoint.turn == summary.turns == 1
    assert checkpoint.tool_calls_used == summary.tool_calls == 0
    assert checkpoint.prompt_tokens == summary.prompt_tokens == 7
    assert checkpoint.completion_tokens == summary.completion_tokens == 3
    assert checkpoint.total_tokens == 10
    assert any(
        message.get("role") == "tool"
        and "cancelled" in message.get("content", "")
        for message in checkpoint.messages
    )
    validate_messages_balanced(checkpoint.messages)


def test_compression_does_not_change_checkpoint_tool_output(tmp_path):
    checkpoint_dir = tmp_path / "cp"
    complete_output = "full uncompressed tool result " * 300

    def execute(call):
        return ToolOutcome(
            tool=call.name,
            ok=True,
            payload={"output": complete_output},
            decision="allow",
        )

    summary, _events, llm = run_agent(
        tmp_path,
        [
            response(tool_calls=[tool_call(call_id="call_1")]),
            response(tool_calls=[tool_call(call_id="call_2")]),
            response(tool_calls=[tool_call(call_id="call_3")]),
            response(content="Done."),
        ],
        features=("compression",),
        checkpoint_dir=checkpoint_dir,
        execute=execute,
    )

    checkpoint = CheckpointStore(checkpoint_dir).load("run-123")
    sent_tool_message = next(
        message
        for message in llm.seen_messages[-1]
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "call_1"
    )
    saved_tool_message = next(
        message
        for message in checkpoint.messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "call_1"
    )

    assert summary.status == "resolved"
    assert "[compressed " in sent_tool_message["content"]
    assert "[compressed " not in saved_tool_message["content"]
    assert complete_output in saved_tool_message["content"]


def test_feature_snapshots_and_loop_guard_abort_balance_multi_call_turn(tmp_path):
    failure = lambda call: ToolOutcome(
        tool=call.name,
        ok=False,
        payload={"error": "failed"},
        decision="allow",
        error_type="not_found",
        retryable=True,
    )
    summary, _events, _llm = run_agent(
        tmp_path,
        [
            response(
                tool_calls=[
                    tool_call(name="read_file", arguments='{"path":"missing"}', call_id="call_1")
                ]
            ),
            response(
                tool_calls=[
                    tool_call(name="read_file", arguments='{"path":"missing"}', call_id="call_2")
                ]
            ),
            response(
                tool_calls=[
                    tool_call(name="read_file", arguments='{"path":"missing"}', call_id="call_3"),
                    tool_call(name="write_file", arguments='{"path":"x"}', call_id="call_4"),
                ]
            ),
        ],
        features=("loop_guard", "test_feedback"),
        checkpoint_dir=tmp_path / "cp",
        execute=failure,
    )

    checkpoint = CheckpointStore(tmp_path / "cp").load("run-123")

    assert summary.status == checkpoint.status == "gave_up"
    assert set(checkpoint.feature_state) == {"loop_guard", "test_feedback"}
    assert checkpoint.feature_state["loop_guard"]["nudges_used"] == 1
    assert checkpoint.feature_state["test_feedback"]["dirty"] is False
    assert any(
        message.get("role") == "tool"
        and message.get("tool_call_id") == "call_4"
        and "cancelled" in message.get("content", "")
        for message in checkpoint.messages
    )
    validate_messages_balanced(checkpoint.messages)


def test_no_checkpoint_store_preserves_hash_and_emits_no_checkpoint_events(tmp_path):
    base = RunConfig(task="task", workspace=tmp_path)
    configured = replace(base, checkpoint_dir=tmp_path / "cp")
    assert base.config_hash() == configured.config_hash()

    _summary, events, _llm = run_agent(
        tmp_path,
        [response(content="Done.")],
        checkpoint_dir=None,
    )

    assert not (tmp_path / "cp").exists()
    assert not any(event["type"] == "checkpoint_saved" for event in events)
