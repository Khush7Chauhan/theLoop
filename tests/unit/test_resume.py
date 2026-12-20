from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from the_loop import cli
from the_loop.agent import Agent
from the_loop.config import RunConfig, load_config
from the_loop.llm.client import LLMResponse, ToolCall
from the_loop.observability.events import EventLogger
from the_loop.state.checkpoint import CheckpointError, CheckpointStore
from the_loop.tools.base import ToolResult
from the_loop.tools.registry import ToolOutcome


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def complete(self, messages, tools=None, tool_choice="auto"):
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


def make_config(tmp_path, *, features=(), max_turns=8, model="test/model"):
    return RunConfig(
        task="finish the task",
        workspace=tmp_path,
        checkpoint_dir=tmp_path / "checkpoints",
        features=frozenset(features),
        max_turns=max_turns,
        model=model,
    )


def run_agent(
    config,
    llm,
    trace_path,
    *,
    task=None,
    resume_from=None,
    allow_config_drift=False,
    execute=None,
):
    logger = EventLogger(trace_path)
    agent = Agent(
        llm_client=llm,
        tool_registry=ToolRegistry(execute),
        event_logger=logger,
        config=config,
        trace_path=str(trace_path),
    )
    try:
        if resume_from is not None and task is None:
            return agent.run(
                resume_from=resume_from,
                allow_config_drift=allow_config_drift,
            )
        return agent.run(
            task if task is not None else config.task,
            resume_from=resume_from,
            allow_config_drift=allow_config_drift,
        )
    finally:
        logger.close()


def read_events(trace_path):
    return [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_crash_and_resume_round_trip_appends_trace_and_cumulative_totals(tmp_path):
    config = make_config(tmp_path)
    trace_path = tmp_path / "run-123" / "trace.jsonl"
    checkpoint_dir = config.checkpoint_dir

    first = run_agent(
        config,
        ScriptedLLM(
            [
                response(
                    tool_calls=[tool_call(call_id="call_1")],
                    prompt_tokens=10,
                    completion_tokens=5,
                ),
                RuntimeError("model interrupted"),
            ]
        ),
        trace_path,
    )
    checkpoint = CheckpointStore(checkpoint_dir).load("run-123")
    assert first.status == checkpoint.status == "error"
    assert checkpoint.turn == 2
    assert checkpoint.tool_calls_used == 1
    assert checkpoint.prompt_tokens == 10
    assert checkpoint.completion_tokens == 5

    second = run_agent(
        config,
        ScriptedLLM(
            [response(content="Done.", prompt_tokens=20, completion_tokens=7)]
        ),
        trace_path,
        task="ignored conflicting prompt",
        resume_from="run-123",
    )
    events = read_events(trace_path)
    resumed = next(event for event in events if event["type"] == "run_resumed")
    assert resumed["run_id"] == "run-123"
    assert resumed["resumed_from_turn"] == 2
    assert resumed["previous_status"] == "error"
    assert resumed["config_drift"] is False
    assert events.index(resumed) > next(
        index for index, event in enumerate(events) if event["type"] == "llm_turn"
    )
    assert second.status == "resolved"
    assert second.turns == 3
    assert second.tool_calls == 1
    assert second.prompt_tokens == 30
    assert second.completion_tokens == 12
    assert [event["type"] for event in events].count("run_resumed") == 1
    assert CheckpointStore(checkpoint_dir).load("run-123").status == "resolved"


def test_budget_exceeded_resume_obeys_turn_cap_and_allows_raised_cap(tmp_path):
    trace_path = tmp_path / "run-budget" / "trace.jsonl"
    config = make_config(tmp_path, max_turns=1)
    first = run_agent(
        config,
        ScriptedLLM([response(tool_calls=[tool_call()])]),
        trace_path,
    )
    assert first.status == "budget_exceeded"

    unchanged_llm = ScriptedLLM([response(content="not called")])
    unchanged = run_agent(
        config,
        unchanged_llm,
        trace_path,
        resume_from="run-budget",
    )
    assert unchanged.status == "budget_exceeded"
    assert unchanged_llm.calls == 0

    raised_config = replace(config, max_turns=3)
    raised = run_agent(
        raised_config,
        ScriptedLLM([response(content="Done.", prompt_tokens=2, completion_tokens=3)]),
        trace_path,
        resume_from="run-budget",
        allow_config_drift=True,
    )
    assert raised.status == "resolved"
    assert raised.turns == 2
    assert raised.tool_calls == 1
    assert raised.prompt_tokens == 3
    assert raised.completion_tokens == 4
    resumed_events = [
        event for event in read_events(trace_path) if event["type"] == "run_resumed"
    ]
    assert [event["config_drift"] for event in resumed_events] == [False, True]


@pytest.mark.parametrize(
    "changed_config",
    [
        lambda config: replace(config, model="different/model"),
        lambda config: replace(config, features=frozenset({"loop_guard"})),
    ],
)
def test_config_drift_requires_opt_in_and_is_logged(tmp_path, changed_config):
    config = make_config(tmp_path)
    trace_path = tmp_path / "run-drift" / "trace.jsonl"
    run_agent(config, ScriptedLLM([RuntimeError("stop")]), trace_path)
    changed = changed_config(config)

    with pytest.raises(CheckpointError, match="allow-config-drift"):
        run_agent(
            changed,
            ScriptedLLM([response(content="Done.")]),
            trace_path,
            resume_from="run-drift",
        )

    summary = run_agent(
        changed,
        ScriptedLLM([response(content="Done.")]),
        trace_path,
        resume_from="run-drift",
        allow_config_drift=True,
    )
    assert summary.status == "resolved"
    assert next(
        event for event in read_events(trace_path) if event["type"] == "run_resumed"
    )["config_drift"] is True


def test_resolved_checkpoint_cannot_be_resumed(tmp_path):
    config = make_config(tmp_path)
    trace_path = tmp_path / "run-resolved" / "trace.jsonl"
    run_agent(config, ScriptedLLM([response(content="Done.")]), trace_path)

    llm = ScriptedLLM([response(content="must not run")])
    with pytest.raises(CheckpointError, match="already resolved"):
        run_agent(config, llm, trace_path, resume_from="run-resolved")
    assert llm.calls == 0


def test_test_feedback_state_is_restored_and_nudges_after_resume(tmp_path):
    config = make_config(tmp_path, features=("test_feedback",))
    trace_path = tmp_path / "run-feedback" / "trace.jsonl"

    run_agent(
        config,
        ScriptedLLM(
            [
                response(
                    tool_calls=[
                        tool_call("edit_file", '{"path":"file.py"}', "edit_1")
                    ]
                ),
                RuntimeError("stop after edit"),
            ]
        ),
        trace_path,
    )
    checkpoint = CheckpointStore(config.checkpoint_dir).load("run-feedback")
    assert checkpoint.feature_state["test_feedback"]["dirty"] is True

    summary = run_agent(
        config,
        ScriptedLLM(
            [
                response(content="Done."),
                response(
                    tool_calls=[tool_call("run_tests", "{}", "tests_1")]
                ),
                response(content="Done."),
            ]
        ),
        trace_path,
        resume_from="run-feedback",
    )
    events = read_events(trace_path)
    nudge_index = next(
        index for index, event in enumerate(events)
        if event["type"] == "test_feedback_nudge"
    )
    resumed_index = next(
        index for index, event in enumerate(events)
        if event["type"] == "run_resumed"
    )
    assert resumed_index < nudge_index
    assert summary.status == "resolved"


def test_loop_guard_nudge_budget_is_restored_after_crash(tmp_path):
    config = make_config(tmp_path, features=("loop_guard",))
    trace_path = tmp_path / "run-guard" / "trace.jsonl"

    def failed(call):
        return ToolOutcome(
            tool=call.name,
            ok=False,
            payload={"error": "missing"},
            decision="allow",
            error_type="not_found",
            retryable=True,
        )

    run_agent(
        config,
        ScriptedLLM(
            [
                response(
                    tool_calls=[
                        tool_call("read_file", '{"path":"missing"}', "read_1")
                    ]
                ),
                response(
                    tool_calls=[
                        tool_call("read_file", '{"path":"missing"}', "read_2")
                    ]
                ),
                RuntimeError("stop after nudge"),
            ]
        ),
        trace_path,
        execute=failed,
    )
    checkpoint = CheckpointStore(config.checkpoint_dir).load("run-guard")
    assert checkpoint.feature_state["loop_guard"]["nudges_used"] == 1

    summary = run_agent(
        config,
        ScriptedLLM(
            [
                response(
                    tool_calls=[
                        tool_call("read_file", '{"path":"missing"}', "read_3")
                    ]
                )
            ]
        ),
        trace_path,
        resume_from="run-guard",
        execute=failed,
    )
    assert summary.status == "gave_up"
    assert any(event["type"] == "loop_guard_abort" for event in read_events(trace_path))


def test_cli_accepts_resume_flags_without_task_and_rejects_bad_checkpoint(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    checkpoint_path = tmp_path / "saved.json"
    config = load_config(
        [
            "--resume",
            str(checkpoint_path),
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
            "--allow-config-drift",
        ]
    )
    assert config.task == ""
    assert config.resume == str(checkpoint_path)
    assert config.checkpoint_dir == (tmp_path / "checkpoints").resolve()
    assert config.allow_config_drift is True

    assert cli.main(["--resume", str(checkpoint_path)]) != 0
    assert "checkpoint error" in capsys.readouterr().err

    checkpoint_path.write_text("{", encoding="utf-8")
    assert cli.main(["--resume", str(checkpoint_path)]) != 0
    assert "Malformed checkpoint JSON" in capsys.readouterr().err


def test_config_hash_ignores_resume_options(tmp_path):
    config = make_config(tmp_path)
    configured = replace(
        config,
        checkpoint_dir=tmp_path / "other-checkpoints",
        resume="some-run",
        allow_config_drift=True,
    )
    assert configured.config_hash() == config.config_hash()


def test_checkpoint_messages_are_not_mutated_by_resume(tmp_path):
    config = make_config(tmp_path)
    trace_path = tmp_path / "run-copy" / "trace.jsonl"
    run_agent(config, ScriptedLLM([RuntimeError("stop")]), trace_path)
    checkpoint = CheckpointStore(config.checkpoint_dir).load("run-copy")
    original_messages = copy.deepcopy(checkpoint.messages)

    run_agent(
        config,
        ScriptedLLM([response(content="Done.")]),
        trace_path,
        resume_from=checkpoint,
    )
    assert checkpoint.messages == original_messages
