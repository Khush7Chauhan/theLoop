import json

import pytest

from the_loop.observability.replay import (
    build_replay,
    format_replay,
    format_replay_json,
    load_trace,
)


def _event(kind, **fields):
    return {"type": kind, **fields}


def test_build_replay_reads_turns_tools_features_and_run_summary():
    events = [
        _event("run_start", run_id="run-1", model="test-model"),
        _event("llm_turn", turn=1, prompt_tokens=4, completion_tokens=3),
        _event("tool_result", tool="read_file", ok=True, duration_ms=12),
        _event("loop_guard_nudge", reason="repeated action"),
        _event("checkpoint_saved", turn=1),
        _event("context_compressed", turn=2, compressed_count=2),
        _event("llm_turn", turn=2, prompt_tokens=5, completion_tokens=2),
        _event("test_feedback_nudge", reason="tests failed"),
        _event("checkpoint_saved", turn=2),
        _event(
            "run_end",
            status="resolved",
            prompt_tokens=9,
            completion_tokens=5,
            estimated_cost_usd=0.01,
        ),
    ]

    summary = build_replay(events, trace_path="trace.jsonl")

    assert summary.run_id == "run-1"
    assert summary.model == "test-model"
    assert summary.status == "resolved"
    assert len(summary.turns) == 2
    assert summary.turns[0].tool_calls[0]["tool"] == "read_file"
    assert summary.turns[0].tokens == 7
    assert summary.turns[0].feature_events[0]["type"] == "loop_guard_nudge"
    assert summary.turns[1].feature_events[0]["type"] == "context_compressed"
    assert summary.turns[1].feature_events[1]["type"] == "test_feedback_nudge"
    assert summary.turns[1].checkpoint_saved
    assert summary.total_tokens == 14
    assert summary.feature_counts == {
        "loop_guard_nudges": 1,
        "loop_guard_aborts": 0,
        "test_feedback_nudges": 1,
        "context_compressions": 1,
        "checkpoints_saved": 2,
    }


def test_resumed_trace_renders_segment_boundary():
    summary = build_replay(
        [
            _event("run_start", run_id="run-2", model="test-model"),
            _event("llm_turn", turn=1, prompt_tokens=1, completion_tokens=1),
            _event("error", error_type="RuntimeError", message="interrupted"),
            _event(
                "run_resumed",
                run_id="run-2",
                resumed_from_turn=1,
                previous_status="error",
                config_drift=True,
            ),
            _event("llm_turn", turn=2, prompt_tokens=1, completion_tokens=1),
            _event("run_end", status="resolved", estimated_cost_usd=0),
        ]
    )

    rendered = format_replay(summary)
    assert summary.segments == 2
    assert summary.resume_events == 1
    assert "Segment 2 (resumed)" in rendered
    assert "resumed_from_turn=1" in rendered
    assert "previous_status=error" in rendered
    assert "config_drift=True" in rendered


def test_corrupt_trailing_line_marks_trace_incomplete_and_warns(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text(
        '{"type":"llm_turn","turn":1,"prompt_tokens":2,"completion_tokens":1}\n'
        '{"type":"run_start"}\n'
        '{"type":"llm_turn"',
        encoding="utf-8",
    )

    events, skipped = load_trace(trace_path)
    summary = build_replay(events, trace_path=str(trace_path), skipped_lines=skipped)

    assert skipped == 1
    assert summary.status == "incomplete"
    assert "WARNING: skipped 1" in format_replay(summary)


def test_filters_errors_and_preview_truncation():
    large_args = {"text": "x" * 400}
    summary = build_replay(
        [
            _event("llm_turn", turn=1, prompt_tokens=1, completion_tokens=1),
            _event("tool_result", turn=1, tool="read_file", ok=True),
            _event("llm_turn", turn=2, prompt_tokens=1, completion_tokens=1),
            _event(
                "tool_call",
                turn=2,
                tool="write_file",
                arguments=large_args,
                output="y" * 400,
            ),
            _event(
                "tool_result",
                turn=2,
                tool="write_file",
                ok=False,
                error_type="PermissionError",
                duration_ms=8,
            ),
            _event("loop_guard_abort", turn=3, reason="limit reached"),
            _event("policy_decision", turn=4, tool="run_shell", decision="deny"),
        ]
    )

    selected = format_replay(summary, turn=2)
    assert "Turn 2" in selected
    assert "Turn 1" not in selected
    assert "Turn 3" not in selected

    errors = format_replay(summary, errors_only=True)
    assert "Turn 1" not in errors
    assert "Turn 2" in errors
    assert "Turn 3" in errors
    assert "Turn 4" in errors

    normal = format_replay(summary)
    verbose = format_replay(summary, verbose=True)
    assert "[truncated]" in normal
    assert "x" * 200 not in normal
    assert "x" * 200 in verbose


def test_json_output_is_deterministic_and_filters_turns():
    summary = build_replay(
        [
            _event("llm_turn", turn=1, prompt_tokens=2, completion_tokens=1),
            _event("llm_turn", turn=2, prompt_tokens=3, completion_tokens=1),
            _event("run_end", status="resolved"),
        ]
    )

    rendered = format_replay_json(summary, turn=2)
    decoded = json.loads(rendered)
    assert [turn["turn"] for turn in decoded["turns"]] == [2]
    assert decoded["total_tokens"] == 7
    assert rendered == format_replay_json(summary, turn=2)
    assert format_replay(summary, turn=9).endswith("No matching turns.")


def test_load_trace_skips_blank_malformed_and_non_object_lines(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text(' \n{"type":"run_start"}\n[]\nnot-json\n', encoding="utf-8")

    events, skipped = load_trace(trace_path)

    assert events == [{"type": "run_start"}]
    assert skipped == 2


def test_cli_replay_is_offline_and_reports_missing_file(tmp_path, monkeypatch, capsys):
    from the_loop import cli

    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text('{"type":"run_end","status":"resolved"}\n', encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LOOP_API_KEY", raising=False)

    assert cli.main(["replay", str(trace_path)]) == 0
    assert "status: resolved" in capsys.readouterr().out

    assert cli.main(["replay", str(tmp_path / "missing.jsonl")]) != 0
    assert "replay error" in capsys.readouterr().err


def test_cli_replay_does_not_change_normal_argument_parsing(monkeypatch, tmp_path):
    from the_loop import cli

    captured = {}

    def fake_load_config(argv):
        captured["argv"] = argv
        raise RuntimeError("stop after parse")

    monkeypatch.setattr(cli, "load_config", fake_load_config)

    with pytest.raises(RuntimeError, match="stop after parse"):
        cli.main(
            [
                "--workspace",
                str(tmp_path),
                "--features",
                "compression",
                "--resume",
                "checkpoint-id",
            ]
        )
    assert captured["argv"] == [
        "--workspace",
        str(tmp_path),
        "--features",
        "compression",
        "--resume",
        "checkpoint-id",
    ]
