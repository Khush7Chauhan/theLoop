import json

from evals.taxonomy import (
    classify_failure,
    load_trace_events,
    summarize_feature_signals,
)


def failed(**overrides):
    result = {
        "passed": False,
        "summary_status": "gave_up",
        "hidden_tests_passed": 0,
        "hidden_tests_total": 1,
        "hidden_tests_failed": 1,
    }
    result.update(overrides)
    return result


def test_passed_category():
    assert classify_failure({"passed": True}) == (
        "passed",
        "hidden_tests_passed",
    )


def test_agent_error_category():
    assert classify_failure(failed(summary_status="error"))[0] == "agent_error"
    assert classify_failure(failed(grading_error="sandbox unavailable"))[0] == "agent_error"


def test_loop_abort_category():
    events = [{"type": "loop_guard_abort", "reason": "repeat"}]
    assert classify_failure(failed(), events)[0] == "loop_abort"


def test_budget_exceeded_category():
    assert classify_failure(failed(summary_status="budget_exceeded"))[0] == "budget_exceeded"


def test_policy_denial_category():
    assert classify_failure(
        failed(),
        [{"type": "policy_decision", "decision": "deny"}],
    )[0] == "policy_denial"


def test_wrong_edit_category():
    events = [
        {"type": "tool_result", "tool": "edit_file", "ok": True},
    ]
    assert classify_failure(failed(), events)[0] == "wrong_edit"


def test_failed_edit_attempt_is_wrong_edit():
    events = [
        {"type": "tool_result", "tool": "edit_file", "ok": False},
    ]
    assert classify_failure(failed(), events)[0] == "wrong_edit"


def test_no_edit_category():
    assert classify_failure(failed(), [])[0] == "no_edit"


def test_tests_failed_fallback():
    assert classify_failure(
        {
            "passed": False,
            "summary_status": "resolved",
        },
        [{"type": "run_end", "status": "resolved"}],
    )[0] == "tests_failed"


def test_agent_error_precedes_all_signals():
    events = [
        {"type": "loop_guard_abort"},
        {"type": "policy_decision", "decision": "deny"},
        {"type": "tool_result", "tool": "edit_file", "ok": True},
    ]
    assert classify_failure(failed(summary_status="error"), events)[0] == "agent_error"


def test_loop_abort_precedes_policy_and_budget():
    events = [
        {"type": "policy_decision", "decision": "deny"},
        {"type": "loop_guard_abort"},
    ]
    assert classify_failure(
        failed(summary_status="budget_exceeded"),
        events,
    )[0] == "loop_abort"


def test_load_trace_events_missing_empty_and_corrupt(tmp_path):
    assert load_trace_events(None) == []
    assert load_trace_events(tmp_path / "missing.jsonl") == []

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert load_trace_events(empty) == []

    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text(
        "\n".join(["{bad json", "", json.dumps({"type": "run_end"})]),
        encoding="utf-8",
    )
    assert load_trace_events(corrupt) == [{"type": "run_end"}]


def test_summarize_feature_signals_counts_mixed_events():
    events = [
        {"type": "loop_guard_nudge"},
        {"type": "loop_guard_nudge"},
        {"type": "loop_guard_abort"},
        {"type": "test_feedback_nudge"},
        {"type": "context_compressed"},
        {"type": "context_compressed"},
        {"type": "policy_decision", "decision": "deny"},
        {"type": "tool_result", "error_type": "denied"},
    ]
    assert summarize_feature_signals(events) == {
        "loop_guard_nudges": 2,
        "loop_guard_aborts": 1,
        "test_feedback_nudges": 1,
        "context_compressions": 2,
        "policy_denials": 2,
    }
