"""Deterministic failure classification and feature telemetry for eval traces."""

from __future__ import annotations

import json
from pathlib import Path


FAILURE_CATEGORIES = (
    "agent_error",
    "loop_abort",
    "budget_exceeded",
    "policy_denial",
    "wrong_edit",
    "no_edit",
    "tests_failed",
)


def load_trace_events(trace_path: Path | str | None) -> list[dict]:
    """Read one JSON object per line, skipping missing or corrupt lines."""
    if trace_path is None:
        return []
    path = Path(trace_path).expanduser()
    if not path.is_file():
        return []

    events: list[dict] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(event, dict):
                    events.append(event)
    except (OSError, UnicodeDecodeError):
        return []
    return events


def _hidden_tests_failed(task_result: dict) -> bool:
    if task_result.get("hidden_tests_failed") is not None:
        try:
            if int(task_result["hidden_tests_failed"]) > 0:
                return True
        except (TypeError, ValueError):
            pass
    if task_result.get("hidden_tests_errors") is not None:
        try:
            if int(task_result["hidden_tests_errors"]) > 0:
                return True
        except (TypeError, ValueError):
            pass
    return (
        task_result.get("grading_error") is not None
        or bool(task_result.get("hidden_tests_failed"))
        or bool(task_result.get("hidden_tests_errors"))
    )


def classify_failure(task_result: dict, events: list[dict] | None = None) -> tuple[str, str]:
    """Classify a failed task trial using a stable precedence order."""
    if bool(task_result.get("passed")):
        return "passed", "hidden_tests_passed"

    if events is None:
        events = load_trace_events(task_result.get("trace_path"))

    summary_status = task_result.get("summary_status")
    summary_status = str(summary_status).strip().lower() if summary_status is not None else None
    summary_missing = "summary_status" not in task_result and "summary_path" not in task_result
    if summary_missing or summary_status == "error":
        return "agent_error", "summary_missing" if summary_missing else "summary_status_error"

    error = str(task_result.get("error") or "").strip()
    grading_error = task_result.get("grading_error")
    infrastructure_error = bool(task_result.get("grading_error"))
    if grading_error and "not graded" not in str(grading_error).lower():
        infrastructure_error = True
    if error:
        lowered = error.casefold()
        infrastructure_markers = (
            "docker",
            "sandbox",
            "grading",
            "harness",
            "could not start agent",
            "invalid summary",
            "invalid cache",
            "trace",
        )
        infrastructure_error = infrastructure_error or any(
            marker in lowered for marker in infrastructure_markers
        )
    if infrastructure_error:
        return "agent_error", "infrastructure_error"

    if any(event.get("type") == "loop_guard_abort" for event in events):
        return "loop_abort", "loop_guard_abort"

    if summary_status == "budget_exceeded" or bool(task_result.get("agent_timed_out")):
        return "budget_exceeded", "summary_status_budget_exceeded"

    policy_denied = any(
        event.get("type") == "policy_decision" and event.get("decision") == "deny"
        for event in events
    )
    policy_denied = policy_denied or any(
        event.get("type") == "tool_result" and event.get("error_type") == "denied"
        for event in events
    )
    if policy_denied:
        return "policy_denial", "policy_decision_or_tool_denial"

    hidden_failed = (
        bool(task_result.get("hidden_tests_failed"))
        or bool(task_result.get("hidden_tests_errors"))
        or (
            int(task_result.get("hidden_tests_passed", 0) or 0)
            < int(task_result.get("hidden_tests_total", 0) or 0)
        )
        or _hidden_tests_failed(task_result)
    )

    successful_mutation = False
    failed_edit_attempt = False
    edit_attempt = False
    for event in events:
        if event.get("type") != "tool_result":
            continue
        tool = str(event.get("tool") or "").strip().lower()
        if tool not in {"edit_file", "write_file"}:
            continue
        edit_attempt = True
        if event.get("ok") is True:
            successful_mutation = True
        if tool == "edit_file" and event.get("ok") is not True:
            failed_edit_attempt = True

    if hidden_failed and (successful_mutation or failed_edit_attempt):
        return "wrong_edit", "mutating_edit_attempt_with_hidden_test_failure"

    if hidden_failed and not successful_mutation and not failed_edit_attempt:
        return "no_edit", "no_mutating_edit_attempt_with_hidden_test_failure"

    if hidden_failed:
        return "tests_failed", "hidden_tests_failed"

    return "tests_failed", "hidden_tests_failed"


def summarize_feature_signals(events: list[dict]) -> dict[str, int]:
    """Count the feature telemetry events relevant to ablation reports."""
    counts = {
        "loop_guard_nudges": 0,
        "loop_guard_aborts": 0,
        "test_feedback_nudges": 0,
        "context_compressions": 0,
        "policy_denials": 0,
    }
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "loop_guard_nudge":
            counts["loop_guard_nudges"] += 1
        elif event_type == "loop_guard_abort":
            counts["loop_guard_aborts"] += 1
        elif event_type == "test_feedback_nudge":
            counts["test_feedback_nudges"] += 1
        elif event_type == "context_compressed":
            counts["context_compressions"] += 1
        elif event_type == "policy_decision" and event.get("decision") == "deny":
            counts["policy_denials"] += 1
        elif event_type == "tool_result" and event.get("error_type") == "denied":
            counts["policy_denials"] += 1
    return counts
