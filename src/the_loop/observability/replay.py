"""Offline inspection helpers for append-only agent traces."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class TurnRecord:
    segment: int
    turn: int
    events: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    policy_denials: int
    feature_events: list[dict[str, Any]]
    checkpoint_saved: bool
    has_error: bool
    tokens: int


@dataclass
class ReplaySummary:
    trace_path: str
    run_id: str | None
    model: str | None
    features: list[str]
    status: str | None
    segments: int
    resume_events: int
    total_events: int
    skipped_lines: int
    turns: list[TurnRecord]
    total_tool_calls: int
    failed_tool_calls: int
    policy_denials: int
    feature_counts: dict[str, int]
    total_tokens: int
    estimated_cost_usd: float | None


_FEATURE_EVENT_TYPES = {
    "loop_guard_nudge",
    "loop_guard_abort",
    "test_feedback_nudge",
    "context_compressed",
}
_FEATURE_COUNT_KEYS = {
    "loop_guard_nudge": "loop_guard_nudges",
    "loop_guard_abort": "loop_guard_aborts",
    "test_feedback_nudge": "test_feedback_nudges",
    "context_compressed": "context_compressions",
    "checkpoint_saved": "checkpoints_saved",
}


def load_trace(trace_path: Path) -> tuple[list[dict[str, Any]], int]:
    """Load valid JSON objects from a JSONL trace and count skipped lines."""
    path = Path(trace_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trace file does not exist or is not a file: {path}")

    events: list[dict[str, Any]] = []
    skipped_lines = 0
    with path.open("r", encoding="utf-8") as trace_file:
        for line in trace_file:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                skipped_lines += 1
                continue
            if not isinstance(event, dict):
                skipped_lines += 1
                continue
            events.append(event)
    return events, skipped_lines


def _event_type(event: dict[str, Any]) -> str:
    return str(event.get("type", ""))


def _int_field(event: dict[str, Any], key: str) -> int:
    value = event.get(key, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _compact(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
        return json.dumps(decoded, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    try:
        return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _tool_name(event: dict[str, Any]) -> str:
    return str(event.get("tool", event.get("name", "unknown")))


def _record_is_error(record: TurnRecord) -> bool:
    return (
        record.has_error
        or record.policy_denials > 0
        or any(
            _event_type(event)
            in {"loop_guard_nudge", "loop_guard_abort", "test_feedback_nudge"}
            for event in record.feature_events
        )
    )


def _filtered_turns(
    summary: ReplaySummary,
    *,
    turn: int | None,
    errors_only: bool,
) -> list[TurnRecord]:
    selected = summary.turns
    if turn is not None:
        selected = [record for record in selected if record.turn == turn]
    if errors_only:
        selected = [record for record in selected if _record_is_error(record)]
    return selected


def build_replay(
    events: list[dict[str, Any]],
    *,
    trace_path: str = "",
    skipped_lines: int = 0,
) -> ReplaySummary:
    """Build ordered segment and turn records without invoking runtime services."""
    records: dict[tuple[int, int], TurnRecord] = {}
    segment = 0
    current_turn = 1
    latest_turn_by_segment: dict[int, int] = {}
    run_id: str | None = None
    model: str | None = None
    features: list[str] = []
    status: str | None = None
    estimated_cost_usd: float | None = None
    resume_events = 0
    feature_counts = {key: 0 for key in _FEATURE_COUNT_KEYS.values()}
    total_tokens = 0

    def get_record(record_segment: int, record_turn: int) -> TurnRecord:
        key = (record_segment, record_turn)
        if key not in records:
            records[key] = TurnRecord(
                segment=record_segment,
                turn=record_turn,
                events=[],
                tool_calls=[],
                policy_denials=0,
                feature_events=[],
                checkpoint_saved=False,
                has_error=False,
                tokens=0,
            )
        return records[key]

    for event in events:
        kind = _event_type(event)
        if kind in {"run_start", "run_resumed", "checkpoint_saved"}:
            event_run_id = event.get("run_id")
            if isinstance(event_run_id, str) and event_run_id:
                run_id = event_run_id
        if kind in {"run_start", "run_resumed"}:
            event_model = event.get("model")
            if isinstance(event_model, str) and event_model:
                model = event_model
            raw_features = event.get("features")
            if isinstance(raw_features, str):
                raw_features = raw_features.split(",")
            if isinstance(raw_features, (list, tuple, set)):
                ordered_features = sorted(raw_features) if isinstance(raw_features, set) else raw_features
                for feature in ordered_features:
                    if isinstance(feature, str) and feature and feature not in features:
                        features.append(feature)

        if kind == "run_resumed":
            segment += 1
            resume_events += 1
            resumed_from = _int_field(event, "resumed_from_turn")
            current_turn = resumed_from + 1
            get_record(segment, current_turn).events.append(event)
            continue

        if kind == "run_end":
            end_status = event.get("status")
            if isinstance(end_status, str):
                status = end_status
            cost = event.get("estimated_cost_usd")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                estimated_cost_usd = float(cost)
            continue

        if kind == "run_start":
            continue

        explicit_turn = event.get("turn")
        if isinstance(explicit_turn, int) and not isinstance(explicit_turn, bool):
            event_turn = explicit_turn
            if kind == "llm_turn":
                current_turn = event_turn
        elif kind == "context_compressed":
            event_turn = max(current_turn, latest_turn_by_segment.get(segment, 0) + 1)
        else:
            event_turn = current_turn

        record = get_record(segment, event_turn)
        latest_turn_by_segment[segment] = max(
            latest_turn_by_segment.get(segment, 0), event_turn
        )
        record.events.append(event)

        if kind == "llm_turn":
            token_count = _int_field(event, "prompt_tokens") + _int_field(
                event, "completion_tokens"
            )
            record.tokens += token_count
            total_tokens += token_count

        if kind == "policy_decision" and str(event.get("decision", "")).lower() in {
            "deny",
            "denied",
        }:
            record.policy_denials += 1

        if kind in _FEATURE_EVENT_TYPES:
            record.feature_events.append(event)
            feature_counts[_FEATURE_COUNT_KEYS[kind]] += 1
            feature_name = {
                "loop_guard_nudge": "loop_guard",
                "loop_guard_abort": "loop_guard",
                "test_feedback_nudge": "test_feedback",
                "context_compressed": "compression",
            }[kind]
            if feature_name not in features:
                features.append(feature_name)

        if kind == "checkpoint_saved":
            record.checkpoint_saved = True
            feature_counts["checkpoints_saved"] += 1

        if kind == "error":
            record.has_error = True

        if kind == "tool_call":
            tool_call = {
                "tool": _tool_name(event),
                "ok": None,
                "error_type": None,
                "duration_ms": None,
                "arguments_preview": _compact(
                    event.get("arguments", event.get("args"))
                ),
                "output_preview": _compact(event.get("output", event.get("result"))),
            }
            if event.get("tool_call_id") is not None:
                tool_call["tool_call_id"] = event["tool_call_id"]
            record.tool_calls.append(tool_call)

        if kind == "tool_result":
            call_id = event.get("tool_call_id")
            matched = None
            for candidate in reversed(record.tool_calls):
                if candidate.get("ok") is not None:
                    continue
                if call_id is not None and candidate.get("tool_call_id") == call_id:
                    matched = candidate
                    break
                if call_id is None and candidate.get("tool") == _tool_name(event):
                    matched = candidate
                    break
            if matched is None:
                matched = {
                    "tool": _tool_name(event),
                    "arguments_preview": "",
                    "output_preview": "",
                }
                record.tool_calls.append(matched)
            matched.update(
                {
                    "ok": event.get("ok"),
                    "error_type": event.get("error_type"),
                    "duration_ms": event.get("duration_ms"),
                }
            )
            if event.get("output") is not None or event.get("payload") is not None:
                matched["output_preview"] = _compact(
                    event.get("output", event.get("payload"))
                )
            if event.get("ok") is False:
                record.has_error = True

    ordered_records = sorted(
        records.values(), key=lambda record: (record.segment, record.turn)
    )
    if not events:
        status = "incomplete"
    elif status is None:
        status = "incomplete"

    return ReplaySummary(
        trace_path=trace_path,
        run_id=run_id,
        model=model,
        features=features,
        status=status,
        segments=segment + 1 if events else 0,
        resume_events=resume_events,
        total_events=len(events),
        skipped_lines=skipped_lines,
        turns=ordered_records,
        total_tool_calls=sum(len(record.tool_calls) for record in ordered_records),
        failed_tool_calls=sum(
            1
            for record in ordered_records
            for call in record.tool_calls
            if call.get("ok") is False
        ),
        policy_denials=sum(record.policy_denials for record in ordered_records),
        feature_counts=feature_counts,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd,
    )


def _display(value: Any, *, limit: int, verbose: bool) -> str:
    text = str(value or "")
    if not text:
        return ""
    if verbose or len(text) <= limit:
        return text
    return text[:limit] + "... [truncated]"


def _format_turn(record: TurnRecord, *, verbose: bool) -> list[str]:
    lines = [f"  Turn {record.turn}"]
    for call in record.tool_calls:
        result = "OK" if call.get("ok") is True else (
            "FAIL" if call.get("ok") is False else "PENDING"
        )
        details = [result, str(call.get("tool", "unknown"))]
        if call.get("error_type"):
            details.append(f"error_type={call['error_type']}")
        if call.get("duration_ms") is not None:
            details.append(f"duration_ms={call['duration_ms']}")
        lines.append("    Tool: " + " ".join(details))
        arguments = _display(
            call.get("arguments_preview", ""), limit=160, verbose=verbose
        )
        output = _display(call.get("output_preview", ""), limit=160, verbose=verbose)
        if arguments:
            lines.append(f"      Args: {arguments}")
        if output:
            lines.append(f"      Output: {output}")
    if record.policy_denials:
        lines.append(f"    Policy denials: {record.policy_denials}")
    for event in record.feature_events:
        kind = _event_type(event)
        if kind == "context_compressed":
            detail = f"compressed_count={event.get('compressed_count', 0)}"
        else:
            detail = str(event.get("reason", "")).strip()
        lines.append(f"    Feature: {kind}" + (f" ({detail})" if detail else ""))
    if record.checkpoint_saved:
        lines.append("    Checkpoint: saved")
    if record.has_error and not any(
        _event_type(event) == "error" for event in record.events
    ) and not any(call.get("ok") is False for call in record.tool_calls):
        lines.append("    Error: reported")
    return lines


def format_replay(
    summary: ReplaySummary,
    *,
    turn: int | None = None,
    errors_only: bool = False,
    verbose: bool = False,
) -> str:
    """Render a plain-text summary and the selected turn timeline."""
    cost = (
        "unknown"
        if summary.estimated_cost_usd is None
        else f"${summary.estimated_cost_usd:.6f}"
    )
    lines = [
        "Trace Replay",
        "============",
        f"run_id: {summary.run_id or 'unknown'}",
        f"model: {summary.model or 'unknown'}",
        f"features: {', '.join(summary.features) if summary.features else 'none recorded'}",
        f"status: {summary.status or 'unknown'}",
        f"segments: {summary.segments}",
    ]
    if summary.resume_events:
        lines.append(f"resume_events: {summary.resume_events}")
    lines.extend(
        [
            f"total_turns: {len(summary.turns)}",
            f"total_tool_calls: {summary.total_tool_calls}",
            f"failed_tool_calls: {summary.failed_tool_calls}",
            f"policy_denials: {summary.policy_denials}",
            f"total_tokens: {summary.total_tokens}",
            f"estimated_cost_usd: {cost}",
        ]
    )
    if summary.skipped_lines:
        lines.append(
            f"WARNING: skipped {summary.skipped_lines} malformed or non-object line(s)."
        )
    lines.append("")

    selected = _filtered_turns(summary, turn=turn, errors_only=errors_only)
    if not selected:
        lines.append("No matching turns.")
        return "\n".join(lines)

    previous_segment = None
    for record in selected:
        if record.segment != previous_segment:
            if record.segment > 0:
                boundary = next(
                    (
                        event
                        for event in record.events
                        if _event_type(event) == "run_resumed"
                    ),
                    {},
                )
                lines.extend(
                    [
                        "",
                        (
                            f"--- Segment {record.segment + 1} (resumed) "
                            f"resumed_from_turn={boundary.get('resumed_from_turn', 'unknown')} "
                            f"previous_status={boundary.get('previous_status', 'unknown')} "
                            f"config_drift={boundary.get('config_drift', 'unknown')} ---"
                        ),
                    ]
                )
            else:
                lines.append(f"--- Segment {record.segment + 1} ---")
            previous_segment = record.segment
        lines.extend(_format_turn(record, verbose=verbose))
    return "\n".join(lines)


def format_replay_json(
    summary: ReplaySummary,
    *,
    turn: int | None = None,
    errors_only: bool = False,
) -> str:
    """Return deterministic JSON with only the requested turns."""
    data = asdict(summary)
    data["turns"] = [
        asdict(record)
        for record in _filtered_turns(summary, turn=turn, errors_only=errors_only)
    ]
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True)


def _run_replay_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Replay an offline agent trace.")
    parser.add_argument("trace_path", help="Path to a JSONL trace file.")
    parser.add_argument("--turn", type=int, default=None, help="Show only turn N.")
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Show only turns with errors, denials, or nudges/aborts.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show full tool argument/output previews."
    )
    parser.add_argument("--json", action="store_true", help="Write summary JSON.")
    args = parser.parse_args(argv)
    try:
        events, skipped_lines = load_trace(Path(args.trace_path))
        summary = build_replay(
            events, trace_path=args.trace_path, skipped_lines=skipped_lines
        )
    except (OSError, UnicodeError) as error:
        print(
            f"replay error: could not read trace {args.trace_path}: {error}",
            file=sys.stderr,
        )
        return 1

    if args.json:
        print(
            format_replay_json(
                summary, turn=args.turn, errors_only=args.errors_only
            )
        )
    else:
        print(
            format_replay(
                summary,
                turn=args.turn,
                errors_only=args.errors_only,
                verbose=args.verbose,
            )
        )
    return 0
