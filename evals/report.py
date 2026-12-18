"""Metrics and Markdown reports for one or more eval result files."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def compute_metrics(results: list[dict], trials: int = 1) -> dict:
    """Compute aggregate and multi-trial metrics from result records."""
    total = len(results)
    resolved = sum(bool(result.get("passed")) for result in results)
    costs = [
        float(result.get("estimated_cost_usd", 0.0) or 0.0) for result in results
    ]
    latencies = [
        float(
            result.get("wall_clock_s")
            if result.get("wall_clock_s") is not None
            else result.get("duration_s", 0.0)
        )
        for result in results
    ]
    task_trials: dict[str, dict[int, bool]] = defaultdict(dict)
    for result in results:
        task_trials[str(result.get("task_id", "unknown"))][
            int(result.get("trial_index", 1))
        ] = bool(result.get("passed"))

    failed_results = [result for result in results if not result.get("passed")]
    failure_counts: dict[str, int] = defaultdict(int)
    for result in failed_results:
        category = result.get("failure_category") or "unknown"
        failure_counts[str(category)] += 1

    metrics = {
        "total": total,
        "resolved": resolved,
        "pass_rate_pct": resolved / total * 100 if total else 0.0,
        "total_cost_usd": sum(costs),
        "cost_per_resolved_usd": sum(costs) / resolved if resolved else None,
        "p50_wall_clock_s": _percentile(latencies, 0.50),
        "p95_wall_clock_s": _percentile(latencies, 0.95),
        "mean_tool_calls": (
            sum(float(result.get("tool_calls", 0) or 0) for result in results)
            / total
            if total
            else 0.0
        ),
        "mean_turns": (
            sum(float(result.get("turns", 0) or 0) for result in results) / total
            if total
            else 0.0
        ),
        "failure_counts": dict(sorted(failure_counts.items())),
        "failed_results": failed_results,
    }

    if trials > 1:
        task_count = len(task_trials)
        solved_any = sum(any(outcomes.values()) for outcomes in task_trials.values())
        solved_all = sum(
            len(outcomes) == trials and all(outcomes.values())
            for outcomes in task_trials.values()
        )
        per_trial_rates = []
        for trial_index in range(1, trials + 1):
            per_trial_rates.append(
                sum(
                    outcomes.get(trial_index, False)
                    for outcomes in task_trials.values()
                )
                / task_count
                * 100
                if task_count
                else 0.0
            )
        metrics.update(
            {
                "pass_at_k_pct": solved_any / task_count * 100 if task_count else 0.0,
                "pass_all_k_pct": (
                    solved_all / task_count * 100 if task_count else 0.0
                ),
                "trial_pass_rate_min_pct": min(per_trial_rates, default=0.0),
                "trial_pass_rate_max_pct": max(per_trial_rates, default=0.0),
            }
        )
    return metrics


def _format_number(value: float | None, digits: int = 2) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _trace_link(result: dict) -> str:
    trace_path = result.get("trace_path")
    if not trace_path:
        return "N/A"
    target = Path(trace_path).expanduser().resolve().as_uri()
    return f"[trace](<{target}>)"


def render_report(document: dict) -> str:
    results = document.get("results", [])
    metadata = document.get("metadata", {})
    trials = int(metadata.get("trials", 1))
    metrics = compute_metrics(results, trials)

    lines = [
        "# Evaluation report",
        "",
        f"- Model: `{metadata.get('model', 'unknown')}`",
        f"- Commit: `{metadata.get('git_commit', 'unknown')}`",
        f"- Config hash: `{metadata.get('config_hash', 'unknown')}`",
        f"- Trials per task: {trials}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        (
            f"| Pass rate | {metrics['resolved']}/{metrics['total']} "
            f"({metrics['pass_rate_pct']:.1f}%) |"
        ),
        (
            f"| Total cost (all runs) | "
            f"${metrics['total_cost_usd']:.6f} |"
        ),
        (
            f"| Cost per resolved task | "
            f"{'$' + format(metrics['cost_per_resolved_usd'], '.6f') if metrics['cost_per_resolved_usd'] is not None else 'N/A'} |"
        ),
        f"| Wall-clock p50 | {_format_number(metrics['p50_wall_clock_s'])} s |",
        f"| Wall-clock p95 | {_format_number(metrics['p95_wall_clock_s'])} s |",
        f"| Mean tool calls per task trial | {metrics['mean_tool_calls']:.2f} |",
        f"| Mean turns per task trial | {metrics['mean_turns']:.2f} |",
    ]

    if trials > 1:
        lines.extend(
            [
                (
                    f"| pass@{trials} | "
                    f"{metrics['pass_at_k_pct']:.1f}% |"
                ),
                (
                    f"| pass^{trials} | "
                    f"{metrics['pass_all_k_pct']:.1f}% |"
                ),
                (
                    f"| Per-trial pass-rate range | "
                    f"{metrics['trial_pass_rate_min_pct']:.1f}-"
                    f"{metrics['trial_pass_rate_max_pct']:.1f}% |"
                ),
            ]
        )

    failed_total = len(metrics["failed_results"])
    lines.extend(["", "## Failure breakdown", ""])
    if metrics["failure_counts"]:
        lines.extend(
            [
                "| Category | Runs | Share of failed runs |",
                "| --- | ---: | ---: |",
            ]
        )
        for category, count in metrics["failure_counts"].items():
            share = count / failed_total * 100 if failed_total else 0.0
            lines.append(f"| {category} | {count} | {share:.1f}% |")
    else:
        lines.append("No failed runs.")

    lines.extend(["", "## Failed runs", ""])
    if metrics["failed_results"]:
        lines.extend(
            [
                "| Task | Trial | Failure | Trace |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for result in metrics["failed_results"]:
            lines.append(
                f"| {result.get('task_id', 'unknown')} | "
                f"{result.get('trial_index', 1)} | "
                f"{result.get('failure_category') or 'unknown'} | "
                f"{_trace_link(result)} |"
            )
    else:
        lines.append("No failed runs.")
    return "\n".join(lines) + "\n"


def _load_results(path: Path) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read results file {path}: {error}") from error
    if not isinstance(document, dict) or not isinstance(document.get("results"), list):
        raise ValueError(f"Results file {path} must contain a 'results' list.")
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output is not None and len(args.results_json) != 1:
        parser.error("--output can only be used with a single results file")

    rendered: list[str] = []
    try:
        for path in args.results_json:
            document = _load_results(path)
            report = render_report(document)
            output_path = (
                args.output
                if args.output is not None
                else path.expanduser().resolve().with_name("report.md")
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(report, encoding="utf-8")
            rendered.append(report)
    except (OSError, ValueError) as error:
        print(f"report error: {error}", file=sys.stderr)
        return 2
    print("\n".join(rendered), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
