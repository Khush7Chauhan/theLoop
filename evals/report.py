"""Metrics and Markdown reports for one or more eval result files."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from evals.taxonomy import (
    FAILURE_CATEGORIES,
    classify_failure,
    load_trace_events,
    summarize_feature_signals,
)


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
    tampering_count = sum(
        1
        for result in results
        if isinstance(result.get("diff_hygiene"), dict)
        and bool(result["diff_hygiene"].get("tampered_visible_tests", False))
    )
    failure_counts: dict[str, int] = defaultdict(int)
    for result in failed_results:
        category, _reason = classify_failure(result)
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
        "test_tampering_count": tampering_count,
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
        f"| Test Tampering | {metrics['test_tampering_count']} |",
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
                f"{classify_failure(result)[0]} | "
                f"{_trace_link(result)} |"
            )
    else:
        lines.append("No failed runs.")
    return "\n".join(lines) + "\n"


def _config_label(document: dict, path: Path | None = None) -> str:
    metadata = document.get("metadata", {}) if isinstance(document, dict) else {}
    config = metadata.get("config", {}) if isinstance(metadata, dict) else {}
    eval_config = config.get("eval_config", {}) if isinstance(config, dict) else {}
    if isinstance(eval_config, dict) and eval_config.get("name"):
        return str(eval_config["name"])
    if path is not None:
        return path.parent.name
    return str(metadata.get("name", "unknown"))


def _config_features(document: dict) -> list[str]:
    metadata = document.get("metadata", {}) if isinstance(document, dict) else {}
    config = metadata.get("config", {}) if isinstance(metadata, dict) else {}
    eval_config = config.get("eval_config", {}) if isinstance(config, dict) else {}
    features = eval_config.get("features", []) if isinstance(eval_config, dict) else []
    return [str(feature) for feature in features] if isinstance(features, list) else []


def _prompt_tokens(result: dict) -> int:
    for key in ("prompt_tokens", "mean_prompt_tokens"):
        value = result.get(key)
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                pass

    summary_path = result.get("summary_path")
    if summary_path:
        try:
            summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
            if isinstance(summary, dict) and summary.get("prompt_tokens") is not None:
                return max(0, int(summary["prompt_tokens"]))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    events = load_trace_events(result.get("trace_path"))
    return sum(
        int(event.get("prompt_tokens") or 0)
        for event in events
        if event.get("type") == "llm_turn"
    )


def _comparison_metrics(document: dict) -> dict:
    results = document.get("results", []) if isinstance(document, dict) else []
    metrics = compute_metrics(results, int(document.get("metadata", {}).get("trials", 1)))
    prompt_values = [_prompt_tokens(result) for result in results]
    mean_prompt = (
        sum(prompt_values) / len(prompt_values) if prompt_values else 0.0
    )
    taxonomy_counts: dict[str, int] = defaultdict(int)
    feature_counts = {
        "loop_guard_nudges": 0,
        "loop_guard_aborts": 0,
        "test_feedback_nudges": 0,
        "context_compressions": 0,
        "policy_denials": 0,
    }
    for result in results:
        if not result.get("passed"):
            category, _reason = classify_failure(result)
            taxonomy_counts[category] += 1
        events = load_trace_events(result.get("trace_path"))
        for key, count in summarize_feature_signals(events).items():
            feature_counts[key] += count

    top_failure = "N/A"
    if taxonomy_counts:
        top_failure = min(
            taxonomy_counts,
            key=lambda category: (
                -taxonomy_counts[category],
                FAILURE_CATEGORIES.index(category)
                if category in FAILURE_CATEGORIES
                else len(FAILURE_CATEGORIES),
            ),
        )
    return {
        "metrics": metrics,
        "mean_prompt_tokens": mean_prompt,
        "taxonomy_counts": dict(taxonomy_counts),
        "feature_counts": feature_counts,
        "top_failure": top_failure,
    }


def render_comparison(
    documents: list[dict],
    paths: list[Path] | None = None,
    baseline_index: int = 0,
) -> str:
    """Render 2+ result documents as a side-by-side Markdown comparison."""
    if len(documents) < 2:
        raise ValueError("Comparison mode requires at least two results files.")
    if not 0 <= baseline_index < len(documents):
        raise ValueError("baseline_index is out of range.")
    if paths is None:
        paths = [None] * len(documents)
    elif len(paths) != len(documents):
        raise ValueError("paths must have the same length as documents.")

    prepared = [_comparison_metrics(document) for document in documents]
    baseline = prepared[baseline_index]
    baseline_pass_rate = baseline["metrics"]["pass_rate_pct"]
    baseline_prompt = baseline["mean_prompt_tokens"]

    lines = [
        "# Ablation comparison",
        "",
        "## Side-by-Side Comparison Table",
        "",
        "| Config | Features | Pass Rate (Δ vs Base) | Cost/Resolved | Mean Prompt Tokens (Δ%) | p95 Latency (s) | Mean Tool Calls | Test Tampering | Top Failure Mode |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for index, (document, path, item) in enumerate(
        zip(documents, paths, prepared)
    ):
        metrics = item["metrics"]
        pass_rate = metrics["pass_rate_pct"]
        pass_delta = pass_rate - baseline_pass_rate
        if index == baseline_index:
            pass_delta_text = "+0.0 pp"
        else:
            pass_delta_text = f"{pass_delta:+.1f} pp"

        cost = metrics["cost_per_resolved_usd"]
        cost_text = "N/A" if cost is None else f"${cost:.6f}"
        prompt = item["mean_prompt_tokens"]
        if baseline_prompt == 0:
            prompt_delta_text = "N/A"
        elif index == baseline_index:
            prompt_delta_text = "+0.0%"
        else:
            prompt_delta = (prompt - baseline_prompt) / baseline_prompt * 100
            prompt_delta_text = f"{prompt_delta:+.1f}%"

        p95 = metrics["p95_wall_clock_s"]
        p95_text = "N/A" if p95 is None else f"{p95:.2f}"
        features = _config_features(document)
        features_text = ", ".join(features) if features else "none"
        label = _config_label(document, path)
        lines.append(
            f"| {label} | {features_text} | "
            f"{metrics['resolved']}/{metrics['total']} ({pass_rate:.1f}%, {pass_delta_text}) | "
            f"{cost_text} | {prompt:.1f} ({prompt_delta_text}) | "
            f"{p95_text} | {metrics['mean_tool_calls']:.2f} | "
            f"{metrics['test_tampering_count']} | {item['top_failure']} |"
        )

    lines.extend(
        [
            "",
            "## Failure Taxonomy Matrix",
            "",
        ]
    )
    category_columns = " | ".join(FAILURE_CATEGORIES)
    lines.append(f"| Config | {category_columns} |")
    lines.append("| --- | " + " | ".join("---:" for _category in FAILURE_CATEGORIES) + " |")
    for document, path, item in zip(documents, paths, prepared):
        counts = item["taxonomy_counts"]
        label = _config_label(document, path)
        values = " | ".join(str(counts.get(category, 0)) for category in FAILURE_CATEGORIES)
        lines.append(f"| {label} | {values} |")

    lines.extend(
        [
            "",
            "## Feature Telemetry Summary",
            "",
            "| Config | loop_guard nudges | loop_guard aborts | test_feedback nudges | context compressions | policy denials |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for document, path, item in zip(documents, paths, prepared):
        counts = item["feature_counts"]
        label = _config_label(document, path)
        lines.append(
            f"| {label} | {counts['loop_guard_nudges']} | "
            f"{counts['loop_guard_aborts']} | {counts['test_feedback_nudges']} | "
            f"{counts['context_compressions']} | {counts['policy_denials']} |"
        )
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
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Results file to use as the baseline in multi-file mode.",
    )
    args = parser.parse_args(argv)
    if args.baseline is not None and len(args.results_json) < 2:
        parser.error("--baseline requires at least two results files")

    rendered: list[str] = []
    try:
        documents = [_load_results(path) for path in args.results_json]
        if len(documents) > 1:
            baseline_index = 0
            if args.baseline is not None:
                baseline_resolved = args.baseline.expanduser().resolve()
                matches = [
                    index
                    for index, path in enumerate(args.results_json)
                    if path.expanduser().resolve() == baseline_resolved
                ]
                if not matches:
                    raise ValueError(
                        f"--baseline results file was not in the input list: {baseline_resolved}"
                    )
                baseline_index = matches[0]
            report = render_comparison(documents, args.results_json, baseline_index)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(report, encoding="utf-8")
            rendered.append(report)
        else:
            path = args.results_json[0]
            document = documents[0]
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
