"""Cross-platform ablation sweep driver for the evaluation harness."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from evals import report
from evals.run_eval import run_evaluation


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "evals" / "configs"

CANONICAL_CONFIGS = [
    "baseline",
    "ablation_loop_guard",
    "ablation_test_feedback",
    "ablation_compression",
    "ablation_all",
]

_WINDOWS_ABSOLUTE_RE = re.compile(r"[A-Za-z]:\\[^\\\s\"<>|]+(?:\\[^\\\s\"<>|]+)*")
_WINDOWS_URI_RE = re.compile(r"file:///[A-Za-z]:/[^\s\"<>]+", re.IGNORECASE)
_ABSOLUTE_UNIX_RE = re.compile(r"/(?:Users|home|tmp)/[^\s\"<>]+")


class AblationError(ValueError):
    """Raised for invalid ablation sweep inputs."""


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def _utc_output_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _git_commit_short() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = completed.stdout.strip()
    return commit if completed.returncode == 0 and commit else "unknown"


def resolve_config_path(value: str | Path) -> Path:
    raw = str(value).strip()
    if not raw:
        raise AblationError("Config names and paths must not be empty.")

    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        path = candidate.resolve()
    elif candidate.exists():
        path = candidate.resolve()
    else:
        with_suffix = candidate if candidate.suffix.lower() == ".json" else candidate.with_suffix(".json")
        config_candidate = CONFIG_DIR / with_suffix
        if config_candidate.is_file():
            path = config_candidate.resolve()
        elif candidate.parent != Path("."):
            path = candidate.resolve()
        else:
            path = (CONFIG_DIR / f"{raw}.json").resolve()

    if not path.is_file():
        raise AblationError(f"Config not found: {path}")
    return path


def _load_config(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AblationError(f"Could not read eval config {path}: {error}") from error
    if not isinstance(raw, dict):
        raise AblationError(f"Eval config {path} must contain a JSON object.")
    return raw


def _normalized_policy(raw: dict) -> str:
    value = raw.get("policy_file", raw.get("policy"))
    if not isinstance(value, str) or not value.strip():
        return ""
    policy = Path(value.strip()).expanduser()
    if not policy.is_absolute():
        policy = PROJECT_ROOT / policy
    return str(policy.resolve())


def validate_config_invariance(configs: list[str | Path | dict]) -> list[dict]:
    """Validate that selected configs differ only in feature/name metadata."""
    loaded: list[dict] = []
    for item in configs:
        if isinstance(item, dict):
            raw = item
        else:
            raw = _load_config(resolve_config_path(item))
        loaded.append(raw)

    if not loaded:
        raise AblationError("At least one config is required.")

    baseline = loaded[0]
    expected_model = baseline.get("model")
    expected_budgets = baseline.get("budgets")
    expected_policy = _normalized_policy(baseline)

    for index, raw in enumerate(loaded[1:], start=1):
        mismatches = []
        if raw.get("model") != expected_model:
            mismatches.append("model")
        if raw.get("budgets") != expected_budgets:
            mismatches.append("budgets")
        if _normalized_policy(raw) != expected_policy:
            mismatches.append("policy_file")
        if mismatches:
            raise AblationError(
                "Ablation config drift detected: "
                f"config #{index + 1} differs in {', '.join(mismatches)} "
                "from the baseline config."
            )

    return loaded


_validate_config_invariance = validate_config_invariance


def _config_name(path: Path, raw: dict) -> str:
    name = raw.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return path.stem


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _scrub_absolute_paths(value):
    if isinstance(value, dict):
        return {key: _scrub_absolute_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_absolute_paths(item) for item in value]
    if isinstance(value, str):
        value = _WINDOWS_URI_RE.sub("[local-trace]", value)
        value = _WINDOWS_ABSOLUTE_RE.sub("[local-path]", value)
        value = _ABSOLUTE_UNIX_RE.sub("[local-path]", value)
        return value
    return value


def _compact_summary(documents: list[dict], names: list[str], features: list[list[str]], trials: int) -> dict:
    configs = []
    for name, feature_list, document in zip(names, features, documents):
        prepared = report._comparison_metrics(document)
        metrics = prepared["metrics"]
        compact_metrics = {
            key: metrics[key]
            for key in (
                "total",
                "resolved",
                "pass_rate_pct",
                "total_cost_usd",
                "cost_per_resolved_usd",
                "p50_wall_clock_s",
                "p95_wall_clock_s",
                "mean_tool_calls",
                "mean_turns",
            )
            if key in metrics
        }
        if trials > 1:
            for key in ("pass_at_k_pct", "pass_all_k_pct", "trial_pass_rate_min_pct", "trial_pass_rate_max_pct"):
                if key in metrics:
                    compact_metrics[key] = metrics[key]
        configs.append(
            {
                "name": name,
                "features": feature_list,
                "trials": trials,
                "metrics": compact_metrics,
                "failure_taxonomy_counts": prepared["taxonomy_counts"],
                "feature_telemetry_counts": prepared["feature_counts"],
                "top_failure": prepared["top_failure"],
                "mean_prompt_tokens": prepared["mean_prompt_tokens"],
            }
        )
    return _scrub_absolute_paths({"configs": configs})


def _effective_config(
    source_path: Path,
    raw: dict,
    run_dir: Path,
    model_override: str | None,
) -> tuple[Path, str]:
    effective_model = model_override.strip() if model_override and model_override.strip() else str(raw["model"])
    effective = dict(raw)
    effective["model"] = effective_model
    effective_path = run_dir / ".effective_config.json"
    _write_json(effective_path, effective)
    return effective_path, effective_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="*",
        help="Config names or paths. Defaults to the five canonical configs.",
    )
    parser.add_argument("--trials", type=int)
    parser.add_argument("--model")
    parser.add_argument("--output-dir")
    parser.add_argument("--export-benchmark")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--broken-agent", action="store_true")
    return parser


def run_sweep(
    *,
    configs: list[str | Path] | None = None,
    trials: int | None = None,
    model: str | None = None,
    output_dir: str | Path | None = None,
    export_benchmark: str | Path | None = None,
    no_cache: bool = False,
    broken_agent: bool = False,
) -> dict:
    selected = CANONICAL_CONFIGS if configs is None else list(configs)
    if not selected:
        raise AblationError("At least one config is required.")

    paths = [resolve_config_path(value) for value in selected]
    raw_configs = validate_config_invariance(paths)
    timestamp = _utc_timestamp()

    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else PROJECT_ROOT / "results" / "ablations" / _utc_output_stamp()
    )
    output.mkdir(parents=True, exist_ok=True)

    effective_trials = trials
    if effective_trials is None:
        effective_trials = raw_configs[0].get("trials", 1)
    if isinstance(effective_trials, bool) or not isinstance(effective_trials, int) or effective_trials < 1:
        raise AblationError("--trials must be at least 1.")

    effective_model = (
        model.strip()
        if model is not None and model.strip()
        else str(raw_configs[0]["model"])
    )

    documents = []
    manifest_configs = []
    names = []
    features = []
    task_counts = []

    for path, raw in zip(paths, raw_configs):
        name = _config_name(path, raw)
        feature_list = [str(feature) for feature in raw.get("features", [])]
        run_dir = output / path.stem
        run_dir.mkdir(parents=True, exist_ok=True)
        effective_path, _ = _effective_config(path, raw, run_dir, model)

        document = run_evaluation(
            config_path=effective_path,
            trials=effective_trials,
            cache_dir=output / ".cache",
            no_cache=no_cache,
            broken_agent=broken_agent,
            output_dir=run_dir,
        )
        if not isinstance(document, dict):
            raise AblationError(f"Evaluation returned invalid data for config {name}.")

        document = json.loads(json.dumps(document))
        document.setdefault("metadata", {})
        document["metadata"]["model"] = effective_model
        document["metadata"]["trials"] = effective_trials
        if not document["metadata"].get("config_hash"):
            document["metadata"]["config_hash"] = hashlib.sha256(
                effective_path.read_bytes()
            ).hexdigest()

        _write_json(run_dir / "results.json", document)
        unique_tasks = {
            str(result.get("task_id"))
            for result in document.get("results", [])
            if result.get("task_id") is not None
        }
        task_counts.append(len(unique_tasks))

        documents.append(document)
        names.append(name)
        features.append(feature_list)
        manifest_configs.append(
            {
                "name": name,
                "features": feature_list,
                "config_hash": document["metadata"]["config_hash"],
            }
        )

    if len(documents) == 1:
        report_text = report.render_report(documents[0])
        report_name = "report.md"
        (output / report_name).write_text(report_text, encoding="utf-8")
    else:
        report_text = report.render_comparison(documents, paths, baseline_index=0)
        report_name = "ablation_comparison.md"
        (output / report_name).write_text(report_text, encoding="utf-8")

    manifest = {
        "timestamp_utc": timestamp,
        "git_commit": _git_commit_short(),
        "model": effective_model,
        "trials": effective_trials,
        "task_count": max(task_counts, default=0),
        "configs": manifest_configs,
    }
    _write_json(output / "manifest.json", manifest)

    summary = _compact_summary(documents, names, features, effective_trials)
    _write_json(output / "summary.json", summary)

    benchmark_dir = None
    if export_benchmark is not None:
        benchmark_dir = Path(export_benchmark).expanduser().resolve()
        benchmark_dir.mkdir(parents=True, exist_ok=True)

        comparison_text = (output / report_name).read_text(encoding="utf-8")
        comparison_text = _scrub_absolute_paths(comparison_text)
        (benchmark_dir / report_name).write_text(comparison_text, encoding="utf-8")

        exported_manifest = _scrub_absolute_paths(manifest)
        _write_json(benchmark_dir / "manifest.json", exported_manifest)
        _write_json(benchmark_dir / "summary.json", summary)

    return {
        "output_dir": output,
        "report_name": report_name,
        "manifest": manifest,
        "summary": summary,
        "benchmark_dir": benchmark_dir,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = run_sweep(
            configs=args.configs,
            trials=args.trials,
            model=args.model,
            output_dir=args.output_dir,
            export_benchmark=args.export_benchmark,
            no_cache=args.no_cache,
            broken_agent=args.broken_agent,
        )
    except AblationError as error:
        print(f"ablation error: {error}", file=sys.stderr)
        return 2
    print(f"Ablation report: {result['output_dir'] / result['report_name']}")
    print(f"Manifest: {result['output_dir'] / 'manifest.json'}")
    if result["benchmark_dir"] is not None:
        print(f"Benchmark: {result['benchmark_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
