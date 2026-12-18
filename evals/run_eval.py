"""Parallel, content-addressed evaluation runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from evals.grader import (
    EvalError,
    TaskEvalResult,
    compute_task_hash,
    discover_tasks,
)
from evals.task_runner import (
    DEFAULT_CONFIG,
    _load_baseline,
    run_single_task,
)


def _without_secrets(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: _without_secrets(item)
            for key, item in value.items()
            if not any(
                marker in str(key).casefold()
                for marker in ("secret", "password", "token", "api_key", "credential")
            )
        }
    if isinstance(value, list):
        return [_without_secrets(item) for item in value]
    return value


def _load_eval_config(
    config_path: str | Path, *, broken_agent: bool
) -> tuple[dict, dict, str]:
    path = Path(config_path).expanduser().resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvalError(f"Could not read eval config {path}: {error}") from error
    if not isinstance(raw, dict):
        raise EvalError(f"Eval config {path} must contain a JSON object.")

    baseline = _load_baseline(path)
    safe_config = _without_secrets(raw)
    policy_digest = hashlib.sha256(baseline["policy"].read_bytes()).hexdigest()
    snapshot = {
        "eval_config": safe_config,
        "eval_config_sha256": (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if safe_config == raw
            else None
        ),
        "policy_sha256": policy_digest,
    }
    hash_payload = {
        **snapshot,
        "broken_agent": broken_agent,
    }
    canonical = json.dumps(
        hash_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return baseline, snapshot, hashlib.sha256(canonical).hexdigest()


def _cache_key(
    task_id: str, task_hash: str, config_hash: str, trial_index: int
) -> str:
    payload = json.dumps(
        [task_id, task_hash, config_hash, trial_index],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary_path = stream.name
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path is not None:
            try:
                Path(temporary_path).unlink()
            except OSError:
                pass
        raise


def _failure_category(result: dict) -> str | None:
    if result["passed"]:
        return None
    if result.get("failure_category"):
        return result["failure_category"]
    error = (result.get("error") or "").casefold()
    if "policy" in error or "denied" in error:
        return "policy_denial"
    if result.get("summary_status") == "budget_exceeded" or result.get(
        "agent_timed_out"
    ):
        return "budget_exceeded"
    if result.get("grading_error"):
        return "infrastructure_error"
    if result.get("summary_status") == "error":
        return "agent_error"
    if result.get("error"):
        return "agent_error"
    if result.get("hidden_tests_failed") or result.get("hidden_tests_errors"):
        return "tests_failed"
    return "wrong_edit"


def _result_record(
    result: TaskEvalResult, *, trial_index: int, from_cache: bool
) -> dict:
    record = result.model_dump(mode="json")
    record["trial_index"] = trial_index
    record["from_cache"] = from_cache
    record["failure_category"] = _failure_category(record)
    return record


def _read_cache(path: Path, key: str) -> dict:
    try:
        cache_entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvalError(f"Could not read cache entry {path}: {error}") from error
    if (
        not isinstance(cache_entry, dict)
        or cache_entry.get("cache_key") != key
        or not isinstance(cache_entry.get("result"), dict)
    ):
        raise EvalError(f"Invalid cache entry: {path}")
    try:
        result = TaskEvalResult.model_validate(cache_entry["result"])
    except Exception as error:
        raise EvalError(f"Invalid result in cache entry {path}: {error}") from error
    return _result_record(
        result,
        trial_index=cache_entry["trial_index"],
        from_cache=True,
    )


def _run_job(
    task: Path,
    task_hash: str,
    trial_index: int,
    *,
    config_path: Path,
    config_hash: str,
    cache_dir: Path,
    use_cache: bool,
    agent_command: list[str] | None,
    trace_dir: Path,
    runner: Callable[..., TaskEvalResult],
) -> dict:
    key = _cache_key(task.name, task_hash, config_hash, trial_index)
    cache_path = cache_dir / f"{key}.json"
    if use_cache and cache_path.is_file():
        return _read_cache(cache_path, key)

    trace_target = trace_dir / f"{task.name}-trial-{trial_index}.jsonl"
    try:
        result = runner(
            task,
            config_path=config_path,
            agent_command=agent_command,
            trace_path=trace_target,
        )
    except Exception as error:
        result = TaskEvalResult(
            task_id=task.name,
            task_hash=task_hash,
            passed=False,
            hidden_tests_passed=0,
            hidden_tests_total=0,
            duration_s=0.0,
            error=f"{type(error).__name__}: {error}",
        )

    record = _result_record(result, trial_index=trial_index, from_cache=False)
    if use_cache:
        _atomic_json_write(
            cache_path,
            {
                "cache_key": key,
                "trial_index": trial_index,
                "result": result.model_dump(mode="json"),
            },
        )
    return record


def _git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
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


def run_evaluation(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    tasks_dir: str | Path = PROJECT_ROOT / "evals" / "tasks",
    task_ids: list[str] | None = None,
    trials: int = 1,
    workers: int = 2,
    cache_dir: str | Path = PROJECT_ROOT / "results" / ".cache",
    no_cache: bool = False,
    broken_agent: bool = False,
    output_dir: str | Path | None = None,
    runner: Callable[..., TaskEvalResult] | None = None,
) -> dict:
    if trials < 1:
        raise EvalError("--trials must be at least 1.")
    if workers < 1:
        raise EvalError("--workers must be at least 1.")
    config = Path(config_path).expanduser().resolve()
    tasks = discover_tasks(tasks_dir)
    if task_ids:
        requested = set(task_ids)
        available = {task.name for task in tasks}
        unknown = sorted(requested - available)
        if unknown:
            raise EvalError(f"Unknown task id(s): {', '.join(unknown)}")
        tasks = [task for task in tasks if task.name in requested]
    baseline, config_snapshot, config_hash = _load_eval_config(
        config, broken_agent=broken_agent
    )
    task_hashes = {task: compute_task_hash(task) for task in tasks}
    cache_root = Path(cache_dir).expanduser().resolve()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = PROJECT_ROOT / "results" / stamp
    else:
        output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    command = (
        [sys.executable, str(PROJECT_ROOT / "evals" / "broken_agent.py")]
        if broken_agent
        else None
    )
    invoke_runner = runner or run_single_task
    jobs = [
        (task, task_hashes[task], trial_index)
        for task in tasks
        for trial_index in range(1, trials + 1)
    ]

    def run(job: tuple[Path, str, int]) -> dict:
        task, task_hash, trial_index = job
        return _run_job(
            task,
            task_hash,
            trial_index,
            config_path=config,
            config_hash=config_hash,
            cache_dir=cache_root,
            use_cache=not no_cache,
            agent_command=command,
            trace_dir=output / "traces",
            runner=invoke_runner,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = list(executor.map(run, jobs))

    document = {
        "metadata": {
            "generated_at_utc": timestamp,
            "git_commit": _git_commit(),
            "model": baseline["model"],
            "config": config_snapshot,
            "config_hash": config_hash,
            "broken_agent": broken_agent,
            "trials": trials,
        },
        "results": records,
    }
    _atomic_json_write(output / "results.json", document)
    return document


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--tasks-dir", default=str(PROJECT_ROOT / "evals" / "tasks"))
    parser.add_argument("--task", action="append", dest="task_ids")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "results" / ".cache"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--broken-agent", action="store_true")
    parser.add_argument("--output-dir")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else PROJECT_ROOT
        / "results"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    try:
        document = run_evaluation(
            config_path=args.config,
            tasks_dir=args.tasks_dir,
            task_ids=args.task_ids,
            trials=args.trials,
            workers=args.workers,
            cache_dir=args.cache_dir,
            no_cache=args.no_cache,
            broken_agent=args.broken_agent,
            output_dir=output_dir,
        )
    except EvalError as error:
        print(f"eval error: {error}", file=sys.stderr)
        return 2
    results_path = output_dir / "results.json"
    print(f"Evaluated {len(document['results'])} task trial(s).")
    print(f"Results: {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
