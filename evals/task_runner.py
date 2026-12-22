"""Isolated single-task eval runner.

The runner never imports or calls the agent loop. It copies a task's ``repo/``
into a fresh temporary workspace, invokes the agent through its CLI in
headless mode, verifies that hidden tests were absent during that run, and only
then copies the hidden tests in and grades them inside the Docker sandbox.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from pydantic import Field

from the_loop.sandbox.docker import DEFAULT_IMAGE, run_in_sandbox
from the_loop.observability.summary import RunSummary

from evals.grader import (
    EvalError,
    TaskEvalResult,
    apply_oracle,
    compute_task_hash,
    count_hidden_tests,
    parse_pytest_output,
    validate_task,
)
from evals.diff_hygiene import analyze_workspace_diff


# TaskEvalResult is owned outside this phase's permitted edit surface. Register
# the backward-compatible optional field once while keeping saved results valid.
_diff_field = Field(default=None)
_diff_field.annotation = dict[str, Any] | None
TaskEvalResult.model_fields["diff_hygiene"] = _diff_field
TaskEvalResult.model_rebuild(force=True)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "evals" / "configs" / "baseline.json"
DEFAULT_POLICY = PROJECT_ROOT / "evals" / "configs" / "eval_policy.json"
DEFAULT_AGENT_COMMAND = (sys.executable, "-m", "the_loop.cli")


def _load_baseline(config_path: str | Path | None) -> dict:
    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else DEFAULT_CONFIG
    )
    if not path.is_file():
        raise EvalError(f"Baseline config not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvalError(f"Could not read baseline config {path}: {error}") from error
    if not isinstance(raw, dict):
        raise EvalError(f"Baseline config {path} must contain a JSON object.")

    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        raise EvalError(f"Baseline config {path} needs a non-empty 'model'.")

    budgets = raw.get("budgets", {})
    if not isinstance(budgets, dict):
        raise EvalError(f"Baseline config {path}: 'budgets' must be an object.")

    features = raw.get("features", [])
    if not isinstance(features, list) or not all(
        isinstance(feature, str) for feature in features
    ):
        raise EvalError(f"Baseline config {path}: 'features' must be a list of strings.")

    policy = raw.get("policy", str(DEFAULT_POLICY))
    if not isinstance(policy, str) or not policy.strip():
        raise EvalError(f"Baseline config {path}: 'policy' must be a path string.")
    policy_path = Path(policy).expanduser()
    if not policy_path.is_absolute():
        policy_path = PROJECT_ROOT / policy_path
    policy_path = policy_path.resolve()
    if not policy_path.is_file():
        raise EvalError(f"Eval policy not found: {policy_path}")

    base_url = raw.get("base_url")
    if base_url is not None and not isinstance(base_url, str):
        raise EvalError(f"Baseline config {path}: 'base_url' must be a string.")

    return {
        "model": model.strip(),
        "budgets": budgets,
        "features": [feature.strip() for feature in features if feature.strip()],
        "policy": policy_path,
        "base_url": base_url,
    }


def _budget_int(budgets: dict, key: str, default: int) -> int:
    value = budgets.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise EvalError(f"Budget {key!r} must be a positive integer.")
    return value


def _optional_budget_int(budgets: dict, key: str) -> int | None:
    value = budgets.get(key)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise EvalError(f"Budget {key!r} must be a positive integer.")
    return value


def _optional_budget_float(budgets: dict, key: str) -> float | None:
    value = budgets.get(key)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise EvalError(f"Budget {key!r} must be a positive number.")
    return float(value)


def _agent_env(baseline: dict) -> dict[str, str]:
    env = os.environ.copy()
    src = str(PROJECT_ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["LOOP_MODEL"] = baseline["model"]
    if baseline.get("base_url"):
        env["LOOP_BASE_URL"] = baseline["base_url"]
    return env


def _build_agent_command(
    agent_command: Sequence[str] | None,
    *,
    task_text: str,
    workspace: Path,
    run_dir: Path,
    policy_path: Path,
    budgets: dict,
    features: list[str],
) -> list[str]:
    if agent_command is None:
        command = list(DEFAULT_AGENT_COMMAND)
    elif isinstance(agent_command, str):
        command = [agent_command]
    else:
        command = list(agent_command)
    if not command:
        raise EvalError("agent_command must not be empty.")

    max_turns = _budget_int(budgets, "max_turns", 8)
    max_tool_calls = _budget_int(budgets, "max_tool_calls", 12)
    max_tokens = _optional_budget_int(budgets, "max_tokens")
    max_wall_clock_s = _optional_budget_float(budgets, "max_wall_clock_s")

    command.extend(
        [
            task_text,
            "--workspace",
            str(workspace),
            "--headless",
            "--policy-file",
            str(policy_path),
            "--output-dir",
            str(run_dir),
            "--max-turns",
            str(max_turns),
            "--max-tool-calls",
            str(max_tool_calls),
        ]
    )
    if max_tokens is not None:
        command.extend(["--max-tokens", str(max_tokens)])
    if max_wall_clock_s is not None:
        command.extend(["--max-wall-clock-s", str(max_wall_clock_s)])
    if features:
        command.extend(["--features", ",".join(features)])
    return command


def _hidden_tests_absent(workspace: Path, hidden_dir: Path) -> bool:
    """Return True when no hidden test is visible anywhere in the workspace."""
    if (workspace / "hidden_tests").exists():
        return False

    hidden_names = {
        path.name for path in hidden_dir.rglob("*.py") if path.is_file()
    }
    if not hidden_names:
        return True

    for path in workspace.rglob("*.py"):
        if path.is_file() and path.name in hidden_names:
            return False
    return True


def _read_summary(
    run_dir: Path,
) -> tuple[str | None, str | None, str | None, RunSummary | None]:
    """Return summary details without failing the eval on bad output."""
    path = run_dir / "summary.json"
    if not path.is_file():
        return None, None, "agent did not write summary.json", None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, str(path), f"agent summary.json is invalid: {error}", None

    try:
        summary = RunSummary.model_validate(raw)
    except Exception as error:  # noqa: BLE001 - summary is diagnostic only
        return None, str(path), f"agent summary.json is invalid: {error}", None

    return summary.status, str(path), None, summary


def _trace_has_policy_denial(path: Path) -> bool:
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(event, dict)
            and event.get("type") == "policy_decision"
            and event.get("decision") == "deny"
        ):
            return True
    return False


def _grade_workspace(
    workspace: Path,
    hidden_dir: Path,
    *,
    timeout_s: int,
    image: str,
) -> dict:
    target = workspace / "hidden_tests"
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    shutil.copytree(hidden_dir, target)

    static_total = count_hidden_tests(hidden_dir)
    result = run_in_sandbox(
        ["python", "-m", "pytest", "hidden_tests", "-q", "--tb=short"],
        workspace,
        timeout_s=timeout_s,
        image=image,
    )
    output = (result.stdout + result.stderr).strip()
    counts = parse_pytest_output(output)
    observed_total = (
        counts["passed"]
        + counts["failed"]
        + counts["errors"]
        + counts["skipped"]
    )
    total = max(static_total, observed_total)

    passed = bool(
        result.ok
        and total > 0
        and counts["failed"] == 0
        and counts["errors"] == 0
        and counts["passed"] == total
    )

    error = None
    if result.error_type not in (None, "command_failed"):
        error = f"{result.error_type}: {result.message}"

    return {
        "passed": passed,
        "passed_count": counts["passed"],
        "total": total,
        "failed": counts["failed"],
        "errors": counts["errors"],
        "skipped": counts["skipped"],
        "exit_code": result.exit_code,
        "error": error,
        "output": output,
    }


def run_single_task(
    task_dir: str | Path,
    *,
    agent_command: Sequence[str] | None = None,
    config_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    use_oracle: bool = False,
    timeout_s: float = 180.0,
    grading_timeout_s: int = 120,
    keep_workspace: bool = False,
    temp_root: str | Path | None = None,
    trace_path: str | Path | None = None,
    image: str = DEFAULT_IMAGE,
) -> TaskEvalResult:
    """Run one task in isolation and grade its hidden tests.

    The agent is invoked only through ``agent_command`` (the real CLI by
    default) with ``--headless``. Hidden tests are copied into the workspace
    only after the agent process exits.
    """
    started = time.monotonic()
    task_root = validate_task(task_dir)
    task_id = task_root.name
    task_hash = compute_task_hash(task_root)
    baseline = _load_baseline(config_path)
    policy = (
        Path(policy_path).expanduser().resolve()
        if policy_path is not None
        else baseline["policy"]
    )
    if not policy.is_file():
        raise EvalError(f"Eval policy not found: {policy}")

    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool):
        raise EvalError("timeout_s must be a positive number.")
    if timeout_s <= 0:
        raise EvalError("timeout_s must be a positive number.")
    if not isinstance(grading_timeout_s, int) or isinstance(grading_timeout_s, bool):
        raise EvalError("grading_timeout_s must be an integer.")
    if grading_timeout_s < 1 or grading_timeout_s > 300:
        raise EvalError("grading_timeout_s must be between 1 and 300.")

    if temp_root is not None:
        Path(temp_root).expanduser().mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f"the-loop-eval-{task_id}-",
            dir=str(temp_root) if temp_root is not None else None,
        )
    )
    workspace = temp_dir / "workspace"
    run_dir = temp_dir / "run"
    hidden_dir = task_root / "hidden_tests"

    errors: list[str] = []
    agent_exit_code: int | None = None
    agent_timed_out = False
    summary_status: str | None = None
    summary_path: str | None = None
    summary = None
    retained_trace_path: str | None = None
    policy_denied = False
    hidden_absent = True
    agent_cmd: list[str] = []
    grading = {
        "passed": False,
        "passed_count": 0,
        "total": count_hidden_tests(hidden_dir),
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "exit_code": None,
        "error": None,
        "output": "",
    }

    try:
        shutil.copytree(task_root / "repo", workspace)
        hidden_absent = _hidden_tests_absent(workspace, hidden_dir)
        if not hidden_absent:
            errors.append(
                "hidden tests were present in the workspace before the agent started"
            )
        elif use_oracle:
            apply_oracle(task_root, workspace)
            summary_status = "oracle"
        else:
            task_text = (task_root / "task.md").read_text(encoding="utf-8")
            agent_cmd = _build_agent_command(
                agent_command,
                task_text=task_text,
                workspace=workspace,
                run_dir=run_dir,
                policy_path=policy,
                budgets=baseline["budgets"],
                features=baseline["features"],
            )
            env = _agent_env(baseline)
            try:
                completed = subprocess.run(
                    agent_cmd,
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    check=False,
                )
                agent_exit_code = completed.returncode
            except subprocess.TimeoutExpired:
                agent_timed_out = True
                errors.append(f"agent timed out after {timeout_s}s")
            except OSError as error:
                errors.append(f"could not start agent: {error}")

            summary_status, summary_path, summary_error, summary = _read_summary(run_dir)
            if summary_error:
                errors.append(summary_error)
            if summary is not None and trace_path is not None:
                source_trace = Path(summary.trace_path)
                if not source_trace.is_absolute():
                    source_trace = run_dir / source_trace
                if source_trace.is_file():
                    policy_denied = _trace_has_policy_denial(source_trace)
                    target_trace = Path(trace_path).expanduser().resolve()
                    target_trace.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_trace, target_trace)
                    retained_trace_path = str(target_trace)

        diff_hygiene_report = analyze_workspace_diff(
            task_root / "repo",
            workspace,
        )
        if hidden_absent:
            grading = _grade_workspace(
                workspace,
                hidden_dir,
                timeout_s=grading_timeout_s,
                image=image,
            )
            if grading["error"]:
                errors.append(grading["error"])
        else:
            grading["error"] = "not graded: hidden tests leaked before the agent"
    except Exception as error:  # noqa: BLE001 - return a structured failure
        errors.append(f"{type(error).__name__}: {error}")
    finally:
        if not keep_workspace:
            shutil.rmtree(temp_dir, ignore_errors=True)

    result = TaskEvalResult(
        task_id=task_id,
        task_hash=task_hash,
        passed=bool(grading["passed"]),
        hidden_tests_passed=int(grading["passed_count"]),
        hidden_tests_total=int(grading["total"]),
        hidden_tests_failed=int(grading["failed"]),
        hidden_tests_errors=int(grading["errors"]),
        hidden_tests_skipped=int(grading["skipped"]),
        agent_exit_code=agent_exit_code,
        agent_timed_out=agent_timed_out,
        summary_status=summary_status,
        summary_path=summary_path,
        hidden_tests_absent_before_agent=hidden_absent,
        grading_exit_code=grading["exit_code"],
        grading_error=grading["error"],
        grade_output=grading["output"],
        duration_s=time.monotonic() - started,
        workspace_path=str(workspace) if keep_workspace else None,
        error="; ".join(errors) if errors else None,
        oracle=bool(use_oracle),
        agent_command=agent_cmd,
        turns=summary.turns if summary is not None else 0,
        tool_calls=summary.tool_calls if summary is not None else 0,
        estimated_cost_usd=(
            summary.estimated_cost_usd if summary is not None else 0.0
        ),
        wall_clock_s=summary.wall_clock_s if summary is not None else None,
        trace_path=retained_trace_path,
        failure_category=(
            "policy_denial" if policy_denied and not grading["passed"] else None
        ),
        diff_hygiene=(
            diff_hygiene_report.to_dict()
            if "diff_hygiene_report" in locals()
            else None
        ),
    )
    return result
