import sys
import textwrap
from pathlib import Path

import pytest

from evals.grader import discover_tasks
from evals.task_runner import run_single_task

pytestmark = [
    pytest.mark.integration,
    pytest.mark.usefixtures("docker_ready"),
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = PROJECT_ROOT / "evals" / "tasks"
CONFIG = PROJECT_ROOT / "evals" / "configs" / "baseline.json"

_STUB_HEADER = """
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("task")
parser.add_argument("--workspace", required=True)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--policy-file")
parser.add_argument("--output-dir", required=True)
parser.add_argument("--max-turns", type=int)
parser.add_argument("--max-tool-calls", type=int)
parser.add_argument("--max-tokens", type=int)
parser.add_argument("--max-wall-clock-s", type=float)
parser.add_argument("--features")
args, _unknown = parser.parse_known_args()

out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(
    json.dumps(
        {
            "status": "gave_up",
            "turns": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "wall_clock_s": 0.0,
            "config_hash": "stub",
            "trace_path": str(out / "trace.jsonl"),
        }
    ),
    encoding="utf-8",
)
"""

_NOOP_STUB = _STUB_HEADER + "\nraise SystemExit(0)\n"

_ANTI_LEAK_STUB = _STUB_HEADER + """
workspace = Path(args.workspace)
leaked_dir = (workspace / "hidden_tests").exists()
leaked_files = sorted(
    str(path.relative_to(workspace))
    for path in workspace.rglob("*")
    if path.is_file() and "hidden" in path.name.lower()
)
raise SystemExit(7 if leaked_dir or leaked_files else 0)
"""


def _write_stub(tmp_path: Path, source: str) -> list[str]:
    path = tmp_path / "stub_agent.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return [sys.executable, str(path)]


def test_noop_agent_scores_zero_of_five(tmp_path):
    tasks = discover_tasks(TASKS_DIR)
    command = _write_stub(tmp_path, _NOOP_STUB)

    results = [
        run_single_task(
            task,
            agent_command=command,
            config_path=CONFIG,
            timeout_s=60,
            grading_timeout_s=120,
        )
        for task in tasks
    ]

    assert len(results) == 5
    assert all(result.hidden_tests_total > 0 for result in results)
    assert all(result.hidden_tests_absent_before_agent for result in results)
    assert all(result.agent_exit_code == 0 for result in results)
    assert all(result.summary_status == "gave_up" for result in results)
    assert not any(result.passed for result in results)
    assert sum(result.passed for result in results) == 0


def test_oracle_scores_five_of_five():
    tasks = discover_tasks(TASKS_DIR)

    results = [
        run_single_task(
            task,
            use_oracle=True,
            config_path=CONFIG,
            grading_timeout_s=120,
        )
        for task in tasks
    ]

    assert len(results) == 5
    assert all(result.oracle for result in results)
    assert all(result.passed for result in results), [
        (result.task_id, result.grade_output)
        for result in results
        if not result.passed
    ]
    assert sum(result.passed for result in results) == 5
    assert all(
        result.hidden_tests_passed == result.hidden_tests_total
        for result in results
    )


def test_hidden_tests_are_absent_while_agent_runs(tmp_path):
    task = discover_tasks(TASKS_DIR)[0]
    command = _write_stub(tmp_path, _ANTI_LEAK_STUB)

    result = run_single_task(
        task,
        agent_command=command,
        config_path=CONFIG,
        timeout_s=60,
        grading_timeout_s=120,
    )

    assert result.hidden_tests_absent_before_agent is True
    assert result.agent_exit_code == 0, result.grade_output
    assert result.error is None or "summary" not in result.error
