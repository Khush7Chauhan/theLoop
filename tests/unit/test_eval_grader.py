import json
import shutil
from pathlib import Path

import pytest

from evals.grader import (
    EvalError,
    apply_oracle,
    compute_task_hash,
    discover_tasks,
    parse_pytest_output,
    validate_task,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = PROJECT_ROOT / "evals" / "tasks"


def test_discover_tasks_returns_all_ten_sorted_tasks():
    tasks = discover_tasks(TASKS_DIR)

    expected_names = [
        "config_merge_pipeline",
        "event_bus_reentrancy",
        "lru_recency",
        "mini_query_engine",
        "off_by_one_pagination",
        "quoted_csv",
        "retry_scheduler_queue",
        "sliding_window",
        "token_bucket_limiter",
        "topo_cycle",
    ]

    assert len(tasks) == 10
    assert [task.name for task in tasks] == expected_names
    assert all(validate_task(task) == task.resolve() for task in tasks)


def test_compute_task_hash_is_stable_and_excludes_oracle(tmp_path):
    task = tmp_path / "task"
    shutil.copytree(TASKS_DIR / "lru_recency", task)

    before = compute_task_hash(task)
    assert before == compute_task_hash(task)

    oracle_file = task / "oracle" / "lru_cache.py"
    oracle_file.write_text("changed oracle\n", encoding="utf-8")
    assert compute_task_hash(task) == before

    hidden_file = task / "hidden_tests" / "test_lru_cache_hidden.py"
    hidden_file.write_text("def test_changed():\n    pass\n", encoding="utf-8")
    assert compute_task_hash(task) != before


def test_apply_oracle_copies_tree(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    apply_oracle(TASKS_DIR / "topo_cycle", workspace)

    assert (workspace / "topo.py").is_file()
    assert "CycleError" in (workspace / "topo.py").read_text(encoding="utf-8")


def test_apply_oracle_supports_patch_json(tmp_path):
    task = tmp_path / "task"
    (task / "repo").mkdir(parents=True)
    (task / "repo" / "app.py").write_text("value = 1\n", encoding="utf-8")
    (task / "hidden_tests").mkdir()
    (task / "hidden_tests" / "test_app.py").write_text(
        "def test_value():\n    pass\n",
        encoding="utf-8",
    )
    (task / "task.md").write_text("# task\n", encoding="utf-8")
    (task / "oracle_patch.json").write_text(
        json.dumps({"files": {"app.py": "value = 2\n"}}),
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    apply_oracle(task, workspace)

    assert (workspace / "app.py").read_text(encoding="utf-8") == "value = 2\n"


def test_validate_task_rejects_incomplete_task(tmp_path):
    task = tmp_path / "broken"
    (task / "repo").mkdir(parents=True)
    (task / "task.md").write_text("# task\n", encoding="utf-8")

    with pytest.raises(EvalError, match="hidden_tests"):
        validate_task(task)


def test_parse_pytest_output():
    assert parse_pytest_output("5 passed in 0.10s") == {
        "passed": 5,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
    }
    assert parse_pytest_output("2 failed, 3 passed in 0.10s") == {
        "passed": 3,
        "failed": 2,
        "errors": 0,
        "skipped": 0,
    }
    assert parse_pytest_output("1 error in 0.10s")["errors"] == 1
    assert parse_pytest_output("1 skipped, 4 passed in 0.10s")["skipped"] == 1
