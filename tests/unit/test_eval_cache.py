import json
from pathlib import Path

import pytest

from evals.grader import TaskEvalResult, compute_task_hash
from evals.run_eval import run_evaluation


def _make_eval_inputs(root: Path) -> tuple[Path, Path, Path, Path]:
    task = root / "tasks" / "sample"
    (task / "repo").mkdir(parents=True)
    (task / "hidden_tests").mkdir()
    (task / "oracle").mkdir()
    (task / "repo" / "module.py").write_text("value = 1\n", encoding="utf-8")
    (task / "task.md").write_text("Fix the value.\n", encoding="utf-8")
    (task / "hidden_tests" / "test_module.py").write_text(
        "def test_value():\n    assert True\n", encoding="utf-8"
    )
    (task / "oracle" / "module.py").write_text("value = 2\n", encoding="utf-8")
    policy = root / "policy.json"
    policy.write_text('{"allow": {}}\n', encoding="utf-8")
    config = root / "config.json"
    config.write_text(
        json.dumps(
            {
                "model": "test/model",
                "policy": str(policy),
                "budgets": {},
                "features": [],
            }
        ),
        encoding="utf-8",
    )
    return root / "tasks", task, config, policy


def _fake_runner(counter):
    def run(task_dir, **kwargs):
        counter.append(task_dir.name)
        return TaskEvalResult(
            task_id=task_dir.name,
            task_hash=compute_task_hash(task_dir),
            passed=False,
            hidden_tests_passed=0,
            hidden_tests_total=1,
            duration_s=0.1,
            summary_status="gave_up",
        )

    return run


def _execute(tasks_dir, config, cache, output, runner, **kwargs):
    return run_evaluation(
        config_path=config,
        tasks_dir=tasks_dir,
        cache_dir=cache,
        output_dir=output,
        runner=runner,
        **kwargs,
    )


def test_identical_key_hits_cache_without_reinvoking_runner(tmp_path):
    tasks_dir, _task, config, _policy = _make_eval_inputs(tmp_path)
    calls = []
    runner = _fake_runner(calls)

    first = _execute(
        tasks_dir, config, tmp_path / "cache", tmp_path / "out1", runner
    )
    second = _execute(
        tasks_dir, config, tmp_path / "cache", tmp_path / "out2", runner
    )

    assert len(calls) == 1
    assert first["results"][0]["from_cache"] is False
    assert second["results"][0]["from_cache"] is True


@pytest.mark.parametrize(
    "component",
    ["task", "repo", "hidden_tests", "config", "policy"],
)
def test_content_changes_invalidate_cache(tmp_path, component):
    tasks_dir, task, config, policy = _make_eval_inputs(tmp_path)
    calls = []
    runner = _fake_runner(calls)
    cache = tmp_path / "cache"
    _execute(tasks_dir, config, cache, tmp_path / "out1", runner)

    if component == "task":
        path = task / "task.md"
    elif component == "repo":
        path = task / "repo" / "module.py"
    elif component == "hidden_tests":
        path = task / "hidden_tests" / "test_module.py"
    elif component == "config":
        path = config
    else:
        path = policy
    original = path.read_bytes()
    if component == "config":
        path.write_bytes(original + b" ")
    else:
        path.write_bytes(original + b" ")

    second = _execute(tasks_dir, config, cache, tmp_path / "out2", runner)

    assert len(calls) == 2
    assert second["results"][0]["from_cache"] is False


def test_no_cache_forces_fresh_run(tmp_path):
    tasks_dir, _task, config, _policy = _make_eval_inputs(tmp_path)
    calls = []
    runner = _fake_runner(calls)
    cache = tmp_path / "cache"
    _execute(tasks_dir, config, cache, tmp_path / "out1", runner)

    result = _execute(
        tasks_dir,
        config,
        cache,
        tmp_path / "out2",
        runner,
        no_cache=True,
    )

    assert len(calls) == 2
    assert result["results"][0]["from_cache"] is False


def test_broken_agent_mode_has_a_distinct_config_hash_and_cache_entry(tmp_path):
    tasks_dir, _task, config, _policy = _make_eval_inputs(tmp_path)
    calls = []
    runner = _fake_runner(calls)
    cache = tmp_path / "cache"

    normal = _execute(tasks_dir, config, cache, tmp_path / "out1", runner)
    broken = _execute(
        tasks_dir,
        config,
        cache,
        tmp_path / "out2",
        runner,
        broken_agent=True,
    )

    assert len(calls) == 2
    assert normal["metadata"]["config_hash"] != broken["metadata"]["config_hash"]
    assert broken["results"][0]["from_cache"] is False
