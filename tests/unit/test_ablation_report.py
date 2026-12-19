import json
from pathlib import Path

from evals.report import render_comparison
from evals.run_eval import _load_eval_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "evals" / "configs"


def _trace(tmp_path: Path, name: str, events):
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )
    return str(path)


def _document(name: str, features: list[str], passed: list[bool], tmp_path: Path, prompt_tokens: int):
    results = []
    for index, outcome in enumerate(passed):
        trace = _trace(
            tmp_path,
            f"{name}-{index}.jsonl",
            [
                {"type": "llm_turn", "prompt_tokens": prompt_tokens},
                *(
                    [{"type": "test_feedback_nudge"}]
                    if "test_feedback" in features
                    else []
                ),
            ],
        )
        results.append(
            {
                "task_id": f"task-{index}",
                "trial_index": 1,
                "passed": outcome,
                "summary_status": "resolved" if outcome else "gave_up",
                "hidden_tests_passed": 1 if outcome else 0,
                "hidden_tests_total": 1,
                "hidden_tests_failed": 0 if outcome else 1,
                "estimated_cost_usd": 0.01,
                "wall_clock_s": 1.0,
                "duration_s": 1.0,
                "tool_calls": 2,
                "trace_path": trace,
            }
        )
    return {
        "metadata": {
            "trials": 1,
            "config": {"eval_config": {"name": name, "features": features}},
        },
        "results": results,
    }


def test_multi_file_comparison_exact_deltas_and_taxonomy(tmp_path):
    baseline = _document("baseline", [], [True, True, False, False, False], tmp_path, 80)
    ablation = _document(
        "ablation_loop_guard",
        ["loop_guard"],
        [True, True, True, False, False],
        tmp_path,
        60,
    )
    worse = _document(
        "ablation_worse",
        ["test_feedback"],
        [True, False, False, False, False],
        tmp_path,
        100,
    )

    report = render_comparison([baseline, ablation, worse])

    assert "## Side-by-Side Comparison Table" in report
    assert "(40.0%, +0.0 pp)" in report
    assert "(60.0%, +20.0 pp)" in report
    assert "(20.0%, -20.0 pp)" in report
    assert "80.0 (+0.0%)" in report
    assert "60.0 (-25.0%)" in report
    assert "## Failure Taxonomy Matrix" in report
    assert "| agent_error | loop_abort | budget_exceeded | policy_denial | wrong_edit | no_edit | tests_failed |" in report
    assert "## Feature Telemetry Summary" in report


def test_comparison_zero_resolved_and_zero_baseline_prompt(tmp_path):
    baseline = _document("baseline", [], [False, False], tmp_path, 0)
    ablation = _document("ablation", [], [False, False], tmp_path, 10)
    report = render_comparison([baseline, ablation])

    assert "Cost/Resolved" in report
    assert "N/A" in report
    assert "0.0 (N/A)" in report


def test_committed_configs_load_and_hash_distinctly():
    names = [
        "baseline.json",
        "ablation_loop_guard.json",
        "ablation_test_feedback.json",
        "ablation_compression.json",
        "ablation_all.json",
    ]
    configs = []
    hashes = set()
    for name in names:
        path = CONFIG_DIR / name
        baseline, snapshot, config_hash = _load_eval_config(path, broken_agent=False)
        configs.append((baseline, snapshot, config_hash))
        hashes.add(config_hash)

    assert len(hashes) == 5
    for baseline, _snapshot, _config_hash in configs:
        assert baseline["model"] == "qwen/qwen2.5-vl-7b"
        assert baseline["budgets"] == {"max_turns": 8, "max_tool_calls": 12}
        assert baseline["policy"].name == "eval_policy.json"
