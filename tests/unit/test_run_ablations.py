import json
from pathlib import Path

import pytest

from evals import run_ablations


CONFIG_DIR = Path(__file__).resolve().parents[2] / "evals" / "configs"


def _fake_evaluation(config_path, trials, output_dir, **kwargs):
    config_path = Path(config_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "metadata": {
            "generated_at_utc": "2026-12-21T12:00:00Z",
            "git_commit": "deadbee",
            "model": raw["model"],
            "config": {"eval_config": raw},
            "config_hash": "hash-" + raw["name"],
            "trials": trials,
        },
        "results": [
            {
                "task_id": "sample-task",
                "trial_index": trial,
                "passed": trial == 1,
                "estimated_cost_usd": 0.01,
                "wall_clock_s": 0.5,
                "duration_s": 0.5,
                "tool_calls": 2,
                "turns": 1,
                "summary_status": "gave_up",
                "trace_path": str(output_dir / "traces" / "sample.jsonl"),
            }
            for trial in range(1, trials + 1)
        ],
    }
    (output_dir / "results.json").write_text(
        json.dumps(document), encoding="utf-8"
    )
    return document


def test_config_invariance_passes_committed_configs():
    names = [
        "baseline.json",
        "ablation_loop_guard.json",
        "ablation_test_feedback.json",
        "ablation_compression.json",
        "ablation_all.json",
    ]

    loaded = run_ablations.validate_config_invariance(
        [CONFIG_DIR / name for name in names]
    )

    assert len(loaded) == 5


def test_config_invariance_rejects_model_or_budget_drift(tmp_path):
    baseline = CONFIG_DIR / "baseline.json"
    mismatched = tmp_path / "mismatched.json"
    raw = json.loads(baseline.read_text(encoding="utf-8"))
    raw["budgets"] = {"max_turns": 99, "max_tool_calls": 99}
    mismatched.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(run_ablations.AblationError, match="budgets"):
        run_ablations.validate_config_invariance([baseline, mismatched])

    raw["budgets"] = {
        "max_turns": 8,
        "max_tool_calls": 12,
    }
    raw["model"] = "other/model"
    mismatched.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(run_ablations.AblationError, match="model"):
        run_ablations.validate_config_invariance([baseline, mismatched])


def test_sweep_two_configs_export_is_git_safe(monkeypatch, tmp_path):
    calls = []

    def fake_evaluation(*args, **kwargs):
        calls.append((Path(kwargs["config_path"]), kwargs))
        return _fake_evaluation(**kwargs)

    monkeypatch.setattr(run_ablations, "run_evaluation", fake_evaluation)
    output = tmp_path / "output"
    benchmark = tmp_path / "bench"

    result = run_ablations.run_sweep(
        configs=["baseline", "ablation_all"],
        trials=2,
        output_dir=output,
        export_benchmark=benchmark,
    )

    assert [path.stem for path, _kwargs in calls] == [
        ".effective_config",
        ".effective_config",
    ]
    assert len(calls) == 2
    assert (output / "ablation_comparison.md").is_file()
    assert (output / "manifest.json").is_file()
    assert (benchmark / "ablation_comparison.md").is_file()
    assert (benchmark / "manifest.json").is_file()
    assert (benchmark / "summary.json").is_file()

    files = list(benchmark.rglob("*"))
    assert not any(path.suffix == ".jsonl" for path in files if path.is_file())
    assert not any(".cache" in str(path).lower() for path in files)
    for path in benchmark.iterdir():
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert "C:\\Users\\" not in text
            assert "file:///C:" not in text


def test_runtime_model_override_is_uniform_and_preserves_committed_configs(
    monkeypatch, tmp_path
):
    source_paths = [
        CONFIG_DIR / "baseline.json",
        CONFIG_DIR / "ablation_all.json",
    ]
    before = {path: path.read_bytes() for path in source_paths}

    seen = []

    def fake_evaluation(*args, **kwargs):
        seen.append(json.loads(Path(kwargs["config_path"]).read_text(encoding="utf-8")))
        return _fake_evaluation(**kwargs)

    monkeypatch.setattr(run_ablations, "run_evaluation", fake_evaluation)

    run_ablations.run_sweep(
        configs=["baseline", "ablation_all"],
        model="runtime/test-model",
        output_dir=tmp_path / "out",
    )

    assert len(seen) == 2
    assert all(raw["model"] == "runtime/test-model" for raw in seen)
    assert all(path.read_bytes() == contents for path, contents in before.items())


def test_single_config_pilot_generates_report(monkeypatch, tmp_path):
    monkeypatch.setattr(
        run_ablations,
        "run_evaluation",
        lambda *args, **kwargs: _fake_evaluation(**kwargs),
    )
    output = tmp_path / "pilot"

    result = run_ablations.run_sweep(
        configs=["baseline"],
        trials=1,
        output_dir=output,
    )

    assert result["report_name"] == "report.md"
    assert (output / "report.md").is_file()
    assert not (output / "ablation_comparison.md").exists()
