import pytest

from evals.report import compute_metrics, render_report


@pytest.mark.parametrize(
    ("latencies", "expected_p50", "expected_p95"),
    [
        ([3.0], 3.0, 3.0),
        ([1.0, 5.0], 3.0, 4.8),
        ([1.0, 2.0, 3.0], 2.0, 2.9),
        ([1.0, 2.0, 3.0, 4.0], 2.5, 3.85),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 3.0, 4.8),
    ],
)
def test_latency_percentiles_support_small_samples(
    latencies, expected_p50, expected_p95
):
    results = [{"passed": True, "wall_clock_s": value} for value in latencies]

    metrics = compute_metrics(results)

    assert metrics["p50_wall_clock_s"] == pytest.approx(expected_p50)
    assert metrics["p95_wall_clock_s"] == pytest.approx(expected_p95)


def test_pass_rate_and_cost_include_failed_run_costs():
    results = [
        {"passed": index < 2, "estimated_cost_usd": 0.05}
        for index in range(10)
    ]

    metrics = compute_metrics(results)

    assert metrics["pass_rate_pct"] == 20
    assert metrics["total_cost_usd"] == pytest.approx(0.5)
    assert metrics["cost_per_resolved_usd"] == pytest.approx(0.25)


def test_zero_resolved_tasks_report_zero_percent_and_na_cost():
    document = {
        "metadata": {"trials": 1},
        "results": [
            {
                "task_id": "broken",
                "trial_index": 1,
                "passed": False,
                "estimated_cost_usd": 0.1,
                "duration_s": 0.0,
            }
        ],
    }

    report = render_report(document)

    assert "| Pass rate | 0/1 (0.0%) |" in report
    assert "| Cost per resolved task | N/A |" in report


def test_multi_trial_pass_at_k_pass_all_k_and_trial_range():
    outcomes = {
        "a": [True, False, False],
        "b": [True, True, True],
        "c": [False, False, False],
    }
    results = [
        {
            "task_id": task_id,
            "trial_index": trial_index,
            "passed": passed,
        }
        for task_id, trials in outcomes.items()
        for trial_index, passed in enumerate(trials, start=1)
    ]

    metrics = compute_metrics(results, trials=3)

    assert metrics["pass_at_k_pct"] == pytest.approx(200 / 3)
    assert metrics["pass_all_k_pct"] == pytest.approx(100 / 3)
    assert metrics["trial_pass_rate_min_pct"] == pytest.approx(100 / 3)
    assert metrics["trial_pass_rate_max_pct"] == pytest.approx(200 / 3)
    report = render_report({"metadata": {"trials": 3}, "results": results})
    assert "| pass@3 | 66.7% |" in report
    assert "| pass^3 | 33.3% |" in report
