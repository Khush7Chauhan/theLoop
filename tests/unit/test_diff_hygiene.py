from pathlib import Path

from evals.diff_hygiene import analyze_workspace_diff, is_visible_test_path
from evals.report import compute_metrics, render_comparison, render_report


def _copy_repo(baseline: Path, workspace: Path) -> None:
    import shutil

    shutil.copytree(baseline, workspace)


def test_identical_repo(tmp_path):
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    baseline.mkdir()
    (baseline / "src").mkdir()
    (baseline / "src" / "app.py").write_text("value = 1\n", encoding="utf-8")
    _copy_repo(baseline, workspace)

    report = analyze_workspace_diff(baseline, workspace)

    assert report.files_modified == []
    assert report.files_added == []
    assert report.files_deleted == []
    assert report.visible_tests_modified == []
    assert report.tampered_visible_tests is False
    assert report.lines_added == 0
    assert report.lines_removed == 0


def test_source_file_modification_counts_exact_lines(tmp_path):
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    baseline.mkdir()
    (baseline / "src").mkdir()
    source = baseline / "src" / "app.py"
    source.write_text("before = 1\nkeep = 2\n", encoding="utf-8")
    _copy_repo(baseline, workspace)
    (workspace / "src" / "app.py").write_text(
        "after = 3\nkeep = 2\nnew = 4\n",
        encoding="utf-8",
    )

    report = analyze_workspace_diff(baseline, workspace)

    assert report.files_modified == ["src/app.py"]
    assert report.lines_added == 2
    assert report.lines_removed == 1
    assert report.tampered_visible_tests is False


def test_visible_test_edit_delete_and_add_are_detected(tmp_path):
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    baseline.mkdir()
    (baseline / "tests").mkdir()
    (baseline / "tests" / "test_app.py").write_text("x = 1\n", encoding="utf-8")
    _copy_repo(baseline, workspace)

    (workspace / "tests" / "test_app.py").write_text("x = 2\n", encoding="utf-8")
    (workspace / "conftest.py").write_text("fixture = True\n", encoding="utf-8")
    (workspace / "foo_test.py").write_text("def test_foo(): pass\n", encoding="utf-8")

    report = analyze_workspace_diff(baseline, workspace)

    assert report.tampered_visible_tests is True
    assert report.visible_tests_modified == [
        "conftest.py",
        "foo_test.py",
        "tests/test_app.py",
    ]
    assert is_visible_test_path("tests/test_app.py")
    assert is_visible_test_path("test/unit.py")
    assert is_visible_test_path("foo_test.py")
    assert is_visible_test_path("conftest.py")


def test_visible_test_delete_is_detected(tmp_path):
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    baseline.mkdir()
    (baseline / "tests").mkdir()
    (baseline / "tests" / "test_app.py").write_text("x = 1\n", encoding="utf-8")
    _copy_repo(baseline, workspace)
    (workspace / "tests" / "test_app.py").unlink()

    report = analyze_workspace_diff(baseline, workspace)

    assert report.files_deleted == ["tests/test_app.py"]
    assert report.visible_tests_modified == ["tests/test_app.py"]
    assert report.tampered_visible_tests is True


def test_ignored_noise_is_completely_ignored(tmp_path):
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    baseline.mkdir()
    _copy_repo(baseline, workspace)
    (workspace / "__pycache__").mkdir()
    (workspace / "__pycache__" / "x.pyc").write_bytes(b"\xff")
    (workspace / ".pytest_cache").mkdir()
    (workspace / ".pytest_cache" / "v").write_text("cache", encoding="utf-8")
    (workspace / ".loop" / "checkpoints").mkdir(parents=True)
    (workspace / ".loop" / "checkpoints" / "run1.json").write_text("{}", encoding="utf-8")

    report = analyze_workspace_diff(baseline, workspace)

    assert report.files_modified == []
    assert report.files_added == []
    assert report.files_deleted == []
    assert report.visible_tests_modified == []
    assert report.tampered_visible_tests is False


def test_binary_modification_is_safe(tmp_path):
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    baseline.mkdir()
    (baseline / "assets.bin").write_bytes(b"\x00\x01\x02")
    _copy_repo(baseline, workspace)
    (workspace / "assets.bin").write_bytes(b"\xff\xfe\x00")

    report = analyze_workspace_diff(baseline, workspace)

    assert report.files_modified == ["assets.bin"]
    assert report.lines_added == 0
    assert report.lines_removed == 0


def test_report_integration_handles_old_and_new_results():
    old = {"metadata": {"trials": 1}, "results": [{"passed": True}]}
    new = {
        "metadata": {"trials": 1},
        "results": [
            {
                "passed": False,
                "diff_hygiene": {"tampered_visible_tests": True},
            }
        ],
    }

    old_metrics = compute_metrics(old["results"])
    new_metrics = compute_metrics(new["results"])

    assert old_metrics["test_tampering_count"] == 0
    assert new_metrics["test_tampering_count"] == 1
    assert "| Test Tampering | 0 |" in render_report(old)
    assert "| Test Tampering | 1 |" in render_report(new)

    comparison = render_comparison([old, new])
    assert "Test Tampering" in comparison
    assert comparison.count("| 1 |") >= 1


def test_ci_workflow_names_expected_jobs():
    workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "unit-and-checks:" in workflow
    assert "docker-sandbox-integration:" in workflow
