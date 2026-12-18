"""Task discovery, hashing, oracle application, and result models.

This module is intentionally independent of the agent implementation. The eval
harness only needs the public task definition (``repo/``, ``task.md``, and
``hidden_tests/``) to identify and hash a task; the oracle is used only by the
ceiling sanity check.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

TASK_MARKERS = ("repo", "task.md", "hidden_tests")
HASH_COMPONENTS = ("repo", "task.md", "hidden_tests")
_IGNORED_DIRS = {"__pycache__", ".pytest_cache"}
_IGNORED_SUFFIXES = {".pyc", ".pyo"}
_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_\w*\s*\(", re.MULTILINE)


class EvalError(ValueError):
    """Raised when a task or eval configuration is malformed."""


class TaskEvalResult(BaseModel):
    """Outcome of running one task through the isolated eval runner."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_hash: str
    passed: bool
    hidden_tests_passed: int
    hidden_tests_total: int
    hidden_tests_failed: int = 0
    hidden_tests_errors: int = 0
    hidden_tests_skipped: int = 0
    agent_exit_code: int | None = None
    agent_timed_out: bool = False
    summary_status: str | None = None
    summary_path: str | None = None
    hidden_tests_absent_before_agent: bool = True
    grading_exit_code: int | None = None
    grading_error: str | None = None
    grade_output: str = ""
    duration_s: float
    workspace_path: str | None = None
    error: str | None = None
    oracle: bool = False
    agent_command: list[str] = Field(default_factory=list)
    turns: int = 0
    tool_calls: int = 0
    estimated_cost_usd: float = 0.0
    wall_clock_s: float | None = None
    trace_path: str | None = None
    failure_category: str | None = None


def validate_task(task_dir: str | Path) -> Path:
    """Return a resolved task directory or raise a descriptive error."""
    root = Path(task_dir).expanduser().resolve()
    if not root.is_dir():
        raise EvalError(f"Task directory not found: {root}")

    missing = []
    for marker in TASK_MARKERS:
        path = root / marker
        if marker == "task.md":
            if not path.is_file():
                missing.append(marker)
        elif not path.is_dir():
            missing.append(marker)

    has_oracle = (root / "oracle").is_dir() or (root / "oracle_patch.json").is_file()
    if not has_oracle:
        missing.append("oracle/ or oracle_patch.json")

    if missing:
        raise EvalError(
            f"Task {root.name!r} is missing required components: "
            f"{', '.join(missing)}"
        )
    return root


def discover_tasks(tasks_dir: str | Path) -> list[Path]:
    """Return task directories in stable name order.

    Directories that do not look like tasks at all are ignored. A directory
    that has some task markers but is incomplete fails loudly instead of being
    silently skipped.
    """
    root = Path(tasks_dir).expanduser().resolve()
    if not root.is_dir():
        raise EvalError(f"Tasks directory not found: {root}")

    tasks: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda path: path.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        looks_like_task = any(
            (child / marker).exists() for marker in TASK_MARKERS
        ) or (child / "oracle").exists() or (child / "oracle_patch.json").exists()
        if not looks_like_task:
            continue
        tasks.append(validate_task(child))

    if not tasks:
        raise EvalError(f"No eval tasks found in {root}")
    return tasks


def _iter_hash_files(task_dir: Path) -> list[Path]:
    files: list[Path] = []
    for component in HASH_COMPONENTS:
        path = task_dir / component
        if path.is_file():
            files.append(path)
            continue
        if not path.is_dir():
            continue
        for file in path.rglob("*"):
            if not file.is_file() or file.is_symlink():
                continue
            relative_parts = file.relative_to(task_dir).parts
            if any(part in _IGNORED_DIRS for part in relative_parts):
                continue
            if file.suffix in _IGNORED_SUFFIXES:
                continue
            files.append(file)

    return sorted(files, key=lambda file: file.relative_to(task_dir).as_posix())


def compute_task_hash(task_dir: str | Path) -> str:
    """SHA-256 over canonical paths and contents of the public task definition.

    Only ``repo/``, ``task.md``, and ``hidden_tests/`` contribute. The oracle is
    deliberately excluded because it is a solution, not part of the task the
    agent sees.
    """
    root = validate_task(task_dir)
    digest = hashlib.sha256()

    for file in _iter_hash_files(root):
        relative = file.relative_to(root).as_posix().encode("utf-8")
        contents = file.read_bytes()
        digest.update(b"path\0")
        digest.update(relative)
        digest.update(b"\0len\0")
        digest.update(str(len(contents)).encode("ascii"))
        digest.update(b"\0")
        digest.update(contents)
        digest.update(b"\0")

    return digest.hexdigest()


def _ensure_within(path: Path, root: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise EvalError(f"Oracle path escapes the workspace: {path}") from error


def apply_oracle(task_dir: str | Path, workspace: str | Path) -> None:
    """Copy oracle files into ``workspace``.

    Tasks may ship either an ``oracle/`` tree mirroring ``repo/`` or an
    ``oracle_patch.json`` mapping relative paths to complete file contents.
    """
    root = validate_task(task_dir)
    target_root = Path(workspace).expanduser().resolve()

    oracle_dir = root / "oracle"
    if oracle_dir.is_dir():
        for source in sorted(oracle_dir.rglob("*")):
            if not source.is_file() or source.is_symlink():
                continue
            target = (target_root / source.relative_to(oracle_dir)).resolve()
            _ensure_within(target, target_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        return

    patch_path = root / "oracle_patch.json"
    try:
        raw = json.loads(patch_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvalError(f"Could not read {patch_path}: {error}") from error

    if not isinstance(raw, dict):
        raise EvalError(f"{patch_path} must contain a JSON object.")
    files = raw.get("files", raw)
    if not isinstance(files, dict):
        raise EvalError(f"{patch_path} must map relative paths to file contents.")

    for relative, contents in files.items():
        if not isinstance(relative, str) or not isinstance(contents, str):
            raise EvalError(
                f"{patch_path} entries must be string path -> string content."
            )
        target = (target_root / relative).resolve()
        _ensure_within(target, target_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")


def count_hidden_tests(hidden_dir: str | Path) -> int:
    """Count ``test_*`` function definitions under a hidden-tests directory."""
    total = 0
    for path in Path(hidden_dir).rglob("*.py"):
        if path.is_file():
            total += len(
                _TEST_DEF_RE.findall(
                    path.read_text(encoding="utf-8", errors="replace")
                )
            )
    return total


def _count(text: str, word_pattern: str) -> int:
    match = re.search(rf"(\d+) {word_pattern}\b", text)
    return int(match.group(1)) if match else 0


def parse_pytest_output(text: str) -> dict[str, int]:
    """Extract pytest's pass/fail/error/skip counts from its output."""
    return {
        "passed": _count(text, "passed"),
        "failed": _count(text, "failed"),
        "errors": _count(text, "errors?"),
        "skipped": _count(text, "skipped"),
    }
