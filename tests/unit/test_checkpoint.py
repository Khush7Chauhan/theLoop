from __future__ import annotations

import json
from pathlib import Path

import pytest

from the_loop.state.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    Checkpoint,
    CheckpointError,
    CheckpointStore,
    validate_messages_balanced,
)


def make_checkpoint(tmp_path: Path, **overrides) -> Checkpoint:
    values = {
        "run_id": "run-123",
        "created_at": "2026-12-20T10:12:44Z",
        "updated_at": "2026-12-20T10:13:44Z",
        "config_hash": "abc123",
        "model": "test/model",
        "features": ["loop_guard", "test_feedback"],
        "task_prompt": "Fix the tests",
        "turn": 3,
        "tool_calls_used": 4,
        "prompt_tokens": 500,
        "completion_tokens": 200,
        "total_tokens": 700,
        "estimated_cost_usd": 0.0042,
        "elapsed_wall_clock_s": 12.5,
        "status": "in_progress",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Fix the tests"},
        ],
        "feature_state": {"loop_guard": {"turn": 3}, "test_feedback": {"failed": 1}},
        "trace_path": str(tmp_path / "trace.jsonl"),
    }
    values.update(overrides)
    return Checkpoint(**values)


def test_round_trip_preserves_all_fields(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    checkpoint = make_checkpoint(tmp_path)

    saved = store.save(checkpoint)
    loaded = store.load(checkpoint.run_id)

    assert saved == tmp_path / "run-123.json"
    assert loaded.model_dump() == checkpoint.model_dump()


def test_overwrite_is_atomic_and_leaves_no_temp_files(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    first = make_checkpoint(tmp_path, status="in_progress", turn=1)
    store.save(first)
    second = make_checkpoint(tmp_path, status="resolved", turn=9)

    store.save(second)

    assert store.load("run-123").status == "resolved"
    assert store.load("run-123").turn == 9
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_failure_preserves_previous_checkpoint(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path)
    original = make_checkpoint(tmp_path, status="in_progress", turn=2)
    store.save(original)

    replacement = make_checkpoint(tmp_path, status="error", turn=50)

    def fail_replace(_source, _target):
        raise OSError("simulated crash")

    monkeypatch.setattr("the_loop.state.checkpoint.os.replace", fail_replace)
    with pytest.raises(CheckpointError, match="Could not atomically save"):
        store.save(replacement)

    assert store.load("run-123").model_dump() == original.model_dump()
    assert list(tmp_path.glob("*.tmp")) == []


def test_schema_version_mismatch(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    checkpoint = make_checkpoint(tmp_path)
    raw = checkpoint.model_dump(mode="json")
    raw["schema_version"] = 99
    path = tmp_path / "run-123.json"
    tmp_path.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(CheckpointError, match="schema_version"):
        store.load("run-123")


def test_corrupt_json(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "run-123.json").write_text('{"run_id":', encoding="utf-8")

    with pytest.raises(CheckpointError, match="Malformed checkpoint JSON"):
        store.load("run-123")


@pytest.mark.parametrize("run_id", ["../evil", "a/b", "a\\b", ""])
def test_path_traversal_run_ids_are_rejected(tmp_path: Path, run_id: str):
    store = CheckpointStore(tmp_path)
    with pytest.raises(CheckpointError, match="Invalid run_id"):
        store.path_for(run_id)


def test_balanced_tool_messages_are_accepted():
    messages = [
        {"role": "system", "content": "test"},
        {"role": "user", "content": "run tools"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "a"}},
                {"id": "call-2", "type": "function", "function": {"name": "b"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
        {"role": "tool", "tool_call_id": "call-2", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    validate_messages_balanced(messages)


def test_dangling_tool_call_rejected_on_save_and_load(tmp_path: Path):
    dangling = [
        {"role": "user", "content": "run tool"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "a"}}
            ],
        },
    ]
    store = CheckpointStore(tmp_path)

    with pytest.raises(CheckpointError, match="Dangling assistant tool_calls"):
        make_checkpoint(tmp_path, messages=dangling)

    constructed = make_checkpoint(tmp_path)
    constructed = Checkpoint.model_construct(
        **{
            **constructed.model_dump(),
            "messages": dangling,
        }
    )
    with pytest.raises(CheckpointError, match="Dangling assistant tool_calls"):
        store.save(constructed)

    balanced = [
        {"role": "user", "content": "run tool"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "a"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
    ]
    saved = store.save(make_checkpoint(tmp_path, messages=balanced))
    raw = json.loads(saved.read_text(encoding="utf-8"))
    raw["messages"] = dangling
    saved.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(CheckpointError, match="Invalid message integrity"):
        store.load(saved)


def test_list_checkpoints_ignores_tmp_and_missing_directory(tmp_path: Path):
    missing = tmp_path / "missing"
    store = CheckpointStore(missing)
    assert store.list_checkpoints() == []

    store = CheckpointStore(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    store.save(make_checkpoint(tmp_path, run_id="z-run"))
    store.save(make_checkpoint(tmp_path, run_id="a-run"))
    (tmp_path / ".orphan.tmp").write_text("partial", encoding="utf-8")

    assert store.list_checkpoints() == ["a-run", "z-run"]
