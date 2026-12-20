"""Typed, crash-safe run checkpoints."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


CHECKPOINT_SCHEMA_VERSION = 1
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_UTC_Z_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$"
)


class CheckpointError(Exception):
    """Typed error for invalid or inaccessible checkpoints."""


def _validate_run_id(run_id: str) -> str:
    if (
        not isinstance(run_id, str)
        or not run_id
        or any(character.isspace() for character in run_id)
        or "/" in run_id
        or "\\" in run_id
        or ".." in run_id
        or _RUN_ID_PATTERN.fullmatch(run_id) is None
    ):
        raise CheckpointError(f"Invalid run_id: {run_id!r}")
    return run_id


def _validate_utc_z(value: str) -> str:
    if not isinstance(value, str) or _UTC_Z_PATTERN.fullmatch(value) is None:
        raise ValueError("Timestamp must be a UTC ISO 8601 string ending in Z")
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("Timestamp must be a valid UTC ISO 8601 string") from error
    return value


def validate_messages_balanced(messages: list[dict[str, Any]]) -> None:
    """Ensure each assistant tool-call batch has matching tool responses."""
    for assistant_index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue

        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue

        expected: set[str] = set()
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                raise CheckpointError(
                    f"Invalid tool call at message index {assistant_index}: "
                    "each tool_call must be an object"
                )
            tool_call_id = tool_call.get("id")
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise CheckpointError(
                    f"Invalid tool_call_id at message index {assistant_index}"
                )
            expected.add(tool_call_id)

        answered: set[str] = set()
        for response_index in range(assistant_index + 1, len(messages)):
            response = messages[response_index]
            if not isinstance(response, dict):
                continue
            role = response.get("role")
            if role in ("assistant", "user"):
                break
            if role == "tool":
                tool_call_id = response.get("tool_call_id")
                if isinstance(tool_call_id, str) and tool_call_id in expected:
                    answered.add(tool_call_id)

        missing = sorted(expected - answered)
        if missing:
            raise CheckpointError(
                "Dangling assistant tool_calls: missing tool responses for "
                f"tool_call_id(s): {', '.join(missing)}"
            )


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: int = CHECKPOINT_SCHEMA_VERSION
    run_id: str
    created_at: str
    updated_at: str
    config_hash: str
    model: str
    features: list[str] = Field(default_factory=list)
    task_prompt: str
    turn: int = 0
    tool_calls_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    elapsed_wall_clock_s: float = 0.0
    status: Literal[
        "in_progress", "resolved", "gave_up", "budget_exceeded", "error"
    ] = "in_progress"
    messages: list[dict[str, Any]] = Field(default_factory=list)
    feature_state: dict[str, Any] = Field(default_factory=dict)
    trace_path: str | None = None

    @field_validator("run_id")
    @classmethod
    def validate_run_id_field(cls, value: str) -> str:
        return _validate_run_id(value)

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_timestamp(cls, value: str) -> str:
        return _validate_utc_z(value)

    @field_validator(
        "turn",
        "tool_calls_used",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    )
    @classmethod
    def validate_nonnegative_int(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Value must be greater than or equal to 0")
        return value

    @field_validator("estimated_cost_usd", "elapsed_wall_clock_s")
    @classmethod
    def validate_nonnegative_float(cls, value: float) -> float:
        if value < 0.0:
            raise ValueError("Value must be greater than or equal to 0.0")
        return value

    @field_validator("messages")
    @classmethod
    def validate_message_integrity(
        cls, value: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        validate_messages_balanced(value)
        return value


class CheckpointStore:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)

    def path_for(self, run_id: str) -> Path:
        validated = _validate_run_id(run_id)
        return self.base_dir / f"{validated}.json"

    def save(self, checkpoint: Checkpoint) -> Path:
        validate_messages_balanced(checkpoint.messages)
        target_path = self.path_for(checkpoint.run_id)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.base_dir,
                prefix=f".{checkpoint.run_id}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                tmp_path = Path(temporary.name)
                temporary.write(checkpoint.model_dump_json(indent=2).encode("utf-8"))
                temporary.flush()
                os.fsync(temporary.fileno())

            os.replace(tmp_path, target_path)
            tmp_path = None
            return target_path
        except BaseException as error:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if isinstance(error, CheckpointError):
                raise
            raise CheckpointError(
                f"Could not atomically save checkpoint {checkpoint.run_id!r}: {error}"
            ) from error

    def load(self, run_id_or_path: str | Path) -> Checkpoint:
        if isinstance(run_id_or_path, Path):
            path = run_id_or_path
        elif isinstance(run_id_or_path, str) and run_id_or_path.lower().endswith(".json"):
            path = Path(run_id_or_path)
        else:
            path = self.path_for(run_id_or_path)

        if not path.exists():
            raise CheckpointError(f"Checkpoint not found: {path}")
        if not path.is_file():
            raise CheckpointError(f"Checkpoint is not a regular file: {path}")

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise CheckpointError(
                f"Malformed checkpoint JSON at {path}: "
                f"(line {error.lineno}, column {error.colno}): {error.msg}"
            ) from error
        except (OSError, UnicodeDecodeError) as error:
            raise CheckpointError(f"Could not read checkpoint {path}: {error}") from error

        if not isinstance(raw, dict):
            raise CheckpointError(f"Checkpoint JSON must be an object: {path}")
        if raw.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint schema_version: "
                f"{raw.get('schema_version')!r}"
            )

        try:
            checkpoint = Checkpoint.model_validate(raw)
        except CheckpointError as error:
            raise CheckpointError(
                f"Invalid message integrity in {path}: {error}"
            ) from error
        except ValidationError as error:
            raise CheckpointError(f"Invalid checkpoint at {path}: {error}") from error

        try:
            validate_messages_balanced(checkpoint.messages)
        except CheckpointError as error:
            raise CheckpointError(f"Invalid message integrity in {path}: {error}") from error
        return checkpoint

    def list_checkpoints(self) -> list[str]:
        if not self.base_dir.exists():
            return []
        if not self.base_dir.is_dir():
            return []
        return sorted(
            path.stem
            for path in self.base_dir.glob("*.json")
            if path.is_file()
        )

    def exists(self, run_id: str) -> bool:
        return self.path_for(run_id).is_file()

    def delete(self, run_id: str) -> bool:
        path = self.path_for(run_id)
        if not path.is_file():
            return False
        try:
            path.unlink()
            return True
        except OSError as error:
            raise CheckpointError(
                f"Could not delete checkpoint {run_id!r}: {error}"
            ) from error
