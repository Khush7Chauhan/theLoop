"""Pure, non-destructive compaction of stale tool output messages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompressionResult:
    messages: list[dict]
    compressed_count: int
    chars_before: int
    chars_after: int


def _serialized_chars(messages: list[dict]) -> int:
    return sum(
        len(json.dumps(message, ensure_ascii=False, default=str))
        for message in messages
    )


def _compact_text(text: str, max_stale_tool_chars: int) -> str:
    keep = max(1, min(100, len(text) // 3))
    if keep * 2 >= len(text):
        keep = max(1, (len(text) - 1) // 2)
    removed = len(text) - (keep * 2)
    if removed <= 0:
        return text
    return (
        text[:keep]
        + f"\n...[compressed {removed} chars]...\n"
        + text[-keep:]
    )


def _compact_json_value(value: Any, max_stale_tool_chars: int) -> Any:
    if isinstance(value, str):
        if len(value) > max_stale_tool_chars:
            return _compact_text(value, max_stale_tool_chars)
        return value
    if isinstance(value, list):
        return [
            _compact_json_value(item, max_stale_tool_chars)
            for item in value
        ]
    if isinstance(value, dict):
        return {
            key: _compact_json_value(item, max_stale_tool_chars)
            for key, item in value.items()
        }
    return value


class ContextCompressor:
    def __init__(
        self,
        *,
        keep_recent_tool_messages: int = 2,
        min_total_chars: int = 4000,
        max_stale_tool_chars: int = 300,
    ) -> None:
        self.keep_recent_tool_messages = max(0, int(keep_recent_tool_messages))
        self.min_total_chars = max(0, int(min_total_chars))
        self.max_stale_tool_chars = max(1, int(max_stale_tool_chars))

    def compress(self, messages: list[dict]) -> CompressionResult:
        copied = [dict(message) for message in messages]
        chars_before = _serialized_chars(copied)
        if chars_before <= self.min_total_chars:
            return CompressionResult(
                messages=copied,
                compressed_count=0,
                chars_before=chars_before,
                chars_after=chars_before,
            )

        tool_indices = [
            index
            for index, message in enumerate(copied)
            if message.get("role") == "tool"
        ]
        recent_count = self.keep_recent_tool_messages
        protected = set(
            tool_indices[-recent_count:] if recent_count > 0 else []
        )
        compressed_count = 0

        for index, message in enumerate(copied):
            if index in protected:
                continue
            if message.get("role") != "tool":
                continue

            content = message.get("content")
            if not isinstance(content, str) or len(content) <= self.max_stale_tool_chars:
                continue

            compacted: str
            try:
                parsed = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                parsed = None

            if isinstance(parsed, dict):
                compacted_dict = _compact_json_value(
                    parsed,
                    self.max_stale_tool_chars,
                )
                compacted = json.dumps(
                    compacted_dict,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            else:
                compacted = _compact_text(content, self.max_stale_tool_chars)

            if len(compacted) < len(content):
                modified = dict(message)
                modified["content"] = compacted
                copied[index] = modified
                compressed_count += 1

        chars_after = _serialized_chars(copied)
        return CompressionResult(
            messages=copied,
            compressed_count=compressed_count,
            chars_before=chars_before,
            chars_after=chars_after,
        )


def compress_messages(
    messages: list[dict],
    *,
    keep_recent_tool_messages: int = 2,
    min_total_chars: int = 4000,
    max_stale_tool_chars: int = 300,
) -> CompressionResult:
    return ContextCompressor(
        keep_recent_tool_messages=keep_recent_tool_messages,
        min_total_chars=min_total_chars,
        max_stale_tool_chars=max_stale_tool_chars,
    ).compress(messages)
