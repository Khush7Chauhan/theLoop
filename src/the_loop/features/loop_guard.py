"""Pure stateful detection for repeated or consecutive tool failures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from the_loop.tools.base import ToolResult


@dataclass(frozen=True)
class LoopGuardDecision:
    action: Literal["continue", "nudge", "abort"]
    reason: str | None = None
    message: str | None = None


class LoopGuard:
    def __init__(
        self,
        *,
        max_identical_failures: int = 2,
        max_consecutive_errors: int = 3,
        max_nudges: int = 1,
    ) -> None:
        if max_identical_failures < 2:
            raise ValueError("max_identical_failures must be at least 2")
        if max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors must be at least 1")
        if max_nudges < 1:
            raise ValueError("max_nudges must be at least 1")

        self.max_identical_failures = max_identical_failures
        self.max_consecutive_errors = max_consecutive_errors
        self.max_nudges = max_nudges
        self._consecutive_errors = 0
        self._failure_counts: dict[tuple[str, str], int] = {}
        self._nudges_used = 0

    def to_state(self) -> dict[str, Any]:
        return {
            "max_identical_failures": self.max_identical_failures,
            "max_consecutive_errors": self.max_consecutive_errors,
            "max_nudges": self.max_nudges,
            "consecutive_errors": self._consecutive_errors,
            "failure_counts": [
                {
                    "tool_name": tool_name,
                    "canonical_args": canonical_args,
                    "count": count,
                }
                for (tool_name, canonical_args), count in sorted(
                    self._failure_counts.items()
                )
            ],
            "nudges_used": self._nudges_used,
        }

    @classmethod
    def from_state(cls, data: dict[str, Any]) -> LoopGuard:
        guard = cls(
            max_identical_failures=data.get("max_identical_failures", 2),
            max_consecutive_errors=data.get("max_consecutive_errors", 3),
            max_nudges=data.get("max_nudges", 1),
        )
        guard._consecutive_errors = data.get("consecutive_errors", 0)
        guard._failure_counts = {
            (item["tool_name"], item["canonical_args"]): item["count"]
            for item in data.get("failure_counts", [])
            if isinstance(item, dict)
            and isinstance(item.get("tool_name"), str)
            and isinstance(item.get("canonical_args"), str)
            and isinstance(item.get("count"), int)
        }
        guard._nudges_used = data.get("nudges_used", 0)
        return guard

    @staticmethod
    def _canonical_args(args: dict) -> str:
        return json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)

    def _trigger(self, reason: str, message: str) -> LoopGuardDecision:
        if self._nudges_used >= self.max_nudges:
            return LoopGuardDecision(action="abort", reason=reason)
        self._nudges_used += 1
        return LoopGuardDecision(action="nudge", reason=reason, message=message)

    def record(
        self, tool_name: str, args: dict, result: ToolResult
    ) -> LoopGuardDecision:
        if getattr(result, "ok", False):
            self._consecutive_errors = 0
            self._failure_counts.clear()
            return LoopGuardDecision(action="continue")

        key = (tool_name, self._canonical_args(args))
        self._consecutive_errors += 1
        repeated_count = self._failure_counts.get(key, 0) + 1
        self._failure_counts[key] = repeated_count

        retryable = bool(getattr(result, "retryable", False))
        if repeated_count >= self.max_identical_failures:
            reason = "repeated_failed_call" if retryable else "non_retryable_repeat"
            message = (
                f"The call to '{tool_name}' with these arguments is repeating "
                "without success. Stop retrying it; inspect the result, change "
                "your strategy, or use a different tool."
            )
            return self._trigger(reason, message)

        if self._consecutive_errors >= self.max_consecutive_errors:
            reason = "consecutive_errors"
            message = (
                f"{self._consecutive_errors} consecutive tool calls have failed. "
                "Change your approach: inspect state or try a different tool "
                "instead of repeating recent failures."
            )
            return self._trigger(reason, message)

        return LoopGuardDecision(action="continue")
