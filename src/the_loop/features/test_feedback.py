"""Pure completion gating based on test runs and successful file mutations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from the_loop.tools.base import ToolResult


@dataclass(frozen=True)
class TestFeedbackDecision:
    action: Literal["allow_finish", "nudge"]
    reason: str | None = None
    message: str | None = None


class TestFeedbackGate:
    def __init__(
        self,
        *,
        max_nudges: int = 2,
        mutating_tools: set[str] | frozenset[str] = frozenset(
            {"edit_file", "write_file"}
        ),
    ) -> None:
        self.max_nudges = max_nudges
        self.mutating_tools = frozenset(mutating_tools)
        self.dirty = False
        self.last_test_passed: bool | None = None
        self.tests_blocked = False
        self.nudges_used = 0

    def to_state(self) -> dict[str, Any]:
        return {
            "dirty": self.dirty,
            "last_test_passed": self.last_test_passed,
            "tests_blocked": self.tests_blocked,
            "nudges_used": self.nudges_used,
            "max_nudges": self.max_nudges,
            "mutating_tools": sorted(self.mutating_tools),
        }

    @classmethod
    def from_state(cls, data: dict[str, Any]) -> TestFeedbackGate:
        gate = cls(
            max_nudges=data.get("max_nudges", 2),
            mutating_tools=data.get("mutating_tools", {"edit_file", "write_file"}),
        )
        gate.dirty = data.get("dirty", False)
        gate.last_test_passed = data.get("last_test_passed")
        gate.tests_blocked = data.get("tests_blocked", False)
        gate.nudges_used = data.get("nudges_used", 0)
        return gate

    def record_tool(self, tool_name: str, result: ToolResult) -> None:
        if tool_name in self.mutating_tools and result.ok:
            self.dirty = True
        elif tool_name == "run_tests":
            if result.error_type == "denied" or getattr(
                result, "decision", None
            ) == "deny":
                self.tests_blocked = True
            else:
                self.dirty = False
                self.last_test_passed = result.ok and result.exit_code in (0, None)

    def check_completion(self) -> TestFeedbackDecision:
        if self.tests_blocked:
            return TestFeedbackDecision("allow_finish", reason="tests_blocked")

        if self.dirty:
            if self.nudges_used < self.max_nudges:
                self.nudges_used += 1
                return TestFeedbackDecision(
                    "nudge",
                    reason="untested_edits",
                    message=(
                        "You modified files since the last test run. Call "
                        "`run_tests` before finishing."
                    ),
                )
            return TestFeedbackDecision(
                "allow_finish", reason="max_nudges_reached"
            )

        if self.last_test_passed is False:
            if self.nudges_used < self.max_nudges:
                self.nudges_used += 1
                return TestFeedbackDecision(
                    "nudge",
                    reason="failing_tests",
                    message=(
                        "The last `run_tests` run failed. Inspect its output, "
                        "fix the issue, and call `run_tests` again before finishing."
                    ),
                )
            return TestFeedbackDecision(
                "allow_finish", reason="max_nudges_reached"
            )

        return TestFeedbackDecision("allow_finish")
