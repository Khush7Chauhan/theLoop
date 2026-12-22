"""Decoupled plan -> act -> observe agent loop.

The agent deliberately knows nothing about Docker, subprocesses, filesystem
paths, policy rules, or approvals.  It talks only to the injected LLM client,
tool registry, event logger, and config object.
"""

from __future__ import annotations

import copy
import json
import time
import uuid
from pathlib import Path
from typing import Any

from the_loop.llm.pricing import estimate_cost_usd
from the_loop.observability.events import utc_timestamp
from the_loop.observability.summary import RunSummary
from the_loop.state.checkpoint import Checkpoint, CheckpointError, CheckpointStore
from the_loop.tools.registry import ToolOutcome
from the_loop.tools.base import ToolResult

SYSTEM_PROMPT = (
    "You are a tiny coding agent. Use tools when you need to inspect "
    "or change the workspace. Paths must stay inside the workspace. "
    "When you have enough information, answer clearly."
)


class Agent:
    """Run one task against injected collaborators."""

    def __init__(
        self,
        *,
        llm_client: Any,
        tool_registry: Any,
        event_logger: Any,
        config: Any,
        trace_path: str,
        system_prompt: str = SYSTEM_PROMPT,
        checkpoint_store: CheckpointStore | None = None,
        mcp_registry: Any | None = None,
    ):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.event_logger = event_logger
        self.config = config
        self.trace_path = trace_path
        self.system_prompt = system_prompt
        self.messages: list[dict] = []
        self.mcp_registry = mcp_registry
        checkpoint_dir = getattr(config, "checkpoint_dir", None)
        self.checkpoint_store = checkpoint_store or (
            CheckpointStore(checkpoint_dir) if checkpoint_dir is not None else None
        )
        if self.mcp_registry is not None:
            built_in_names = {
                str(schema.get("function", {}).get("name", ""))
                for schema in self.tool_registry.tool_schemas()
                if isinstance(schema, dict)
            }
            mcp_names = {
                str(schema.get("function", {}).get("name", ""))
                for schema in self.mcp_registry.openai_tool_schemas()
                if isinstance(schema, dict)
            }
            collisions = sorted(built_in_names & mcp_names)
            if collisions:
                raise ValueError(
                    "MCP tool name collides with built-in tool name: "
                    + ", ".join(collisions)
                )

    def _wall_clock_exceeded(self, started: float) -> bool:
        limit = getattr(self.config, "max_wall_clock_s", None)
        return limit is not None and (time.monotonic() - started) >= limit

    def _config_hash(self) -> str:
        hasher = getattr(self.config, "config_hash", None)
        if callable(hasher):
            return str(hasher())
        return str(getattr(self.config, "config_hash", ""))

    def _emit(self, event_type: str, **fields: Any) -> None:
        emitter = getattr(self.event_logger, "emit", None)
        if callable(emitter):
            emitter(event_type, **fields)
            return
        method = getattr(self.event_logger, event_type, None)
        if callable(method):
            method(**fields)
            return
        logger = getattr(self.event_logger, "log", None)
        if callable(logger):
            logger(event_type, **fields)

    @staticmethod
    def _tool_call_id(tool_call: Any) -> str:
        if isinstance(tool_call, dict):
            return str(tool_call.get("id", ""))
        return str(getattr(tool_call, "id", ""))

    @staticmethod
    def _tool_call_parts(tool_call: Any) -> tuple[str, str]:
        function = getattr(tool_call, "function", None)
        if function is not None:
            return (
                str(getattr(function, "name", "") or ""),
                str(getattr(function, "arguments", "{}") or "{}"),
            )
        if isinstance(tool_call, dict):
            function = tool_call.get("function", {})
            if isinstance(function, dict):
                return (
                    str(function.get("name", "") or ""),
                    str(function.get("arguments", "{}") or "{}"),
                )
            return (
                str(tool_call.get("name", "") or ""),
                str(tool_call.get("arguments", "{}") or "{}"),
            )
        return (
            str(getattr(tool_call, "name", "") or ""),
            str(getattr(tool_call, "arguments", "{}") or "{}"),
        )

    def _tool_schemas(self) -> list[dict]:
        if self.mcp_registry is None:
            return self.tool_registry.tool_schemas()
        return [
            *self.tool_registry.tool_schemas(),
            *self.mcp_registry.openai_tool_schemas(),
        ]

    def _save_checkpoint(
        self,
        *,
        status: str,
        run_id: str,
        created_at: str,
        task: str,
        state: dict[str, Any],
        started: float,
        guard: Any,
        test_gate: Any,
    ) -> None:
        if self.checkpoint_store is None:
            return

        prompt_tokens = state["prompt_tokens"]
        completion_tokens = state["completion_tokens"]
        checkpoint = Checkpoint(
            run_id=run_id,
            created_at=created_at,
            updated_at=utc_timestamp(),
            config_hash=self._config_hash(),
            model=str(getattr(self.config, "model", "")),
            features=sorted(getattr(self.config, "features", frozenset())),
            task_prompt=task,
            turn=state["turns"],
            tool_calls_used=state["tool_calls"],
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=state["total_tokens"],
            estimated_cost_usd=state["estimated_cost_usd"],
            elapsed_wall_clock_s=max(0.0, time.monotonic() - started),
            status=status,
            messages=self.messages,
            feature_state={
                **({"loop_guard": guard.to_state()} if guard is not None else {}),
                **(
                    {"test_feedback": test_gate.to_state()}
                    if test_gate is not None
                    else {}
                ),
            },
            trace_path=self.trace_path,
        )
        path = self.checkpoint_store.save(checkpoint)
        self._emit(
            "checkpoint_saved",
            run_id=run_id,
            turn=checkpoint.turn,
            status=status,
            path=str(path),
        )

    def run(
        self,
        task: str | None = None,
        *,
        resume_from: str | Path | Checkpoint | None = None,
        allow_config_drift: bool = False,
        trace_path: str | None = None,
    ) -> RunSummary:
        checkpoint: Checkpoint | None = None
        if resume_from is not None:
            if isinstance(resume_from, Checkpoint):
                checkpoint = Checkpoint.model_validate(resume_from.model_dump())
            else:
                if self.checkpoint_store is None:
                    if isinstance(resume_from, Path) or str(resume_from).lower().endswith(
                        ".json"
                    ):
                        self.checkpoint_store = CheckpointStore(
                            Path(resume_from).expanduser().resolve().parent
                        )
                    else:
                        raise CheckpointError(
                            "A checkpoint directory is required to resume by run ID."
                        )
                checkpoint = self.checkpoint_store.load(resume_from)

            if checkpoint.status == "resolved":
                raise CheckpointError(
                    f"Checkpoint {checkpoint.run_id!r} is already resolved."
                )
            config_drift = checkpoint.config_hash != self._config_hash()
            if config_drift and not allow_config_drift:
                raise CheckpointError(
                    "Checkpoint configuration hash "
                    f"{checkpoint.config_hash} differs from current configuration "
                    f"{self._config_hash()}; use --allow-config-drift to resume."
                )
            task = checkpoint.task_prompt
        elif task is None:
            raise ValueError("A task prompt is required for a new run.")
        else:
            config_drift = False

        started = time.monotonic()
        status = "error"
        if checkpoint is None:
            trace_parent = Path(self.trace_path).parent.name
            run_id = trace_parent or uuid.uuid4().hex
            if (
                run_id in {".", ".."}
                or ".." in run_id
                or not all(
                    character.isalnum() or character in "._-" for character in run_id
                )
            ):
                run_id = uuid.uuid4().hex
            created_at = utc_timestamp()
            state = {
                "turns": 0,
                "tool_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "base_prompt_tokens": 0,
                "base_completion_tokens": 0,
                "base_estimated_cost_usd": 0.0,
                "reprice_cumulative_cost": True,
            }
        else:
            run_id = checkpoint.run_id
            created_at = checkpoint.created_at
            state = {
                "turns": checkpoint.turn,
                "tool_calls": checkpoint.tool_calls_used,
                "prompt_tokens": checkpoint.prompt_tokens,
                "completion_tokens": checkpoint.completion_tokens,
                "total_tokens": checkpoint.total_tokens,
                "estimated_cost_usd": checkpoint.estimated_cost_usd,
                "base_prompt_tokens": checkpoint.prompt_tokens,
                "base_completion_tokens": checkpoint.completion_tokens,
                "base_estimated_cost_usd": checkpoint.estimated_cost_usd,
                "reprice_cumulative_cost": checkpoint.model
                == str(getattr(self.config, "model", "")),
            }
            started -= checkpoint.elapsed_wall_clock_s

        self.trace_path = (
            trace_path
            or (checkpoint.trace_path if checkpoint and checkpoint.trace_path else None)
            or self.trace_path
        )
        pending_tool_calls: list[Any] = []
        max_turns = int(getattr(self.config, "max_turns", 8))
        max_tool_calls = int(getattr(self.config, "max_tool_calls", 12))
        max_tokens = getattr(self.config, "max_tokens", None)
        guard = None
        test_gate = None
        compressor = None
        features = getattr(self.config, "features", frozenset())
        if "loop_guard" in features:
            from the_loop.features.loop_guard import LoopGuard

            guard = (
                LoopGuard.from_state(checkpoint.feature_state["loop_guard"])
                if checkpoint is not None
                and "loop_guard" in checkpoint.feature_state
                else LoopGuard()
            )
        if "test_feedback" in features:
            from the_loop.features.test_feedback import TestFeedbackGate

            test_gate = (
                TestFeedbackGate.from_state(checkpoint.feature_state["test_feedback"])
                if checkpoint is not None
                and "test_feedback" in checkpoint.feature_state
                else TestFeedbackGate()
            )
        if "compression" in features:
            from the_loop.features.compression import ContextCompressor

            compressor = ContextCompressor()

        self.messages = (
            copy.deepcopy(checkpoint.messages)
            if checkpoint is not None
            else [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": task},
            ]
        )

        def cancel_pending_tool_calls(reason: str) -> None:
            for pending_call in pending_tool_calls:
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": self._tool_call_id(pending_call),
                        "content": json.dumps(
                            {"cancelled": True, "reason": reason},
                            separators=(",", ":"),
                        ),
                    }
                )
            pending_tool_calls.clear()

        try:
            if checkpoint is not None:
                self._emit(
                    "run_resumed",
                    run_id=run_id,
                    resumed_from_turn=checkpoint.turn,
                    previous_status=checkpoint.status,
                    config_drift=config_drift,
                )
            else:
                self._emit(
                    "run_start",
                    task=task,
                    model=getattr(self.config, "model", ""),
                    config_hash=self._config_hash(),
                    headless=bool(getattr(self.config, "headless", False)),
                    max_turns=max_turns,
                    max_tool_calls=max_tool_calls,
                    max_tokens=max_tokens,
                    max_wall_clock_s=getattr(self.config, "max_wall_clock_s", None),
                )

            for turn in range(state["turns"] + 1, max_turns + 1):
                if self._wall_clock_exceeded(started):
                    status = "budget_exceeded"
                    break

                if checkpoint is not None and (
                    (max_tokens is not None and state["total_tokens"] >= int(max_tokens))
                    or state["tool_calls"] >= max_tool_calls
                ):
                    status = "budget_exceeded"
                    break

                state["turns"] = turn
                llm_messages = self.messages
                if compressor is not None:
                    comp = compressor.compress(self.messages)
                    llm_messages = comp.messages
                    if comp.compressed_count > 0:
                        self._emit(
                            "context_compressed",
                            compressed_count=comp.compressed_count,
                            chars_before=comp.chars_before,
                            chars_after=comp.chars_after,
                            chars_saved=comp.chars_before - comp.chars_after,
                        )

                response = self.llm_client.complete(
                    llm_messages,
                    tools=self._tool_schemas(),
                )
                state["prompt_tokens"] += int(getattr(response, "prompt_tokens", 0) or 0)
                state["completion_tokens"] += int(
                    getattr(response, "completion_tokens", 0) or 0
                )
                response_prompt_tokens = int(
                    getattr(response, "prompt_tokens", 0) or 0
                )
                response_completion_tokens = int(
                    getattr(response, "completion_tokens", 0) or 0
                )
                state["total_tokens"] += (
                    response_prompt_tokens + response_completion_tokens
                )
                if state["reprice_cumulative_cost"]:
                    state["estimated_cost_usd"] = estimate_cost_usd(
                        getattr(self.config, "model", ""),
                        state["prompt_tokens"],
                        state["completion_tokens"],
                    )
                else:
                    state["estimated_cost_usd"] = (
                        state["base_estimated_cost_usd"]
                        + estimate_cost_usd(
                            getattr(self.config, "model", ""),
                            state["prompt_tokens"] - state["base_prompt_tokens"],
                            state["completion_tokens"]
                            - state["base_completion_tokens"],
                        )
                    )

                tool_calls = list(getattr(response, "tool_calls", []) or [])
                self._emit(
                    "llm_turn",
                    turn=turn,
                    prompt_tokens=int(getattr(response, "prompt_tokens", 0) or 0),
                    completion_tokens=int(
                        getattr(response, "completion_tokens", 0) or 0
                    ),
                    latency_ms=int(getattr(response, "latency_ms", 0) or 0),
                    tool_call_count=len(tool_calls),
                )

                self.messages.append(response.to_assistant_message())
                pending_tool_calls = list(tool_calls)

                total_tokens = state["total_tokens"]
                if max_tokens is not None and total_tokens >= int(max_tokens):
                    cancel_pending_tool_calls("token_budget_exceeded")
                    status = "budget_exceeded"
                    self._save_checkpoint(
                        status="in_progress",
                        run_id=run_id,
                        created_at=created_at,
                        task=task,
                        state=state,
                        started=started,
                        guard=guard,
                        test_gate=test_gate,
                    )
                    break

                if self._wall_clock_exceeded(started):
                    cancel_pending_tool_calls("wall_clock_budget_exceeded")
                    status = "budget_exceeded"
                    self._save_checkpoint(
                        status="in_progress",
                        run_id=run_id,
                        created_at=created_at,
                        task=task,
                        state=state,
                        started=started,
                        guard=guard,
                        test_gate=test_gate,
                    )
                    break

                if not tool_calls:
                    if test_gate is not None:
                        decision = test_gate.check_completion()
                        if decision.action == "nudge":
                            self._emit(
                                "test_feedback_nudge",
                                reason=decision.reason,
                            )
                            self.messages.append(
                                {
                                    "role": "user",
                                    "content": decision.message or "",
                                }
                            )
                            self._save_checkpoint(
                                status="in_progress",
                                run_id=run_id,
                                created_at=created_at,
                                task=task,
                                state=state,
                                started=started,
                                guard=guard,
                                test_gate=test_gate,
                            )
                            continue
                        if decision.reason in {
                            "tests_blocked",
                            "max_nudges_reached",
                        }:
                            self._emit(
                                "test_feedback_bypass",
                                reason=decision.reason,
                            )
                    content = getattr(response, "content", None)
                    status = (
                        "resolved"
                        if isinstance(content, str) and content.strip()
                        else "gave_up"
                    )
                    self._save_checkpoint(
                        status="in_progress",
                        run_id=run_id,
                        created_at=created_at,
                        task=task,
                        state=state,
                        started=started,
                        guard=guard,
                        test_gate=test_gate,
                    )
                    break

                budget_hit = False
                guard_abort = False
                for tool_call in tool_calls:
                    if self._wall_clock_exceeded(started):
                        cancel_pending_tool_calls("wall_clock_budget_exceeded")
                        status = "budget_exceeded"
                        budget_hit = True
                        break

                    if state["tool_calls"] >= max_tool_calls:
                        cancel_pending_tool_calls("tool_call_budget_exceeded")
                        status = "budget_exceeded"
                        budget_hit = True
                        break

                    tool_name, raw_arguments = self._tool_call_parts(tool_call)
                    if (
                        self.mcp_registry is not None
                        and self.mcp_registry.is_mcp_tool(tool_name)
                    ):
                        parsed_args: dict[str, Any] = {}
                        try:
                            parsed_args = json.loads(raw_arguments or "{}")
                            if not isinstance(parsed_args, dict):
                                raise ValueError("MCP tool arguments must be a JSON object")
                        except (json.JSONDecodeError, TypeError, ValueError) as error:
                            mcp_result = ToolResult.failure(
                                "invalid_tool_arguments",
                                f"Arguments were not valid JSON: {error}",
                                retryable=True,
                            )
                            policy_decision = None
                        else:
                            mcp_result, policy_decision = self.mcp_registry.execute(
                                tool_name,
                                parsed_args,
                            )

                        if policy_decision is None:
                            decision_name = "deny" if not mcp_result.ok else "allow"
                            decision_reason = (
                                "mcp_default_deny"
                                if not mcp_result.ok
                                else "allow"
                            )
                            rule_hint = None
                        else:
                            decision_name = policy_decision.decision
                            decision_reason = policy_decision.reason
                            rule_hint = policy_decision.rule_hint

                        payload = {
                            "ok": mcp_result.ok,
                            "tool": tool_name,
                            "duration_ms": mcp_result.duration_ms,
                        }
                        if mcp_result.ok:
                            payload["result"] = mcp_result.data
                        else:
                            payload.update(
                                {
                                    "error_type": mcp_result.error_type,
                                    "message": mcp_result.message,
                                    "retryable": mcp_result.retryable,
                                }
                            )
                        outcome = ToolOutcome(
                            tool=tool_name,
                            ok=mcp_result.ok,
                            payload=payload,
                            decision=decision_name,
                            reason=decision_reason,
                            rule_hint=rule_hint,
                            error_type=mcp_result.error_type,
                            retryable=mcp_result.retryable,
                            duration_ms=mcp_result.duration_ms,
                            exit_code=mcp_result.exit_code,
                        )
                        guard_result = mcp_result

                        self._emit(
                            "tool_call",
                            tool=tool_name,
                            tool_call_id=self._tool_call_id(tool_call),
                            arguments=parsed_args,
                        )
                    else:
                        outcome = self.tool_registry.execute(tool_call)
                        guard_result = outcome
                    state["tool_calls"] += 1
                    if test_gate is not None:
                        test_gate.record_tool(outcome.tool, outcome)

                    self._emit(
                        "policy_decision",
                        tool=outcome.tool,
                        decision=outcome.decision,
                        reason=outcome.reason,
                        rule_hint=outcome.rule_hint,
                    )
                    self._emit(
                        "tool_result",
                        tool=outcome.tool,
                        ok=outcome.ok,
                        error_type=outcome.error_type,
                        retryable=outcome.retryable,
                        duration_ms=outcome.duration_ms,
                        exit_code=outcome.exit_code,
                        **(
                            {"payload": outcome.payload}
                            if (
                                self.mcp_registry is not None
                                and self.mcp_registry.is_mcp_tool(outcome.tool)
                            )
                            else {}
                        ),
                    )

                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": self._tool_call_id(tool_call),
                            "content": json.dumps(outcome.payload, default=str),
                        }
                    )
                    tool_call_id = self._tool_call_id(tool_call)
                    pending_tool_calls[:] = [
                        pending
                        for pending in pending_tool_calls
                        if self._tool_call_id(pending) != tool_call_id
                    ]

                    if guard is not None:
                        raw_args = (
                            tool_call.get("arguments", "{}")
                            if isinstance(tool_call, dict)
                            else getattr(tool_call, "arguments", "{}")
                        )
                        try:
                            args = json.loads(raw_args or "{}")
                            if not isinstance(args, dict):
                                args = {"value": args}
                        except (json.JSONDecodeError, TypeError):
                            args = {"raw": str(raw_args)}

                        decision = guard.record(outcome.tool, args, guard_result)
                        if decision.action == "nudge":
                            self._emit(
                                "loop_guard_nudge",
                                reason=decision.reason,
                            )
                            cancel_pending_tool_calls("loop_guard_nudge")
                            self.messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "[Loop guard] "
                                        + (decision.message or "Change your approach.")
                                    ),
                                }
                            )
                            break
                        if decision.action == "abort":
                            self._emit(
                                "loop_guard_abort",
                                reason=decision.reason,
                            )
                            cancel_pending_tool_calls("loop_guard_abort")
                            guard_abort = True
                            break

                self._save_checkpoint(
                    status="in_progress",
                    run_id=run_id,
                    created_at=created_at,
                    task=task,
                    state=state,
                    started=started,
                    guard=guard,
                    test_gate=test_gate,
                )
                if budget_hit:
                    break
                if guard_abort:
                    status = "gave_up"
                    break
            else:
                status = "budget_exceeded"

        except Exception as error:  # noqa: BLE001 - the run must still summarize
            cancel_pending_tool_calls("run_error")
            status = "error"
            try:
                self._emit(
                    "error",
                    error_type=type(error).__name__,
                    message=str(error),
                )
            except Exception:  # noqa: BLE001 - never mask the original failure
                pass
        finally:
            wall_clock_s = max(0.0, time.monotonic() - started)
            estimated_cost = state["estimated_cost_usd"]
            self._save_checkpoint(
                status=status,
                run_id=run_id,
                created_at=created_at,
                task=task,
                state=state,
                started=started,
                guard=guard,
                test_gate=test_gate,
            )
            summary = RunSummary(
                status=status,
                turns=state["turns"],
                tool_calls=state["tool_calls"],
                prompt_tokens=state["prompt_tokens"],
                completion_tokens=state["completion_tokens"],
                estimated_cost_usd=estimated_cost,
                wall_clock_s=wall_clock_s,
                config_hash=self._config_hash(),
                trace_path=self.trace_path,
            )
            self._emit(
                "run_end",
                status=summary.status,
                turns=summary.turns,
                tool_calls=summary.tool_calls,
                prompt_tokens=summary.prompt_tokens,
                completion_tokens=summary.completion_tokens,
                estimated_cost_usd=summary.estimated_cost_usd,
                wall_clock_s=summary.wall_clock_s,
                config_hash=summary.config_hash,
            )

        return summary
