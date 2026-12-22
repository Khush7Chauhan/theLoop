"""Lifecycle management and policy-gated execution for MCP tools."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable

from the_loop.mcp.client import (
    McpError,
    McpProtocolError,
    McpTimeoutError,
    StdioMcpClient,
)
from the_loop.mcp.config import McpConfig, McpServerConfig
from the_loop.mcp.schema import (
    MCP_TOOL_PREFIX,
    McpToolSpec,
    mcp_tool_to_openai_schema,
    namespaced_tool_name,
)
from the_loop.policy.rules import PolicyDecision, PolicyEngine
from the_loop.tools.base import ToolResult


class McpToolRegistry:
    """Start configured MCP servers and dispatch only policy-approved tools."""

    def __init__(
        self,
        config: McpConfig,
        policy_engine: PolicyEngine | None = None,
        client_factory: Callable[[McpServerConfig], StdioMcpClient] = StdioMcpClient,
        max_output_chars: int = 16000,
    ):
        self.config = config
        self.policy_engine = policy_engine
        self.client_factory = client_factory
        self.max_output_chars = max_output_chars
        self._clients: dict[str, StdioMcpClient] = {}
        self._tools: dict[str, McpToolSpec] = {}
        self._started = False
        self._closed = False

    def __enter__(self) -> McpToolRegistry:
        return self.start()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    @staticmethod
    def is_mcp_tool(tool_name: str) -> bool:
        return tool_name.startswith(MCP_TOOL_PREFIX)

    def start(self) -> McpToolRegistry:
        """Start enabled servers and discover their allowed tools."""
        if self._started:
            return self
        if self._closed:
            raise McpError("MCP tool registry has already been closed")

        try:
            for server in self.config.servers:
                if not server.enabled:
                    continue

                client = self.client_factory(server)
                self._clients[server.name] = client
                client.start()
                for discovered in client.list_tools():
                    if (
                        server.allowed_tools is not None
                        and discovered.name not in server.allowed_tools
                    ):
                        continue

                    spec = discovered.model_copy(
                        update={"server_name": server.name}
                    )
                    namespaced_name = namespaced_tool_name(server.name, spec.name)
                    if namespaced_name in self._tools:
                        raise McpError(
                            f"Duplicate namespaced MCP tool name: {namespaced_name}"
                        )
                    self._tools[namespaced_name] = spec
            self._started = True
            return self
        except Exception as error:
            rollback_errors = self._rollback_clients()
            self._tools.clear()
            if isinstance(error, McpError) and not rollback_errors:
                raise
            message = f"Could not start MCP tool registry: {error}"
            if rollback_errors:
                message += "; rollback close errors: " + "; ".join(rollback_errors)
            raise McpError(message) from error

    def _rollback_clients(self) -> list[str]:
        failures = []
        for server_name, client in reversed(list(self._clients.items())):
            try:
                client.close()
            except Exception as error:
                failures.append(
                    f"{server_name}: {type(error).__name__}: {error}"
                )
        self._clients.clear()
        self._closed = True
        return failures

    def close(self) -> None:
        """Close all started clients; report shutdown errors after attempting all."""
        if self._closed:
            return
        self._closed = True
        failures: list[str] = []
        for server_name, client in reversed(list(self._clients.items())):
            try:
                client.close()
            except Exception as error:
                failures.append(f"{server_name}: {type(error).__name__}: {error}")
        self._clients.clear()
        if failures:
            raise McpError(
                "Could not close all MCP servers: " + "; ".join(failures)
            )

    def list_tools(self) -> list[McpToolSpec]:
        """Return discovered tools in deterministic namespaced-name order."""
        return [
            self._tools[name]
            for name in sorted(self._tools)
        ]

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        """Return schemas only for enabled, allowed, discovered tools."""
        return [
            mcp_tool_to_openai_schema(tool)
            for tool in self.list_tools()
        ]

    def manifest(self) -> dict[str, Any]:
        """Return a stable enabled-server summary without environment values."""
        tools_by_server: dict[str, list[str]] = {
            server.name: [] for server in self.config.servers if server.enabled
        }
        for tool in self._tools.values():
            tools_by_server.setdefault(tool.server_name, []).append(tool.name)

        servers = []
        for server in sorted(
            (item for item in self.config.servers if item.enabled),
            key=lambda item: item.name,
        ):
            allowed_tools = (
                None
                if server.allowed_tools is None
                else sorted(set(server.allowed_tools))
            )
            servers.append(
                {
                    "name": server.name,
                    "command": server.command,
                    "args": list(server.args),
                    "allowed_tools": allowed_tools,
                    "tools": sorted(tools_by_server.get(server.name, [])),
                }
            )
        return {"servers": servers}

    def manifest_hash(self) -> str:
        """Return the SHA-256 hash of the secret-free canonical manifest."""
        canonical = json.dumps(
            self.manifest(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> tuple[ToolResult, PolicyDecision | None]:
        """Call a registered MCP tool and return its result plus policy decision."""
        spec = self._tools.get(tool_name)
        if spec is None:
            return (
                ToolResult.failure(
                    "not_found",
                    f"Unknown or unavailable MCP tool: {tool_name}",
                    retryable=False,
                ),
                None,
            )

        if self.policy_engine is None:
            return (
                ToolResult.failure(
                    "denied",
                    "MCP tool denied by default; an explicit policy allow rule is required",
                    retryable=False,
                ),
                None,
            )

        decision = self.policy_engine.evaluate(tool_name, arguments)
        if decision.decision != "allow":
            return (
                ToolResult.failure(
                    "denied",
                    decision.message or decision.reason or "MCP tool call denied by policy",
                    retryable=False,
                ),
                decision,
            )

        started_at = time.monotonic()
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return (
                ToolResult.failure(
                    "validation_error",
                    "MCP tool arguments must be a dictionary.",
                    retryable=False,
                    duration_ms=_duration_ms(started_at),
                ),
                decision,
            )

        client = self._clients[spec.server_name]
        try:
            result = client.call_tool(
                spec.name,
                arguments,
                max_chars=self.max_output_chars,
            )
        except McpTimeoutError as error:
            return (
                ToolResult.failure(
                    "timeout",
                    str(error),
                    retryable=True,
                    duration_ms=_duration_ms(started_at),
                ),
                decision,
            )
        except (McpProtocolError, McpError) as error:
            return (
                ToolResult.failure(
                    "mcp_protocol_error",
                    str(error),
                    retryable=False,
                    duration_ms=_duration_ms(started_at),
                ),
                decision,
            )

        duration_ms = _duration_ms(started_at)
        if result.ok:
            return (
                ToolResult.success(result.text, duration_ms=duration_ms),
                decision,
            )
        return (
            ToolResult.failure(
                "mcp_tool_error",
                result.text,
                retryable=True,
                duration_ms=duration_ms,
            ),
            decision,
        )


def _duration_ms(started_at: float) -> int:
    return max(0, int(round((time.monotonic() - started_at) * 1000)))
