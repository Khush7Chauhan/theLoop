"""Windows- and Linux-safe JSON-RPC stdio transport for MCP servers."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from typing import Any, TextIO

from pydantic import ValidationError

from the_loop.mcp.config import McpServerConfig
from the_loop.mcp.schema import McpCallResult, McpToolSpec, format_mcp_call_result

_EOF = object()
_INHERITED_ENV = (
    "PATH",
    "SYSTEMROOT",
    "PATHEXT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "PYTHONPATH",
)
_MAX_TOOL_PAGES = 100


class McpError(Exception):
    """Base exception for MCP client failures."""


class McpTimeoutError(McpError):
    """Raised when an MCP response misses its deadline."""


class McpProtocolError(McpError):
    """Raised when an MCP server violates JSON-RPC or MCP expectations."""

    def __init__(self, message: str, *, code: int | None = None):
        super().__init__(message)
        self.code = code


class StdioMcpClient:
    """JSON-RPC 2.0 client communicating with a subprocess over stdio."""

    def __init__(self, config: McpServerConfig):
        self.config = config
        self._process: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[Any] = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=50)
        self._request_lock = threading.Lock()
        self._next_id = 1
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._closed = False

    def __enter__(self) -> StdioMcpClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def start(self) -> StdioMcpClient:
        """Start the server process and complete the MCP initialization handshake."""
        if self._process is not None and self._process.poll() is None:
            return self
        if self._closed:
            raise McpError("MCP client has already been closed")

        safe_env = {key: os.environ[key] for key in _INHERITED_ENV if key in os.environ}
        safe_env.update(self.config.env)
        try:
            self._process = subprocess.Popen(
                [self.config.command, *self.config.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.config.cwd,
                env=safe_env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            raise McpError(f"Could not start MCP server {self.config.name}: {error}") from error

        assert self._process.stdout is not None
        assert self._process.stderr is not None
        self._stdout_thread = threading.Thread(
            target=self._read_stdout,
            args=(self._process.stdout,),
            name=f"mcp-{self.config.name}-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self._process.stderr,),
            name=f"mcp-{self.config.name}-stderr",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        initialized = False
        try:
            self._initialize()
            initialized = True
        finally:
            if not initialized:
                self.close()
        return self

    def _read_stdout(self, stream: TextIO) -> None:
        try:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError as error:
                    self._responses.put(error)
                else:
                    self._responses.put(message)
        except OSError as error:
            self._responses.put(error)
        finally:
            self._responses.put(_EOF)

    def _drain_stderr(self, stream: TextIO) -> None:
        try:
            for line in stream:
                self._stderr_lines.append(line.rstrip())
        except OSError:
            return

    def _stderr_context(self) -> str:
        tail = "\n".join(self._stderr_lines)
        return f"\nMCP server stderr (last lines):\n{tail}" if tail else "\nMCP server stderr: <empty>"

    def _write_message(self, message: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise McpProtocolError(f"MCP server is not running.{self._stderr_context()}")
        try:
            process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
            process.stdin.flush()
        except OSError as error:
            raise McpProtocolError(
                f"Could not write to MCP server: {error}.{self._stderr_context()}"
            ) from error

    def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        timeout = self.config.timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + max(0.0, timeout)
        with self._request_lock:
            request_id = self._next_id
            self._next_id += 1
            self._write_message(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params or {},
                }
            )

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise McpTimeoutError(
                        f"MCP request {method!r} timed out after {timeout:g}s."
                    )
                try:
                    message = self._responses.get(timeout=remaining)
                except queue.Empty as error:
                    raise McpTimeoutError(
                        f"MCP request {method!r} timed out after {timeout:g}s."
                    ) from error

                if message is _EOF:
                    raise McpProtocolError(
                        f"MCP server closed stdout while handling {method!r}."
                        f"{self._stderr_context()}"
                    )
                if isinstance(message, json.JSONDecodeError):
                    raise McpProtocolError(
                        f"MCP server emitted malformed JSON: {message}."
                        f"{self._stderr_context()}"
                    ) from message
                if isinstance(message, OSError):
                    raise McpProtocolError(
                        f"Could not read MCP server stdout: {message}."
                        f"{self._stderr_context()}"
                    ) from message
                if not isinstance(message, dict):
                    raise McpProtocolError(
                        f"MCP server returned a non-object JSON-RPC message."
                        f"{self._stderr_context()}"
                    )
                if "id" not in message:
                    continue
                if message.get("id") != request_id:
                    raise McpProtocolError(
                        f"MCP server returned unexpected response id {message.get('id')!r}."
                        f"{self._stderr_context()}"
                    )
                if "error" in message:
                    error = message["error"]
                    code = error.get("code") if isinstance(error, dict) else None
                    detail = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                    try:
                        error_code = int(code) if code is not None else None
                    except (TypeError, ValueError):
                        error_code = None
                    raise McpProtocolError(
                        f"MCP server returned JSON-RPC error for {method!r}"
                        f" ({error_code}): {detail}.{self._stderr_context()}",
                        code=error_code,
                    )
                result = message.get("result")
                if not isinstance(result, dict):
                    raise McpProtocolError(
                        f"MCP response for {method!r} must contain an object result."
                        f"{self._stderr_context()}"
                    )
                return result

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._write_message(
            {"jsonrpc": "2.0", "method": method, "params": params or {}}
        )

    def _initialize(self) -> None:
        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": "2025-11-25",
                    "clientInfo": {"name": "the-loop", "version": "1.0.0"},
                    "capabilities": {},
                },
            )
        except McpProtocolError as error:
            if error.code != -32601:
                raise
            try:
                self._request("server/discover")
            except McpProtocolError as discover_error:
                if discover_error.code != -32601:
                    raise
                self.list_tools()
            return
        self._notify("notifications/initialized")

    def list_tools(self, timeout_s: float | None = None) -> list[McpToolSpec]:
        """List server tools, following bounded MCP cursor pagination."""
        tools: list[McpToolSpec] = []
        cursor: Any = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_TOOL_PAGES):
            params = {"cursor": cursor} if cursor is not None else {}
            result = self._request("tools/list", params, timeout_s)
            page = result.get("tools", [])
            if not isinstance(page, list):
                raise McpProtocolError("MCP tools/list result 'tools' must be a list.")
            for item in page:
                if not isinstance(item, dict):
                    raise McpProtocolError("MCP tools/list returned a non-object tool.")
                try:
                    tools.append(
                        McpToolSpec(
                            server_name=self.config.name,
                            name=item.get("name"),
                            description=item.get("description", ""),
                            input_schema=item.get("inputSchema", {}),
                            output_schema=item.get("outputSchema"),
                            annotations=item.get("annotations", {}),
                        )
                    )
                except ValidationError as error:
                    raise McpProtocolError(
                        f"MCP tools/list returned an invalid tool: {error}"
                    ) from error
            cursor = result.get("nextCursor")
            if cursor is None:
                return tools
            cursor_key = json.dumps(cursor, sort_keys=True, separators=(",", ":"))
            if cursor_key in seen_cursors:
                raise McpProtocolError("MCP tools/list repeated a pagination cursor.")
            seen_cursors.add(cursor_key)
        raise McpProtocolError(
            f"MCP tools/list exceeded the {_MAX_TOOL_PAGES}-page pagination limit."
        )

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        max_chars: int = 16000,
    ) -> McpCallResult:
        """Invoke a server-local tool and format its result."""
        result = self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            timeout_s,
        )
        return format_mcp_call_result(result, max_chars=max_chars)

    def close(self) -> None:
        """Close the subprocess, escalating to terminate/kill after bounded waits."""
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process is None:
            return

        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                process.terminate()
            except OSError:
                pass
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except OSError:
                    pass
                process.wait()

        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        for thread in (self._stdout_thread, self._stderr_thread):
            if thread is not None:
                thread.join(timeout=0.2)
