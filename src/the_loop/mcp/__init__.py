"""Standalone Model Context Protocol client and schema helpers."""

from the_loop.mcp.client import (
    McpError,
    McpProtocolError,
    McpTimeoutError,
    StdioMcpClient,
)
from the_loop.mcp.config import (
    DEFAULT_MCP_TIMEOUT_S,
    MAX_MCP_TIMEOUT_S,
    McpConfig,
    McpConfigError,
    McpServerConfig,
    load_mcp_config,
)
from the_loop.mcp.schema import (
    MCP_TOOL_PREFIX,
    McpCallResult,
    McpToolSpec,
    format_mcp_call_result,
    mcp_tool_to_openai_schema,
    namespaced_tool_name,
    parse_namespaced_tool_name,
)
from the_loop.mcp.registry import McpToolRegistry

__all__ = [
    "DEFAULT_MCP_TIMEOUT_S",
    "MAX_MCP_TIMEOUT_S",
    "MCP_TOOL_PREFIX",
    "McpCallResult",
    "McpConfig",
    "McpConfigError",
    "McpError",
    "McpProtocolError",
    "McpServerConfig",
    "McpTimeoutError",
    "McpToolRegistry",
    "McpToolSpec",
    "StdioMcpClient",
    "format_mcp_call_result",
    "load_mcp_config",
    "mcp_tool_to_openai_schema",
    "namespaced_tool_name",
    "parse_namespaced_tool_name",
]
