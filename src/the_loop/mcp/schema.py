"""MCP tool schemas and result conversion helpers."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

MCP_TOOL_PREFIX = "mcp__"
_TRUNCATION_MARKER = "\n...[truncated]"


def namespaced_tool_name(server_name: str, tool_name: str) -> str:
    """Return a globally namespaced MCP tool name."""
    return f"{MCP_TOOL_PREFIX}{server_name}__{tool_name}"


def parse_namespaced_tool_name(full_name: str) -> tuple[str, str] | None:
    """Parse an MCP namespaced name, preserving delimiters within the tool name."""
    if not full_name.startswith(MCP_TOOL_PREFIX):
        return None
    parts = full_name[len(MCP_TOOL_PREFIX) :].split("__", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


class McpToolSpec(BaseModel):
    """Tool description returned by an MCP server."""

    server_name: str
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    output_schema: dict[str, Any] | None = None
    annotations: dict[str, Any] = Field(default_factory=dict)


class McpCallResult(BaseModel):
    """Safe text-facing representation of an MCP tool result."""

    ok: bool
    text: str
    is_error: bool = False
    structured_content: Any = None
    truncated: bool = False


def mcp_tool_to_openai_schema(tool: McpToolSpec) -> dict[str, Any]:
    """Convert one MCP tool into the OpenAI function-tool shape."""
    parameters = dict(tool.input_schema)
    parameters.pop("$schema", None)
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})
    return {
        "type": "function",
        "function": {
            "name": namespaced_tool_name(tool.server_name, tool.name),
            "description": tool.description,
            "parameters": parameters,
        },
    }


def _byte_length(value: Any) -> int:
    if isinstance(value, str):
        padding = len(value) - len(value.rstrip("="))
        return max(0, (len(value) * 3) // 4 - padding)
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    return 0


def _format_resource(block: dict[str, Any], *, is_link: bool) -> str:
    resource = block.get("resource")
    if isinstance(resource, dict):
        uri = resource.get("uri", block.get("uri", ""))
        summary = resource.get("text", "") or resource.get("description", "")
    else:
        uri = block.get("uri", "")
        summary = block.get("description", "") or block.get("text", "")
    label = "resource_link" if is_link else "resource"
    details = f"[{label}: {uri}]" if uri else f"[{label}]"
    if summary:
        details += f" {summary}"
    return details


def format_mcp_call_result(
    raw_result: dict[str, Any],
    *,
    max_chars: int = 16000,
) -> McpCallResult:
    """Format MCP result blocks without exposing binary payloads."""
    is_error = bool(raw_result.get("isError", False))
    blocks = raw_result.get("content", [])
    formatted: list[str] = []
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                formatted.append(str(block.get("text", "")))
            elif block_type in {"image", "audio"}:
                mime_type = block.get("mimeType", "unknown")
                byte_count = _byte_length(block.get("data", b""))
                formatted.append(f"[{block_type}: {mime_type}, {byte_count} bytes]")
            elif block_type == "resource":
                formatted.append(_format_resource(block, is_link=False))
            elif block_type == "resource_link":
                formatted.append(_format_resource(block, is_link=True))

    text = "\n".join(part for part in formatted if part)
    structured_content = raw_result.get("structuredContent")
    if not text and "structuredContent" in raw_result:
        text = json.dumps(
            structured_content,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    truncated = len(text) > max_chars
    if truncated:
        if max_chars <= len(_TRUNCATION_MARKER):
            text = _TRUNCATION_MARKER[: max(0, max_chars)]
        else:
            text = text[: max_chars - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
    return McpCallResult(
        ok=not is_error,
        text=text,
        is_error=is_error,
        structured_content=structured_content,
        truncated=truncated,
    )
