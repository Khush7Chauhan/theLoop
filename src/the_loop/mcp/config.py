"""Typed configuration for standalone MCP servers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

MAX_MCP_TIMEOUT_S = 300.0
DEFAULT_MCP_TIMEOUT_S = 30.0
_SERVER_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class McpConfigError(Exception):
    """Raised when an MCP configuration file cannot be loaded or validated."""


class McpServerConfig(BaseModel):
    """Configuration for one MCP server process."""

    name: str = Field(min_length=1, max_length=32, pattern=_SERVER_NAME_PATTERN.pattern)
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    timeout_s: float = Field(default=DEFAULT_MCP_TIMEOUT_S, gt=0.0, le=MAX_MCP_TIMEOUT_S)
    enabled: bool = True
    allowed_tools: list[str] | None = None

    @field_validator("name")
    @classmethod
    def validate_name_namespace(cls, value: str) -> str:
        if "__" in value:
            raise ValueError("'__' is reserved in MCP server names")
        return value

    @field_validator("command")
    @classmethod
    def validate_command(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("command must name a non-empty executable")
        return value


class McpConfig(BaseModel):
    """Collection of MCP server configurations."""

    servers: list[McpServerConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_server_names(self) -> McpConfig:
        names = [server.name for server in self.servers]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate MCP server names: {', '.join(duplicates)}")
        return self


def load_mcp_config(path: Path | str) -> McpConfig:
    """Load and validate an MCP configuration JSON file."""
    config_path = Path(path).expanduser()
    try:
        raw: Any = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise McpConfigError(f"Could not read MCP config {config_path}: {error}") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise McpConfigError(f"MCP config is not valid JSON: {config_path}: {error}") from error

    try:
        return McpConfig.model_validate(raw)
    except ValidationError as error:
        raise McpConfigError(f"MCP config validation failed for {config_path}: {error}") from error
