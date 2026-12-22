# 0006: MCP Tool Integration

**Status:** Accepted

## Context

The agent needs a bounded path to use tools hosted outside the built-in registry.
External servers must not weaken the existing policy boundary, leak host
environment secrets by default, or make runs appear equivalent after their
configured tool surface changes.

## Decision

MCP servers use a stdlib JSON-RPC 2.0 client over subprocess `stdio`. The client
uses reader threads and queues to match responses and enforce request timeouts,
and drains server `stderr` separately so diagnostics cannot corrupt the JSON-RPC
stream. This transport uses the same line-oriented behavior on Windows and
Linux. The child receives a small inherited environment allowlist plus only
the configured server environment values, not the complete parent environment.
Initialization supports the `2025-11-25` flow and discovery fallback; the
reference server also advertises `2026-07-28`.

Discovered tools are exposed as `mcp__<server>__<tool>` names through
`McpToolRegistry`. Every call passes through `PolicyEngine` before dispatch:
MCP tools are denied unless a matching MCP-scoped allow rule exists, and
matching deny rules take precedence. Server-provided `annotations` are metadata
only and never grant permission.

When MCP is configured, the secret-free `mcp_manifest_hash` is conditionally
included in `config_hash`. It summarizes enabled server commands, arguments,
allowlists, and discovered tools without environment values. With no MCP
manifest, existing `v1.0.0` baseline hashes remain unchanged; with MCP enabled,
tool configuration drift is detected when resuming a checkpoint.

`StdioMcpClient` is the initial transport. A future Streamable HTTP client can
sit behind the same registry boundary without changing agent dispatch or
policy enforcement.

## Alternatives Considered

- **Trusting server annotations:** rejected because remote metadata is not an
  authorization decision.
- **Passing the full host environment:** rejected because unrelated secrets
  would be inherited by child processes.
- **Hashing environment values:** rejected because secrets must not enter
  manifests or checkpoint configuration hashes.
- **Embedding transport in the agent:** rejected in favor of a registry
  boundary that keeps policy and transport concerns separate.

## Consequences / Trade-offs

- MCP is opt-in per tool and remains governed by the existing `allow.tools` and
  `deny.tools` policy shape.
- Stdio servers execute as host subprocesses; they are not inside the Docker
  sandbox. The operator must configure only trusted servers and narrow their
  capabilities.
- Server stderr is drained independently, and request failures remain visible
  to the caller as bounded MCP errors.
- Changes to enabled MCP commands, arguments, allowlists, and discovered tools
  affect resume compatibility without recording configured secret values.
- Additional transports can reuse registry naming, policy checks, and agent
  integration.
