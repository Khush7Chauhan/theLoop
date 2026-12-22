# Architecture Decision Records

| ADR | Decision |
| --- | --- |
| [0001: Docker Sandbox and Policy Isolation](0001-docker-sandbox-and-policy-isolation.md) | Run agent-chosen commands in a non-root, network-less container while hard-denying internal loop state. |
| [0002: Composable Opt-in Guardrails](0002-composable-opt-in-guardrails.md) | Keep guardrail behavior behind explicit, composable feature flags. |
| [0003: Two-Sided Evals and Diff Hygiene](0003-two-sided-evals-and-diff-hygiene.md) | Calibrate with a deterministic no-op floor and oracle ceiling, plus hidden tests and diff checks. |
| [0004: Atomic Turn-Boundary Checkpointing](0004-atomic-turn-boundary-checkpointing.md) | Persist complete, validated run state at turn boundaries with atomic replacement. |
| [0005: Offline Append-Only Trace Replay](0005-offline-append-only-trace-replay.md) | Preserve append-only traces and replay them without model or network access. |
| [0006: MCP Tool Integration](0006-mcp-tool-integration.md) | Add policy-gated external tools over stdio with secret-free resume drift protection. |
