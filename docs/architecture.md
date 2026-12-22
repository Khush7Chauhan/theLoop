# System Architecture

This document describes the implemented runtime and evaluation paths in the repository.

## Runtime flow

```mermaid
flowchart LR
    CLI[CLI] --> Agent[Agent Loop]
    Agent --> Guardrails[LoopGuard TestFeedbackGate ContextCompressor]
    Guardrails --> Policy[Policy Engine]
    Policy --> Docker[Docker Sandbox network none non-root]
    Agent --> McpRegistry[McpToolRegistry]
    McpRegistry --> Policy
    Policy --> StdioClient[StdioMcpClient]
    StdioClient --> McpServer[Host MCP Server]
    Agent --> Trace[EventLogger trace jsonl]
    Agent --> Checkpoint[CheckpointStore atomic JSON]
    Trace --> Replay[Offline Replay CLI]
    Checkpoint --> Replay
```

The CLI builds immutable run configuration, resolves the workspace and optional checkpoint, and wires the agent to the concrete LLM client, tool registry, policy approver, event logger, and checkpoint store.

Tool calls pass through `src/the_loop/policy/rules.py` before a tool implementation can run. Shell and test tools then use `run_in_sandbox`; filesystem tools remain inside the workspace checks. MCP calls pass through `McpToolRegistry` and the same policy engine before `StdioMcpClient` dispatches them to a configured host process.

The append-only event trace and checkpoint store are independent outputs of the agent loop. Replay reads the trace only and does not invoke the model or Docker.

## Evaluation flow

```mermaid
flowchart LR
    Sweep[evals run ablations] --> Runner[evals task runner]
    Runner --> Hygiene[diff hygiene]
    Hygiene --> Grader[grader hidden tests]
    Grader --> Taxonomy[taxonomy]
    Grader --> Report
    Taxonomy --> Report
```

The ablation runner loads one of five canonical configs, enforces config invariance apart from feature selection, and runs the evaluation across the 10 task directories. The task runner creates an isolated workspace, protects hidden tests, runs the agent or oracle, grades hidden tests, and computes the workspace diff report.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/the_loop/cli.py` | CLI parsing, replay routing, composition root, exit codes, summary output |
| `src/the_loop/config.py` | Environment and CLI precedence, feature normalization, policy loading, config hash |
| `src/the_loop/agent.py` | Plan-act-observe loop, budget state, feature composition, checkpoint and resume control |
| `src/the_loop/policy/` | Workspace-safe paths, tool decisions, interactive/headless approvals |
| `src/the_loop/tools/` | Filesystem and sandbox-backed tool implementations and schemas |
| `src/the_loop/mcp/` | MCP server config, stdio JSON-RPC client, schemas, and policy-gated registry |
| `src/the_loop/sandbox/docker.py` | The sole Docker CLI invocation layer and container hardening |
| `examples/mcp_docs_server.py` | Stdlib, read-only local Markdown MCP server for offline examples |
| `src/the_loop/state/checkpoint.py` | Typed checkpoint schema, validation, atomic save, load and resume |
| `src/the_loop/observability/` | Append-only JSONL events, summaries, and offline replay |
| `src/the_loop/features/` | Opt-in loop guard, test feedback gate, and JSON-aware context compression |
| `src/the_loop/llm/` | OpenAI-compatible client and cost estimation |
| `evals/configs/` | Baseline and four isolated/combined feature configurations |
| `evals/tasks/` | 10 deterministic tasks with `repo`, `task.md`, `hidden_tests`, and oracle |
| `evals/run_ablations.py` | Five-config sweep, cache control, manifest/export, comparison report |
| `evals/run_eval.py` | Task discovery, task/config hashing, cache, parallel trial orchestration |
| `evals/task_runner.py` | Workspace isolation, agent invocation, hidden-test grading, diff analysis |
| `evals/grader.py` | Task validation, content hashing, hidden-test counting and execution |
| `evals/diff_hygiene.py` | Added/deleted/modified file and visible-test tampering report |
| `evals/taxonomy.py` | Stable deterministic failure classification and feature telemetry |
| `evals/report.py` | Report and comparison metrics rendering |
| `tests/unit/` | Fast unit coverage, policy, resume, replay, Docker logic, and eval plumbing |
| `tests/integration/` | Docker sandbox and evaluation harness integration coverage |
| `Dockerfile.sandbox` | Unprivileged Python sandbox image |
| `.github/workflows/ci.yml` | Unit, smoke, and Docker integration CI jobs |

## Security and isolation boundaries

| Boundary | What is mounted or available | What is blocked or constrained | What stays host-only |
| --- | --- | --- | --- |
| Workspace | One resolved workspace bind-mounted at `/workspace` | Paths outside the workspace, symlinks escaping it, `.loop/`, `.env`, `secrets/` | Repository policy logic and checkpoint/trace I/O |
| Docker container | `/workspace` writable; `/tmp` writable tmpfs | Network; container root writes; Linux capabilities; privileged escalation | Agent host process and Docker CLI process |
| Policy engine | Tool name and arguments | Unknown tools, malformed paths, `.loop/` writes, secret reads/writes, unresolved headless shell asks | Interactive approval decisions |
| MCP stdio server | Configured host process with its configured working directory and environment | MCP calls denied unless explicitly allowed by policy; reference docs server confines reads to its configured root | MCP process is host-side and does not inherit Docker sandbox isolation |
| Runtime state | Trace and run data under `.loop/runs/` | Agent access to `.loop/` through policy | Checkpoints under `.loop/checkpoints/` and event/config state |
| Evaluation workspace | Copy of `repo/` only | Hidden tests before agent start; hidden test source and oracle | Hidden-test execution is run in a sandboxed grading path |
| Replay | Trace JSON lines | Model calls, Docker calls, source mutation | Event parsing and local report formatting |

## Persistence and observability

Each run writes `trace.jsonl` in append-only JSONL form and `summary.json` on completion or error. Checkpoints are stored as validated JSON below `.loop/checkpoints/` unless `--checkpoint-dir` or a checkpoint path changes the location.

Replay can inspect a trace with `$0` model cost because it reads local files only.

For implementation details and trade-offs, see the [ADR index](decisions/README.md).
