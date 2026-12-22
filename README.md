# the-loop

A policy-guarded coding-agent loop with an isolated Docker runtime, crash-safe checkpoints, offline trace replay, and deterministic evaluation tooling.

[![CI](https://github.com/Khush7Chauhan/theLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/Khush7Chauhan/theLoop/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)](pyproject.toml)
[![Docker](https://img.shields.io/badge/docker-sandbox-2496ED)](Dockerfile.sandbox)

## Architecture Overview

```mermaid
flowchart LR
    CLI[CLI] --> Agent[Agent Loop]
    Agent --> Policy[Policy Engine]
    Policy --> Sandbox[Docker Sandbox]
    Agent --> McpRegistry[McpToolRegistry]
    McpRegistry --> Policy
    Policy --> McpServer[Host MCP Server over stdio]
    Agent --> Trace[trace jsonl]
    Agent --> Checkpoint[Checkpoint JSON]
    Trace --> Replay[Offline Replay]
    Checkpoint --> Replay
```

The CLI routes normal runs and `replay` through `src/the_loop/cli.py`.

## Key Design Decisions

| Decision | Design |
| --- | --- |
| Sandbox isolation | Run commands in a non-root, network-disabled Docker container; enforce workspace and secret boundaries in policy. |
| Opt-in guardrails | Keep the baseline unchanged with `features=[]`; enable loop guard, test feedback, and compression independently. |
| Atomic checkpoints | Validate complete turn state and replace checkpoints atomically so interrupted writes cannot corrupt the last saved state. |
| Offline replay | Append-only traces can be inspected locally without model or Docker calls, including after a partial final line. |
| Two-sided evals and diff hygiene | Verify the deterministic `0/10` floor and `10/10` oracle ceiling; grade hidden tests and report visible-test tampering. |
| Default-deny MCP | Require explicit policy allows for external tools; matching denies win, and server annotations do not authorize calls. |

## Key Engineering Features

- **Sandbox and policy engine:** Agent-chosen commands run in Docker with `--network=none`, no Linux capabilities, a read-only root, and a non-root `sandbox` user. `.loop/`, secrets, workspace escapes, and unknown tools are denied.
- **Composable guardrails:** `loop_guard`, `test_feedback`, and JSON-aware `compression` are independent opt-in features; `features=[]` preserves the baseline.
- **Crash-safe checkpointing and resume:** Turn boundaries write validated atomic JSON checkpoints and restore canonical history, feature state, and cumulative budgets with `--resume`.
- **Offline `$0` trace replay:** Append-only `trace.jsonl` is replayed locally, with corrupt-tail tolerance and resumed segment markers.
- **MCP external tools:** Configured stdio servers expose `mcp__<server>__<tool>` names, are default-deny until explicitly allowed by policy, and contribute a secret-free manifest to `config_hash` so resume detects MCP tool drift.
- **Two-sided evaluation harness:** 10 deterministic tasks span 5 single-module and 5 multi-file bugs, with diff hygiene, hidden tests, cache hashing, and deterministic failure taxonomy.
- **GitHub Actions CI:** Unit and evaluation smoke checks run first, followed by Docker sandbox integration tests on Ubuntu.

## Benchmarks and Calibration

The two-sided Docker calibration is deterministic:

| Calibration mode | Score | Scope |
| --- | ---: | --- |
| No-op floor | `0/10` | 10 tasks |
| Oracle ceiling | `10/10` | 10 tasks |

The corpus contains 5 single-module tasks (`lru_recency`, `off_by_one_pagination`, `quoted_csv`, `sliding_window`, `topo_cycle`) and 5 multi-file tasks (`config_merge_pipeline`, `event_bus_reentrancy`, `mini_query_engine`, `retry_scheduler_queue`, `token_bucket_limiter`). Calibration verifies no hidden-test leakage and no visible-test tampering.

No exported real-model ablation run is present under `benchmarks/` yet. Generate one with the exact sweep command:

```bash
python -m evals.run_ablations --export-benchmark benchmarks
```

The runner compares these 5 isolated configs under `evals/configs/`:

| Config | Features |
| --- | --- |
| `baseline.json` | none |
| `ablation_loop_guard.json` | `loop_guard` |
| `ablation_test_feedback.json` | `test_feedback` |
| `ablation_compression.json` | `compression` |
| `ablation_all.json` | `loop_guard`, `test_feedback`, `compression` |

The export creates `benchmarks/ablation_comparison.md` and `benchmarks/manifest.json`. Add those verified artifacts after a real-model run; do not treat this reproduction command as a benchmark result.

## Quickstart

Python 3.10 or newer is required.

### Install and build

```bash
python -m pip install -e .
docker build -f Dockerfile.sandbox -t the-loop-sandbox:latest .
```

### Run with guardrails and checkpoints

```bash
python -m the_loop.cli "Fix the failing tests" --workspace . --features loop_guard,test_feedback,compression --headless --policy-file evals/configs/eval_policy.json --max-turns 8 --max-tool-calls 12
```

The workspace defaults to the current directory. The default run directory is `<workspace>/.loop/runs/<run_id>`, and default checkpoints are stored in `<workspace>/.loop/checkpoints/`.

### Connect a local MCP server

Save a config like this as `mcp-config.json`, replacing the command and
arguments with those for a trusted stdio server:

```json
{
  "servers": [
    {
      "name": "docs",
      "command": "python",
      "args": ["/path/to/trusted_mcp_server.py"],
      "allowed_tools": ["list_docs", "search_docs", "read_doc"]
    }
  ]
}
```

Allow the needed `mcp__docs__*` tools explicitly in your policy file, then
pass both files to the CLI:

```bash
python -m the_loop.cli "Search the documentation" --workspace . --headless --policy-file mcp-policy.json --mcp-config mcp-config.json
```

MCP servers run as host subprocesses, not inside the Docker sandbox. Only use
trusted servers, and grant access narrowly in the policy file.

### Resume an interrupted or budget-exceeded run

```bash
python -m the_loop.cli --workspace . --resume RUN_ID
```

If the configuration changed, explicitly allow the drift:

```bash
python -m the_loop.cli --workspace . --resume RUN_ID --allow-config-drift
```

A checkpoint JSON path can also be passed to `--resume`.

### Replay a trace offline

Replay is local and makes no model or Docker calls:

```bash
python -m the_loop.cli replay .loop/runs/RUN_ID/trace.jsonl --errors-only
```

Example output shape:

```text
Trace Replay
============
run_id: RUN_ID
model: qwen/qwen2.5-vl-7b
features: loop_guard, test_feedback
status: budget_exceeded
segments: 2
resume_events: 1
total_turns: 8
total_tool_calls: 12
failed_tool_calls: 2
policy_denials: 1
total_tokens: 18420
estimated_cost_usd: unknown

--- Segment 2 (resumed) resumed_from_turn=4 previous_status=budget_exceeded config_drift=False ---
  Turn 5
    Tool: OK read_file
    Policy denials: 1
    Feature: loop_guard_nudge (repeated_failed_call)
```

Use `--verbose` for full tool previews or `--json` for deterministic JSON output.

### Tests and evaluation

```bash
python -m pytest tests/unit -q
python -m pytest tests/integration -q
python -m evals.run_ablations
```

## Configuration

CLI flags take precedence over environment variables, then defaults.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `LOOP_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible endpoint |
| `LOOP_API_KEY` | `lm-studio` | Endpoint API key |
| `LOOP_MODEL` | `qwen/qwen2.5-vl-7b` | Model name |

| CLI flag | Default | Purpose |
| --- | --- | --- |
| `--workspace PATH` | current directory | Workspace visible to tools |
| `--headless` | off | Never prompt for approvals |
| `--policy-file PATH` | none | JSON allow/deny overrides |
| `--max-turns N` | `8` | Maximum model turns |
| `--max-tool-calls N` | `12` | Maximum tool calls |
| `--max-tokens N` | unbounded | Optional total token budget |
| `--max-wall-clock-s N` | unbounded | Optional wall-clock budget |
| `--features a,b` | empty | Comma-separated opt-in features |
| `--output-dir PATH` | `<workspace>/.loop/runs/<run_id>` | Trace and summary directory |
| `--checkpoint-dir PATH` | workspace default | Checkpoint directory |
| `--resume RUN_ID_OR_PATH` | none | Resume from checkpoint |
| `--allow-config-drift` | off | Permit resume with a changed config hash |
