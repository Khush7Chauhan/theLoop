# 0002: Composable Opt-in Guardrails

**Status:** Accepted

## Context

The agent loop needs useful guardrails without changing behavior when no feature is selected. The implementation also needs to support isolated ablation runs so one guardrail can be tested independently or in combination.

The baseline invariant is `features=[]`: it must retain the original plan-act-observe loop and must not add nudges, compression, or test gating.

## Decision

Guardrails are independent opt-in plugins selected with `--features`, which is parsed as a comma-separated set in `src/the_loop/config.py`. Supported names are `loop_guard`, `test_feedback`, and `compression`.

Each plugin is activated explicitly:

- `loop_guard` detects repeated failed calls and consecutive failures, emits nudge or abort events, and can stop a loop.
- `test_feedback` tracks successful mutations and test outcomes, nudges before completion when edits are untested or tests fail, and then can allow completion after the configured nudge limit.
- `compression` is JSON-aware and compacts stale tool messages while preserving the newest two tool messages by default.

The plugins read and produce plain state or data structures. They do not execute tools, open the network, or own agent control flow. `Agent` composes them around the model loop.

The five canonical configs keep budgets and policy constant and vary only `features`: baseline, loop guard only, test feedback only, compression only, and all three.

## Alternatives Considered

- **Always-on guardrails:** rejected because it breaks the baseline invariant and conflates ablations.
- **One monolithic policy mode:** rejected because isolated behavior and telemetry would be harder to verify.
- **String-only feature parsing:** retained for convenience, but normalized and sorted in `RunConfig`.
- **Prompt-only guidance:** insufficient because stateful enforcement and telemetry are required.

## Consequences / Trade-offs

- The baseline remains explicit and reproducible.
- Individual and combined effects can be compared across identical tasks and budgets.
- Plugin state is serialized for checkpoints, allowing feature behavior to resume without reset.
- Compression changes only the view sent to the model; canonical history remains available for checkpoints.
- Loop and test guards can produce nudge or abort events that are visible in traces and taxonomy reports.
- A feature error or unsupported name is isolated by configuration validation rather than silently enabled.
