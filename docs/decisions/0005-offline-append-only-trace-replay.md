# 0005: Offline Append-Only Trace Replay

**Status:** Accepted

## Context

Run traces must remain useful after a model process, Docker daemon, or API endpoint is unavailable. Replay should also connect resumed segments and tolerate a crash at the tail of a JSONL file.

The evaluation package should be able to depend on runtime capabilities for sandboxing and summaries, while the runtime package must not depend on the evaluation harness.

## Decision

`EventLogger` opens `trace.jsonl` in append mode and flushes after every emitted JSON object. Each line includes a UTC timestamp and redacted secret fields.

The trace is a sequence of segments:

- `run_start` begins the first segment
- `run_resumed` begins a later segment
- `checkpoint_saved` identifies checkpoint boundaries
- `run_end` records final status and usage

Replay accepts the CLI route `python -m the_loop.cli replay <trace_path>`. It supports `--turn`, `--errors-only`, `--verbose`, and `--json` and never calls an LLM or Docker.

The loader ignores blank lines and skips malformed or non-object JSON lines while reporting `skipped_lines`. `run_resumed` events are rendered as segment boundaries and include the resumed turn, previous status, and config-drift marker.

The dependency direction is strict: `evals/*` may import `the_loop` for its Docker runner or summary types, but `src/the_loop/*` does not import `evals`.

## Alternatives Considered

- **Rewriteable trace database:** rejected because append-only JSONL is simpler to survive crashes and inspect offline.
- **Replay by executing model calls again:** rejected because replay must cost no API calls and remain deterministic.
- **Failing on any corrupt tail:** rejected because the last complete event can still be valuable.
- **Bidirectional package imports:** rejected to keep runtime independent of evaluation code.

## Consequences / Trade-offs

- A missing or partially written final line does not invalidate earlier events.
- Replay reports malformed tails rather than silently claiming a clean trace.
- The CLI remains backward-compatible through routing `replay` before normal run parsing.
- Traces contain enough metadata for offline turn, tool, policy, feature, and checkpoint inspection.
- Replay does not reconstruct or validate hidden test results or source edits.
- The strict package dependency makes the runtime deployable without eval modules.
