# 0004: Atomic Turn-Boundary Checkpointing

**Status:** Accepted

## Context

Agent runs can stop for a wall-clock limit, token limit, tool-call limit, explicit budget exception, or process interruption. Resume must preserve conversation state and feature state without silently accepting incompatible configuration.

Checkpoint writes must also survive crashes and be safe on both POSIX and Windows. The checkpoint format needs strict validation before it is trusted.

## Decision

`CheckpointStore.save()` writes a checkpoint through a temporary file in the checkpoint directory:

1. create a named `.tmp` file
2. encode the Pydantic model as UTF-8 JSON
3. flush and call `os.fsync()`
4. close the file
5. call `os.replace(tmp_path, target_path)`

The target is `.loop/checkpoints/<run_id>.json` by default. The Pydantic schema uses `extra="forbid"` and validates all counters and timestamps.

Before saving or loading, message integrity validation requires every assistant `tool_calls` batch to have one matching tool response for every `tool_call_id`.

Checkpoints preserve:

- canonical, uncompressed `messages`
- `feature_state` for active loop and test guard plugins
- `config_hash`
- model and enabled feature names
- turn and tool-call counts
- prompt, completion, and total tokens
- cumulative estimated cost
- elapsed wall-clock time
- trace path and run status

Resume rejects a changed `config_hash` unless `--allow-config-drift` is supplied. Resume also starts from cumulative counters and elapsed wall-clock time rather than resetting them.

## Alternatives Considered

- **Writing JSON directly to the target:** rejected because partial writes could replace a valid checkpoint.
- **Directory-copy or database persistence:** unnecessary for the single-run, schema-validated format.
- **Storing only the model messages:** rejected because budgets and plugin state would reset incorrectly.
- **Automatic config replacement on drift:** rejected because silent behavioral changes can invalidate a resumed run.

## Consequences / Trade-offs

- Atomic replacement prevents partial target files, though file-level crash guarantees still depend on the filesystem.
- Windows-safe replacement is used after the temporary file is closed.
- `os.replace()` can replace an existing checkpoint atomically at the final turn boundary.
- Validation catches dangling tool calls and malformed schemas before resume.
- Canonical history is not compressed, preventing lossy context changes from corrupting checkpoint semantics.
- Drift requires an explicit opt-in flag.
- Cost and elapsed-time values continue from the checkpoint rather than restarting.
