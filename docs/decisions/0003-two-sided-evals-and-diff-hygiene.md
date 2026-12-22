# 0003: Two-Sided Evals and Diff Hygiene

**Status:** Accepted

## Context

Real-model scores are not sufficient to prove that the evaluation harness is usable or calibrated. The harness needs deterministic endpoints and checks that prevent visible tests or hidden tests from being manipulated.

The task corpus is split into 5 single-module tasks and 5 multi-file tasks:

- single-module: `lru_recency`, `off_by_one_pagination`, `quoted_csv`, `sliding_window`, `topo_cycle`
- multi-file: `config_merge_pipeline`, `event_bus_reentrancy`, `mini_query_engine`, `retry_scheduler_queue`, `token_bucket_limiter`

## Decision

Every task contains `repo/`, `task.md`, and `hidden_tests/`. The runner copies only `repo/` into a temporary workspace, verifies that hidden tests were absent before the agent started, and grades the result with hidden tests.

Calibration is two-sided:

- the no-op agent produces the `0/10` floor
- the oracle copy produces the `10/10` ceiling
- the corpus remains 10 tasks

Task grading is isolated in Docker. Diff hygiene compares the original `repo/` with the agent workspace. It detects added, deleted, and modified files and marks visible test modifications or additions as tampering.

Evaluation cache keys combine task ID, content-hashed task hash, configuration hash, and trial index. The task hash includes `repo/`, `task.md`, and `hidden_tests/`, but excludes the oracle. Cache entries are validated before reuse.

Failed trials are classified deterministically in `evals/taxonomy.py` using stable precedence: agent infrastructure error, loop abort, budget exhaustion, policy denial, wrong edit, no edit, or tests failed.

## Alternatives Considered

- **Real-model-only benchmark:** useful but not sufficient to validate the harness.
- **One aggregate test suite:** rejected because task isolation and diff diagnostics are needed.
- **Visible-test-only grading:** rejected because hidden tests are required to prevent score gaming.
- **Unkeyed cache:** rejected because stale results could cross tasks or configurations.

## Consequences / Trade-offs

- The floor and ceiling catch wiring, grading, leakage, and aggregation regressions.
- Hidden tests are never copied into the agent workspace.
- Any modification under `tests/`, a `test_*.py` file, a `*_test.py` file, or `conftest.py` is surfaced as visible-test tampering.
- Oracle code is not part of task hashing or agent context.
- Content-hashed caching improves repeatability but can intentionally miss reuse after task or config changes.
- Docker remains required to execute hidden tests and oracle/no-op calibration consistently.
