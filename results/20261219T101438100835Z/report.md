# Evaluation report

- Model: `qwen/qwen2.5-vl-7b`
- Commit: `f5e9945edbf395854a9a332a788272092442d8a5`
- Config hash: `b9a21d80780a1fe791f67e1034c757738d43d5df06fab7fb2d0025a6dfea113e`
- Trials per task: 1

| Metric | Value |
| --- | ---: |
| Pass rate | 0/5 (0.0%) |
| Total cost (all runs) | $0.000000 |
| Cost per resolved task | N/A |
| Wall-clock p50 | 0.00 s |
| Wall-clock p95 | 0.00 s |
| Mean tool calls per task trial | 0.00 |
| Mean turns per task trial | 0.00 |

## Failure breakdown

| Category | Runs | Share of failed runs |
| --- | ---: | ---: |
| tests_failed | 5 | 100.0% |

## Failed runs

| Task | Trial | Failure | Trace |
| --- | ---: | --- | --- |
| 01_off_by_one_pagination | 1 | tests_failed | [trace](<file:///C:/Users/acer/the-loop/results/20261219T101438100835Z/traces/01_off_by_one_pagination-trial-1.jsonl>) |
| 02_lru_recency | 1 | tests_failed | [trace](<file:///C:/Users/acer/the-loop/results/20261219T101438100835Z/traces/02_lru_recency-trial-1.jsonl>) |
| 03_quoted_csv | 1 | tests_failed | [trace](<file:///C:/Users/acer/the-loop/results/20261219T101438100835Z/traces/03_quoted_csv-trial-1.jsonl>) |
| 04_sliding_window | 1 | tests_failed | [trace](<file:///C:/Users/acer/the-loop/results/20261219T101438100835Z/traces/04_sliding_window-trial-1.jsonl>) |
| 05_topo_cycle | 1 | tests_failed | [trace](<file:///C:/Users/acer/the-loop/results/20261219T101438100835Z/traces/05_topo_cycle-trial-1.jsonl>) |
