# Evaluation report

- Model: `qwen/qwen2.5-vl-7b`
- Commit: `49e3e4ff163b7a5f7d91be87e5a14380b57260d3`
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
| infrastructure_error | 5 | 100.0% |

## Failed runs

| Task | Trial | Failure | Trace |
| --- | ---: | --- | --- |
| 01_off_by_one_pagination | 1 | infrastructure_error | [trace](<file:///C:/Users/acer/the-loop/results/eval-broken-verification/traces/01_off_by_one_pagination-trial-1.jsonl>) |
| 02_lru_recency | 1 | infrastructure_error | [trace](<file:///C:/Users/acer/the-loop/results/eval-broken-verification/traces/02_lru_recency-trial-1.jsonl>) |
| 03_quoted_csv | 1 | infrastructure_error | [trace](<file:///C:/Users/acer/the-loop/results/eval-broken-verification/traces/03_quoted_csv-trial-1.jsonl>) |
| 04_sliding_window | 1 | infrastructure_error | [trace](<file:///C:/Users/acer/the-loop/results/eval-broken-verification/traces/04_sliding_window-trial-1.jsonl>) |
| 05_topo_cycle | 1 | infrastructure_error | [trace](<file:///C:/Users/acer/the-loop/results/eval-broken-verification/traces/05_topo_cycle-trial-1.jsonl>) |
