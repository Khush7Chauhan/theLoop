# Evaluation report

- Model: `qwen/qwen2.5-vl-7b`
- Commit: `f5e9945edbf395854a9a332a788272092442d8a5`
- Config hash: `d2385e99270c2ce200ce6c299e498f73a3d6b9475a6941cc579595c592a21af9`
- Trials per task: 1

| Metric | Value |
| --- | ---: |
| Pass rate | 0/5 (0.0%) |
| Total cost (all runs) | $0.000000 |
| Cost per resolved task | N/A |
| Wall-clock p50 | 23.25 s |
| Wall-clock p95 | 26.15 s |
| Mean tool calls per task trial | 0.00 |
| Mean turns per task trial | 0.60 |

## Failure breakdown

| Category | Runs | Share of failed runs |
| --- | ---: | ---: |
| agent_error | 5 | 100.0% |

## Failed runs

| Task | Trial | Failure | Trace |
| --- | ---: | --- | --- |
| 01_off_by_one_pagination | 1 | agent_error | [trace](<file:///C:/Users/acer/the-loop/results/baseline/traces/01_off_by_one_pagination-trial-1.jsonl>) |
| 02_lru_recency | 1 | agent_error | [trace](<file:///C:/Users/acer/the-loop/results/baseline/traces/02_lru_recency-trial-1.jsonl>) |
| 03_quoted_csv | 1 | agent_error | [trace](<file:///C:/Users/acer/the-loop/results/baseline/traces/03_quoted_csv-trial-1.jsonl>) |
| 04_sliding_window | 1 | agent_error | [trace](<file:///C:/Users/acer/the-loop/results/baseline/traces/04_sliding_window-trial-1.jsonl>) |
| 05_topo_cycle | 1 | agent_error | [trace](<file:///C:/Users/acer/the-loop/results/baseline/traces/05_topo_cycle-trial-1.jsonl>) |
