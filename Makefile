PYTHON ?= python
EVAL_OUTPUT ?= results/eval
BROKEN_EVAL_OUTPUT ?= results/eval-broken

.PHONY: test test-all lint eval eval-broken eval-ablations

test:
	$(PYTHON) -m pytest tests/unit

test-all:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m compileall -q src evals tests

eval:
	$(PYTHON) -m evals.run_eval --config evals/configs/baseline.json --output-dir $(EVAL_OUTPUT)
	$(PYTHON) -m evals.report $(EVAL_OUTPUT)/results.json

eval-broken:
	$(PYTHON) -m evals.run_eval --config evals/configs/baseline.json --broken-agent --no-cache --output-dir $(BROKEN_EVAL_OUTPUT)
	$(PYTHON) -m evals.report $(BROKEN_EVAL_OUTPUT)/results.json

eval-ablations:
	$(PYTHON) -m evals.run_eval --config evals/configs/baseline.json --no-cache --output-dir results/baseline
	$(PYTHON) -m evals.run_eval --config evals/configs/ablation_loop_guard.json --no-cache --output-dir results/ablation_loop_guard
	$(PYTHON) -m evals.run_eval --config evals/configs/ablation_test_feedback.json --no-cache --output-dir results/ablation_test_feedback
	$(PYTHON) -m evals.run_eval --config evals/configs/ablation_compression.json --no-cache --output-dir results/ablation_compression
	$(PYTHON) -m evals.run_eval --config evals/configs/ablation_all.json --no-cache --output-dir results/ablation_all
	$(PYTHON) -m evals.report results/baseline/results.json results/ablation_loop_guard/results.json results/ablation_test_feedback/results.json results/ablation_compression/results.json results/ablation_all/results.json --output results/ablation_comparison.md
