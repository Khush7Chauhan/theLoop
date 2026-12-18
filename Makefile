PYTHON ?= python
EVAL_OUTPUT ?= results/eval
BROKEN_EVAL_OUTPUT ?= results/eval-broken

.PHONY: test test-all lint eval eval-broken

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
