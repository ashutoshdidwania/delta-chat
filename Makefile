.PHONY: eval test run chat help

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

help:
	@echo "make eval  - run evaluation harness + print scorecard"
	@echo "make test  - run pytest"
	@echo "make run   - start API on :8000"
	@echo "make chat  - alias for run (API includes /chat)"

eval:
	$(PYTHON) eval/run_eval.py --output-dir eval/results

test:
	$(PYTHON) -m pytest tests/unit tests/integration -q

run:
	$(PYTHON) -m uvicorn delta_chat.main:app --reload --port 8000

chat: run
