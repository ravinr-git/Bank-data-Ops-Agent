# Bank Data Ops Agent: common commands.
# Override the interpreter if needed:  make setup PYTHON=python3.11

PYTHON ?= python3.12
VENV   := .venv
PY     := $(VENV)/bin/python
IMAGE  := bank-data-ops-agent

.PHONY: setup data test run evals docker clean

setup:            ## create venv, install requirements
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:             ## build data/bank.duckdb and data/injected_issues.json
	$(PY) scripts/generate_data.py

test:             ## run pytest (no AWS calls)
	$(PY) -m pytest -q

run:              ## start the API with auto-reload on http://127.0.0.1:8000
	$(PY) -m uvicorn app.api.main:app --reload

evals:            ## score the agent on evals/questions.jsonl
	$(PY) evals/run_evals.py

docker:           ## build and run the container (AWS creds passed at run time)
	docker build -t $(IMAGE) .
	docker run --rm -p 8000:8000 --env-file .env $(IMAGE)

clean:            ## remove caches (keeps .venv and data)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
