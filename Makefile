.PHONY: install lint test eval eval-live run docker

install:
	pip install -e ".[dev]"

lint:
	ruff check . && ruff format --check . && mypy daa evals tests

test:
	pytest -q

eval:
	python -m evals.run_eval

eval-live:   ## calls the real Claude API: costs money, needs credentials
	python -m evals.run_eval --live --report var/eval-live.json

run:
	uvicorn --factory daa.main:create_app --reload

docker:
	docker build -t ai-data-analyst-agent:dev .
