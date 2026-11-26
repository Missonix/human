.PHONY: install db-up db-down lint fmt test-fast test test-live test-db-clean

install:
	uv sync

db-up:
	docker compose up -d --pull never --wait --wait-timeout 60 db

db-down:
	docker compose stop db

lint:
	uv run ruff check .
	uv run ruff format --check --extend-exclude docs/plans/tasks/M1-llm.md .
	uv run mypy src/human

fmt:
	uv run ruff format --extend-exclude docs/plans/tasks/M1-llm.md .
	uv run ruff check --fix .

test-fast:
	uv run --no-env-file pytest -m unit

test:
	uv run --no-env-file pytest -m 'unit or db or scenario'

test-live:
	uv run --no-env-file pytest -s -m live

test-db-clean:
	uv run humanctl db clean-tests
