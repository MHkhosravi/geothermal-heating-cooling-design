.PHONY: sync test lint format typecheck check

sync:
	uv sync --all-groups

test:
	uv run pytest

lint:
	uv run ruff format --check .
	uv run ruff check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run ty check src/

check: test lint typecheck

