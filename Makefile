# Shortcuts. On Windows without make, run the commands on the right directly.
.PHONY: setup data results reproduce test lint

setup:
	uv sync --all-extras

data: setup
	uv run engine data

results:
	uv run engine results

reproduce: setup
	uv run engine reproduce

test:
	uv run pytest

lint:
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy
