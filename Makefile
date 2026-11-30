.DEFAULT_GOAL := help

.PHONY: help init_env lock normalize thesis-tables thesis-tables-processed lint format check test test-cov test-ui types up down logs ps

AUDIT_PY = cd scripts && uv run --no-project --python ../.venv python

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

init_env: ## Create .venv with uv (Python 3.11) and install locked requirements
	uv venv .venv --python 3.11
	uv pip install -r requirements.lock

lock: ## Regenerate requirements.lock files from requirements.txt
	uv pip compile -q --universal --python-version 3.11 --no-header requirements.txt -o requirements.lock
	uv pip compile -q --universal --python-version 3.11 --no-header backend/requirements.txt -o backend/requirements.lock
	uv pip compile -q --universal --python-version 3.11 --no-header frontend/requirements.txt -o frontend/requirements.lock

normalize: ## Rebuild data/processed from data/raw with notebooks/00_normalize.ipynb
	HORUS_RENORMALIZE=1 uv run --no-project --python .venv jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --stdout notebooks/00_normalize.ipynb > /dev/null

# Steps that only read data/processed, so they run on a fresh clone without data/raw.
define TABLES_FROM_PROCESSED
	$(AUDIT_PY) train_models.py
	$(AUDIT_PY) evaluate_consensus.py
	$(AUDIT_PY) eda_ablation.py
endef

thesis-tables: normalize ## Regenerate the thesis tables in reports from data/raw
	$(AUDIT_PY) audit_provenance.py
	$(TABLES_FROM_PROCESSED)

thesis-tables-processed: ## Regenerate the thesis tables from the committed data/processed CSV
	$(TABLES_FROM_PROCESSED)

lint: ## Lint with ruff (E, F, I, UP, B, S)
	uvx ruff check --config .code_quality/ruff.toml backend frontend

format: ## Auto-format with ruff
	uvx ruff format --config .code_quality/ruff.toml backend frontend

check: lint ## Lint + verify formatting
	uvx ruff format --check --config .code_quality/ruff.toml backend frontend

types: ## Static type check with mypy
	uvx mypy --config-file .code_quality/mypy.ini backend frontend

test: ## Run tests
	pytest backend/tests/ -v

test-cov: ## Run tests with coverage
	pytest backend/tests/ -v --cov=backend/app --cov-report=term-missing

test-ui: ## Run frontend unit tests
	pytest frontend/tests/ -v

up: ## Build and start services with Docker Compose
	docker compose up --build -d

down: ## Stop and remove services
	docker compose down

logs: ## Follow service logs
	docker compose logs -f

ps: ## Show service status
	docker compose ps
