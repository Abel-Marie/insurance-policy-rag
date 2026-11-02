.PHONY: setup setup-full data ingest index run api ui eval gate test lint format typecheck reproduce clean

setup:
	uv sync --all-groups

setup-full:
	uv sync --all-groups --all-extras

# Build the deterministic synthetic corpus (PDF + Markdown) and verify it against corpus/manifest.yaml
data:
	uv run python -m insurance_policy_rag.cli data

ingest: data

index:
	uv run python -m insurance_policy_rag.cli index

run:
	uv run python -m insurance_policy_rag.cli ask "What is the surrender charge in contract year 3 of the Horizon Variable Annuity?"

api:
	uv run --extra api uvicorn insurance_policy_rag.api.app:app --reload

ui:
	uv run --extra ui streamlit run src/insurance_policy_rag/ui/app.py

eval:
	uv run python -m insurance_policy_rag.evals.run --all

gate:
	uv run python -m insurance_policy_rag.evals.run --gate

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src

reproduce: setup data test eval

clean:
	rm -rf data/corpus data/index data/audit
