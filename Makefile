# Spoiler Shield: one entry point for the whole monorepo.
# Run `make help` to list targets.

# Hugging Face's Xet download service may be blocked by restricted networks;
# plain HTTPS downloads serve the same files.
export HF_HUB_DISABLE_XET := 1

ML  := cd ml &&
EXT := cd extension &&

.PHONY: help setup check check-ml check-ext spike-model build-ext e2e bench data baselines gold label-plan teacher-smoke

help:  ## List targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install Python (with training extras) and extension dependencies
	$(ML) uv sync --extra train --extra label
	$(EXT) pnpm install

check: check-ml check-ext  ## Lint, typecheck and unit-test everything

check-ml:  ## Python: ruff, pyright, pytest
	$(ML) uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest

check-ext:  ## Extension: typecheck and unit tests
	$(EXT) pnpm run typecheck && pnpm run test

spike-model:  ## Build the Phase 0 stand-in model into extension/public/models/spike
	$(ML) uv run spoiler-shield spike-model --out ../extension/public/models/spike

build-ext:  ## Build the Chrome extension
	$(EXT) pnpm run build

e2e: spike-model  ## Build, then end-to-end test the real extension in headless Chromium
	$(EXT) pnpm run e2e

bench: spike-model  ## Build, then run the in-browser latency benchmark (writes docs/results/)
	$(EXT) pnpm run bench

data:  ## Download raw datasets (checksums verified) and build a 5% Goodreads sample
	$(ML) uv run spoiler-shield download
	$(ML) uv run spoiler-shield prepare --goodreads ../data/raw/goodreads_reviews_spoiler.json.gz --goodreads-works ../data/raw/goodreads_book_works.json.gz --title-fraction 0.05 --out ../data/processed/goodreads-5pct.jsonl

baselines:  ## Keyword and TF-IDF baselines on the validation split
	$(ML) uv run spoiler-shield baselines --data ../data/processed/goodreads-5pct.jsonl --out ../docs/results/phase1-baselines.md

gold:  ## Sample gold-set candidates from held-out IMDb films
	$(ML) uv run spoiler-shield gold-candidates

label-plan:  ## Choose flagged IMDb reviews for the LLM labeller and estimate cost (no API calls)
	$(ML) uv run spoiler-shield label-plan

teacher-smoke:  ## Fine-tune the teacher on 2,000 sentences on CPU to prove the pipeline
	$(ML) uv run spoiler-shield train-teacher --config configs/teacher-smoke.yaml --data ../data/processed/goodreads-5pct.jsonl --out artifacts/teacher-smoke --report ../docs/results/phase2-teacher-smoke.md
