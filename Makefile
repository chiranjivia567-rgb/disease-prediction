PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: help install data train train-fast test lint format serve docker-build docker-run clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install:  ## Create a virtualenv and install the project with dev tools
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

data:  ## Re-download the raw datasets (checksum-verified)
	$(BIN)/disease-prediction download

train:  ## Tune, evaluate and save models for every disease (~1 min)
	$(BIN)/disease-prediction train --all

train-fast:  ## Quick training run for smoke tests
	$(BIN)/disease-prediction train --all --fast

test:  ## Run the test suite
	$(BIN)/pytest

lint:  ## Lint and check formatting
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-format the code
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

serve:  ## Run the API + web app on http://127.0.0.1:8000
	$(BIN)/disease-prediction serve --reload

docker-build:  ## Build the Docker image (trains models inside)
	docker build -t disease-prediction .

docker-run:  ## Run the Docker image on port 8000
	docker run --rm -p 8000:8000 disease-prediction

clean:  ## Remove caches and trained model binaries
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find models -mindepth 1 ! -name .gitkeep -exec rm -rf {} +
