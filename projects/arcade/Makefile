# AI Arcade - uv workflow (https://docs.astral.sh/uv/). Do not mix with pip/venv/conda.
SPEAKER ?= me
COUNT   ?= 10
ALGO    ?= rf

.PHONY: help install run test smoke train-audio collect-audio hand-model clean check-uv

help:
	@echo "make install        uv sync: create .venv and install locked dependencies"
	@echo "make run            launch AI Arcade   (uv run python -m src.main)"
	@echo "make test           run the automated tests (uv run pytest)"
	@echo "make smoke          headless check that every screen opens"
	@echo "make collect-audio  record animal imitations  (SPEAKER=yourname COUNT=10)"
	@echo "make train-audio    train the sound classifier (ALGO=rf|svm)"
	@echo "make hand-model     download the hand model (only for mediapipe >= 0.10.22)"
	@echo "make clean          remove caches (keeps your dataset and trained model)"

check-uv:
	@command -v uv >/dev/null 2>&1 || { echo "uv is not installed. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

install: check-uv
	uv sync

run: check-uv
	uv run python -m src.main

test: check-uv
	uv run pytest -q

smoke: check-uv
	uv run python -m src.main --smoke-test

collect-audio: check-uv
	uv run python -m src.games.sound_guess.collect_data --speaker $(SPEAKER) --count $(COUNT)

train-audio: check-uv
	uv run python -m src.games.sound_guess.train --algorithm $(ALGO)

hand-model: check-uv
	uv run python scripts/download_hand_model.py

clean:
	find . -name "__pycache__" -type d -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .pytest_cache
