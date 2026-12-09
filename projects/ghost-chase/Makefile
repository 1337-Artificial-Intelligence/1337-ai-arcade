PYTHON := .ghost/bin/python
CONFIG ?= configs/club-fair.toml
OUTPUT_DIR ?= runs/club-fair
RELEASE_DIR ?= $(OUTPUT_DIR)/release
PLAY_DIR ?= $(if $(wildcard $(RELEASE_DIR)/manifest.json),$(RELEASE_DIR),models/release)
FLAGS = --config "$(CONFIG)" --output-dir "$(OUTPUT_DIR)" $(if $(DEVICE),--device $(DEVICE)) $(if $(THREADS),--threads $(THREADS)) $(if $(SEED),--seed $(SEED)) $(if $(STEPS),--max-steps $(STEPS)) $(if $(ROUNDS),--rounds $(ROUNDS)) $(if $(RUNNER_WEIGHTS),--runner-weights "$(RUNNER_WEIGHTS)") $(if $(GHOST_WEIGHTS),--ghost-weights "$(GHOST_WEIGHTS)") $(EXTRA)
PIPELINE = $(PYTHON) -m src.training.pipeline
PLAY = $(PYTHON) -m src.main --play $(if $(filter command line environment,$(origin CONFIG)),--config "$(CONFIG)") $(if $(DEVICE),--device $(DEVICE)) $(if $(SEED),--seed $(SEED)) $(EXTRA) --runner-weights "$(or $(RUNNER_WEIGHTS),$(PLAY_DIR)/runner.pt)" --ghost-weights "$(or $(GHOST_WEIGHTS),$(PLAY_DIR)/ghost.pt)"
.PHONY: help setup test benchmark smoke train-runner train-ghost train-adversarial train-competitive train-all evaluate release play spectate tensorboard

help:
	@echo 'setup test benchmark smoke | train-runner train-ghost train-adversarial train-competitive train-all'
	@echo 'evaluate release play spectate tensorboard'
	@echo 'CONFIG DEVICE THREADS SEED STEPS ROUNDS OUTPUT_DIR RELEASE_DIR PLAY_DIR RUNNER_WEIGHTS GHOST_WEIGHTS EXTRA'

setup:
	@test -x $(PYTHON) || python3.12 -m venv .ghost
	$(PYTHON) -m pip install -r requirements.txt

test:
	OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy $(PYTHON) -m pytest -q

benchmark:
	$(PIPELINE) --phase competitive --rounds 1 --max-steps $(or $(STEPS),1000) --device $(or $(DEVICE),cpu) --threads $(or $(THREADS),4) --runner-weights "$(or $(RUNNER_WEIGHTS),$(PLAY_DIR)/runner.pt)" --ghost-weights "$(or $(GHOST_WEIGHTS),$(PLAY_DIR)/ghost.pt)" --config "$(CONFIG)" --output-dir "$$(mktemp -d)" --set runner.warmup_steps=128 --set ghost.warmup_steps=128 --set training.evaluation_episodes=1

smoke:
	$(PYTHON) -m pytest -q tests/test_fair_pipeline.py
	$(PIPELINE) --phase all --config configs/smoke-test.toml --output-dir "$$(mktemp -d)" $(if $(RUNNER_WEIGHTS),--runner-weights "$(RUNNER_WEIGHTS)")

train-runner train-ghost train-adversarial train-competitive train-all:
	$(PIPELINE) --phase $(@:train-%=%) $(FLAGS) --release-dir "$(RELEASE_DIR)"

evaluate release:
	$(PIPELINE) --phase $@ $(FLAGS) --release-dir "$(RELEASE_DIR)"

play:
	$(PLAY) --mode competitive
spectate:
	$(PLAY) --mode spectator
tensorboard:
	$(PYTHON) -m tensorboard.main --logdir "$(OUTPUT_DIR)"
