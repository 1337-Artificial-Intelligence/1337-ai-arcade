PYTHON := .ghost/bin/python
CONFIG ?= configs/club-fair.toml
OUTPUT_DIR ?= runs/club-fair
RELEASE_DIR ?= $(OUTPUT_DIR)/release
EVENT_DIR ?= models/event-m152
PLAY_DIR ?= $(if $(wildcard $(RELEASE_DIR)/manifest.json),$(RELEASE_DIR),$(if $(wildcard $(EVENT_DIR)/manifest.json),$(EVENT_DIR),models/release))
FLAGS = $(if $(DURATION),--duration $(DURATION)) --config "$(CONFIG)" --output-dir "$(OUTPUT_DIR)" $(if $(DEVICE),--device $(DEVICE)) $(if $(THREADS),--threads $(THREADS)) $(if $(SEED),--seed $(SEED)) $(if $(STEPS),--max-steps $(STEPS)) $(if $(ROUNDS),--rounds $(ROUNDS)) $(if $(RUNNER_WEIGHTS),--runner-weights "$(RUNNER_WEIGHTS)") $(if $(GHOST_WEIGHTS),--ghost-weights "$(GHOST_WEIGHTS)") $(EXTRA)
PIPELINE = $(PYTHON) -m src.training.pipeline
PLAY = $(PYTHON) -m src.main --play $(if $(DURATION),--duration $(DURATION)) $(if $(filter command line environment,$(origin CONFIG)),--config "$(CONFIG)") $(if $(DEVICE),--device $(DEVICE)) $(if $(SEED),--seed $(SEED)) $(EXTRA) --runner-weights "$(or $(RUNNER_WEIGHTS),$(PLAY_DIR)/runner.pt)" --ghost-weights "$(or $(GHOST_WEIGHTS),$(PLAY_DIR)/ghost.pt)"

help:
	@echo 'setup test benchmark smoke | train-runner train-ghost train-adversarial train-competitive train-all'
	@echo 'evaluate release event fallback play spectate tensorboard'
	@echo 'CONFIG DURATION DEVICE THREADS SEED STEPS ROUNDS OUTPUT_DIR RELEASE_DIR PLAY_DIR RUNNER_WEIGHTS GHOST_WEIGHTS EXTRA'

setup:
	@test -x $(PYTHON) || python3.12 -m venv .ghost
	$(PYTHON) -m pip install -r requirements.txt

test:
	OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy $(PYTHON) -m pytest -q

benchmark:
	$(PYTHON) -m src.training.benchmark_escape --config "$(CONFIG)" --device $(or $(DEVICE),cpu) --threads $(or $(THREADS),4) --steps $(or $(STEPS),1500) $(if $(DURATION),--duration $(DURATION)) --runner-weights "$(or $(RUNNER_WEIGHTS),$(PLAY_DIR)/runner.pt)" --ghost-weights "$(or $(GHOST_WEIGHTS),$(PLAY_DIR)/ghost.pt)"

smoke:
	$(PYTHON) -m pytest -q tests/test_fair_pipeline.py tests/test_escape.py
	$(PIPELINE) --phase all --config configs/smoke-test.toml --output-dir "$$(mktemp -d)" --runner-weights "$(or $(RUNNER_WEIGHTS),$(PLAY_DIR)/runner.pt)" --ghost-weights "$(or $(GHOST_WEIGHTS),$(PLAY_DIR)/ghost.pt)"

train-runner train-ghost train-adversarial train-competitive train-all:
	$(PIPELINE) --phase $(@:train-%=%) $(FLAGS) --release-dir "$(RELEASE_DIR)"

evaluate release:
	$(PIPELINE) --phase $@ $(FLAGS) --release-dir "$(RELEASE_DIR)"

event:
	$(PYTHON) -m src.main --play --mode competitive --config "$(EVENT_DIR)/config.json" --device cpu --runner-weights "$(EVENT_DIR)/runner.pt" --ghost-weights "$(EVENT_DIR)/ghost.pt" $(if $(DURATION),--duration $(DURATION)) $(EXTRA)

fallback:
	$(PYTHON) -m src.main --play --mode competitive --config "$(EVENT_DIR)/config.json" --device cpu --runner-controller learned --ghost-controller scripted --runner-weights "$(EVENT_DIR)/runner.pt" $(if $(DURATION),--duration $(DURATION)) $(EXTRA)

play:
	$(PLAY) --mode competitive
spectate:
	$(PLAY) --mode spectator
tensorboard:
	$(PYTHON) -m tensorboard.main --logdir "$(OUTPUT_DIR)"

.PHONY: help setup test benchmark smoke train-runner train-ghost train-adversarial train-competitive train-all evaluate release event fallback play spectate tensorboard
