"""Recovery regressions that exercise the actual trainer, simulator and inference path."""
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from src.agents.dqn import DQNAgent, migrate_inputs
from src.environment import GhostChaseEnvironment
from src.environment.multi_agent_wrapper import GhostChaseSingleAgentEnv
from src.environment.observations import GEOMETRY_OFFSET, OBSERVATION_SIZE
from src.environment.rewards import runner_return_ceiling, calculate_reward_breakdowns
from src.game_modes.human_playing import run_game
from src.training.diagnostics import returns_to_go
from src.training.experiment import load
from src.training.fair_trainer import PhaseTrainer, recent_metrics, skill_score
from src.training.imitation import fit
from src.training.match_evaluation import rank
from src.training.policies import controller, snapshot


@pytest.fixture()
def exp():
    torch.set_num_threads(1)
    return load("tests/fixtures/short-match.toml", [("training.tensorboard", False)])


def test_teacher_replay_records_executed_action_and_final_observation(exp, tmp_path):
    e = replace(exp, training=replace(exp.training, teacher_probability=1., imitation_epochs=1,
                                      diagnostic_interval=1))
    trainer = PhaseTrainer(e, "runner", tmp_path, {}, {"runner": [], "ghost": []})
    block = trainer.plan[0]
    try:
        trainer.begin(block)
        trainer.episode(block, 7)
    finally:
        trainer.log.close()
    rows = [json.loads(x) for x in (tmp_path/"metrics/metrics.jsonl").read_text().splitlines()]
    seed = rows[-1]["seed"]
    replay = trainer.agent.replay.state_dict()["arrays"]
    env = GhostChaseSingleAgentEnv(e.config, include_ghost=True, max_decisions=7,
        opponents={"ghost_0":controller("scripted","ghost", e.config,seed)})
    obs, _ = env.reset(seed=seed, options={"world_seed": seed})
    expert = controller("scripted","runner",e.config,seed)
    for i, action in enumerate(replay["actions"].tolist()):
        assert action == expert.select_action(env.simulation.get_observation("runner_0"))
        np.testing.assert_array_equal(obs, replay["observations"][i])
        obs, reward, done, cut, _ = env.step(action)
        np.testing.assert_array_equal(obs, replay["next_observations"][i])
        assert reward == pytest.approx(replay["rewards"][i].item())
        assert bool(replay["terminated"][i]) == done and bool(replay["truncated"][i]) == cut
    assert cut and not done
    assert rows[-1]["teacher_fraction"] == 1 and rows[-1]["exploratory"] == 0
    assert any(r["event"]=="optimization" and len(r["action_q"])==3 for r in rows)


def test_fresh_imitation_transfer_and_split(exp,tmp_path):
    root = tmp_path/"cloned"
    fit(exp, "runner", root, 64, 32, 2, .2)
    src = snapshot(root/"runner.pt","runner")
    p = src["provenance"]
    assert p["train"]["first_world"] < 2**30 <= p["validation"]["first_world"]
    a = DQNAgent(device="cpu",role="runner",settings=exp.runner)
    a.restore(src,resume=False)
    assert not a.optimizer.state and not len(a.replay)
    x=torch.randn(8, OBSERVATION_SIZE)
    torch.testing.assert_close(a.online(x), a.target(x))
    with pytest.raises(FileExistsError):
        fit(exp, "runner", root, 64, 32, 2, .2)


def test_v5_migration_and_exact_resume_barrier(exp):
    a = DQNAgent(device="cpu",role="runner", observation_size=GEOMETRY_OFFSET, observation_version=5, settings=exp.runner)
    b = DQNAgent(device="cpu",role="runner", settings=exp.runner)
    source = a.checkpoint_state()
    with pytest.raises(ValueError,match="mismatch"):
        b.restore(source)
    data = migrate_inputs(source,"runner")
    assert not {"replay","optimizer","target"} & data.keys()
    b.restore(data,resume=False)
    x = torch.randn(10, OBSERVATION_SIZE)
    torch.testing.assert_close(a.online(x[:,:GEOMETRY_OFFSET]), b.online(x))


def test_fractional_contact_and_value_bound(exp):
    env = GhostChaseEnvironment(exp.config)
    old = env.reset(14)
    env._state = old = replace(old,runners=(replace(old.runners[0],position=old.ghost.position),old.runners[1]))
    state, events = env.step({k:1 for k in env.active_entity_ids})
    assert state.instant_tick == 0
    rewards = calculate_reward_breakdowns(old,state,[events],exp.config)
    assert all(v.time == 0 for v in rewards.values())
    assert rewards["runner_0"].terminal < 0 < rewards["ghost_0"].terminal
    assert runner_return_ceiling(load("configs/club-fair.toml").config,.995) == pytest.approx(139.51,abs=.1)
    assert returns_to_go([1, 0, -4], .5) == [0, -2, -4]


def test_mastery_requires_skill_and_retention(exp):
    assert rank("runner", dict(win_rate=1, escape_rate=0, normalized_survival=.04,
                penalties_min=10,apples_min=5)) < rank("runner", dict(win_rate=0,escape_rate=0,
                normalized_survival=.5,penalties_min=3,apples_min=12))
    assert skill_score(exp.training,"R2",dict(penalties_min=8,apples_min=55)) < 1
    m=recent_metrics([(1., 1.), (2., 50.)],10.)
    assert m["clipped_fraction"]==.5 and m["gradient_after_clip_mean"]==5.5


@pytest.mark.parametrize("runner_kind",("scripted","learned"))
@pytest.mark.parametrize("ghost_kind",("scripted","learned"))
def test_runtime_mixed_controllers(exp, tmp_path, monkeypatch,runner_kind,ghost_kind):
    monkeypatch.setenv("SDL_VIDEODRIVER","dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER","dummy")
    for role,kind in (("runner",runner_kind),("ghost",ghost_kind)):
        if kind=="learned":
            DQNAgent(device="cpu",role=role,settings=getattr(exp,role)).save_checkpoint(tmp_path/f"{role}.pt",include_replay=False)
    assert run_game(profile="tests/fixtures/short-match.toml", verify=True,
        runner_controller=runner_kind,ghost_controller=ghost_kind,
        runner_weights=tmp_path/"runner.pt",ghost_weights=tmp_path/"ghost.pt") == 0
