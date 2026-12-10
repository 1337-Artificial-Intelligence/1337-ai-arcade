"""Exercise the terminal tick of a real match before publishing a release."""

from dataclasses import replace
from src.environment import Action, GhostChaseEnvironment, Vector2
from src.environment.escape import prepare_exit


def verify_outcomes(config):
    expected = {
        "timeout": "win",
        "human_first": "loss",
        "ai_first": "win",
        "simultaneous": "draw",
        "exit": "aborted",
    }
    if config.escape.enabled:
        expected.pop("timeout")
        expected.update(both_escape="win", ai_escapes_human_expires="loss")
    observed = {}
    for case, want in expected.items():
        env = GhostChaseEnvironment(config, runner_count=2, include_ghost=True)
        state = env.reset(seed=42)
        if case == "exit":
            state = env.abort()
        elif case in ("both_escape", "ai_escapes_human_expires"):
            door = prepare_exit(config, state)
            runners = tuple(replace(r, position=Vector2(door.x, door.y if i or case == "both_escape" else r.radius))
                            for i, r in enumerate(state.runners))
            env._state = replace(state, runners=runners, door=door, tick=door.unlock_tick-1)
            state, events = env.step({k: Action.STAY for k in env.active_entity_ids})
            if case == "ai_escapes_human_expires":
                if state.is_finished or env.active_entity_ids != ("runner_0", "ghost_0"):
                    raise ValueError("An individually escaped runner was not retired correctly.")
                env._state = replace(state, tick=state.door.deadline_tick-1)
                state, _ = env.step({k: Action.STAY for k in env.active_entity_ids})
            elif len(events.escapes) != 2:
                raise ValueError("Both runners should enter precisely at unlock.")
        else:
            touching = {
                "human_first": [0],
                "ai_first": [1],
                "simultaneous": [0, 1],
            }.get(case, [])
            runners = tuple(
                replace(r, position=state.ghost.position) if i in touching else r
                for i, r in enumerate(state.runners)
            )
            env._state = replace(
                state, runners=runners, tick=config.game.match_duration_ticks - 1
            )
            state, _ = env.step({key: Action.STAY for key in env.active_entity_ids})
        outcome = state.result.outcome_for_runner("runner_0").value
        if outcome != want or (
            case == "timeout" and state.result.reason.value != "timeout"
        ):
            raise ValueError(f"Release gameplay check failed for {case}.")
        observed[case] = outcome
    return observed
