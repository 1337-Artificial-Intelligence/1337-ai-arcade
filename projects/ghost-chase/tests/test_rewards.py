"""Tests for reinforcement learning rewards."""

from dataclasses import replace

import pytest

from src.config import DEFAULT_CONFIG

from src.environment import (
    ContactEvent,
    GameResult,
    GhostChaseEnvironment,
    StepEvents,
    TerminationReason,
    Vector2,
)

from src.environment.rewards import (
    RewardBreakdown,
    calculate_reward_breakdowns,
    calculate_rewards,
    ghost_distance_reward,
    ghost_terminal_reward,
    runner_distance_reward,
    runner_terminal_reward,
)


CONFIG = DEFAULT_CONFIG

TICKS = CONFIG.game.ticks_per_decision


# ============================================================
# Helpers
# ============================================================


@pytest.fixture
def initial_state():
    env = GhostChaseEnvironment()

    return env.reset(seed=42)


def empty_events(
    start_tick: int = 0,
    count: int = TICKS,
) -> tuple[StepEvents, ...]:
    return tuple(
        StepEvents(tick=tick)
        for tick in range(
            start_tick + 1,
            start_tick + count + 1,
        )
    )


def terminal_state(
    state,
    reason,
    captured=(),
    tick=TICKS,
):
    runners = tuple(
        replace(
            runner,
            alive=False,
            velocity=Vector2(),
        )
        if runner.entity_id in captured
        else runner
        for runner in state.runners
    )

    result = GameResult(
        reason=reason,
        tick=tick,
        simulation_hz=state.simulation_hz,
        runner_ids=state.runner_ids,
        captured_runner_ids=captured,
    )

    return replace(
        state,
        tick=tick,
        runners=runners,
        result=result,
    )


# ============================================================
# Reward breakdown
# ============================================================


def test_reward_total():
    reward = RewardBreakdown(
        time=0.01,
        apples=2.0,
        obstacles=-1.0,
        distance=0.10,
        terminal=20.0,
    )

    assert reward.total == pytest.approx(21.11)

    assert reward.as_dict()["total"] == (
        pytest.approx(21.11)
    )


# ============================================================
# Time rewards
# ============================================================


def test_one_time_reward_per_decision(initial_state):
    current = replace(
        initial_state,
        tick=TICKS,
    )

    breakdowns = calculate_reward_breakdowns(
        initial_state,
        current,
        empty_events(),
        CONFIG,
    )

    assert breakdowns["runner_0"].time == (
        pytest.approx(0.01)
    )

    assert breakdowns["runner_1"].time == (
        pytest.approx(0.01)
    )

    assert breakdowns["ghost_0"].time == (
        pytest.approx(-0.01)
    )


def test_partial_decision_time_reward(initial_state):
    current = replace(
        initial_state,
        tick=2,
    )

    breakdowns = calculate_reward_breakdowns(
        initial_state,
        current,
        empty_events(count=2),
        CONFIG,
    )

    assert breakdowns["runner_0"].time == (
        pytest.approx(0.005)
    )

    assert breakdowns["ghost_0"].time == (
        pytest.approx(-0.005)
    )


# ============================================================
# Event rewards
# ============================================================


def test_apple_rewards(initial_state):
    current = replace(
        initial_state,
        tick=TICKS,
    )

    events = list(empty_events())

    events[0] = StepEvents(
        tick=1,
        collected_apples=(
            ContactEvent(
                entity_id="runner_0",
                object_id="apple_0",
                fraction=0.5,
            ),
        ),
    )

    events[2] = StepEvents(
        tick=3,
        collected_apples=(
            ContactEvent(
                entity_id="runner_0",
                object_id="apple_1",
                fraction=0.5,
            ),
            ContactEvent(
                entity_id="ghost_0",
                object_id="apple_2",
                fraction=0.5,
            ),
        ),
    )

    breakdowns = calculate_reward_breakdowns(
        initial_state,
        current,
        events,
        CONFIG,
    )

    assert breakdowns["runner_0"].apples == 2.0
    assert breakdowns["runner_1"].apples == 0.0
    assert breakdowns["ghost_0"].apples == CONFIG.rewards.ghost_apple_reward


def test_obstacle_penalties(initial_state):
    current = replace(
        initial_state,
        tick=TICKS,
    )

    events = list(empty_events())

    events[0] = StepEvents(
        tick=1,
        obstacle_collisions=(
            ContactEvent(
                entity_id="runner_0",
                object_id="obstacle_0",
                fraction=0.5,
            ),
        ),
    )

    breakdowns = calculate_reward_breakdowns(
        initial_state,
        current,
        events,
        CONFIG,
    )

    assert breakdowns["runner_0"].obstacles == -1.0
    assert breakdowns["runner_1"].obstacles == 0.0
    assert breakdowns["ghost_0"].obstacles == 0.0


# ============================================================
# Distance shaping
# ============================================================


def test_runner_reward_for_escaping(initial_state):
    runner = initial_state.runners[0]

    moved = replace(
        runner,
        position=Vector2(
            runner.x + 100.0,
            runner.y,
        ),
    )

    current = replace(
        initial_state,
        runners=(
            moved,
            initial_state.runners[1],
        ),
        tick=TICKS,
    )

    assert runner_distance_reward(
        initial_state,
        current,
        runner.entity_id,
        CONFIG,
    ) > 0.0


def test_runner_penalty_for_approaching_ghost(initial_state):
    runner = initial_state.runners[0]

    moved = replace(
        runner,
        position=Vector2(
            runner.x - 100.0,
            runner.y,
        ),
    )

    current = replace(
        initial_state,
        runners=(
            moved,
            initial_state.runners[1],
        ),
        tick=TICKS,
    )

    assert runner_distance_reward(
        initial_state,
        current,
        runner.entity_id,
        CONFIG,
    ) < 0.0


def test_ghost_reward_for_closing_distance(initial_state):
    ghost = initial_state.ghost

    moved = replace(
        ghost,
        position=Vector2(
            ghost.x + 100.0,
            ghost.y,
        ),
    )

    current = replace(
        initial_state,
        ghost=moved,
        tick=TICKS,
    )

    assert ghost_distance_reward(
        initial_state,
        current,
        CONFIG,
    ) > 0.0


def test_ghost_penalty_for_losing_distance(initial_state):
    ghost = initial_state.ghost

    moved = replace(
        ghost,
        position=Vector2(
            ghost.x - 100.0,
            ghost.y,
        ),
    )

    current = replace(
        initial_state,
        ghost=moved,
        tick=TICKS,
    )

    assert ghost_distance_reward(
        initial_state,
        current,
        CONFIG,
    ) < 0.0


def test_distance_reward_is_clipped(initial_state):
    runner = initial_state.runners[0]

    moved = replace(
        runner,
        position=Vector2(
            runner.x + 100_000.0,
            runner.y,
        ),
    )

    current = replace(
        initial_state,
        runners=(
            moved,
            initial_state.runners[1],
        ),
        tick=TICKS,
    )

    reward = runner_distance_reward(
        initial_state,
        current,
        runner.entity_id,
        CONFIG,
    )

    assert reward == (
        CONFIG.rewards.distance_reward_clip
    )


def test_no_ghost_distance_reward():
    env = GhostChaseEnvironment(
        runner_count=1,
        include_ghost=False,
    )

    previous = env.reset(seed=42)

    current = replace(
        previous,
        tick=TICKS,
    )

    assert runner_distance_reward(
        previous,
        current,
        "runner_0",
        CONFIG,
    ) == 0.0

    assert ghost_distance_reward(
        previous,
        current,
        CONFIG,
    ) == 0.0


def test_ghost_target_switching_uses_nearest_distance(
    initial_state,
):
    ghost = initial_state.ghost

    first, second = initial_state.runners

    previous = replace(
        initial_state,
        runners=(
            replace(
                first,
                position=Vector2(
                    ghost.x + 100.0,
                    ghost.y,
                ),
            ),
            replace(
                second,
                position=Vector2(
                    ghost.x + 200.0,
                    ghost.y,
                ),
            ),
        ),
    )

    current = replace(
        previous,
        tick=TICKS,
        runners=(
            replace(
                previous.runners[0],
                position=Vector2(
                    ghost.x + 200.0,
                    ghost.y,
                ),
            ),
            replace(
                previous.runners[1],
                position=Vector2(
                    ghost.x + 100.0,
                    ghost.y,
                ),
            ),
        ),
    )

    # The target changes, but the minimum distance
    # remains identical.
    assert ghost_distance_reward(
        previous,
        current,
        CONFIG,
    ) == 0.0


# ============================================================
# Terminal outcomes
# ============================================================


def test_capture_rewards(initial_state):
    current = terminal_state(
        initial_state,
        TerminationReason.CAPTURE,
        captured=("runner_0",),
    )

    assert runner_terminal_reward(
        current,
        "runner_0",
    ) == -20.0

    assert runner_terminal_reward(
        current,
        "runner_1",
    ) == 20.0

    assert ghost_terminal_reward(
        current
    ) == 20.0


def test_timeout_rewards(initial_state):
    current = terminal_state(
        initial_state,
        TerminationReason.TIMEOUT,
        tick=CONFIG.game.match_duration_ticks,
    )

    assert runner_terminal_reward(
        current,
        "runner_0",
    ) == 20.0

    assert runner_terminal_reward(
        current,
        "runner_1",
    ) == 20.0

    assert ghost_terminal_reward(
        current
    ) == -20.0


def test_simultaneous_capture_rewards(initial_state):
    current = terminal_state(
        initial_state,
        TerminationReason.CAPTURE,
        captured=(
            "runner_0",
            "runner_1",
        ),
    )

    assert runner_terminal_reward(
        current,
        "runner_0",
    ) == 0.0

    assert runner_terminal_reward(
        current,
        "runner_1",
    ) == 0.0

    # The ghost receives one terminal reward,
    # not one reward per captured runner.
    assert ghost_terminal_reward(
        current
    ) == 20.0


def test_aborted_match_has_no_terminal_reward(initial_state):
    current = terminal_state(
        initial_state,
        TerminationReason.ABORTED,
    )

    assert runner_terminal_reward(
        current,
        "runner_0",
    ) == 0.0

    assert ghost_terminal_reward(
        current
    ) == 0.0


def test_no_terminal_reward_for_running_state(initial_state):
    assert runner_terminal_reward(
        initial_state,
        "runner_0",
    ) == 0.0

    assert ghost_terminal_reward(
        initial_state
    ) == 0.0


# ============================================================
# Aggregation and validation
# ============================================================


def test_total_rewards(initial_state):
    current = replace(
        initial_state,
        tick=TICKS,
    )

    rewards = calculate_rewards(
        initial_state,
        current,
        empty_events(),
        CONFIG,
    )

    assert rewards == pytest.approx({
        "runner_0": 0.01,
        "runner_1": 0.01,
        "ghost_0": -0.01,
    })


def test_terminal_reward_applied_once(initial_state):
    current = terminal_state(
        initial_state,
        TerminationReason.CAPTURE,
        captured=("runner_0",),
    )

    breakdowns = calculate_reward_breakdowns(
        initial_state,
        current,
        empty_events(),
        CONFIG,
    )

    assert breakdowns["runner_0"].terminal == -20.0
    assert breakdowns["runner_1"].terminal == 20.0
    assert breakdowns["ghost_0"].terminal == 20.0


def test_finished_state_cannot_start_transition(initial_state):
    finished = terminal_state(
        initial_state,
        TerminationReason.CAPTURE,
        captured=("runner_0",),
    )

    with pytest.raises(ValueError):
        calculate_rewards(
            finished,
            finished,
            (),
            CONFIG,
        )


def test_missing_events_are_rejected(initial_state):
    current = replace(
        initial_state,
        tick=TICKS,
    )

    with pytest.raises(ValueError):
        calculate_rewards(
            initial_state,
            current,
            (),
            CONFIG,
        )


def test_duplicate_events_are_rejected(initial_state):
    current = replace(
        initial_state,
        tick=TICKS,
    )

    events = list(empty_events())

    events[1] = events[0]

    with pytest.raises(ValueError):
        calculate_rewards(
            initial_state,
            current,
            events,
            CONFIG,
        )


def test_no_time_advancement_rejected(initial_state):
    with pytest.raises(ValueError):
        calculate_rewards(
            initial_state,
            initial_state,
            (),
            CONFIG,
        )
        