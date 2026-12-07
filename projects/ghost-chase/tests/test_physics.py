"""Unit tests for the Ghost Chase physics engine."""

from dataclasses import replace

from src.config import DEFAULT_CONFIG
from src.environment import (
    Action,
    Apple,
    Ghost,
    Obstacle,
    Runner,
    SpeedModifier,
    Vector2,
    advance_entity,
    apple_contact_time,
    apply_apple_boost,
    capture_contact_time,
    circle_overlaps_obstacle,
    circles_overlap,
    clamp,
    consume_apple,
    expire_modifiers,
    get_effective_speed,
    get_speed_multiplier,
    get_vertical_velocity,
    interpolate_position,
    obstacle_contact_time,
    prune_obstacle_history,
    swept_circle_circle_contact_time,
    swept_circle_obstacle_contact_time,
    try_apply_obstacle_penalty,
)

import pytest


CONFIG = DEFAULT_CONFIG
PHYSICS = CONFIG.physics
DT = CONFIG.game.delta_time



# Fixtures
@pytest.fixture
def runner() -> Runner:
    return Runner(
        entity_id="runner_0",
        position=Vector2(50.0, 120.0),
        velocity=Vector2(
            PHYSICS.runner_base_speed,
            0.0,
        ),
        radius=PHYSICS.runner_radius,
        base_speed=PHYSICS.runner_base_speed,
        vertical_speed=PHYSICS.runner_vertical_speed,
    )


@pytest.fixture
def ghost() -> Ghost:
    return Ghost(
        entity_id="ghost_0",
        position=Vector2(20.0, 120.0),
        velocity=Vector2(
            PHYSICS.ghost_base_speed,
            0.0,
        ),
        radius=PHYSICS.ghost_radius,
        base_speed=PHYSICS.ghost_base_speed,
        vertical_speed=PHYSICS.ghost_vertical_speed,
        capture_radius=PHYSICS.ghost_capture_radius,
    )


@pytest.fixture
def obstacle() -> Obstacle:
    return Obstacle(
        entity_id="obstacle_0",
        position=Vector2(100.0, 100.0),
        width=20.0,
        height=40.0,
    )


@pytest.fixture
def apple() -> Apple:
    return Apple(
        entity_id="apple_0",
        position=Vector2(100.0, 120.0),
        radius=PHYSICS.apple_radius,
    )



# Helper
class TestHelpers:

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (-10.0, 0.0),
            (0.0, 0.0),
            (5.0, 5.0),
            (10.0, 10.0),
            (20.0, 10.0),
        ],
    )
    def test_clamp(
        self,
        value: float,
        expected: float,
    ) -> None:
        assert clamp(value, 0.0, 10.0) == expected

    def test_invalid_clamp_interval(self) -> None:
        with pytest.raises(ValueError):
            clamp(5.0, 10.0, 0.0)

    @pytest.mark.parametrize(
        ("fraction", "expected"),
        [
            (0.0, Vector2(0.0, 10.0)),
            (0.5, Vector2(50.0, 20.0)),
            (1.0, Vector2(100.0, 30.0)),
        ],
    )
    def test_interpolation(
        self,
        fraction: float,
        expected: Vector2,
    ) -> None:
        result = interpolate_position(
            Vector2(0.0, 10.0),
            Vector2(100.0, 30.0),
            fraction,
        )

        assert result == expected

    @pytest.mark.parametrize(
        "fraction",
        [-0.1, 1.1, float("nan"), float("inf")],
    )
    def test_invalid_interpolation(
        self,
        fraction: float,
    ) -> None:
        with pytest.raises(ValueError):
            interpolate_position(
                Vector2(),
                Vector2(100.0, 100.0),
                fraction,
            )



# Effective spee
class TestEffectiveSpeed:

    def test_normal_runner_speed(
        self,
        runner: Runner,
    ) -> None:
        assert get_speed_multiplier(
            runner,
            0,
            PHYSICS,
        ) == 1.0

        assert get_effective_speed(
            runner,
            0,
            PHYSICS,
        ) == runner.base_speed

    def test_normal_ghost_speed(
        self,
        ghost: Ghost,
    ) -> None:
        assert get_effective_speed(
            ghost,
            0,
            PHYSICS,
        ) == ghost.base_speed

    def test_boosted_runner_speed(
        self,
        runner: Runner,
    ) -> None:
        boosted = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
        )

        assert get_effective_speed(
            boosted,
            0,
            PHYSICS,
        ) == pytest.approx(337.5)

    def test_boosted_ghost_speed(
        self,
        ghost: Ghost,
    ) -> None:
        boosted = replace(
            ghost,
            boost=SpeedModifier(1.35, 150),
        )

        assert get_effective_speed(boosted, 0, PHYSICS) == ghost.velocity.x
        current = boosted
        for tick in range(30):
            previous = current
            current = advance_entity(previous, Action.STAY, tick, CONFIG)
            assert 0 <= current.velocity.x - previous.velocity.x <= (
                PHYSICS.ghost_acceleration * DT + 1e-8
            )
        assert get_effective_speed(current, 30, PHYSICS) == pytest.approx(
            PHYSICS.ghost_base_speed * 1.35
        )

    def test_slowed_runner_speed(
        self,
        runner: Runner,
    ) -> None:
        slowed = replace(
            runner,
            penalty=SpeedModifier(0.60, 90),
        )

        assert get_effective_speed(
            slowed,
            0,
            PHYSICS,
        ) == pytest.approx(150.0)

    def test_combined_modifiers(
        self,
        runner: Runner,
    ) -> None:
        modified = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
            penalty=SpeedModifier(0.60, 90),
        )

        assert get_speed_multiplier(
            modified,
            0,
            PHYSICS,
        ) == pytest.approx(0.81)

        assert get_effective_speed(
            modified,
            0,
            PHYSICS,
        ) == pytest.approx(202.5)

    def test_expired_boost_ignored(
        self,
        runner: Runner,
    ) -> None:
        boosted = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
        )

        assert get_effective_speed(
            boosted,
            150,
            PHYSICS,
        ) == runner.base_speed

    def test_expired_penalty_ignored(
        self,
        runner: Runner,
    ) -> None:
        slowed = replace(
            runner,
            penalty=SpeedModifier(0.60, 90),
        )

        assert get_effective_speed(
            slowed,
            90,
            PHYSICS,
        ) == runner.base_speed

    def test_independent_modifier_expiration(
        self,
        runner: Runner,
    ) -> None:
        modified = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
            penalty=SpeedModifier(0.60, 90),
        )

        assert get_effective_speed(
            modified,
            89,
            PHYSICS,
        ) == pytest.approx(202.5)

        assert get_effective_speed(
            modified,
            90,
            PHYSICS,
        ) == pytest.approx(337.5)

        assert get_effective_speed(
            modified,
            150,
            PHYSICS,
        ) == pytest.approx(250.0)

    def test_maximum_speed_limit(
        self,
        runner: Runner,
    ) -> None:
        modified = replace(
            runner,
            boost=SpeedModifier(10.0, 150),
        )

        assert get_speed_multiplier(
            modified,
            0,
            PHYSICS,
        ) == PHYSICS.max_speed_multiplier

    def test_minimum_speed_limit(
        self,
        runner: Runner,
    ) -> None:
        modified = replace(
            runner,
            penalty=SpeedModifier(0.01, 150),
        )

        assert get_speed_multiplier(
            modified,
            0,
            PHYSICS,
        ) == PHYSICS.min_speed_multiplier

    def test_dead_runner_speed(
        self,
        runner: Runner,
    ) -> None:
        dead = replace(runner, alive=False)

        assert get_effective_speed(
            dead,
            0,
            PHYSICS,
        ) == 0.0

    def test_invalid_tick(
        self,
        runner: Runner,
    ) -> None:
        with pytest.raises(ValueError):
            get_effective_speed(
                runner,
                -1,
                PHYSICS,
            )



# Modifier expiratio
class TestModifierExpiration:

    def test_active_boost_preserved(
        self,
        runner: Runner,
    ) -> None:
        boosted = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
        )

        assert expire_modifiers(
            boosted,
            149,
        ) is boosted

    def test_expired_boost_removed(
        self,
        runner: Runner,
    ) -> None:
        boosted = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
        )

        updated = expire_modifiers(boosted, 150)

        assert updated.boost is None
        assert boosted.boost is not None

    def test_expired_penalty_removed(
        self,
        runner: Runner,
    ) -> None:
        slowed = replace(
            runner,
            penalty=SpeedModifier(0.60, 90),
        )

        updated = expire_modifiers(slowed, 90)

        assert updated.penalty is None
        assert slowed.penalty is not None

    def test_expiration_preserves_other_modifier(
        self,
        runner: Runner,
    ) -> None:
        modified = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
            penalty=SpeedModifier(0.60, 90),
        )

        updated = expire_modifiers(modified, 90)

        assert updated.penalty is None
        assert updated.boost is not None

    def test_ghost_boost_expiration(
        self,
        ghost: Ghost,
    ) -> None:
        boosted = replace(
            ghost,
            boost=SpeedModifier(1.35, 150),
        )

        updated = expire_modifiers(boosted, 150)

        assert updated.boost is None



# Movemen
class TestMovement:

    @pytest.mark.parametrize(
        ("action", "direction"),
        [
            (Action.MOVE_UP, -1.0),
            (Action.STAY, 0.0),
            (Action.MOVE_DOWN, 1.0),
        ],
    )
    def test_vertical_velocity(
        self,
        runner: Runner,
        action: Action,
        direction: float,
    ) -> None:
        assert get_vertical_velocity(
            runner,
            action,
        ) == runner.vertical_speed * direction

    def test_horizontal_movement(
        self,
        runner: Runner,
    ) -> None:
        updated = advance_entity(
            runner,
            Action.STAY,
            0,
            CONFIG,
        )

        assert updated.x == pytest.approx(
            runner.x + runner.base_speed * DT,
        )

        assert updated.y == runner.y

        assert updated.velocity.x == pytest.approx(
            runner.base_speed,
        )

        assert updated.velocity.y == 0.0

    def test_move_up(self, runner: Runner) -> None:
        updated = advance_entity(
            runner,
            Action.MOVE_UP,
            0,
            CONFIG,
        )

        assert updated.y == pytest.approx(
            runner.y - runner.vertical_speed * DT,
        )

        assert updated.velocity.y == pytest.approx(
            -runner.vertical_speed,
        )

    def test_move_down(self, runner: Runner) -> None:
        updated = advance_entity(
            runner,
            Action.MOVE_DOWN,
            0,
            CONFIG,
        )

        assert updated.y == pytest.approx(
            runner.y + runner.vertical_speed * DT,
        )

    def test_upper_boundary(
        self,
        runner: Runner,
    ) -> None:
        runner = replace(
            runner,
            position=Vector2(
                runner.x,
                runner.radius + 1.0,
            ),
        )

        updated = advance_entity(
            runner,
            Action.MOVE_UP,
            0,
            CONFIG,
        )

        assert updated.y == runner.radius

        assert updated.velocity.y == pytest.approx(
            -1.0 / DT,
        )

    def test_lower_boundary(
        self,
        runner: Runner,
    ) -> None:
        limit = CONFIG.world.height - runner.radius

        runner = replace(
            runner,
            position=Vector2(
                runner.x,
                limit - 1.0,
            ),
        )

        updated = advance_entity(
            runner,
            Action.MOVE_DOWN,
            0,
            CONFIG,
        )

        assert updated.y == limit

    def test_moving_against_boundary(
        self,
        runner: Runner,
    ) -> None:
        runner = replace(
            runner,
            position=Vector2(
                runner.x,
                runner.radius,
            ),
        )

        updated = advance_entity(
            runner,
            Action.MOVE_UP,
            0,
            CONFIG,
        )

        assert updated.y == runner.radius
        assert updated.velocity.y == 0.0
        assert updated.x > runner.x

    def test_can_move_away_from_boundary(
        self,
        runner: Runner,
    ) -> None:
        runner = replace(
            runner,
            position=Vector2(
                runner.x,
                runner.radius,
            ),
        )

        updated = advance_entity(
            runner,
            Action.MOVE_DOWN,
            0,
            CONFIG,
        )

        assert updated.y > runner.radius

    def test_boost_affects_horizontal_speed(
        self,
        runner: Runner,
    ) -> None:
        boosted = apply_apple_boost(
            runner,
            0,
            CONFIG,
        )

        updated = advance_entity(
            boosted,
            Action.STAY,
            0,
            CONFIG,
        )

        assert updated.x == pytest.approx(
            runner.x + 337.5 * DT,
        )

    def test_penalty_affects_horizontal_speed(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        slowed, applied = try_apply_obstacle_penalty(
            runner,
            obstacle,
            0,
            CONFIG,
        )

        assert applied

        updated = advance_entity(
            slowed,
            Action.STAY,
            0,
            CONFIG,
        )

        assert updated.x == pytest.approx(
            runner.x + 150.0 * DT,
        )

    def test_modifier_does_not_change_vertical_speed(
        self,
        runner: Runner,
    ) -> None:
        boosted = apply_apple_boost(
            runner,
            0,
            CONFIG,
        )

        normal = advance_entity(
            runner,
            Action.MOVE_UP,
            0,
            CONFIG,
        )

        modified = advance_entity(
            boosted,
            Action.MOVE_UP,
            0,
            CONFIG,
        )

        assert normal.y == modified.y

    def test_final_boost_tick_is_active(
        self,
        runner: Runner,
    ) -> None:
        boosted = replace(
            runner,
            boost=SpeedModifier(1.35, 150),
        )

        updated = advance_entity(
            boosted,
            Action.STAY,
            149,
            CONFIG,
        )

        assert updated.x == pytest.approx(
            runner.x + 337.5 * DT,
        )

        # The returned state is now at tick 150.
        assert updated.boost is None

        next_state = advance_entity(
            updated,
            Action.STAY,
            150,
            CONFIG,
        )

        assert next_state.x - updated.x == pytest.approx(
            250.0 * DT,
        )

    def test_ghost_movement(
        self,
        ghost: Ghost,
    ) -> None:
        updated = advance_entity(
            ghost,
            Action.MOVE_UP,
            0,
            CONFIG,
        )

        assert updated.x == pytest.approx(
            ghost.x + ghost.base_speed * DT,
        )

        assert updated.y < ghost.y

    def test_dead_runner_does_not_move(
        self,
        runner: Runner,
    ) -> None:
        dead = replace(runner, alive=False)

        updated = advance_entity(
            dead,
            Action.MOVE_UP,
            0,
            CONFIG,
        )

        assert updated.position == dead.position
        assert updated.velocity == Vector2()

    def test_original_entity_not_modified(
        self,
        runner: Runner,
    ) -> None:
        original_position = runner.position

        updated = advance_entity(
            runner,
            Action.MOVE_DOWN,
            0,
            CONFIG,
        )

        assert runner.position == original_position
        assert updated.position != original_position
        assert updated is not runner

    def test_one_second_of_movement(
        self,
        runner: Runner,
    ) -> None:
        updated = runner

        for tick in range(CONFIG.game.simulation_hz):
            updated = advance_entity(
                updated,
                Action.STAY,
                tick,
                CONFIG,
            )

        assert updated.x == pytest.approx(
            runner.x + runner.base_speed,
        )

    def test_movement_at_different_tick_rates(
        self,
        runner: Runner,
    ) -> None:
        results = []

        for frequency in (30, 60, 120):
            config = replace(
                CONFIG,
                game=replace(
                    CONFIG.game,
                    simulation_hz=frequency,
                ),
            )

            updated = runner

            for tick in range(frequency):
                updated = advance_entity(
                    updated,
                    Action.STAY,
                    tick,
                    config,
                )

            results.append(updated.x)

        assert results == pytest.approx(
            [runner.x + runner.base_speed] * 3,
        )

    @pytest.mark.parametrize(
        "action",
        [-1, 3, None, "up"],
    )
    def test_invalid_action(
        self,
        runner: Runner,
        action,
    ) -> None:
        with pytest.raises(ValueError):
            advance_entity(
                runner,
                action,
                0,
                CONFIG,
            )

    def test_outside_world_position_rejected(
        self,
        runner: Runner,
    ) -> None:
        invalid = replace(
            runner,
            position=Vector2(runner.x, -100.0),
        )

        with pytest.raises(ValueError):
            advance_entity(
                invalid,
                Action.STAY,
                0,
                CONFIG,
            )



# Static collision detection
class TestCircleCollision:

    def test_overlapping_circles(self) -> None:
        assert circles_overlap(
            Vector2(0.0, 0.0),
            10.0,
            Vector2(15.0, 0.0),
            10.0,
        )

    def test_tangent_circles(self) -> None:
        assert circles_overlap(
            Vector2(0.0, 0.0),
            10.0,
            Vector2(20.0, 0.0),
            10.0,
        )

    def test_separated_circles(self) -> None:
        assert not circles_overlap(
            Vector2(0.0, 0.0),
            10.0,
            Vector2(20.01, 0.0),
            10.0,
        )

    def test_identical_centers(self) -> None:
        assert circles_overlap(
            Vector2(),
            10.0,
            Vector2(),
            5.0,
        )

    def test_invalid_radius(self) -> None:
        with pytest.raises(ValueError):
            circles_overlap(
                Vector2(),
                -1.0,
                Vector2(),
                10.0,
            )

class TestObstacleCollision:

    def test_circle_inside_obstacle(
        self,
        obstacle: Obstacle,
    ) -> None:
        assert circle_overlaps_obstacle(
            Vector2(110.0, 120.0),
            5.0,
            obstacle,
        )

    def test_circle_overlapping_side(
        self,
        obstacle: Obstacle,
    ) -> None:
        assert circle_overlaps_obstacle(
            Vector2(95.0, 120.0),
            10.0,
            obstacle,
        )

    def test_tangent_to_side(
        self,
        obstacle: Obstacle,
    ) -> None:
        assert circle_overlaps_obstacle(
            Vector2(90.0, 120.0),
            10.0,
            obstacle,
        )

    def test_circle_outside_obstacle(
        self,
        obstacle: Obstacle,
    ) -> None:
        assert not circle_overlaps_obstacle(
            Vector2(80.0, 120.0),
            10.0,
            obstacle,
        )

    def test_corner_false_positive_rejected(
        self,
        obstacle: Obstacle,
    ) -> None:
        assert not circle_overlaps_obstacle(
            Vector2(95.0, 95.0),
            5.0,
            obstacle,
        )

    def test_actual_corner_collision(
        self,
        obstacle: Obstacle,
    ) -> None:
        assert circle_overlaps_obstacle(
            Vector2(97.0, 96.0),
            5.0,
            obstacle,
        )



# Swept circle-circle collision
class TestSweptCircleCollision:

    def test_fast_moving_circle_cannot_tunnel(
        self,
    ) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(0.0, 0.0),
            Vector2(100.0, 0.0),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(50.0, 0.0),
            5.0,
        )

        assert contact == pytest.approx(0.4)

    def test_two_moving_circles(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(0.0, 0.0),
            Vector2(100.0, 0.0),
            10.0,
            Vector2(100.0, 0.0),
            Vector2(0.0, 0.0),
            10.0,
        )

        assert contact == pytest.approx(0.4)

    def test_moving_in_same_direction(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(0.0, 0.0),
            Vector2(100.0, 0.0),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(100.0, 0.0),
            5.0,
        )

        assert contact == pytest.approx(0.8)

    def test_same_velocity_no_collision(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(0.0, 0.0),
            Vector2(100.0, 0.0),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(150.0, 0.0),
            5.0,
        )

        assert contact is None

    def test_already_overlapping(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(0.0, 0.0),
            Vector2(-100.0, 0.0),
            10.0,
            Vector2(5.0, 0.0),
            Vector2(100.0, 0.0),
            10.0,
        )

        assert contact == 0.0

    def test_stationary_separated_circles(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(),
            Vector2(),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(50.0, 0.0),
            5.0,
        )

        assert contact is None

    def test_moving_away_from_target(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(),
            Vector2(-100.0, 0.0),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(50.0, 0.0),
            5.0,
        )

        assert contact is None

    def test_tangential_collision(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(0.0, 10.0),
            Vector2(100.0, 10.0),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(50.0, 0.0),
            5.0,
        )

        assert contact == pytest.approx(0.5)

    def test_near_miss(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(0.0, 10.01),
            Vector2(100.0, 10.01),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(50.0, 0.0),
            5.0,
        )

        assert contact is None

    def test_collision_exactly_at_end(self) -> None:
        contact = swept_circle_circle_contact_time(
            Vector2(),
            Vector2(40.0, 0.0),
            5.0,
            Vector2(50.0, 0.0),
            Vector2(50.0, 0.0),
            5.0,
        )

        assert contact == pytest.approx(1.0)



# Swept circle-obstacle collision
class TestSweptObstacleCollision:

    def test_horizontal_tunneling(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(0.0, 120.0),
            Vector2(200.0, 120.0),
            10.0,
            obstacle,
        )

        assert contact == pytest.approx(0.45)

    def test_vertical_tunneling(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(110.0, 0.0),
            Vector2(110.0, 200.0),
            10.0,
            obstacle,
        )

        assert contact == pytest.approx(0.45)

    def test_reverse_direction(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(200.0, 120.0),
            Vector2(0.0, 120.0),
            10.0,
            obstacle,
        )

        assert contact == pytest.approx(0.35)

    def test_initial_overlap(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(110.0, 120.0),
            Vector2(200.0, 120.0),
            10.0,
            obstacle,
        )

        assert contact == 0.0

    def test_clear_passage(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(0.0, 50.0),
            Vector2(200.0, 50.0),
            10.0,
            obstacle,
        )

        assert contact is None

    def test_parallel_tangent(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(0.0, 90.0),
            Vector2(200.0, 90.0),
            10.0,
            obstacle,
        )

        assert contact == pytest.approx(0.5)

    def test_parallel_near_miss(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(0.0, 89.99),
            Vector2(200.0, 89.99),
            10.0,
            obstacle,
        )

        assert contact is None

    def test_corner_false_positive_rejected(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(80.0, 95.0),
            Vector2(95.0, 95.0),
            5.0,
            obstacle,
        )

        assert contact is None

    def test_diagonal_corner_contact(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(80.0, 80.0),
            Vector2(110.0, 110.0),
            10.0,
            obstacle,
        )

        expected = (
            100.0 - 10.0 / (2.0 ** 0.5) - 80.0
        ) / 30.0

        assert contact == pytest.approx(expected)

    def test_stationary_circle_outside(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(50.0, 50.0),
            Vector2(50.0, 50.0),
            10.0,
            obstacle,
        )

        assert contact is None

    def test_collision_at_end_of_segment(
        self,
        obstacle: Obstacle,
    ) -> None:
        contact = swept_circle_obstacle_contact_time(
            Vector2(50.0, 120.0),
            Vector2(90.0, 120.0),
            10.0,
            obstacle,
        )

        assert contact == pytest.approx(1.0)



# Gameplay collision detection
class TestGameplayCollisions:

    def test_runner_hits_obstacle(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        updated = replace(
            runner,
            position=Vector2(200.0, 120.0),
        )

        contact = obstacle_contact_time(
            runner,
            updated,
            obstacle,
        )

        assert contact is not None
        assert 0.0 <= contact <= 1.0

    def test_ghost_ignores_obstacle(
        self,
        ghost: Ghost,
        obstacle: Obstacle,
    ) -> None:
        updated = replace(
            ghost,
            position=Vector2(200.0, 120.0),
        )

        assert obstacle_contact_time(
            ghost,
            updated,
            obstacle,
        ) is None

    def test_runner_collects_apple(
        self,
        runner: Runner,
        apple: Apple,
    ) -> None:
        updated = replace(
            runner,
            position=Vector2(150.0, 120.0),
        )

        contact = apple_contact_time(
            runner,
            updated,
            apple,
        )

        assert contact == pytest.approx(0.24)

    def test_ghost_collects_apple(
        self,
        ghost: Ghost,
        apple: Apple,
    ) -> None:
        updated = replace(
            ghost,
            position=Vector2(150.0, 120.0),
        )

        assert apple_contact_time(
            ghost,
            updated,
            apple,
        ) is not None

    def test_consumed_apple_ignored(
        self,
        runner: Runner,
        apple: Apple,
    ) -> None:
        apple = replace(apple, consumed=True)

        updated = replace(
            runner,
            position=apple.position,
        )

        assert apple_contact_time(
            runner,
            updated,
            apple,
        ) is None

    def test_dead_runner_cannot_collect_apple(
        self,
        runner: Runner,
        apple: Apple,
    ) -> None:
        dead = replace(
            runner,
            alive=False,
            position=apple.position,
        )

        assert apple_contact_time(
            dead,
            dead,
            apple,
        ) is None

    def test_ghost_captures_moving_runner(
        self,
        ghost: Ghost,
        runner: Runner,
    ) -> None:
        previous_ghost = replace(
            ghost,
            position=Vector2(0.0, 120.0),
        )

        current_ghost = replace(
            previous_ghost,
            position=Vector2(100.0, 120.0),
        )

        previous_runner = replace(
            runner,
            position=Vector2(80.0, 120.0),
        )

        current_runner = replace(
            previous_runner,
            position=Vector2(120.0, 120.0),
        )

        contact = capture_contact_time(
            previous_ghost,
            current_ghost,
            previous_runner,
            current_runner,
        )

        expected = (
            80.0
            - previous_ghost.capture_radius
            - previous_runner.radius
        ) / 60.0

        assert contact == pytest.approx(expected)

    def test_capture_uses_capture_radius(
        self,
        ghost: Ghost,
        runner: Runner,
    ) -> None:
        ghost = replace(
            ghost,
            position=Vector2(0.0, 120.0),
            capture_radius=50.0,
        )

        runner = replace(
            runner,
            position=Vector2(60.0, 120.0),
        )

        assert not circles_overlap(
            ghost.position,
            ghost.radius,
            runner.position,
            runner.radius,
        )

        assert capture_contact_time(
            ghost,
            ghost,
            runner,
            runner,
        ) == 0.0

    def test_ghost_misses_runner(
        self,
        ghost: Ghost,
        runner: Runner,
    ) -> None:
        previous_ghost = replace(
            ghost,
            position=Vector2(0.0, 50.0),
        )

        current_ghost = replace(
            previous_ghost,
            position=Vector2(200.0, 50.0),
        )

        runner = replace(
            runner,
            position=Vector2(100.0, 500.0),
        )

        assert capture_contact_time(
            previous_ghost,
            current_ghost,
            runner,
            runner,
        ) is None

    def test_captured_runner_ignored(
        self,
        ghost: Ghost,
        runner: Runner,
    ) -> None:
        dead = replace(
            runner,
            alive=False,
            position=ghost.position,
        )

        assert capture_contact_time(
            ghost,
            ghost,
            dead,
            dead,
        ) is None

    def test_earliest_capture_can_be_identified(
        self,
        ghost: Ghost,
        runner: Runner,
    ) -> None:
        previous_ghost = replace(
            ghost,
            position=Vector2(0.0, 120.0),
        )

        current_ghost = replace(
            previous_ghost,
            position=Vector2(200.0, 120.0),
        )

        runner_a = replace(
            runner,
            entity_id="runner_a",
            position=Vector2(80.0, 120.0),
        )

        runner_b = replace(
            runner,
            entity_id="runner_b",
            position=Vector2(130.0, 120.0),
        )

        first = capture_contact_time(
            previous_ghost,
            current_ghost,
            runner_a,
            runner_a,
        )

        second = capture_contact_time(
            previous_ghost,
            current_ghost,
            runner_b,
            runner_b,
        )

        assert first is not None
        assert second is not None
        assert first < second



# Apple boosts
class TestAppleBoost:

    def test_boost_application(
        self,
        runner: Runner,
    ) -> None:
        updated = apply_apple_boost(
            runner,
            100,
            CONFIG,
        )

        assert updated.boost is not None
        assert updated.boost.multiplier == 1.35
        assert updated.boost.expires_at_tick == 250

        assert runner.boost is None

    def test_ghost_can_receive_boost(
        self,
        ghost: Ghost,
    ) -> None:
        updated = apply_apple_boost(
            ghost,
            100,
            CONFIG,
        )

        assert isinstance(updated, Ghost)
        assert updated.boost is not None
        assert updated.boost.multiplier == 1.35

    def test_boost_refreshes_duration(
        self,
        runner: Runner,
    ) -> None:
        first = apply_apple_boost(
            runner,
            100,
            CONFIG,
        )

        second = apply_apple_boost(
            first,
            150,
            CONFIG,
        )

        assert second.boost is not None
        assert second.boost.multiplier == 1.35
        assert second.boost.expires_at_tick == 300

    def test_boost_preserves_penalty(
        self,
        runner: Runner,
    ) -> None:
        runner = replace(
            runner,
            penalty=SpeedModifier(0.60, 90),
        )

        updated = apply_apple_boost(
            runner,
            10,
            CONFIG,
        )

        assert updated.penalty == runner.penalty
        assert updated.boost is not None

    def test_consume_apple(
        self,
        runner: Runner,
        apple: Apple,
    ) -> None:
        updated, consumed = consume_apple(
            runner,
            apple,
            100,
            CONFIG,
        )

        assert consumed.consumed
        assert updated.boost is not None

        assert not apple.consumed
        assert runner.boost is None

    def test_cannot_consume_apple_twice(
        self,
        runner: Runner,
        apple: Apple,
    ) -> None:
        first_runner, consumed = consume_apple(
            runner,
            apple,
            100,
            CONFIG,
        )

        second_runner = replace(
            runner,
            entity_id="runner_1",
        )

        unchanged, apple_state = consume_apple(
            second_runner,
            consumed,
            101,
            CONFIG,
        )

        assert first_runner.boost is not None
        assert unchanged is second_runner
        assert unchanged.boost is None
        assert apple_state is consumed

    def test_dead_runner_cannot_consume(
        self,
        runner: Runner,
        apple: Apple,
    ) -> None:
        dead = replace(runner, alive=False)

        updated, untouched = consume_apple(
            dead,
            apple,
            100,
            CONFIG,
        )

        assert updated is dead
        assert untouched is apple
        assert not untouched.consumed



# Obstacle penalties
class TestObstaclePenalty:

    def test_penalty_application(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        updated, applied = try_apply_obstacle_penalty(
            runner,
            obstacle,
            100,
            CONFIG,
        )

        assert applied
        assert updated.penalty is not None
        assert updated.penalty.multiplier == 0.60
        assert updated.penalty.expires_at_tick == 190

        assert updated.next_penalty_tick == 115

        assert obstacle.entity_id in (
            updated.penalized_obstacle_ids
        )

    def test_original_runner_unchanged(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        try_apply_obstacle_penalty(
            runner,
            obstacle,
            100,
            CONFIG,
        )

        assert runner.penalty is None
        assert runner.penalized_obstacle_ids == frozenset()
        assert runner.next_penalty_tick == 0

    def test_same_obstacle_cannot_penalize_twice(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        first, applied = try_apply_obstacle_penalty(
            runner,
            obstacle,
            100,
            CONFIG,
        )

        assert applied

        second, applied = try_apply_obstacle_penalty(
            first,
            obstacle,
            300,
            CONFIG,
        )

        assert not applied
        assert second is first

    def test_collision_cooldown(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        first, _ = try_apply_obstacle_penalty(
            runner,
            obstacle,
            100,
            CONFIG,
        )

        second_obstacle = replace(
            obstacle,
            entity_id="obstacle_1",
        )

        updated, applied = try_apply_obstacle_penalty(
            first,
            second_obstacle,
            114,
            CONFIG,
        )

        assert not applied
        assert updated is first

        assert second_obstacle.entity_id not in (
            updated.penalized_obstacle_ids
        )

    def test_cooldown_expiration_boundary(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        first, _ = try_apply_obstacle_penalty(
            runner,
            obstacle,
            100,
            CONFIG,
        )

        second_obstacle = replace(
            obstacle,
            entity_id="obstacle_1",
        )

        updated, applied = try_apply_obstacle_penalty(
            first,
            second_obstacle,
            115,
            CONFIG,
        )

        assert applied
        assert updated.penalty is not None

        assert updated.penalty.expires_at_tick == 205

    def test_penalty_does_not_stack(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        first, _ = try_apply_obstacle_penalty(
            runner,
            obstacle,
            100,
            CONFIG,
        )

        second_obstacle = replace(
            obstacle,
            entity_id="obstacle_1",
        )

        second, applied = try_apply_obstacle_penalty(
            first,
            second_obstacle,
            120,
            CONFIG,
        )

        assert applied
        assert second.penalty is not None
        assert second.penalty.multiplier == 0.60

        assert get_effective_speed(
            second,
            120,
            PHYSICS,
        ) == pytest.approx(150.0)

    def test_penalty_preserves_boost(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        boosted = apply_apple_boost(
            runner,
            100,
            CONFIG,
        )

        updated, applied = try_apply_obstacle_penalty(
            boosted,
            obstacle,
            110,
            CONFIG,
        )

        assert applied
        assert updated.boost == boosted.boost
        assert updated.penalty is not None

    def test_ghost_cannot_receive_penalty(
        self,
        ghost: Ghost,
        obstacle: Obstacle,
    ) -> None:
        updated, applied = try_apply_obstacle_penalty(
            ghost,
            obstacle,
            100,
            CONFIG,
        )

        assert not applied
        assert updated is ghost

    def test_dead_runner_cannot_receive_penalty(
        self,
        runner: Runner,
        obstacle: Obstacle,
    ) -> None:
        dead = replace(runner, alive=False)

        updated, applied = try_apply_obstacle_penalty(
            dead,
            obstacle,
            100,
            CONFIG,
        )

        assert not applied
        assert updated is dead



# Obstacle history cleanup
class TestObstacleHistory:

    def test_remove_old_obstacle_ids(
        self,
        runner: Runner,
    ) -> None:
        runner = replace(
            runner,
            penalized_obstacle_ids=frozenset({
                "obstacle_0",
                "obstacle_1",
                "obstacle_2",
            }),
        )

        updated = prune_obstacle_history(
            runner,
            {"obstacle_1", "obstacle_2"},
        )

        assert updated.penalized_obstacle_ids == frozenset({
            "obstacle_1",
            "obstacle_2",
        })

    def test_clear_all_obstacle_history(
        self,
        runner: Runner,
    ) -> None:
        runner = replace(
            runner,
            penalized_obstacle_ids=frozenset({
                "obstacle_0",
                "obstacle_1",
            }),
        )

        updated = prune_obstacle_history(
            runner,
            set(),
        )

        assert updated.penalized_obstacle_ids == frozenset()

    def test_unchanged_history_preserves_entity(
        self,
        runner: Runner,
    ) -> None:
        runner = replace(
            runner,
            penalized_obstacle_ids=frozenset({
                "obstacle_0",
            }),
        )

        updated = prune_obstacle_history(
            runner,
            {"obstacle_0", "obstacle_1"},
        )

        assert updated is runner
