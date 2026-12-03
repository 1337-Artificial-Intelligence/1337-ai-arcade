
"""Tests for Ghost Chase configuration."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.config import (
    DEFAULT_CONFIG,
    CameraConfig,
    Config,
    Difficulty,
    GameConfig,
    GraphicsConfig,
    PhysicsConfig,
    RewardConfig,
    TrainingConfig,
    WorldConfig,
    create_config,
)


class TestGameConfig:

    def test_defaults(self) -> None:
        config = GameConfig()

        assert config.simulation_hz == 60
        assert config.agent_decision_hz == 15
        assert config.match_duration_seconds == 60
        assert config.countdown_seconds == 3

    def test_delta_time(self) -> None:
        config = GameConfig()

        assert config.delta_time == pytest.approx(1.0 / 60)

    def test_ticks_per_decision(self) -> None:
        assert GameConfig().ticks_per_decision == 4

    def test_match_duration_ticks(self) -> None:
        assert GameConfig().match_duration_ticks == 3600

    def test_countdown_ticks(self) -> None:
        assert GameConfig().countdown_ticks == 180

    def test_runner_spawn_position(self) -> None:
        assert GameConfig().runner_spawn_x == 400.0

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0.0, 0),
            (1.0, 60),
            (1.5, 90),
            (2.5, 150),
            (3.0, 180),
            (0.001, 1),
        ],
    )
    def test_seconds_to_ticks(
        self,
        seconds: float,
        expected: int,
    ) -> None:
        assert GameConfig().seconds_to_ticks(seconds) == expected

    @pytest.mark.parametrize(
        "seconds",
        [-1.0, float("nan"), float("inf")],
    )
    def test_invalid_duration(self, seconds: float) -> None:
        with pytest.raises(ValueError):
            GameConfig().seconds_to_ticks(seconds)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"simulation_hz": 0},
            {"simulation_hz": -60},
            {"simulation_hz": 60.5},
            {"agent_decision_hz": 0},
            {"agent_decision_hz": 17},
            {"agent_decision_hz": 120},
            {"match_duration_seconds": 0},
            {"countdown_seconds": -1},
            {"initial_ghost_distance": 0},
            {"ghost_spawn_x": -1},
        ],
    )
    def test_invalid_configuration(self, kwargs) -> None:
        with pytest.raises(ValueError):
            GameConfig(**kwargs)


class TestPhysicsConfig:

    def test_default_speeds(self) -> None:
        config = PhysicsConfig()

        assert config.runner_base_speed == 250.0
        assert config.ghost_base_speed == 235.0
        assert (
            config.runner_base_speed
            > config.ghost_base_speed
        )

    def test_default_modifiers(self) -> None:
        config = PhysicsConfig()

        assert config.apple_speed_multiplier == 1.35
        assert config.obstacle_speed_multiplier == 0.60

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"runner_base_speed": 0},
            {"ghost_base_speed": -1},
            {"runner_radius": 0},
            {"ghost_capture_radius": -1},
            {"apple_speed_multiplier": 1.0},
            {"apple_speed_multiplier": 2.0},
            {"apple_boost_duration": 0},
            {"obstacle_speed_multiplier": 1.0},
            {"obstacle_speed_multiplier": 0},
            {"obstacle_penalty_duration": -1},
            {"obstacle_collision_cooldown": -1},
            {"min_speed_multiplier": 1.1},
            {"max_speed_multiplier": 0.9},
            {"min_speed_multiplier": 2.0},
            {"runner_vertical_speed": float("nan")},
            {"ghost_vertical_speed": float("inf")},
        ],
    )
    def test_invalid_configuration(self, kwargs) -> None:
        with pytest.raises(ValueError):
            PhysicsConfig(**kwargs)


class TestWorldConfig:

    def test_multiple_passages_required(self) -> None:
        config = WorldConfig()

        assert config.min_passages >= 2
        assert config.max_passages >= config.min_passages

    def test_world_height(self) -> None:
        assert WorldConfig().height == 720.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"height": 0},
            {"height": 100},
            {"section_spacing_min": 500},
            {"obstacle_width_min": 100},
            {"obstacle_width_max": 300},
            {"min_passages": 1},
            {"min_passages": 4},
            {"min_passage_height": 0},
            {"min_obstacle_height": -1},
            {"apple_probability": -0.1},
            {"apple_probability": 1.1},
            {"max_apples_per_section": 0},
            {"generation_lookahead": 0},
            {"cleanup_distance": -1},
        ],
    )
    def test_invalid_configuration(self, kwargs) -> None:
        with pytest.raises(ValueError):
            WorldConfig(**kwargs)


class TestRewardConfig:

    def test_runner_rewards(self) -> None:
        config = RewardConfig()

        assert config.runner_survival_reward > 0
        assert config.runner_capture_penalty < 0
        assert config.runner_timeout_reward > 0

    def test_ghost_rewards(self) -> None:
        config = RewardConfig()

        assert config.ghost_capture_reward > 0
        assert config.ghost_timeout_penalty < 0
        assert config.ghost_time_penalty < 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"runner_apple_reward": -1},
            {"runner_capture_penalty": 1},
            {"ghost_capture_reward": -1},
            {"ghost_time_penalty": 1},
            {"distance_normalization": 0},
            {"distance_reward_clip": -1},
            {"runner_survival_reward": float("nan")},
        ],
    )
    def test_invalid_configuration(self, kwargs) -> None:
        with pytest.raises(ValueError):
            RewardConfig(**kwargs)


class TestTrainingConfig:

    def test_default_network(self) -> None:
        config = TrainingConfig()

        assert config.hidden_layers == (128, 128)
        assert config.double_dqn is True

    def test_default_learning_parameters(self) -> None:
        config = TrainingConfig()

        assert config.learning_rate == 0.0003
        assert config.gamma == 0.99
        assert config.batch_size == 128

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"hidden_layers": ()},
            {"hidden_layers": (128, 0)},
            {"hidden_layers": (-1,)},
            {"learning_rate": 0},
            {"gamma": -0.1},
            {"gamma": 1.1},
            {"batch_size": 0},
            {"batch_size": 200_000},
            {"replay_capacity": 0},
            {"warmup_steps": -1},
            {"warmup_steps": 200_000},
            {"epsilon_start": 1.1},
            {"epsilon_min": -0.1},
            {"epsilon_start": 0.01},
            {"epsilon_decay_steps": 0},
            {"target_update_interval": 0},
            {"optimization_interval": 0},
            {"gradient_clip": 0},
        ],
    )
    def test_invalid_configuration(self, kwargs) -> None:
        with pytest.raises(ValueError):
            TrainingConfig(**kwargs)


class TestGraphicsConfig:

    def test_defaults(self) -> None:
        config = GraphicsConfig()

        assert config.logical_width == 1280
        assert config.logical_height == 720
        assert config.fps == 60

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"logical_width": 0},
            {"logical_height": -1},
            {"fps": 0},
            {"window_screen_ratio": 0},
            {"window_screen_ratio": 1.2},
            {"camera_smoothing": -0.1},
            {"human_color": (256, 0, 0)},
            {"ghost_color": (0, -1, 0)},
            {"apple_color": (0, 0)},
        ],
    )
    def test_invalid_configuration(self, kwargs) -> None:
        with pytest.raises(ValueError):
            GraphicsConfig(**kwargs)


class TestCameraConfig:

    def test_defaults(self) -> None:
        config = CameraConfig()

        assert config.device_index == 0
        assert config.capture_width == 640
        assert config.capture_height == 480
        assert config.capture_fps == 30

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"device_index": -1},
            {"capture_width": 0},
            {"capture_fps": 0},
            {"calibration_duration_seconds": 0},
            {"calibration_min_samples": 0},
            {"dead_zone": 1.0},
            {"dead_zone": -0.1},
            {"sensitivity": 0},
            {"smoothing_factor": 0},
            {"smoothing_factor": 1.1},
            {"min_detection_confidence": 1.1},
            {"min_tracking_confidence": -0.1},
            {"tracking_loss_timeout": 0},
            {"model_path": ""},
        ],
    )
    def test_invalid_configuration(self, kwargs) -> None:
        with pytest.raises(ValueError):
            CameraConfig(**kwargs)


class TestAggregateConfig:

    def test_default_configuration(self) -> None:
        config = DEFAULT_CONFIG

        assert config.difficulty is Difficulty.NORMAL
        assert isinstance(config.game, GameConfig)
        assert isinstance(config.physics, PhysicsConfig)
        assert isinstance(config.world, WorldConfig)
        assert isinstance(config.rewards, RewardConfig)
        assert isinstance(config.training, TrainingConfig)
        assert isinstance(config.graphics, GraphicsConfig)
        assert isinstance(config.camera, CameraConfig)

    def test_configuration_is_immutable(self) -> None:
        config = Config()

        with pytest.raises(FrozenInstanceError):
            config.physics.runner_base_speed = 999

    def test_replace_does_not_modify_original(self) -> None:
        original = Config()

        modified = replace(
            original,
            physics=replace(
                original.physics,
                runner_base_speed=280.0,
            ),
        )

        assert original.physics.runner_base_speed == 250.0
        assert modified.physics.runner_base_speed == 280.0

    def test_runner_must_fit_inside_passage(self) -> None:
        with pytest.raises(ValueError):
            Config(
                physics=PhysicsConfig(
                    runner_radius=60.0,
                ),
            )

    def test_ghost_cannot_spawn_too_close(self) -> None:
        with pytest.raises(ValueError):
            Config(
                game=GameConfig(
                    initial_ghost_distance=10.0,
                ),
            )

    def test_safe_spawn_area(self) -> None:
        with pytest.raises(ValueError):
            Config(
                world=WorldConfig(
                    safe_spawn_distance=200.0,
                ),
            )

    def test_runners_must_fit_at_spawn(self) -> None:
        with pytest.raises(ValueError):
            Config(
                game=GameConfig(
                    runner_spawn_vertical_separation=800.0,
                ),
            )


class TestDifficulty:

    @pytest.mark.parametrize(
        "difficulty",
        list(Difficulty),
    )
    def test_all_presets_are_valid(self, difficulty) -> None:
        config = create_config(difficulty)

        assert config.difficulty is difficulty

    def test_string_difficulty(self) -> None:
        config = create_config("hard")

        assert config.difficulty is Difficulty.HARD

    def test_invalid_difficulty(self) -> None:
        with pytest.raises(ValueError):
            create_config("invalid")

    def test_difficulty_progression(self) -> None:
        easy = create_config(Difficulty.EASY)
        normal = create_config(Difficulty.NORMAL)
        hard = create_config(Difficulty.HARD)

        assert (
            easy.physics.ghost_base_speed
            < normal.physics.ghost_base_speed
            < hard.physics.ghost_base_speed
        )

        assert (
            easy.game.initial_ghost_distance
            > normal.game.initial_ghost_distance
            > hard.game.initial_ghost_distance
        )

        assert (
            easy.game.match_duration_seconds
            < normal.game.match_duration_seconds
            < hard.game.match_duration_seconds
        )

        assert (
            easy.world.section_spacing_min
            > normal.world.section_spacing_min
            > hard.world.section_spacing_min
        )

    def test_runner_physics_are_identical_across_presets(self) -> None:
        configs = [
            create_config(difficulty)
            for difficulty in Difficulty
        ]

        assert len({
            config.physics.runner_base_speed
            for config in configs
        }) == 1

        assert len({
            config.physics.runner_vertical_speed
            for config in configs
        }) == 1

        assert len({
            config.physics.runner_radius
            for config in configs
        }) == 1
