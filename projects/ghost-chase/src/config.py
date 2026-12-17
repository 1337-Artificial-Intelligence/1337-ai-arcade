"""Central configuration for Ghost Chase."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

import math


# Validation helpers
def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")

def _non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative.")

def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")

def _probability(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

def _validate_range(
    name: str,
    minimum: float,
    maximum: float,
) -> None:
    _positive(f"{name}.minimum", minimum)
    _positive(f"{name}.maximum", maximum)

    if minimum > maximum:
        raise ValueError(f"{name}: minimum cannot exceed maximum.")


def waypoints_connected(
    sources: tuple[float, ...], targets: tuple[float, ...], budget: float
) -> bool:
    """Each source can continue and every target has a reachable predecessor."""
    return all(any(abs(y - t) <= budget for t in targets) for y in sources) and all(
        any(abs(y - t) <= budget for y in sources) for t in targets
    )


# Difficulty
class Difficulty(str, Enum):
    EASY = "easy"
    NORMAL = "normal"
    HARD = "hard"


CHALLENGE_NAMES = {60: "Quick Escape", 120: "Standard Escape", 180: "Endurance Escape"}


@dataclass(frozen=True, slots=True)
class EscapeConfig:
    enabled: bool = False  # Original curriculum stages retain their survival objective.
    preview_seconds: float = 10.0
    grace_seconds: float = 8.0
    door_width: float = 64.0
    door_height: float = 180.0
    approach_length: float = 240.0
    preview_distance: float = 0.0  # Optional minimum distance ahead of the leader.
    window_policy: str = "reachable"
    early_arrival: str = "wait_at_gate"
    unlock_at: str = "survival_deadline"
    stop_generation_at_exit: bool = True
    require_door_entry: bool = True


@dataclass(frozen=True, slots=True)
class EffectsConfig:
    particles: bool = True
    speed_trails: bool = True
    proximity_warning: bool = True
    warning_distance: float = 260.0
    screen_shake: bool = True
    final_countdown: bool = True
    sound: bool = True


# Game configuration
@dataclass(frozen=True, slots=True)
class GameConfig:
    """Match lifecycle and simulation timing."""

    simulation_hz: int = 60
    agent_decision_hz: int = 15

    match_duration_seconds: int = 60
    available_durations: tuple = tuple(CHALLENGE_NAMES)
    countdown_seconds: int = 3

    initial_ghost_distance: float = 250.0

    ghost_spawn_x: float = 100.0
    runner_spawn_vertical_separation: float = 100.0

    def __post_init__(self) -> None:
        if (not self.available_durations or any(type(d) is not int or d <= 0 for d in self.available_durations)
                or len(set(self.available_durations)) != len(self.available_durations)):
            raise ValueError("available_durations requires distinct positive whole seconds.")
        _positive_int("simulation_hz", self.simulation_hz)
        _positive_int(
            "agent_decision_hz",
            self.agent_decision_hz,
        )
        _positive_int(
            "match_duration_seconds",
            self.match_duration_seconds,
        )

        _non_negative(
            "countdown_seconds",
            self.countdown_seconds,
        )
        _positive(
            "initial_ghost_distance",
            self.initial_ghost_distance,
        )
        _non_negative("ghost_spawn_x", self.ghost_spawn_x)
        _non_negative(
            "runner_spawn_vertical_separation",
            self.runner_spawn_vertical_separation,
        )

        if self.simulation_hz % self.agent_decision_hz != 0:
            raise ValueError(
                "simulation_hz must be divisible by "
                "agent_decision_hz."
            )

    @property
    def delta_time(self) -> float:
        """Duration of one simulation tick in seconds."""

        return 1.0 / self.simulation_hz

    @property
    def ticks_per_decision(self) -> int:
        """Simulation ticks executed per agent action."""

        return self.simulation_hz // self.agent_decision_hz

    @property
    def match_duration_ticks(self) -> int:
        return self.match_duration_seconds * self.simulation_hz

    @property
    def countdown_ticks(self) -> int:
        return self.seconds_to_ticks(self.countdown_seconds)

    @property
    def runner_spawn_x(self) -> float:
        return self.ghost_spawn_x + self.initial_ghost_distance

    def seconds_to_ticks(self, seconds: float) -> int:
        """Convert a duration to whole simulation ticks."""

        _non_negative("seconds", seconds)

        return math.ceil(seconds * self.simulation_hz)


# Physics configuration
@dataclass(frozen=True, slots=True)
class PhysicsConfig:
    """Movement, collision and speed modifier parameters."""

    runner_base_speed: float = 250.0
    ghost_base_speed: float = 259.0

    ghost_reverse_speed: float = 120.0
    ghost_acceleration: float = 400.0
    ghost_braking: float = 600.0
    pursuit_response_seconds: float = 0.24
    pursuit_switch_margin_seconds: float = 0.30

    runner_vertical_speed: float = 300.0
    ghost_vertical_speed: float = 300.0

    runner_radius: float = 16.0
    ghost_radius: float = 18.0
    apple_radius: float = 10.0

    # Capture uses this radius around the ghost, plus
    # the radius of the runner.
    ghost_capture_radius: float = 18.0

    apple_speed_multiplier: float = 1.35
    apple_boost_duration: float = 2.5

    obstacle_speed_multiplier: float = 0.60
    obstacle_penalty_duration: float = 1.5

    obstacle_collision_cooldown: float = 0.25

    min_speed_multiplier: float = 0.35
    max_speed_multiplier: float = 1.50

    def __post_init__(self) -> None:
        for name in (
            "runner_base_speed",
            "ghost_base_speed",
            "runner_vertical_speed",
            "ghost_vertical_speed",
            "ghost_reverse_speed",
            "ghost_acceleration",
            "ghost_braking",
            "pursuit_response_seconds",
            "runner_radius",
            "ghost_radius",
            "apple_radius",
            "ghost_capture_radius",
            "apple_boost_duration",
            "obstacle_penalty_duration",
        ):
            _positive(name, getattr(self, name))

        _non_negative("pursuit_switch_margin_seconds", self.pursuit_switch_margin_seconds)

        _non_negative(
            "obstacle_collision_cooldown",
            self.obstacle_collision_cooldown,
        )

        _positive(
            "apple_speed_multiplier",
            self.apple_speed_multiplier,
        )
        _positive(
            "obstacle_speed_multiplier",
            self.obstacle_speed_multiplier,
        )

        if self.apple_speed_multiplier <= 1.0:
            raise ValueError(
                "Apple speed multiplier must exceed 1."
            )

        if not 0.0 < self.obstacle_speed_multiplier < 1.0:
            raise ValueError(
                "Obstacle speed multiplier must be between 0 and 1."
            )

        _validate_range(
            "speed_multiplier",
            self.min_speed_multiplier,
            self.max_speed_multiplier,
        )

        if not (
            self.min_speed_multiplier
            <= 1.0
            <= self.max_speed_multiplier
        ):
            raise ValueError(
                "Speed limits must include the normal multiplier 1.0."
            )

        if self.apple_speed_multiplier > self.max_speed_multiplier:
            raise ValueError(
                "Apple multiplier exceeds the maximum speed multiplier."
            )

        if self.obstacle_speed_multiplier < self.min_speed_multiplier:
            raise ValueError(
                "Obstacle multiplier is below the minimum speed multiplier."
            )


# World configuration
@dataclass(frozen=True, slots=True)
class WorldConfig:
    """Procedural obstacle and apple generation parameters."""

    height: float = 720.0

    # Horizontal distance between obstacle sections.
    section_spacing_min: float = 260.0
    section_spacing_max: float = 380.0

    obstacle_width_min: float = 24.0
    obstacle_width_max: float = 44.0

    min_obstacle_height: float = 24.0

    min_passages: int = 2
    max_passages: int = 3

    min_passage_height: float = 100.0

    # No obstacles may appear before this world coordinate.
    safe_spawn_distance: float = 800.0

    # Generate objects ahead of the leading entity.
    generation_lookahead: float = 1600.0

    # Remove objects behind all active entities.
    cleanup_distance: float = 300.0

    apple_probability: float = 0.65
    max_apples_per_section: int = 2

    stationary_window: int = 6
    generation_attempts: int = 24
    boundary_probability: float = 0.65
    apple_detour_probability: float = 0.25
    runner_clearance: float = 3.0

    apple_obstacle_clearance: float = 12.0

    def __post_init__(self) -> None:
        _positive("height", self.height)
        _positive_int("stationary_window", self.stationary_window)
        if self.stationary_window < 3:
            raise ValueError("stationary_window must be at least three.")
        if type(self.generation_attempts) is not int or self.generation_attempts < 0:
            raise ValueError("generation_attempts must be a non-negative integer.")
        _probability("boundary_probability", self.boundary_probability)
        _probability("apple_detour_probability", self.apple_detour_probability)
        _positive("runner_clearance", self.runner_clearance)

        _validate_range(
            "section_spacing",
            self.section_spacing_min,
            self.section_spacing_max,
        )
        _validate_range(
            "obstacle_width",
            self.obstacle_width_min,
            self.obstacle_width_max,
        )

        _positive(
            "min_obstacle_height",
            self.min_obstacle_height,
        )
        _positive(
            "min_passage_height",
            self.min_passage_height,
        )
        _positive(
            "generation_lookahead",
            self.generation_lookahead,
        )

        _non_negative(
            "safe_spawn_distance",
            self.safe_spawn_distance,
        )
        _non_negative(
            "cleanup_distance",
            self.cleanup_distance,
        )
        _non_negative(
            "apple_obstacle_clearance",
            self.apple_obstacle_clearance,
        )

        _positive_int("min_passages", self.min_passages)
        _positive_int("max_passages", self.max_passages)

        if self.min_passages < 2:
            raise ValueError(
                "Every obstacle section must provide at least two passages."
            )

        if self.min_passages > self.max_passages:
            raise ValueError(
                "min_passages cannot exceed max_passages."
            )

        required_height = (
            self.max_passages * self.min_passage_height
            + (self.max_passages - 1) * self.min_obstacle_height
        )

        if required_height > self.height:
            raise ValueError(
                "World height cannot accommodate the configured passages."
            )

        if self.obstacle_width_max >= self.section_spacing_min:
            raise ValueError(
                "Obstacle sections must have horizontal separation."
            )

        _probability(
            "apple_probability",
            self.apple_probability,
        )
        _positive_int(
            "max_apples_per_section",
            self.max_apples_per_section,
        )


# Reward configuration
@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Initial reward values for both learning objectives."""

    # Runner rewards
    runner_survival_reward: float = 0.01
    runner_apple_reward: float = 1.0
    runner_obstacle_penalty: float = -1.0
    runner_capture_penalty: float = -20.0
    runner_escape_reward: float = 20.0
    runner_escape_failure_penalty: float = -20.0
    ghost_escape_failure_penalty: float = -20.0
    exit_progress_weight: float = 0.0
    runner_timeout_reward: float = 20.0
    runner_opponent_captured_reward: float = 20.0

    # Ghost rewards
    ghost_time_penalty: float = -0.01
    ghost_apple_reward: float = 0.03
    ghost_capture_reward: float = 20.0
    ghost_timeout_penalty: float = -20.0

    # Simultaneous capture
    runner_draw_reward: float = 0.0

    # Distance-based reward shaping
    runner_distance_weight: float = 0.10
    ghost_distance_weight: float = 0.10

    distance_normalization: float = 100.0
    distance_reward_clip: float = 0.25

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if not math.isfinite(getattr(self, name)):
                raise ValueError(
                    f"{name} must be finite."
                )

        for name in (
            "runner_survival_reward",
            "runner_apple_reward",
            "runner_timeout_reward", "runner_escape_reward", "exit_progress_weight",
            "runner_opponent_captured_reward",
            "ghost_apple_reward",
            "ghost_capture_reward",
            "runner_distance_weight",
            "ghost_distance_weight",
            "distance_reward_clip",
        ):
            _non_negative(name, getattr(self, name))

        for name in (
            "runner_obstacle_penalty",
            "runner_capture_penalty",
            "ghost_time_penalty",
            "ghost_timeout_penalty", "runner_escape_failure_penalty", "ghost_escape_failure_penalty",
        ):
            if getattr(self, name) > 0:
                raise ValueError(
                    f"{name} cannot be positive."
                )

        _positive(
            "distance_normalization",
            self.distance_normalization,
        )


# Training configuration
@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Shared DQN and training hyperparameters."""

    hidden_layers: tuple[int, ...] = (128, 128)

    learning_rate: float = 0.0003
    gamma: float = 0.99

    batch_size: int = 128
    replay_capacity: int = 100_000
    warmup_steps: int = 5_000

    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay_steps: int = 100_000

    target_update_interval: int = 1_000
    optimization_interval: int = 4

    gradient_clip: float = 10.0

    double_dqn: bool = True

    total_episodes: int = 10_000

    evaluation_interval: int = 100
    evaluation_episodes: int = 50

    checkpoint_interval: int = 100

    def __post_init__(self) -> None:
        if not self.hidden_layers:
            raise ValueError(
                "At least one hidden layer is required."
            )

        for size in self.hidden_layers:
            _positive_int("hidden_layer_size", size)

        _positive("learning_rate", self.learning_rate)
        _positive("gradient_clip", self.gradient_clip)

        _probability("gamma", self.gamma)
        _probability("epsilon_start", self.epsilon_start)
        _probability("epsilon_min", self.epsilon_min)

        if self.epsilon_min > self.epsilon_start:
            raise ValueError(
                "epsilon_min cannot exceed epsilon_start."
            )

        for name in (
            "batch_size",
            "replay_capacity",
            "epsilon_decay_steps",
            "target_update_interval",
            "optimization_interval",
            "total_episodes",
            "evaluation_interval",
            "evaluation_episodes",
            "checkpoint_interval",
        ):
            _positive_int(name, getattr(self, name))

        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError(
                "warmup_steps must be a non-negative integer."
            )

        if self.batch_size > self.replay_capacity:
            raise ValueError(
                "Batch size cannot exceed replay capacity."
            )

        if self.warmup_steps > self.replay_capacity:
            raise ValueError(
                "Warm-up steps cannot exceed replay capacity."
            )


# Graphics configuration
Color = tuple[int, int, int]

@dataclass(frozen=True, slots=True)
class GraphicsConfig:
    """Window dimensions, rendering settings and visual identity."""

    logical_width: int = 1280
    logical_height: int = 720

    fps: int = 60

    window_screen_ratio: float = 0.85

    fullscreen: bool = False
    resizable: bool = True
    vsync: bool = True

    camera_smoothing: float = 0.12
    camera_lookahead: float = 0.25

    show_fps: bool = False
    show_debug_overlay: bool = False

    background_color: Color = (17, 17, 27)
    surface_color: Color = (30, 30, 46)

    grid_color: Color = (49, 50, 68)

    human_color: Color = (137, 180, 250)
    runner_color: Color = (166, 227, 161)
    ghost_color: Color = (203, 166, 247)

    obstacle_color: Color = (88, 91, 112)
    apple_color: Color = (249, 226, 175)

    text_color: Color = (205, 214, 244)
    secondary_text_color: Color = (166, 173, 200)

    success_color: Color = (166, 227, 161)
    danger_color: Color = (243, 139, 168)

    def __post_init__(self) -> None:
        _positive_int("logical_width", self.logical_width)
        _positive_int("logical_height", self.logical_height)
        _positive_int("fps", self.fps)

        _probability(
            "window_screen_ratio",
            self.window_screen_ratio,
        )
        _probability(
            "camera_smoothing",
            self.camera_smoothing,
        )
        _probability(
            "camera_lookahead",
            self.camera_lookahead,
        )

        if self.window_screen_ratio == 0:
            raise ValueError(
                "window_screen_ratio must be positive."
            )

        for name in self.__dataclass_fields__:
            if not name.endswith("_color"):
                continue

            color = getattr(self, name)

            if (
                not isinstance(color, tuple)
                or len(color) != 3
                or any(
                    type(channel) is not int
                    or not 0 <= channel <= 255
                    for channel in color
                )
            ):
                raise ValueError(
                    f"{name} must be a valid RGB tuple."
                )


# Computer vision configuration
@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Webcam capture and head movement calibration settings."""

    device_index: int = 0

    capture_width: int = 640
    capture_height: int = 480
    capture_fps: int = 30

    calibration_duration_seconds: float = 2.0
    calibration_min_samples: int = 30

    # Normalized vertical head displacement.
    dead_zone: float = 0.08

    sensitivity: float = 1.0
    smoothing_factor: float = 0.25

    min_detection_confidence: float = 0.60
    min_tracking_confidence: float = 0.60

    tracking_loss_timeout: float = 0.75

    mirror_image: bool = True
    show_camera_preview: bool = False

    model_path: str = "assets/face_landmarker.task"

    def __post_init__(self) -> None:
        if type(self.device_index) is not int or self.device_index < 0:
            raise ValueError(
                "device_index must be a non-negative integer."
            )

        for name in (
            "capture_width",
            "capture_height",
            "capture_fps",
            "calibration_min_samples",
        ):
            _positive_int(name, getattr(self, name))

        for name in (
            "calibration_duration_seconds",
            "sensitivity",
            "tracking_loss_timeout",
        ):
            _positive(name, getattr(self, name))

        for name in (
            "dead_zone",
            "smoothing_factor",
            "min_detection_confidence",
            "min_tracking_confidence",
        ):
            _probability(name, getattr(self, name))

        if self.dead_zone >= 1.0:
            raise ValueError(
                "dead_zone must be smaller than 1."
            )

        if self.smoothing_factor == 0:
            raise ValueError(
                "smoothing_factor must be positive."
            )

        if not self.model_path.strip():
            raise ValueError(
                "Computer vision model path cannot be empty."
            )


# Aggregate configuration
@dataclass(frozen=True, slots=True)
class Config:
    """Complete application configuration."""

    difficulty: Difficulty = Difficulty.NORMAL

    game: GameConfig = field(default_factory=GameConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    escape: EscapeConfig = field(default_factory=EscapeConfig)
    effects: EffectsConfig = field(default_factory=EffectsConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    graphics: GraphicsConfig = field(default_factory=GraphicsConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)

    def __post_init__(self) -> None:
        runner_diameter = self.physics.runner_radius * 2.0

        e = self.escape
        for name in ("preview_seconds", "grace_seconds", "door_width", "door_height", "approach_length"):
            _positive(name, getattr(e, name))
        _positive("warning_distance", self.effects.warning_distance)
        _non_negative("preview_distance", e.preview_distance)
        if e.window_policy not in ("reachable", "fixed"):
            raise ValueError("Unknown escape window policy.")
        if e.early_arrival != "wait_at_gate" or e.unlock_at != "survival_deadline":
            raise ValueError("Unsupported gate movement or unlock rule.")
        if e.enabled:
            if not e.stop_generation_at_exit or not e.require_door_entry:
                raise ValueError("An escape match requires finite generation and physical entry.")
            if e.window_policy == "fixed":
                p, g, w = self.physics, self.game, self.world
                # Conservative upper bound independent of procedural seed or controller.
                fastest = max(p.runner_base_speed, p.ghost_base_speed) * p.max_speed_multiplier
                slowest = p.runner_base_speed * min(p.max_speed_multiplier, max(p.min_speed_multiplier, p.obstacle_speed_multiplier))
                span = (fastest-slowest)*g.match_duration_seconds + max(p.runner_radius, p.ghost_radius)
                span += max(e.preview_distance, w.generation_lookahead + w.obstacle_width_max + p.apple_radius + e.approach_length)
                if e.grace_seconds < span/slowest + w.height/p.runner_vertical_speed + 1/g.agent_decision_hz:
                    raise ValueError("Fixed escape window is below the certified reachability bound.")
            if e.preview_seconds > self.game.match_duration_seconds:
                raise ValueError("Escape preview exceeds match duration.")
            if not runner_diameter + self.physics.runner_vertical_speed/self.game.agent_decision_hz <= e.door_height <= self.world.height:
                raise ValueError("Door must admit a runner and a vertical decision step inside the world.")
            if e.approach_length <= runner_diameter:
                raise ValueError("Final approach must clear the last obstacle.")
        if self.world.min_passage_height <= runner_diameter:
            raise ValueError(
                "Passages must be wider than the runner diameter."
            )

        required_spawn_height = (
            self.game.runner_spawn_vertical_separation
            + runner_diameter
        )

        if required_spawn_height > self.world.height:
            raise ValueError(
                "World cannot accommodate both starting runners."
            )

        if self.physics.ghost_radius * 2.0 > self.world.height:
            raise ValueError(
                "Ghost does not fit inside the world."
            )

        if self.game.initial_ghost_distance <= (
            self.physics.ghost_capture_radius + self.physics.runner_radius
        ):
            raise ValueError("Ghost starts too close to the runners.")

        if self.world.safe_spawn_distance <= (
            self.game.runner_spawn_x + self.physics.runner_radius
        ):
            raise ValueError("The safe spawn area must extend beyond the runners.")

        world, physics = self.world, self.physics
        quantum = physics.runner_vertical_speed / self.game.agent_decision_hz
        if quantum / 2 > physics.runner_radius + physics.apple_radius:
            raise ValueError(
                "Decision steps are too large to guarantee collection at a waypoint."
            )
        if (
            world.min_passage_height
            < 2 * (physics.runner_radius + world.runner_clearance) + quantum
        ):
            raise ValueError(
                "Passages need radius, clearance and a decision step of tolerance."
            )
        if world.min_passage_height < 2 * (
            physics.apple_radius + world.apple_obstacle_clearance
        ):
            raise ValueError("An apple with clearance must fit in a passage.")
        if (
            world.section_spacing_min - world.obstacle_width_max
            < 2 * physics.apple_radius
        ):
            raise ValueError("Adjacent sections need apple separation.")
        cell = world.height / world.min_passages
        if (
            cell
            < world.min_passage_height
            + self.layout_shift
            + 2 * world.min_obstacle_height
        ):
            raise ValueError(
                "World height cannot accommodate alternating fallback passages."
            )
        if (
            self.travel_budget(
                world.section_spacing_min
                - world.obstacle_width_max
                - 2 * physics.runner_radius
            )
            < self.layout_shift
        ):
            raise ValueError(
                "Section spacing provides insufficient decision time for fallback transitions."
            )
        budget = self.travel_budget(
            world.safe_spawn_distance - self.game.runner_spawn_x - physics.runner_radius
        )
        for direction in (-1, 1):
            targets = self.fallback_centers(direction)
            if not all(
                waypoints_connected(group, targets, budget)
                for group in self.spawn_groups
            ):
                raise ValueError("First section is unreachable from runner spawns.")

    @property
    def spawn_groups(self) -> tuple[tuple[float, ...], ...]:
        center = self.world.height / 2
        half = self.game.runner_spawn_vertical_separation / 2
        return ((center,), (center - half, center + half))

    def fallback_centers(self, direction: int) -> tuple[float, ...]:
        cell = self.world.height / self.world.min_passages
        return tuple(
            (i + 0.5) * cell + direction * self.layout_shift / 2
            for i in range(self.world.min_passages)
        )

    @property
    def layout_shift(self) -> float:
        # Two fallback layouts have disjoint collision-free center intervals.
        return self.world.min_passage_height - 2 * self.physics.runner_radius + 4

    def travel_budget(self, clear_distance: float) -> float:
        """Certified waypoint displacement after reserving a decision for alignment."""
        hz = self.game.agent_decision_hz
        fastest = self.physics.runner_base_speed * self.physics.max_speed_multiplier
        # The policy can start steering once both the old section is clear
        # and the approaching face is within its observation horizon.
        visible_distance = self.world.generation_lookahead - self.physics.runner_radius
        steps = math.floor(min(clear_distance, visible_distance) * hz / fastest) - 1
        return max(0, steps) * self.physics.runner_vertical_speed / hz


# Difficulty presets
def create_config(
    difficulty: Difficulty | str = Difficulty.NORMAL,
) -> Config:
    """Create an independent configuration for a difficulty level."""

    difficulty = Difficulty(difficulty)

    config = Config(difficulty=difficulty)

    if difficulty is Difficulty.EASY:
        return replace(
            config,
            game=replace(
                config.game,
                match_duration_seconds=30,
                initial_ghost_distance=350.0,
            ),
            physics=replace(
                config.physics,
                ghost_base_speed=235.0,
                apple_boost_duration=1.25,
            ),
            world=replace(
                config.world,
                section_spacing_min=340.0,
                section_spacing_max=500.0,
                min_passage_height=140,
                stationary_window=8,
                boundary_probability=0.45,
                apple_probability=0.80,
                apple_detour_probability=0.15,
            ),
        )

    if difficulty is Difficulty.HARD:
        return replace(
            config,
            game=replace(
                config.game,
                match_duration_seconds=90,
                initial_ghost_distance=200.0,
            ),
            physics=replace(
                config.physics,
                ghost_base_speed=273.0,
                apple_boost_duration=1.15,
            ),
            world=replace(
                config.world,
                section_spacing_min=220.0,
                section_spacing_max=300.0,
                min_passage_height=80,
                stationary_window=4,
                boundary_probability=0.85,
                apple_probability=0.60,
                apple_detour_probability=0.40,
            ),
        )

    return config


DEFAULT_CONFIG = create_config()
