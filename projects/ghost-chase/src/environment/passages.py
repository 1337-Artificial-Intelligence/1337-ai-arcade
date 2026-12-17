"""Observable wall sections and valid runner-center intervals."""
from .environment import EntityObservation
from .entities import Obstacle


def next_section(
    observation: EntityObservation,
    runner=None,
) -> tuple[Obstacle, ...]:
    runner = runner or observation.entity

    upcoming = [
        obstacle
        for obstacle in observation.obstacles
        if obstacle.right >= runner.left
    ]

    if not upcoming:
        return ()

    first_x = min(obstacle.x for obstacle in upcoming)

    return tuple(
        sorted(
            (obstacle for obstacle in upcoming if abs(obstacle.x - first_x) < 1e-6),
            key=lambda obstacle: obstacle.top,
        )
    )

def safe_intervals(
    obstacles: tuple[Obstacle, ...],
    world_height: float,
    radius: float,
    margin: float,
) -> tuple[tuple[float, float], ...]:
    """
    Calculate valid runner-center intervals.

    Clearance includes the runner's physical radius
    and an additional navigation margin.
    """

    clearance = radius + margin

    intervals = []
    cursor = 0.0

    for obstacle in obstacles:
        minimum = cursor + clearance
        maximum = obstacle.top - clearance

        if minimum <= maximum:
            intervals.append((minimum, maximum))

        cursor = max(cursor, obstacle.bottom)

    minimum = cursor + clearance
    maximum = world_height - clearance

    if minimum <= maximum:
        intervals.append((minimum, maximum))

    return tuple(intervals)


def geometry_features(obs, config, plan):
    """Passage boundaries and collectible offsets, in units of one vertical decision."""
    from .entities import Ghost
    from .physics import get_effective_speed

    entity = obs.entity
    is_ghost = isinstance(entity, Ghost)
    if (is_ghost and plan is None) or (not is_ghost and (not entity.alive or entity.escaped)):
        return [0.] * 49
    runner = plan.target if is_ghost else entity
    quantum = runner.vertical_speed / config.game.agent_decision_hz
    def near(value):
        return value / (abs(value) + quantum)

    result = []
    ordered = sorted((o for o in obs.obstacles if o.right >= runner.left), key=lambda o: (o.x, o.top))
    sections = []
    for obstacle in ordered:
        if not sections or sections[-1][0].x != obstacle.x:
            if len(sections) == 2:
                break
            sections.append([])
        sections[-1].append(obstacle)
    speed = get_effective_speed(runner, obs.tick, config.physics)
    for section in sections:
        contact = max(0., section[0].left - runner.right) / speed
        result.append(contact / (1 + contact))
        intervals = safe_intervals(section, obs.world_height, runner.radius, config.world.runner_clearance)
        # Nearest interval first, with a physical tie-break independent of entity identity.
        ordered_gaps = sorted(intervals, key=lambda gap: (max(gap[0]-runner.y, runner.y-gap[1], 0), gap))
        for lo, hi in ordered_gaps[:3]:
            center = (lo+hi)/2
            apples = [a for a in obs.apples if section[0].x <= a.x <= section[0].right
                      and a.x+a.radius >= runner.left and lo <= a.y <= hi]
            apple = min(apples, key=lambda a: abs(a.y-runner.y), default=None)
            miss = max(lo-runner.y, runner.y-hi, 0)
            result.extend((1., near(lo-runner.y), near(hi-runner.y), near(center-runner.y),
                           near(contact*runner.vertical_speed-miss), float(apple is not None),
                           near(apple.y-runner.y) if apple else 0.))
        result.extend([0.] * (7 * max(0, 3 - len(ordered_gaps))))
    result.extend([0.] * (22 * (2-len(sections))))
    door = obs.door
    lo, hi = door.entry_band(entity.radius) if door else (entity.y, entity.y)
    result.extend((near(lo-entity.y), near(hi-entity.y), near(door.y-entity.y) if door else 0.,
                   near(plan.aim_y-entity.y) if is_ghost and plan else 0.,
                   near(runner.y-entity.y) if is_ghost else 0.))
    return result
