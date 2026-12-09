"""Episode statistics shared by training, validation and held-out evaluation."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


class EpisodeMetrics:
    def __init__(self):
        self.actions = [0, 0, 0]
        self.components = Counter()
        self.hits = self.apples = self.decisions = self.ticks = 0
        self.sections = self.clean = self.streak = self.longest = 0
        self.dirty = set()
        self.distance_sum = self.displacement = 0.0
        self.minimum_distance = None
        self.boost_ticks = 0

    def record(self, previous, current, events, action, info):
        runner = current.runners[0]
        old = previous.runners[0]
        ticks = info["executed_ticks"]
        self.actions[action] += 1
        self.decisions += 1
        self.ticks += ticks
        self.displacement += runner.x - old.x
        self.hits += info["obstacles_hit"]
        self.apples += info["apples_collected"]
        self.components.update(info["reward_breakdown"])
        # Count movement ticks that began boosted. Pickups take effect next tick.
        expiry = old.boost.expires_at_tick if old.boost else 0
        for event in events:
            self.boost_ticks += event.tick - 1 < expiry
            if any(e.entity_id == runner.entity_id for e in event.collected_apples):
                # A decision spans at most four ticks in the presets. A newly
                # acquired boost covers the rest of this decision.
                expiry = current.tick + 1
            for hit in event.obstacle_collisions:
                if hit.entity_id == runner.entity_id:
                    self.dirty.update(
                        o.right for o in previous.obstacles if o.entity_id == hit.object_id
                    )
        # All walls in a generated section share a trailing edge.
        edges = {o.right for o in previous.obstacles if old.left <= o.right < runner.left}
        for edge in sorted(edges):
            clean = edge not in self.dirty
            self.sections += 1
            self.clean += clean
            self.streak = self.streak + 1 if clean else 0
            self.longest = max(self.streak, self.longest)
            self.dirty.discard(edge)
        if current.ghost:
            distance = runner.position.distance_to(current.ghost.position)
            self.distance_sum += distance * ticks
            self.minimum_distance = (
                distance if self.minimum_distance is None else min(self.minimum_distance, distance)
            )

    def finish(self, hz, reason):
        chase = self.minimum_distance is not None
        return dict(
            decisions=self.decisions,
            ticks=self.ticks,
            seconds=self.ticks / hz,
            reward=self.components["total"],
            reward_components=dict(self.components),
            hits=self.hits,
            apples=self.apples,
            sections=self.sections,
            clean_sections=self.clean,
            longest_clean_streak=self.longest,
            actions=self.actions,
            boost_ticks=self.boost_ticks,
            displacement=self.displacement,
            distance_sum=self.distance_sum,
            distance_min=self.minimum_distance,
            captured=(reason == "capture") if chase and reason in ("timeout", "capture") else None,
            reason=reason,
        )


def summarize(rows):
    if not rows:
        raise ValueError("At least one episode is required.")

    def total(key):
        return sum(row[key] for row in rows)

    seconds, ticks = total("seconds"), total("ticks")
    distances = [r for r in rows if r["distance_min"] is not None]
    chase = [r for r in rows if r["captured"] is not None]
    components = Counter()
    for row in rows:
        components.update(row["reward_components"])
    return dict(
        episodes=len(rows),
        ticks=ticks,
        decisions=total("decisions"),
        seconds=seconds,
        reward=mean(r["reward"] for r in rows),
        reward_components={k: v / len(rows) for k, v in components.items()},
        penalties=total("hits"),
        apples=total("apples"),
        sections=total("sections"),
        clean_sections=total("clean_sections"),
        penalties_min=total("hits") * 60 / seconds,
        apples_min=total("apples") * 60 / seconds,
        collision_free=mean(r["hits"] == 0 for r in rows),
        navigation=total("clean_sections") / max(1, total("sections")),
        mean_longest_streak=mean(r["longest_clean_streak"] for r in rows),
        speed=total("displacement") / seconds,
        boost_utilization=total("boost_ticks") / ticks,
        capture=mean(r["captured"] for r in chase) if chase else None,
        survival=mean(not r["captured"] for r in chase) if chase else None,
        survival_mean=mean(r["seconds"] for r in chase) if chase else None,
        survival_median=median(r["seconds"] for r in chase) if chase else None,
        distance_mean=(
            sum(r["distance_sum"] for r in distances) / sum(r["ticks"] for r in distances)
            if distances
            else None
        ),
        distance_min=min((r["distance_min"] for r in distances), default=None),
        actions=[sum(r["actions"][i] for r in rows) for i in range(3)],
    )


class MetricLog:
    def __init__(self, directory, tensorboard):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.file = (directory / "metrics.jsonl").open("a", buffering=1)
        self.writer = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(directory))

    def write(self, event, step, **data):
        self.file.write(json.dumps(dict(event=event, step=step, **data), allow_nan=False) + "\n")
        if self.writer:

            def log_values(prefix, values):
                for key, value in values.items():
                    tag = f"{prefix}/{key}"
                    if isinstance(value, dict):
                        log_values(tag, value)
                    elif isinstance(value, (int, float)):
                        self.writer.add_scalar(tag, value, step)

            log_values(event, data)

    def close(self):
        self.file.close()
        if self.writer:
            self.writer.close()
