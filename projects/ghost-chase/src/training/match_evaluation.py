"""Paired evaluation on the game simulation. One row per map and slot assignment."""

from collections import Counter
from math import hypot
from statistics import mean, median
from time import perf_counter, process_time

from src.environment import GhostChaseEnvironment
from .policies import controller, digest


def match(config, runners, ghost, seed, slot, device="cpu"):
    env = GhostChaseEnvironment(config, runner_count=len(runners), include_ghost=True)
    state = env.reset(seed=seed)
    # Index zero in the caller's runner list is the policy under assessment.
    specs = list(runners)
    if slot:
        specs.reverse()
    agents = {
        f"runner_{i}": controller(
            spec, "runner", config, seed + (i ^ slot), device=device
        )
        for i, spec in enumerate(specs)
    }
    agents["ghost_0"] = controller(ghost, "ghost", config, seed + 2, device=device)
    actions = {key: [0, 0, 0] for key in agents}
    inference_ns = Counter()
    apples, hits = Counter(), Counter()
    over = passes = switches = decisions = 0
    previous_target = None
    missed_at, recovered_seconds = {}, []
    reverse_ticks = 0
    distances = [0.0] * len(specs)
    minima = [float("inf")] * len(specs)
    while not state.is_finished:
        chosen = {}
        for key, policy in agents.items():
            obs = env.get_observation(key)
            start = perf_counter()
            chosen[key] = policy.select_action(obs)
            inference_ns[key] += (perf_counter() - start) * 1e9
            actions[key][chosen[key]] += 1
        decisions += 1
        for _ in range(config.game.ticks_per_decision):
            target = env.pursuit.target_id
            switches += (
                target is not None
                and previous_target is not None
                and target != previous_target
            )
            previous_target = target or previous_target
            state, events = env.step(chosen)
            apples.update(e.entity_id for e in events.collected_apples)
            hits.update(e.entity_id for e in events.obstacle_collisions)
            over += len(events.overtakes)
            passes += len(events.runners_passing_ghost)
            reverse_ticks += state.ghost.velocity.x < 0
            for e in events.overtakes:
                missed_at[e.object_id] = state.tick
            for e in (*events.runners_passing_ghost, *events.captures):
                if e.object_id in missed_at:
                    recovered_seconds.append(
                        (state.tick - missed_at.pop(e.object_id))
                        / config.game.simulation_hz
                    )
            if state.is_finished:
                break
        for i, runner in enumerate(state.runners):
            d = hypot(state.ghost.x - runner.x, state.ghost.y - runner.y)
            distances[i] += d
            minima[i] = min(minima[i], d)
    result = state.result
    return dict(
        seed=seed,
        slot=slot,
        reason=result.reason.value,
        seconds=state.elapsed_seconds,
        captured=list(result.captured_runner_ids),
        outcome=result.outcome_for_runner(f"runner_{slot}").value,
        decisions=decisions,
        ticks=state.tick,
        distance_mean=distances[slot] / decisions,
        distance_min=minima[slot],
        apples=dict(apples),
        hits=dict(hits),
        actions=actions,
        target_switches=switches,
        overtakes=over,
        runners_passing_ghost=passes,
        reverse_ticks=reverse_ticks,
        recovered_seconds=recovered_seconds,
        unrecovered_overtakes=len(missed_at),
        inference_us={k: v / decisions / 1000 for k, v in inference_ns.items()},
    )


def panel(config, runners, ghost, seeds, *, device="cpu"):
    start, cpu = perf_counter(), process_time()
    rows = [
        match(config, runners, ghost, seed, slot, device)
        for seed in seeds
        for slot in range(len(runners))
    ]
    wall = perf_counter() - start
    seconds = [r["seconds"] for r in rows]
    captured = [r["seconds"] for r in rows if r["captured"]]

    def rate(predicate):
        return mean(bool(predicate(r)) for r in rows)

    def runner(r):
        return f"runner_{r['slot']}"

    count = sum(r["decisions"] for r in rows)
    result = dict(
        episodes=len(rows),
        win_rate=rate(lambda r: r["outcome"] == "win"),
        loss_rate=rate(lambda r: r["outcome"] == "loss"),
        draw_rate=rate(lambda r: r["outcome"] == "draw"),
        first_capture_rate=rate(lambda r: runner(r) in r["captured"]),
        capture_rate=len(captured) / len(rows),
        timeout_rate=rate(lambda r: r["reason"] == "timeout"),
        seconds_mean=mean(seconds),
        seconds_median=median(seconds),
        seconds_min=min(seconds),
        seconds_max=max(seconds),
        capture_mean=mean(captured) if captured else None,
        capture_median=median(captured) if captured else None,
        apples_min=60 * sum(r["apples"].get(runner(r), 0) for r in rows) / sum(seconds),
        penalties_min=60
        * sum(r["hits"].get(runner(r), 0) for r in rows)
        / sum(seconds),
        ghost_apples=sum(r["apples"].get("ghost_0", 0) for r in rows),
        distance_mean=sum(r["distance_mean"] * r["decisions"] for r in rows) / count,
        distance_min=min(r["distance_min"] for r in rows),
        decisions_s=count / wall,
        ticks_s=sum(r["ticks"] for r in rows) / wall,
        cpu_process_seconds=process_time() - cpu,
        wall_seconds=wall,
        target_switches=sum(r["target_switches"] for r in rows),
        overtakes=sum(r["overtakes"] for r in rows),
        runners_passing_ghost=sum(r["runners_passing_ghost"] for r in rows),
        slot_capture_rates=[
            rate(lambda r: f"runner_{i}" in r["captured"]) for i in range(len(runners))
        ],
        rows=rows,
    )
    for name in ("runner", "ghost"):
        result[name + "_actions"] = [
            sum(
                r["actions"][runner(r) if name == "runner" else "ghost_0"][i]
                for r in rows
            )
            for i in range(3)
        ]
    return result


def rank(role, metrics):
    if role == "runner":
        return (
            metrics["win_rate"],
            metrics["seconds_mean"],
            -metrics["penalties_min"],
            metrics["apples_min"],
        )
    return (
        metrics["capture_rate"],
        -(metrics["capture_mean"] or metrics["seconds_mean"]),
        -metrics["distance_mean"],
    )


def select_initial(exp, sources, seeds):
    by_id, records = {}, {}
    for name, policy in sources:
        if tuple(policy["settings"]["hidden_layers"]) != exp.runner.hidden_layers:
            records[name] = {"status": "incompatible architecture"}
            continue
        identity = digest(policy)
        if identity not in by_id:
            metrics = panel(exp.config, [policy], "scripted", seeds)
            by_id[identity] = (rank("runner", metrics), policy, metrics)
        records[name] = {"identity": identity, "validation": by_id[identity][2]}
    if not by_id:
        raise ValueError(
            "Hard fine-tuning needs a compatible pretrained runner. Supply --runner-weights."
        )
    chosen = max(by_id.values(), key=lambda item: item[0])[1]
    return chosen, {"selected": chosen["source"], "checkpoints": records}
