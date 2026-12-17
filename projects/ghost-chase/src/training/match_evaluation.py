"""Paired evaluation on the game simulation. One row per map and slot assignment."""

from dataclasses import replace
from collections import Counter
from math import hypot
from statistics import mean, median
from time import perf_counter, process_time

from src.environment import GhostChaseEnvironment
from .policies import controller, digest


def match(config, runners, ghost, seed, slot, device="cpu", *, practice=False, varied_gate=False, strength=1.0):
    env = GhostChaseEnvironment(config, runner_count=len(runners), include_ghost=ghost is not None)
    state = env.reset(seed=seed, gate_practice=practice, varied_gate=varied_gate)
    start_tick = state.tick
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
    if ghost is not None:
        agents["ghost_0"] = controller(ghost, "ghost", config, seed + 2, device=device, strength=strength)
    actions = {key: [0, 0, 0] for key in agents}
    inference_ns = Counter()
    apples, hits = Counter(), Counter()
    over = passes = switches = decisions = 0
    at_gate = {r.entity_id for r in state.runners if state.door and r.x >= state.door.x}
    early = set(at_gate) if state.door and state.tick < state.door.unlock_tick else set()
    samples = Counter()
    previous_target = None
    missed_at, recovered_seconds = {}, []
    reverse_ticks = 0
    distances = [0.0] * len(specs)
    minima = [float("inf")] * len(specs)
    while not state.is_finished:
        chosen = {}
        for key in env.active_entity_ids:
            policy = agents[key]
            obs = env.get_observation(key)
            start = perf_counter()
            chosen[key] = policy.select_action(obs)
            inference_ns[key] += (perf_counter() - start) * 1e9
            actions[key][chosen[key]] += 1
        decisions += 1
        acting = tuple(chosen)
        for _ in range(config.game.ticks_per_decision - state.tick % config.game.ticks_per_decision):
            target = env.pursuit.target_id if env.pursuit else None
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
            reverse_ticks += bool(state.ghost and state.ghost.velocity.x < 0)
            for e in events.overtakes:
                missed_at[e.object_id] = state.tick
            for e in (*events.runners_passing_ghost, *events.captures):
                if e.object_id in missed_at:
                    recovered_seconds.append(
                        (state.tick - missed_at.pop(e.object_id))
                        / config.game.simulation_hz
                    )
            if state.door:
                for event in events.gate_arrivals:
                    at_gate.add(event.entity_id)
                    if state.tick - 1 + event.fraction < state.door.unlock_tick:
                        early.add(event.entity_id)
            if state.is_finished:
                break
            for entry in events.escapes:
                chosen.pop(entry.entity_id)
        for i, runner in enumerate(state.runners):
            if runner.entity_id not in acting:
                continue
            samples[i] += 1
            if not state.ghost:
                continue
            d = hypot(state.ghost.x - runner.x, state.ghost.y - runner.y)
            distances[i] += d
            minima[i] = min(minima[i], d)
    result = state.result
    return dict(
        seed=seed,
        slot=slot,
        reason=result.reason.value,
        seconds=result.elapsed_seconds - start_tick / state.simulation_hz,
        challenge_seconds=config.game.match_duration_seconds,
        door_visible=state.door is not None,
        unlock_reached=bool(state.door and result.elapsed_seconds >= state.door.unlock_tick/state.simulation_hz),
        escaped={r.entity_id: r.escaped_at / state.simulation_hz for r in state.runners if r.escaped},
        early_arrivals=sorted(early), gate_arrivals=sorted(at_gate),
        escape_window_seconds=(state.door.deadline_tick-state.door.unlock_tick)/state.simulation_hz if state.door else None,
        survival_seconds=(state.runners[slot].escaped_at / state.simulation_hz
                          if state.runners[slot].escaped else result.elapsed_seconds) - start_tick / state.simulation_hz,
        captured=list(result.captured_runner_ids),
        outcome=result.outcome_for_runner(f"runner_{slot}").value,
        decisions=decisions,
        ticks=state.tick - start_tick,
        active_decisions=samples[slot],
        distance_mean=distances[slot] / samples[slot],
        distance_min=minima[slot] if state.ghost else None,
        apples=dict(apples),
        hits=dict(hits),
        actions=actions,
        target_switches=switches,
        overtakes=over,
        runners_passing_ghost=passes,
        reverse_ticks=reverse_ticks,
        recovered_seconds=recovered_seconds,
        unrecovered_overtakes=len(missed_at),
        inference_us={k: v / sum(actions[k]) / 1000 for k, v in inference_ns.items()},
    )


def duration_panel(exp, runners, ghost, seeds, *, device="cpu"):
    durations = exp.training.durations if exp.training.sample_durations else (exp.config.game.match_duration_seconds,)
    by_duration = {}
    for d in durations:
        cfg = replace(exp.config, game=replace(exp.config.game, match_duration_seconds=d))
        by_duration[str(d)] = panel(cfg, runners, ghost, seeds, device=device)
    rows = [row for metrics in by_duration.values() for row in metrics["rows"]]
    pooled = summarize(rows, len(runners), sum(m["wall_seconds"] for m in by_duration.values()),
                       sum(m["cpu_process_seconds"] for m in by_duration.values()))
    pooled["by_duration"] = {k: {m:v for m,v in metrics.items() if m != "rows"}
                             for k,metrics in by_duration.items()}
    return pooled


def panel(config, runners, ghost, seeds, *, device="cpu", **scenario):
    start, cpu = perf_counter(), process_time()
    rows = [
        match(config, runners, ghost, seed, slot, device, **scenario)
        for seed in seeds
        for slot in range(len(runners))
    ]
    wall = perf_counter() - start
    return summarize(rows, len(runners), wall, process_time() - cpu)


def summarize(rows, runner_count, wall, cpu_seconds):
    seconds = [r["seconds"] for r in rows]
    captured = [r["seconds"] for r in rows if r["captured"]]

    def rate(predicate):
        return mean(bool(predicate(r)) for r in rows)

    def runner(r):
        return f"runner_{r['slot']}"

    unlock_to_entry = [r["escaped"][runner(r)] - r["challenge_seconds"] for r in rows if runner(r) in r["escaped"]]
    count = sum(r["decisions"] for r in rows)
    active_seconds = sum(r["survival_seconds"] for r in rows)
    active_count = sum(r["active_decisions"] for r in rows)
    result = dict(
        episodes=len(rows),
        win_rate=rate(lambda r: r["outcome"] == "win"),
        loss_rate=rate(lambda r: r["outcome"] == "loss"),
        draw_rate=rate(lambda r: r["outcome"] == "draw"),
        first_capture_rate=rate(lambda r: runner(r) in r["captured"]),
        capture_rate=len(captured) / len(rows),
        field_capture_rate=rate(lambda r: bool(r["captured"]) and not r["door_visible"]),
        unlock_reached_rate=rate(lambda r: r["unlock_reached"]),
        no_capture_rate=rate(lambda r: not r["captured"]),
        escape_rate=rate(lambda r: runner(r) in r["escaped"]),
        capture_before_unlock_rate=rate(lambda r: r["captured"] and not r["unlock_reached"]),
        capture_during_escape_rate=rate(lambda r: r["captured"] and r["unlock_reached"]),
        escape_failure_rate=rate(lambda r: r["reason"] == "escape_expired" and runner(r) not in r["escaped"]),
        survival_seconds_mean=mean(r["survival_seconds"] for r in rows),
        survival_seconds_median=median(r["survival_seconds"] for r in rows),
        normalized_survival=mean(min(1., r["survival_seconds"]/r["challenge_seconds"]) for r in rows),
        gate_arrival_rate=rate(lambda r: runner(r) in r["gate_arrivals"]),
        unlock_to_escape_mean=mean(unlock_to_entry) if unlock_to_entry else None,
        early_arrival_rate=rate(lambda r: runner(r) in r["early_arrivals"]),
        door_approach_failures=sum(r["reason"] == "escape_expired" and runner(r) not in r["gate_arrivals"] for r in rows),
        competitor_first_capture_rate=rate(lambda r: r["captured"] == [f"runner_{1-r['slot']}"]) if runner_count == 2 else None,
        competitor_first_escape_rate=rate(lambda r: r["escaped"].get(f"runner_{1-r['slot']}", float("inf")) <
                                        r["escaped"].get(runner(r), float("inf"))) if runner_count == 2 else None,
        timeout_rate=rate(lambda r: r["reason"] == "timeout"),
        seconds_mean=mean(seconds),
        seconds_median=median(seconds),
        seconds_min=min(seconds),
        seconds_max=max(seconds),
        capture_mean=mean(captured) if captured else None,
        capture_median=median(captured) if captured else None,
        apples_min=60 * sum(r["apples"].get(runner(r), 0) for r in rows) / active_seconds,
        penalties_min=60
        * sum(r["hits"].get(runner(r), 0) for r in rows)
        / active_seconds,
        ghost_apples=sum(r["apples"].get("ghost_0", 0) for r in rows),
        distance_mean=sum(r["distance_mean"] * r["active_decisions"] for r in rows) / active_count,
        distance_min=min((r["distance_min"] for r in rows if r["distance_min"] is not None), default=None),
        decisions_s=count / wall,
        ticks_s=sum(r["ticks"] for r in rows) / wall,
        cpu_process_seconds=cpu_seconds,
        wall_seconds=wall,
        target_switches=sum(r["target_switches"] for r in rows),
        overtakes=sum(r["overtakes"] for r in rows),
        runners_passing_ghost=sum(r["runners_passing_ghost"] for r in rows),
        slot_capture_rates=[
            rate(lambda r: f"runner_{i}" in r["captured"]) for i in range(runner_count)
        ],
        rows=rows,
    )
    for name in ("runner", "ghost"):
        result[name + "_actions"] = [
            sum(
                r["actions"].get(runner(r) if name == "runner" else "ghost_0", [0,0,0])[i]
                for r in rows
            )
            for i in range(3)
        ]
    return result


def rank(role, metrics):
    if role == "runner":
        return (
            metrics["escape_rate"],
            metrics["normalized_survival"],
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
            metrics = duration_panel(exp, [policy], "scripted", seeds)
            by_id[identity] = (rank("runner", metrics), policy, metrics)
        records[name] = {"identity": identity, "validation": by_id[identity][2]}
    if not by_id:
        raise ValueError(
            "Hard fine-tuning needs a compatible pretrained runner. Supply --runner-weights."
        )
    chosen = max(by_id.values(), key=lambda item: item[0])[1]
    return chosen, {"selected": chosen["source"], "checkpoints": records}
