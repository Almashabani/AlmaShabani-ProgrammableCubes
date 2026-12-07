
from pathlib import Path
from random import Random
from time import perf_counter
from collections import Counter

import numpy as np

from cube_core import (
    Problem,
    replay,
    advance,
    articulation_points
)

from route_planner import solve_macros
from RUN_OFFICIAL_TRO import official_verify

import performance_v5182 as fast2


ROOT = Path("/kaggle/working/twocube_official_test")


def topology_repair(
    case,
    seed=5401,
    seconds=300,
    max_trials=60,
    radius=4,
    max_helpers=6
):

    rng = Random(seed)
    p = Problem.official(ROOT, case)

    alpha = (
        ROOT / "verified_elite_v4"
        / case / "checkpoint.npz"
    )

    output = (
        ROOT / "verified_elite_v4_beta"
        / case / "checkpoint.npz"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    def evaluate(moves, state):

        return {
            "moves": list(moves),
            "state": tuple(state),
            "correct": int(p.overlap(state)),
            "fitness": float(
                p.fitness(state, len(moves))
            )
        }

    # Select best available checkpoint

    candidates = []

    for path in [alpha, output]:

        if not path.exists():
            continue

        with np.load(
            path, allow_pickle=False
        ) as data:

            moves = [
                tuple(map(int, row))
                for row in data["moves"]
            ]

        positions, _, _ = replay(
            p.initial, moves
        )

        candidates.append(
            evaluate(moves, positions)
        )

    assert candidates, "No checkpoint found"

    best = min(
        candidates,
        key=lambda r: (
            -r["correct"], r["fitness"]
        )
    )

    starting_correct = best["correct"]

    print("=== UNIVERSAL V4 BETA ===", flush=True)
    print("Dataset:", case, flush=True)
    print("Starting:", starting_correct, "/", p.n)
    print("Moves:", len(best["moves"]))

    started = perf_counter()
    deadline = started + seconds

    stats = Counter()
    attempts = Counter()

    def distance(a, b):

        return sum(
            abs(x - y)
            for x, y in zip(a, b)
        )

    def mobility(state, cube_id):

        articulation = articulation_points(state)

        if cube_id in articulation:
            return 0

        occupied = set(state)

        return len(list(
            fast2.fast_static_moves(
                state[cube_id],
                occupied - {state[cube_id]}
            )
        ))

    # ==========================================
    # TOPOLOGY-AWARE SEARCH
    # ==========================================

    for trial in range(1, max_trials + 1):

        if perf_counter() >= deadline:
            break

        if best["correct"] == p.n:
            break

        current = best["state"]

        occupied = set(current)
        articulation = articulation_points(current)

        wrong = [
            i for i, pos in enumerate(current)
            if p.target_pos_types.get(pos)
            != p.types[i]
        ]

        empty_goals = [
            q for q in p.target_pos_types
            if q not in occupied
        ]

        blocked = []

        for i in wrong:

            if i in articulation:

                blocked.append(
                    (i, "connectivity")
                )

            elif not list(
                fast2.fast_static_moves(
                    current[i],
                    occupied - {current[i]}
                )
            ):

                blocked.append(
                    (i, "geometry")
                )

        if not wrong:
            break

        # Prefer blocked cubes not yet explored

        if blocked:

            focus_id, reason = min(
                blocked,
                key=lambda item: (
                    attempts[item[0]],
                    rng.random()
                )
            )

        else:

            focus_id = min(
                wrong,
                key=lambda i: (
                    attempts[i], rng.random()
                )
            )

            reason = "movable"

        attempts[focus_id] += 1

        stats["trials"] += 1
        stats[reason] += 1

        extra = []
        visited = {current}

        initial_mobility = mobility(
            current, focus_id
        )

        freed = initial_mobility > 0

        # ======================================
        # SEARCH FOR SUPPORT CUBES
        # ======================================

        for step in range(max_helpers):

            if freed:
                break

            if perf_counter() >= deadline:
                break

            if (
                len(best["moves"]) + len(extra)
                >= p.max_cmds
            ):
                break

            occupied = set(current)
            articulation = articulation_points(current)

            focus = current[focus_id]

            actions = []

            for i, origin in enumerate(current):

                if i == focus_id:
                    continue

                if i in articulation:
                    continue

                if distance(origin, focus) > radius:
                    continue

                old_correct = int(
                    p.target_pos_types.get(origin)
                    == p.types[i]
                )

                for cmd, destination in (
                    fast2.fast_static_moves(
                        origin,
                        occupied - {origin}
                    )
                ):

                    new_correct = int(
                        p.target_pos_types.get(
                            destination
                        ) == p.types[i]
                    )

                    delta = new_correct - old_correct

                    if reason == "geometry":

                        topology_priority = (
                            distance(origin, focus)
                            - 2 * distance(destination, focus)
                        )

                        # Prefer freeing adjacent cells
                        if distance(origin, focus) == 1:
                            topology_priority += (
                                distance(destination, focus)
                            )

                    else:

                        # Prefer potential support near focus
                        topology_priority = (
                            -distance(destination, focus)
                        )

                    priority = (
                        3 * delta
                        + topology_priority
                        + rng.random() * 2
                    )

                    actions.append((
                        priority,
                        i,
                        cmd,
                        destination
                    ))

            if not actions:
                break

            actions.sort(
                key=lambda x: x[0],
                reverse=True
            )

            shortlist = actions[:12]

            chosen = None
            chosen_score = -float("inf")

            for _, i, cmd, destination in shortlist:

                if perf_counter() >= deadline:
                    break

                shifted = tuple(
                    advance(
                        current,
                        (i, cmd, destination)
                    )
                )

                if shifted in visited:
                    continue

                overlap = int(
                    p.overlap(shifted)
                )

                if overlap < best["correct"] - 5:
                    continue

                new_mobility = mobility(
                    shifted, focus_id
                )

                value = (
                    20 * int(new_mobility > 0)
                    + 2 * new_mobility
                    + overlap
                    + rng.random()
                )

                if value > chosen_score:

                    chosen_score = value

                    chosen = (
                        i,
                        cmd,
                        shifted,
                        new_mobility
                    )

            if chosen is None:
                break

            i, cmd, current, new_mobility = chosen

            extra.append((i, cmd))
            visited.add(current)

            freed = new_mobility > 0

        if freed and initial_mobility == 0:
            stats["unblocked"] += 1

        if not freed:

            print(
                f"Trial {trial}/{max_trials}",
                "| Cube:", focus_id,
                "| Reason:", reason,
                "| Unblocked: NO",
                "| Helpers:", len(extra),
                "| Best:", best["correct"],
                flush=True
            )

            continue

        # ======================================
        # RECONSTRUCTION
        # ======================================

        remaining = deadline - perf_counter()

        if remaining <= 0:
            break

        stats["reconstructions"] += 1

        branch = solve_macros(
            p,
            initial=current,
            prefix_length=(
                len(best["moves"]) + len(extra)
            ),
            seconds=min(20, remaining),
            seed=seed + trial * 193,
            mode="support",
            max_depth=120,
            max_nodes=12000,
            max_routes=240
        )

        commands = (
            best["moves"]
            + extra
            + list(branch.commands)
        )

        if len(commands) > p.max_cmds:
            continue

        candidate = evaluate(
            commands, branch.positions
        )

        accepted = False

        if (
            candidate["correct"] >= best["correct"]
            and
            candidate["fitness"] < best["fitness"] - 1e-12
        ):

            checked, _, _ = replay(
                p.initial, commands
            )

            assert tuple(checked) == candidate["state"]

            score, chromosome = official_verify(
                ROOT, case, p, commands
            )

            assert np.isclose(
                score,
                candidate["fitness"],
                atol=1e-9,
                rtol=0
            )

            temp = output.with_name(
                "checkpoint.tmp.npz"
            )

            np.savez_compressed(
                temp,
                moves=np.asarray(
                    commands, dtype=np.int32
                ),
                chromosome=chromosome,
                correct=candidate["correct"],
                fitness=score
            )

            temp.replace(output)

            best = candidate
            best["fitness"] = float(score)

            stats["improvements"] += 1

            accepted = True

            print(
                "NEW BETA RECORD",
                best["correct"], "/", p.n,
                "| Moves:", len(best["moves"]),
                "| ESA: PASSED",
                flush=True
            )

        print(
            f"Trial {trial}/{max_trials}",
            "| Cube:", focus_id,
            "| Reason:", reason,
            "| Unblocked: YES",
            "| Helpers:", len(extra),
            "| Candidate:", candidate["correct"],
            "| Best:", best["correct"],
            "| Accepted:", accepted,
            flush=True
        )

    print("\n=== V4 BETA FINAL SUMMARY ===")

    print("Case:", case)
    print("Starting:", starting_correct)
    print("Final:", best["correct"])
    print("Gain:", best["correct"] - starting_correct)
    print("Moves:", len(best["moves"]))
    print("Fitness:", best["fitness"])
    print("Statistics:", dict(stats))
    print("Elapsed:", perf_counter() - started)

    return best, dict(stats)
