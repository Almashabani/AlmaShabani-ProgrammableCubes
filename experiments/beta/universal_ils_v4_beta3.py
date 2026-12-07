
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

from route_planner import solve_macros, route_to_targets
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
        ROOT / "verified_elite_v4_beta3"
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

    print("=== UNIVERSAL V4 BETA.3 - TTR ===", flush=True)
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


        # ======================================
        # TARGETED TRANSPORT REPAIR - TTR
        # ======================================

        occupied = set(current)

        compatible_goals = {
            q for q, ty in p.target_pos_types.items()
            if ty == p.types[focus_id]
            and q not in occupied
        }

        transport_success = False

        if compatible_goals:

            stats["targeted_bfs_attempts"] += 1

            transport_deadline = min(
                deadline,
                perf_counter() + 8
            )

            route, goal, expanded = route_to_targets(
                p,
                current,
                focus_id,
                compatible_goals,
                max_depth=160,
                max_nodes=20000,
                deadline=transport_deadline
            )

            stats["bfs_expanded"] += expanded

            if route:

                if (
                    len(best["moves"])
                    + len(extra)
                    + len(route)
                    <= p.max_cmds
                ):

                    try:

                        shifted, _, bad = replay(
                            current,
                            list(route)
                        )

                        valid = (
                            not bad
                            and shifted[focus_id] == goal
                        )

                    except (AssertionError, ValueError):

                        valid = False

                    if valid:

                        current = tuple(shifted)

                        extra.extend(route)

                        transport_success = True

                        stats["targeted_bfs_success"] += 1
                        stats["transport_moves"] += len(route)

                        print(
                            "TARGETED TRANSPORT SUCCESS",
                            "| Cube:", focus_id,
                            "| Goal:", goal,
                            "| Route:", len(route),
                            "| Expanded:", expanded,
                            flush=True
                        )

                    else:

                        stats["invalid_routes"] += 1

                else:

                    stats["command_limit"] += 1

            else:

                stats["no_route_found"] += 1

                print(
                    "TARGETED TRANSPORT FAILED",
                    "| Cube:", focus_id,
                    "| Goals:", len(compatible_goals),
                    "| Expanded:", expanded,
                    flush=True
                )

        else:

            stats["no_compatible_empty_goal"] += 1


        # ======================================
        # DYNAMIC HELPER TRANSPORT
        # ======================================

        if not transport_success:

            occupied = set(current)

            arts = articulation_points(current)

            goals = {
                q for q, ty in p.target_pos_types.items()
                if ty == p.types[focus_id]
                and q not in occupied
            }

            helper_actions = []

            if goals:

                for j, origin in enumerate(current):

                    if j == focus_id or j in arts:
                        continue

                    goal_distance = min(
                        distance(origin, q)
                        for q in goals
                    )

                    focus_distance = distance(
                        origin, current[focus_id]
                    )

                    if min(goal_distance, focus_distance) > 3:
                        continue

                    old_correct = int(
                        p.target_pos_types.get(origin)
                        == p.types[j]
                    )

                    for cmd, dest in fast2.fast_static_moves(
                        origin, occupied - {origin}
                    ):

                        new_correct = int(
                            p.target_pos_types.get(dest)
                            == p.types[j]
                        )

                        new_goal_distance = min(
                            distance(dest, q)
                            for q in goals
                        )

                        priority = (
                            3 * (new_correct - old_correct)
                            - min(goal_distance, focus_distance)
                            + abs(
                                new_goal_distance
                                - goal_distance
                            )
                            + rng.random() * 2
                        )

                        helper_actions.append(
                            (priority, j, cmd, dest)
                        )

            helper_actions.sort(
                key=lambda x: x[0],
                reverse=True
            )

            stats["dynamic_helper_candidates"] += len(
                helper_actions
            )

            dynamic_deadline = min(
                deadline,
                perf_counter() + 4
            )

            tested = set()
            selected = []

            # Preserve helper diversity

            for action in helper_actions:

                _, j, _, _ = action

                if j in tested:
                    continue

                tested.add(j)
                selected.append(action)

                if len(selected) >= 24:
                    break

            best_transport = None
            best_transport_rank = None

            for _, j, cmd, dest in selected:

                if perf_counter() >= dynamic_deadline:
                    break

                stats["dynamic_helper_tests"] += 1

                try:

                    shifted, _, bad = replay(
                        current, [(j, cmd)]
                    )

                except (AssertionError, ValueError):
                    continue

                if bad:
                    continue

                shifted = tuple(shifted)

                if shifted[j] != dest:
                    continue

                if p.overlap(shifted) < best["correct"] - 5:
                    continue

                if focus_id in articulation_points(shifted):

                    stats["focus_reblocked"] += 1
                    continue

                shifted_occupied = set(shifted)

                shifted_goals = {
                    q for q, ty in p.target_pos_types.items()
                    if ty == p.types[focus_id]
                    and q not in shifted_occupied
                }

                if not shifted_goals:
                    continue

                route, goal, expanded = route_to_targets(
                    p,
                    shifted,
                    focus_id,
                    shifted_goals,
                    max_depth=160,
                    max_nodes=20000,
                    deadline=dynamic_deadline
                )

                stats["dynamic_bfs_expanded"] += expanded

                if not route:
                    continue

                if (
                    len(best["moves"])
                    + len(extra)
                    + 1
                    + len(route)
                    > p.max_cmds
                ):
                    continue

                try:

                    final_state, _, bad = replay(
                        shifted, list(route)
                    )

                except (AssertionError, ValueError):
                    continue

                if bad or final_state[focus_id] != goal:
                    continue

                stats["dynamic_routes_found"] += 1

                rank = (
                    -int(p.overlap(final_state)),
                    len(route)
                )

                if (
                    best_transport_rank is None
                    or rank < best_transport_rank
                ):

                    best_transport_rank = rank

                    best_transport = (
                        tuple(final_state),
                        [(j, cmd)] + list(route),
                        j,
                        goal
                    )

            if best_transport is not None:

                current, transport_cmds, helper, goal = (
                    best_transport
                )

                extra.extend(transport_cmds)

                transport_success = True

                stats["dynamic_transport_success"] += 1
                stats["dynamic_transport_moves"] += len(
                    transport_cmds
                )

                print(
                    "DYNAMIC TRANSPORT SUCCESS",
                    "| Cube:", focus_id,
                    "| Helper:", helper,
                    "| Goal:", goal,
                    "| Moves:", len(transport_cmds),
                    flush=True
                )


        if not transport_success:

            stats["macro_fallback"] += 1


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
                "NEW BETA.3 RECORD",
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

    print("\n=== V4 BETA.3 FINAL SUMMARY ===")

    print("Case:", case)
    print("Starting:", starting_correct)
    print("Final:", best["correct"])
    print("Gain:", best["correct"] - starting_correct)
    print("Moves:", len(best["moves"]))
    print("Fitness:", best["fitness"])
    print("Statistics:", dict(stats))
    print("Elapsed:", perf_counter() - started)

    return best, dict(stats)
