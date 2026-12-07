
from pathlib import Path
from random import Random
from time import perf_counter
from collections import deque
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import json

from cube_core import (
    Problem, replay, advance,
    articulation_points, distance_star
)

from route_planner import solve_macros
from RUN_OFFICIAL_TRO import official_verify

import performance_v5182 as fast2

ROOT = Path("/kaggle/working/twocube_official_test")
WORK = ROOT.parent




def elite_ils_v4(
    case,
    seed=5210,
    seconds=900,
    max_trials=150,
    elite_size=8
):

    p = Problem.official(ROOT, case)
    rng = Random(seed)

    output = (
        ROOT / "verified_elite_v4"
        / case / "checkpoint.npz"
    )

    sources = [
        ROOT / "verified_shorter"
        / case / "best_moves.npy",

        ROOT / "verified_rebuild"
        / case / "checkpoint.npz",

        ROOT / "verified_multi_helper"
        / case / "checkpoint.npz",

        ROOT / "verified_ils"
        / case / "checkpoint.npz",

        ROOT / "verified_elite"
        / case / "checkpoint.npz",

        output
    ]

    def evaluate(moves, state):
        return {
            "moves": moves,
            "state": tuple(state),
            "correct": int(p.overlap(state)),
            "fitness": float(
                p.fitness(state, len(moves))
            )
        }

    def fingerprint(state):
        return frozenset(
            (pos, int(p.types[i]))
            for i, pos in enumerate(state)
        )

    baselines = []

    for path in sources:

        if not path.exists():
            continue

        if path.suffix == ".npz":

            with np.load(path, allow_pickle=False) as d:
                raw = d["moves"].copy()

        else:

            raw = np.load(path, allow_pickle=False)

        moves = [tuple(map(int, row)) for row in raw]

        state, _, _ = replay(p.initial, moves)

        baselines.append(evaluate(moves, state))

    best = min(
        baselines,
        key=lambda x: (-x["correct"], x["fitness"])
    )

    start_correct = best["correct"]

    verified_score, _ = official_verify(
        ROOT, case, p, best["moves"]
    )

    assert np.isclose(
        verified_score, best["fitness"],
        atol=1e-9, rtol=0
    )

    population = deque(maxlen=elite_size)

    pool_path = output.parent / "elite_pool.json"
    pool_path.parent.mkdir(parents=True, exist_ok=True)

    def save_population():
        data = {
            "case": case,
            "total_cubes": int(p.n),
            "alternatives": [
                item["moves"] for item in population
            ]
        }

        temp_pool = pool_path.with_suffix(".tmp")

        temp_pool.write_text(
            json.dumps(data, separators=(",", ":"))
        )

        temp_pool.replace(pool_path)

    if pool_path.exists():

        saved = json.loads(pool_path.read_text())

        assert saved["case"] == case
        assert saved["total_cubes"] == p.n

        seen = {fingerprint(best["state"])}

        for raw in saved["alternatives"][-elite_size:]:

            moves = [
                tuple(map(int, row))
                for row in raw
            ]

            if len(moves) > p.max_cmds:
                continue

            state, _, _ = replay(p.initial, moves)

            candidate = evaluate(moves, state)
            key = fingerprint(candidate["state"])

            if (
                candidate["correct"] >= best["correct"] - 2
                and len(moves) <= len(best["moves"]) + 120
                and key not in seen
            ):
                population.append(candidate)
                seen.add(key)

    print("Restored Elite Population:", len(population))


    stagnant = 0
    improvements = 0
    alternatives = 0
    history = []

    started = perf_counter()
    deadline = started + seconds

    print("=== ELITE ILS V4 ALPHA ===")
    print("Case:", case)
    print("Starting:", start_correct, "/", p.n)
    print("Moves:", len(best["moves"]))

    for trial in range(1, max_trials + 1):

        if perf_counter() >= deadline:
            break

        if best["correct"] == p.n:
            break

        # Select global best or alternative parent.
        if population and rng.random() < 0.55:

            parent = rng.choice(list(population))
            parent_type = "ELITE"

        else:

            parent = best
            parent_type = "BEST"

        current = parent["state"]
        extra = []

        strength = min(32, 3 + stagnant // 3)

        if trial % 5 == 0:
            strength = rng.randint(2, 8)

        elif trial % 7 == 0:
            strength = rng.randint(12, 24)

        occupied = set(current)

        wrong = [
            i for i, pos in enumerate(current)
            if p.target_pos_types.get(pos) != p.types[i]
        ]

        empty_goals = [
            q for q in p.target_pos_types
            if q not in occupied
        ]

        if not wrong:
            break

        articulation = articulation_points(current)

        blocked_wrong = [
            i for i in wrong
            if i in articulation
            or not list(fast2.fast_static_moves(
                current[i],
                occupied - {current[i]}
            ))
        ]

        if trial % 3 == 0 and empty_goals:

            focus = rng.choice(empty_goals)

        elif trial % 3 == 1 and blocked_wrong:

            focus = current[rng.choice(blocked_wrong)]

        else:

            focus = current[rng.choice(wrong)]

        radius = min(8, 3 + stagnant // 25)

        if trial % 5 == 0:
            radius = 3

        elif trial % 7 == 0:
            radius = rng.randint(4, 8)
        visited = {current}

        # ====================================================
        # PERTURBATION WITH INCREMENTAL EVALUATION
        # ====================================================

        current_correct = parent["correct"]

        for step in range(strength):

            if perf_counter() >= deadline:
                break

            if len(parent["moves"]) + len(extra) >= p.max_cmds:
                break

            occupied = set(current)
            articulation = articulation_points(current)

            actions = []

            for i, origin in enumerate(current):

                if i in articulation:
                    continue

                if max(
                    abs(a-b)
                    for a, b in zip(origin, focus)
                ) > radius:
                    continue

                old_correct = int(
                    p.target_pos_types.get(origin)
                    == p.types[i]
                )

                for cmd, destination in fast2.fast_static_moves(
                    origin, occupied - {origin}
                ):

                    new_correct = int(
                        p.target_pos_types.get(destination)
                        == p.types[i]
                    )

                    delta = new_correct - old_correct

                    if current_correct + delta < best["correct"] - 5:
                        continue

                    # Evaluate only the moved cube.
                    priority = (
                        2 * delta
                        - 0.10 * distance_star(destination, focus)
                        + rng.random() * 4
                    )

                    actions.append(
                        (priority, i, cmd, destination, delta)
                    )

            if not actions:
                break

            actions.sort(
                key=lambda x: x[0],
                reverse=True
            )

            selected = False

            shortlist = actions[:min(12, len(actions))]
            rng.shuffle(shortlist)

            for _, i, cmd, destination, delta in shortlist:

                shifted = tuple(
                    advance(current, (i, cmd, destination))
                )

                if shifted in visited:
                    continue

                current = shifted
                current_correct += delta
                extra.append((i, cmd))
                visited.add(current)

                selected = True
                break

            if not selected:
                break

        if not extra:

            stagnant += 1
            continue

        # Confirm incremental overlap calculation.
        assert current_correct == int(p.overlap(current))

        remaining = deadline - perf_counter()

        if remaining <= 0:
            break

        # ====================================================
        # MACRO RECONSTRUCTION
        # ====================================================

        branch = solve_macros(
            p,
            initial=current,
            prefix_length=len(parent["moves"]) + len(extra),
            seconds=min(15 + stagnant // 10, 30, remaining),
            seed=seed + trial * 193,
            mode="support" if trial % 2 else "balanced",
            max_depth=min(150, 90 + stagnant // 2),
            max_nodes=min(16000, 8000 + stagnant * 100),
            max_routes=min(300, 180 + stagnant * 2)
        )

        commands = (
            parent["moves"]
            + extra
            + list(branch.commands)
        )

        candidate = evaluate(
            commands,
            branch.positions
        )

        accepted = False

        if len(commands) > p.max_cmds:

            stagnant += 1
            continue

        # ====================================================
        # GLOBAL RECORD VERIFICATION
        # ====================================================

        if (
            candidate["correct"] >= best["correct"]
            and candidate["fitness"] < best["fitness"] - 1e-12
        ):

            checked, _, _ = replay(
                p.initial, commands
            )

            assert tuple(checked) == candidate["state"]

            esa_score, chromosome = official_verify(
                ROOT, case, p, commands
            )

            assert np.isclose(
                esa_score,
                candidate["fitness"],
                atol=1e-9, rtol=0
            )

            output.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            temp = output.with_name("checkpoint.tmp.npz")

            np.savez_compressed(
                temp,
                moves=np.asarray(commands, dtype=np.int32),
                chromosome=chromosome,
                correct=candidate["correct"],
                fitness=esa_score
            )

            temp.replace(output)

            population.append(best)

            best = candidate
            best["fitness"] = float(esa_score)

            improvements += 1
            stagnant = 0
            accepted = True

            backup = WORK / (
                f"ESA_ELITE_V4_{case}_"
                f'{best["correct"]}correct_'
                f'{len(commands)}moves.zip'
            )

            temp_zip = backup.with_suffix(".tmp")

            with ZipFile(temp_zip, "w", ZIP_DEFLATED) as z:
                z.write(output, output.relative_to(ROOT))

            with ZipFile(temp_zip) as z:
                assert z.testzip() is None

            temp_zip.replace(backup)

            print(
                "NEW RECORD",
                best["correct"], "/", p.n,
                "| Moves:", len(commands),
                "| ESA: PASSED",
                flush=True
            )

        else:

            stagnant += 1

            # Retain distinct near-optimal configurations.
            if (
                candidate["correct"] >= best["correct"] - 2
                and len(commands) <= len(best["moves"]) + 120
            ):

                key = fingerprint(candidate["state"])

                existing = {
                    fingerprint(x["state"])
                    for x in population
                }

                existing.add(fingerprint(best["state"]))

                if key not in existing:

                    population.append(candidate)
                    alternatives += 1

        # Remove alternatives that are no longer competitive.
        population = deque(
            [
                x for x in population
                if x["correct"] >= best["correct"] - 2
                and len(x["moves"]) <= len(best["moves"]) + 120
            ],
            maxlen=elite_size
        )

        print(
            f"Trial {trial}/{max_trials}",
            "| Parent:", parent_type,
            "| Strength:", strength,
            "| Candidate:", candidate["correct"],
            "| Best:", best["correct"],
            "| Population:", len(population),
            flush=True
        )

        if accepted or trial % 50 == 0:
            save_population()

        history.append({
            "trial": trial,
            "parent": parent_type,
            "strength": strength,
            "candidate": candidate["correct"],
            "best": best["correct"],
            "population": len(population),
            "accepted": accepted
        })

        report = {
            "version": "Elite ILS V4 Alpha",
            "case": case,
            "seed": seed,
            "starting_correct": start_correct,
            "best_correct": best["correct"],
            "moves": len(best["moves"]),
            "fitness": best["fitness"],
            "improvements": improvements,
            "alternatives_generated": alternatives,
            "history": history
        }

        (WORK / f"ELITE_V4_{case}_SUMMARY.json").write_text(
            json.dumps(report, indent=2)
        )

    print("\n=== ELITE ILS FINAL SUMMARY ===")
    print("Case:", case)
    print("Starting:", start_correct)
    print("Final:", best["correct"])
    print("Gain:", best["correct"] - start_correct)
    print("Moves:", len(best["moves"]))
    print("Fitness:", best["fitness"])
    print("Alternatives generated:", alternatives)
    print("Improvements:", improvements)
    print("Elapsed:", perf_counter() - started)

    save_population()

    print("Saved Elite Population:", len(population))

    return best
