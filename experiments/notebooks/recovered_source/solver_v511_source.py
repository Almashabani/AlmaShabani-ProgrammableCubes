
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.11
# ADAPTIVE BEAM SEARCH + MULTI-CUBE REPAIR
# ISS / JWST / ENTERPRISE
# ============================================================

from pathlib import Path
from random import Random
from time import perf_counter
import json
import os
import zipfile
import numpy as np

ROOT = Path("/kaggle/working/twocube_official_test")
OUT511 = ROOT / "universal_solver_v511"
OUT511.mkdir(parents=True, exist_ok=True)

CASES511 = ["ISS", "JWST", "Enterprise"]
SEED_START511 = 5110

# Functions inherited from the previously executed V5.10 cell.
required = [
    "Problem", "replay", "official_verify",
    "read_moves", "verify", "write_json",
    "placement_round", "optimize_commands",
    "legal_detours", "find_route"
]

missing = [name for name in required if name not in globals()]
if missing:
    raise RuntimeError(
        "V5.10 functions are not loaded. "
        "Run the V5.10 cell first. Missing: "
        + ", ".join(missing)
    )


# ------------------------------------------------------------
# 1. More diverse selection of targets
# ------------------------------------------------------------

def select_targets(p, state, rng):
    candidates = []
    occupied = set(state)

    for i in range(p.n):
        if correct_cube(p, state, i):
            continue

        goals = [
            tuple(q)
            for q in p.target_by_type[p.types[i]]
            if tuple(q) not in occupied
        ]

        if not goals:
            continue

        nearest = min(
            distance(state[i], q)
            for q in goals
        )

        candidates.append((nearest, rng.random(), i))

    if not candidates:
        return []

    candidates.sort()

    # Mix short routes and harder / randomized targets.
    near_count = min(TARGET_LIMIT // 3, len(candidates))
    near = [v[2] for v in candidates[:near_count]]

    remaining = [v[2] for v in candidates[near_count:]]
    rng.shuffle(remaining)

    return (
        near + remaining[:max(0, TARGET_LIMIT - len(near))]
    )


# ------------------------------------------------------------
# 2. Adaptive helper selection
# ------------------------------------------------------------

def helpers_for(p, state, target, used, rng):
    goals = goals_for(p, state, target)

    if not goals:
        return []

    near_goals = sorted(
        goals,
        key=lambda q: distance(state[target], q)
    )[:4]

    ranked = []

    for j, pos in enumerate(state):
        if j == target:
            continue

        corridor = min(
            corridor_distance(
                pos, state[target], q
            )
            for q in near_goals
        )

        nearby = distance(pos, state[target])

        # Vary helper preference between runs.
        score = (
            corridor * rng.uniform(1.0, 3.0)
            + nearby * rng.uniform(0.0, 0.3)
            + len(used) * 0.15
            + rng.random() * 2.0
        )

        if j in used:
            score += rng.uniform(0.5, 3.0)

        ranked.append((score, j))

    ranked.sort()
    return [j for _, j in ranked[:HELPER_LIMIT]]


# ------------------------------------------------------------
# 3. Store and validate checkpoints
# ------------------------------------------------------------

def save511(folder, case, p, moves, state, fitness):
    folder.mkdir(parents=True, exist_ok=True)

    # Verify immediately before saving.
    checked_state, checked_fitness = verify(
        p, case, moves
    )

    if checked_state != state:
        raise ValueError("State mismatch during save")

    if abs(checked_fitness - fitness) > 1e-8:
        raise ValueError("Fitness mismatch during save")

    filename = folder / "best_moves.npy"
    tmp = folder / "best_moves.tmp"

    with open(tmp, "wb") as f:
        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(tmp, filename)

    write_json(folder / "report.json", {
        "case": case,
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(fitness),
        "ESA_Verification": "PASSED"
    })

    backup = Path(
        f"/kaggle/working/V511_{case}_LATEST_BACKUP.zip"
    )
    tmp_backup = backup.with_name(
        backup.name + ".tmp"
    )

    with zipfile.ZipFile(
        tmp_backup, "w", zipfile.ZIP_DEFLATED
    ) as z:
        for file in folder.iterdir():
            if file.is_file():
                z.write(file, arcname=file.name)

    os.replace(tmp_backup, backup)


def load511(p, case):
    folders = [
        OUT511 / case,
        ROOT / "universal_solver_v510" / case,
        ROOT / "universal_solver_v59" / case,
        ROOT / "universal_solver_v58" / case,
        ROOT / "recovered_checkpoints" / case
    ]

    winner = None

    for folder in folders:
        file = folder / "best_moves.npy"

        if not file.exists():
            continue

        try:
            moves = read_moves(file)
            state, fitness = verify(p, case, moves)

            if winner is None or fitness < winner[2]:
                winner = (
                    moves, state, fitness, str(file)
                )

        except Exception as e:
            print("SKIPPED:", file, str(e)[:100])

    if winner is None:
        raise FileNotFoundError(
            f"No verified checkpoint found for {case}"
        )

    return winner


# ------------------------------------------------------------
# 4. Adaptive profiles - same profiles for all cases
# ------------------------------------------------------------

PROFILES511 = [
    {
        "name": "wide-beam",
        "seconds": 45,
        "beam": 20,
        "helpers": 16,
        "detours": 3,
        "depth": 80,
        "nodes": 2600,
        "targets": 22,
        "moves_per_helper": 4
    },
    {
        "name": "deep-repair",
        "seconds": 45,
        "beam": 14,
        "helpers": 14,
        "detours": 4,
        "depth": 90,
        "nodes": 3200,
        "targets": 18,
        "moves_per_helper": 3
    },
    {
        "name": "diversified-search",
        "seconds": 45,
        "beam": 24,
        "helpers": 18,
        "detours": 3,
        "depth": 75,
        "nodes": 2400,
        "targets": 25,
        "moves_per_helper": 5
    }
]


def apply_profile(profile):
    global TARGET_LIMIT, HELPER_LIMIT
    global BEAM_WIDTH, MAX_DETOURS
    global MOVES_PER_HELPER, ROUTE_DEPTH, ROUTE_NODES

    TARGET_LIMIT = profile["targets"]
    HELPER_LIMIT = profile["helpers"]
    BEAM_WIDTH = profile["beam"]
    MAX_DETOURS = profile["detours"]
    MOVES_PER_HELPER = profile["moves_per_helper"]
    ROUTE_DEPTH = profile["depth"]
    ROUTE_NODES = profile["nodes"]


# ------------------------------------------------------------
# 5. Universal optimization execution
# ------------------------------------------------------------

print("=== UNIVERSAL SOLVER V5.11 ===", flush=True)

for case in CASES511:
    print("\n" + "=" * 55)
    print("UNIVERSAL V5.11:", case)
    print("=" * 55, flush=True)

    try:
        p = Problem.official(ROOT, case)
        folder = OUT511 / case
        folder.mkdir(parents=True, exist_ok=True)

        best, state, fitness, source = load511(p, case)

        history_path = folder / "history.json"
        history = (
            json.loads(history_path.read_text())
            if history_path.exists()
            else []
        )

        completed_seeds = {
            int(h["seed"])
            for h in history
            if h.get("completed")
        }

        seed = SEED_START511
        while seed in completed_seeds:
            seed += 1

        rng = Random(seed)

        start_correct = p.overlap(state)
        start_moves = len(best)
        start_fitness = fitness

        print("Source:", source)
        print("Starting:", start_correct, "/", p.n)
        print("Moves:", start_moves)
        print("Fitness:", start_fitness)
        print("Seed:", seed, flush=True)

        save511(folder, case, p, best, state, fitness)

        placement_history = []

        if start_correct < p.n:

            for profile in PROFILES511:
                apply_profile(profile)

                deadline = (
                    perf_counter() + profile["seconds"]
                )

                print(
                    "\nADAPTIVE PROFILE:",
                    profile["name"],
                    flush=True
                )

                # Continue while improvements are found,
                # within the selected profile's time budget.
                passes = 0

                while (
                    perf_counter() < deadline
                    and passes < 8
                ):
                    old_fitness = fitness
                    old_moves = best

                    # Temporary saving from placement_round
                    # uses the existing V5.10 format.
                    # Save into a separate V5.11 working folder.
                    best, state, fitness, stats = (
                        placement_round(
                            p, case, best, state,
                            fitness, folder, rng, deadline
                        )
                    )

                    passes += 1

                    placement_history.append({
                        "profile": profile["name"],
                        "pass": passes,
                        **stats
                    })

                    print(
                        f"PASS {passes}: "
                        f"targets={stats['targets']} "
                        f"| expansions={stats['expansions']} "
                        f"| routes={stats['routes']} "
                        f"| improvements={stats['improvements']}",
                        flush=True
                    )

                    if fitness < old_fitness - 1e-12:
                        save511(
                            folder, case, p,
                            best, state, fitness
                        )

                    if stats["improvements"] == 0:
                        break
        else:
            print("Placement skipped: all cubes correct")

        # Command optimization after all adaptive profiles.
        print("\n=== COMMAND OPTIMIZATION ===", flush=True)

        optimization_deadline = perf_counter() + 35

        best, state, fitness, optimization_stats = (
            optimize_commands(
                p, case, best, state,
                fitness, folder, rng,
                optimization_deadline
            )
        )

        state, fitness = verify(p, case, best)

        record = {
            "seed": seed,
            "completed": True,
            "initial_correct": int(start_correct),
            "initial_moves": start_moves,
            "initial_fitness": start_fitness,
            "final_correct": int(p.overlap(state)),
            "final_moves": len(best),
            "final_fitness": fitness,
            "placement": placement_history,
            "command_optimization": optimization_stats
        }

        history.append(record)
        write_json(history_path, history)

        save511(folder, case, p, best, state, fitness)

        print("\n=== V5.11 CHECKPOINT ===")
        print("Correct:", p.overlap(state), "/", p.n)
        print("Moves:", len(best))
        print("ESA fitness:", fitness)
        print(
            "Cubes gained:",
            p.overlap(state) - start_correct
        )
        print(
            "Net command change:",
            len(best) - start_moves
        )
        print("Optimization:", optimization_stats)
        print("ESA Verification: PASSED", flush=True)

    except Exception as e:
        print(
            "CASE ERROR:",
            type(e).__name__,
            str(e),
            flush=True
        )

print("\n=== V5.11 TEST COMPLETED ===")
