
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.16
# PHASE 1 - CONSTRUCTION FROM SCRATCH
# ============================================================

from pathlib import Path
from time import perf_counter
import sys
import json
import os
import zipfile
import numpy as np

ROOT = Path("/kaggle/working/twocube_official_test")

sys.path.insert(0, str(ROOT))

from cube_core import Problem
from route_planner import solve_macros
from RUN_OFFICIAL_TRO import official_verify

import universal_solver_v5121 as optimizer

OUT516 = ROOT / "universal_solver_v516_construction"

OUT516.mkdir(parents=True, exist_ok=True)

SEED516 = 5161

CASES = ["ISS", "JWST", "Enterprise"]


# ============================================================
# 1. UNIVERSAL CONSTRUCTION
# ============================================================

def construction_from_scratch(problem, seed):

    # Adaptive budget based on problem size.
    # Same formula for every dataset.

    seconds = min(
        300.0,
        max(60.0, 40.0 + problem.n * 0.15)
    )

    print("Construction budget:", seconds)
    print("Initial cubes correct:",
          problem.overlap(problem.initial))

    print("Initial commands: 0")
    print("Checkpoint used: NO")
    print("Mode: balanced", flush=True)

    result = solve_macros(
        problem=problem,
        seconds=seconds,
        seed=seed,
        max_depth=55,
        max_nodes=1600,
        max_routes=100,
        max_commands=problem.max_cmds,
        mode="balanced",
        initial=problem.initial,
        prefix_length=0
    )

    moves = [
        tuple(map(int, action))
        for action in result.commands
    ]

    return moves


# ============================================================
# 2. SAVE VERIFIED CONSTRUCTION
# ============================================================

def save_construction(case, moves, chromosome, report):

    folder = OUT516 / case
    folder.mkdir(parents=True, exist_ok=True)

    temp = folder / "best_moves.tmp"

    with open(temp, "wb") as f:
        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(temp, folder / "best_moves.npy")

    np.save(
        folder / "ESA_chromosome.npy",
        chromosome
    )

    (folder / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    backup = Path(
        f"/kaggle/working/V516_{case}_CONSTRUCTION.zip"
    )

    temp_zip = Path(str(backup) + ".tmp")

    with zipfile.ZipFile(
        temp_zip, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for file in folder.iterdir():

            if file.is_file():
                z.write(file, file.name)

    os.replace(temp_zip, backup)

    print("Checkpoint saved:", folder)
    print("Backup saved:", backup)


# ============================================================
# 3. RUN CONSTRUCTION TEST
# ============================================================

def test_construction(case, seed):

    print("\n" + "=" * 60)
    print("V5.16 CONSTRUCTION:", case)
    print("=" * 60)

    p = Problem.official(ROOT, case)

    print("Cubes:", p.n)
    print("Cube types:", len(set(p.types)))
    print("Max commands:", p.max_cmds)
    print("Seed:", seed)

    initial_correct = int(
        p.overlap(p.initial)
    )

    started = perf_counter()

    moves = construction_from_scratch(
        p, seed
    )

    construction_time = (
        perf_counter() - started
    )

    print("\n=== CONSTRUCTION FINISHED ===")
    print("Generated commands:", len(moves))

    # Official verification

    state, fitness = optimizer.verify(
        p, case, moves
    )

    esa, chromosome = official_verify(
        ROOT, case, p, moves
    )

    assert abs(esa - fitness) < 1e-8
    assert len(moves) <= p.max_cmds

    correct = int(p.overlap(state))

    result = {
        "version": "V5.16",
        "phase": "construction",
        "case": case,
        "seed": seed,
        "checkpoint_used": False,
        "initial_correct": initial_correct,
        "correct": correct,
        "total": int(p.n),
        "cubes_gained": correct - initial_correct,
        "remaining": int(p.n) - correct,
        "accuracy": 100 * correct / p.n,
        "moves": len(moves),
        "max_commands": int(p.max_cmds),
        "fitness": float(fitness),
        "construction_seconds": construction_time,
        "elapsed_seconds": perf_counter() - started,
        "esa_verified": True
    }

    save_construction(
        case, moves, chromosome, result
    )

    print("\n=== V5.16 CONSTRUCTION RESULT ===")
    print("Dataset:", case)
    print("Initial correct:", initial_correct)
    print("Final correct:", correct, "/", p.n)
    print("Cubes gained:", result["cubes_gained"])
    print("Remaining:", result["remaining"])
    print("Accuracy:", result["accuracy"])
    print("Moves:", len(moves))
    print("ESA fitness:", fitness)
    print("Construction time:", round(construction_time, 2))
    print("Total time:", round(result["elapsed_seconds"], 2))
    print("Previous checkpoint used: NO")
    print("ESA VERIFICATION: PASSED", flush=True)

    return result


# ============================================================
# 4. RUN SAME ALGORITHM FOR ALL DATASETS
# ============================================================

results516 = []

print("=== UNIVERSAL SOLVER V5.16 ===")
print("=== CONSTRUCTION FROM SCRATCH ===")

for case in CASES:

    try:

        result = test_construction(
            case, SEED516
        )

        results516.append(result)

    except Exception as e:

        print(
            "CASE ERROR:",
            case,
            type(e).__name__,
            str(e),
            flush=True
        )

summary = Path(
    "/kaggle/working/V516_CONSTRUCTION_SUMMARY.json"
)

summary.write_text(
    json.dumps(results516, indent=2)
)

print("\n=== V5.16 CONSTRUCTION SUMMARY ===")

for r in results516:

    print(
        r["case"],
        f'{r["correct"]}/{r["total"]}',
        "| Moves:", r["moves"],
        "| Fitness:", r["fitness"],
        "| Time:", round(r["elapsed_seconds"], 2),
        "| Checkpoint: NO",
        "| ESA: PASSED"
    )

print("\nVerified:", len(results516), "/", len(CASES))
print("Summary:", summary)
print("=== V5.16 CONSTRUCTION COMPLETED ===")