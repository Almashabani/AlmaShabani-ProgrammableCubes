
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER
# PHASE 5 - ADAPTIVE COMMAND OPTIMIZATION
# ============================================================

from pathlib import Path
from time import perf_counter

import json
import os
import zipfile
import numpy as np

from cube_core import Problem
from RUN_OFFICIAL_TRO import official_verify

import universal_solver_v5121 as optimizer


ROOT = Path("/kaggle/working/twocube_official_test")

WORK = Path("/kaggle/working")

SEED516P5 = 5166

CASES = ["ISS", "JWST", "Enterprise"]

SOURCES = {
    "V516": ROOT / "universal_solver_v516_pair_repair",
    "V515": ROOT / "universal_solver_v515"
}

OUTPUTS = {
    "V516": ROOT / "universal_solver_v516_final",
    "V515": ROOT / "universal_solver_v515_command_optimized"
}


# ============================================================
# 1. SAVE OPTIMIZER SETTINGS
# ============================================================

parameter_names = [
    "SECONDS_PER_CASE",
    "SECONDS_PER_SEARCH",
    "MAX_WINDOWS",
    "MAX_ACTIVE_CUBES",
    "WINDOW_SIZES"
]

original_settings = {
    name: getattr(optimizer, name)
    for name in parameter_names
}

original_save = optimizer.save_best

print("=== ORIGINAL OPTIMIZER SETTINGS ===")

for name, value in original_settings.items():
    print(name, "=", value)


# ============================================================
# 2. VERIFIED CHECKPOINT SAVING
# ============================================================

def save516_optimized(version, p, case,
                      moves, state, score):

    folder = OUTPUTS[version] / case

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    esa, chromosome = official_verify(
        ROOT, case, p, moves
    )

    assert abs(esa - score) < 1e-8

    report = {
        "version": version,
        "phase": "command_optimization",
        "case": case,
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(esa),
        "esa_verified": True
    }

    temp = folder / "best_moves.tmp"

    with open(temp, "wb") as f:
        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(
        temp,
        folder / "best_moves.npy"
    )

    np.save(
        folder / "ESA_chromosome.npy",
        chromosome
    )

    (folder / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    backup = WORK / (
        f"{version}_{case}_COMMAND_OPTIMIZED.zip"
    )

    temp_zip = Path(str(backup) + ".tmp")

    with zipfile.ZipFile(
        temp_zip, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for file in folder.iterdir():

            if file.is_file():
                z.write(file, file.name)

    os.replace(temp_zip, backup)


# ============================================================
# 3. UNIVERSAL COMMAND OPTIMIZATION
# ============================================================

def run_command_optimization(version, case, seed):

    started = perf_counter()

    p = Problem.official(ROOT, case)

    source = (
        SOURCES[version]
        / case
        / "best_moves.npy"
    )

    raw = np.load(
        source, allow_pickle=False
    )

    moves = [
        tuple(map(int, row))
        for row in raw
    ]

    state, score = optimizer.verify(
        p, case, moves
    )

    initial_correct = int(p.overlap(state))
    initial_moves = len(moves)
    initial_score = float(score)
    initial_state = tuple(state)

    print("\n" + "=" * 60)
    print("COMMAND OPTIMIZATION:", version, case)
    print("=" * 60)

    print("Source:", source)
    print("Correct:", initial_correct, "/", p.n)
    print("Starting commands:", initial_moves)
    print("Starting fitness:", initial_score)

    # Same adaptive formula for every dataset.

    budget = min(
        240.0,
        max(60.0, 45.0 + p.n * 0.10)
    )

    optimizer.SECONDS_PER_CASE = budget

    optimizer.SECONDS_PER_SEARCH = 0.8

    optimizer.MAX_WINDOWS = 300

    optimizer.MAX_ACTIVE_CUBES = 4

    optimizer.WINDOW_SIZES = [
        4, 6, 8, 10, 12, 16, 20
    ]

    print("Search budget:", budget)
    print("Max windows:", optimizer.MAX_WINDOWS)
    print("Max active cubes:",
          optimizer.MAX_ACTIVE_CUBES)

    # Redirect all optimizer checkpoint writes.

    optimizer.save_best = (
        lambda p, case, moves, state, score:
        save516_optimized(
            version, p, case,
            moves, state, score
        )
    )

    # Save baseline before optimization.

    save516_optimized(
        version, p, case,
        moves, state, score
    )

    # Execute existing command optimizer.

    moves, state, score, stats = (
        optimizer.optimize(
            p, case,
            moves, state,
            score, seed
        )
    )

    # Final independent replay and ESA verification.

    state, score = optimizer.verify(
        p, case, moves
    )

    esa, chromosome = official_verify(
        ROOT, case, p, moves
    )

    assert abs(esa - score) < 1e-8

    assert tuple(state) == initial_state

    assert int(p.overlap(state)) == initial_correct

    assert len(moves) <= initial_moves

    assert score <= initial_score + 1e-10

    assert len(moves) <= p.max_cmds

    commands_saved = (
        initial_moves - len(moves)
    )

    reduction = (
        100 * commands_saved / initial_moves
        if initial_moves else 0
    )

    report = {
        "version": version,
        "phase": "command_optimization",
        "case": case,
        "seed": seed,
        "correct": initial_correct,
        "total": int(p.n),
        "starting_moves": initial_moves,
        "moves": len(moves),
        "commands_saved": commands_saved,
        "reduction_percent": reduction,
        "starting_fitness": initial_score,
        "fitness": float(score),
        "fitness_improvement": (
            initial_score - float(score)
        ),
        "same_final_configuration": True,
        "elapsed_seconds": (
            perf_counter() - started
        ),
        "stats": {
            k: int(v)
            for k, v in stats.items()
        },
        "esa_verified": True
    }

    save516_optimized(
        version, p, case,
        moves, state, score
    )

    report_path = (
        OUTPUTS[version]
        / case
        / "COMMAND_OPTIMIZATION_REPORT.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== OPTIMIZATION RESULT ===")
    print(json.dumps(report, indent=2))

    print("ESA VERIFICATION: PASSED")

    return report


# ============================================================
# 4. RUN BOTH VERSIONS
# ============================================================

results516p5 = []

print("\n=== PHASE 5 COMMAND OPTIMIZATION ===")

try:

    for version in ["V516", "V515"]:

        for case in CASES:

            try:

                result = run_command_optimization(
                    version,
                    case,
                    SEED516P5
                )

                results516p5.append(result)

            except Exception as e:

                print(
                    "CASE ERROR:",
                    version,
                    case,
                    type(e).__name__,
                    str(e),
                    flush=True
                )

finally:

    optimizer.save_best = original_save

    for name, value in original_settings.items():

        setattr(
            optimizer,
            name,
            value
        )


# ============================================================
# 5. FINAL SUMMARY
# ============================================================

summary = WORK / (
    "V516_COMMAND_OPTIMIZATION_SUMMARY.json"
)

summary.write_text(
    json.dumps(results516p5, indent=2)
)

print("\n=== PHASE 5 FINAL SUMMARY ===")

for r in results516p5:

    print(
        r["version"],
        r["case"],
        f'{r["correct"]}/{r["total"]}',
        "| Commands:",
        f'{r["starting_moves"]}->{r["moves"]}',
        "| Saved:", r["commands_saved"],
        "| Reduction:",
        f'{r["reduction_percent"]:.2f}%',
        "| Fitness:", r["fitness"],
        "| ESA: PASSED"
    )

print(
    "\nTotal commands saved:",
    sum(
        r["commands_saved"]
        for r in results516p5
    )
)

print("Verified:", len(results516p5), "/ 6")

print("Summary:", summary)

print("=== PHASE 5 COMPLETED ===")