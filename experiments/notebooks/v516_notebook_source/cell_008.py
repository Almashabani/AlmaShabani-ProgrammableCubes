
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.16
# PHASE 3 - TOPOLOGY-AWARE ADAPTIVE REPAIR
# ============================================================

from pathlib import Path
from time import perf_counter
from random import Random

import json
import os
import zipfile
import inspect
import numpy as np

import placement_v515 as topology
import universal_solver_v5121 as optimizer

ROOT = Path("/kaggle/working/twocube_official_test")

SOURCE516P3 = ROOT / "universal_solver_v516_multipass"

OUT516P3 = ROOT / "universal_solver_v516_repair"

OUT516P3.mkdir(parents=True, exist_ok=True)

SEED516P3 = 5163

CASES = ["ISS", "JWST", "Enterprise"]


# ============================================================
# 1. LOAD ONLY V5.16 GENERATED SOLUTIONS
# ============================================================

def load516_repair(p, case):

    candidates = [
        OUT516P3 / case / "best_moves.npy",
        SOURCE516P3 / case / "best_moves.npy"
    ]

    best = None

    for path in candidates:

        if not path.exists():
            continue

        raw = np.load(path, allow_pickle=False)

        moves = [
            tuple(map(int, row))
            for row in raw
        ]

        state, score = optimizer.verify(
            p, case, moves
        )

        correct = int(p.overlap(state))

        if best is None or (
            correct >= best[4]
            and score < best[2]
        ):

            best = (
                moves,
                state,
                score,
                path,
                correct
            )

    if best is None:

        raise FileNotFoundError(
            f"No V5.16 solution found for {case}"
        )

    print(
        "V5.16 source:",
        best[3],
        flush=True
    )

    return best[:4]


# ============================================================
# 2. ISOLATE ORIGINAL V5.15 RUNNER
# ============================================================

runner_path = ROOT / "v515_runner_functions.py"

source = runner_path.read_text(encoding="utf-8")

# Change backup names to avoid overwriting V5.15 ZIPs.

source = source.replace(
    "V515_",
    "V516_REPAIR_"
)

source = source.replace(
    '"universal_solver_v515"',
    '"universal_solver_v516_repair"'
)

source = source.replace(
    "'universal_solver_v515'",
    "'universal_solver_v516_repair'"
)

repair_env = dict(globals())

repair_env.update({
    "ROOT": ROOT,
    "OUT515": OUT516P3,
    "SEED515": SEED516P3,
    "topology": topology,
    "optimizer": optimizer
})

exec(
    compile(
        source,
        str(runner_path),
        "exec"
    ),
    repair_env
)

# Replace historical checkpoint loader.

repair_env["load515"] = load516_repair

repair_solver = repair_env[
    "universal_solver_v515"
]

repair_save = repair_env["save515"]

print("Repair runner: LOADED")
print("V5.16 source:", SOURCE516P3)
print("V5.16 output:", OUT516P3)
print("Historical V5.15 loader: DISABLED")


# ============================================================
# 3. PRE-FLIGHT VERIFICATION
# ============================================================

baseline516 = {}

print("\n=== V5.16 REPAIR BASELINES ===")

for case in CASES:

    p = optimizer.Problem.official(
        ROOT, case
    )

    moves, state, score, path = (
        load516_repair(p, case)
    )

    assert (
        path.is_relative_to(SOURCE516P3)
        or path.is_relative_to(OUT516P3)
    )

    baseline516[case] = {
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(score)
    }

    print(
        case,
        f"{p.overlap(state)}/{p.n}",
        "| Moves:", len(moves),
        "| Fitness:", score,
        "| ESA: PASSED"
    )


# ============================================================
# 4. ADAPTIVE TOPOLOGY SEARCH
# ============================================================

original_save = topology.save_best
original_profiles = topology.PROFILES515.copy()

results516p3 = []

print("\n=== V5.16 TOPOLOGY-AWARE REPAIR ===")

try:

    topology.save_best = repair_save

    for case in CASES:

        p = optimizer.Problem.official(
            ROOT, case
        )

        # Adaptive budget based only on cube count.

        budget = min(
            180.0,
            max(45.0, 30.0 + p.n * 0.10)
        )

        topology.PROFILES515 = [
            {
                "name": "mobility-repair",
                "mode": "mobility",
                "seconds": budget,
                "target_seconds": 5,
                "beam": 16,
                "helpers": 16,
                "detours": 4,
                "depth": 80,
                "nodes": 2800,
                "targets": 45,
                "moves_per_helper": 4
            },
            {
                "name": "blocked-repair",
                "mode": "blocked",
                "seconds": budget,
                "target_seconds": 10,
                "beam": 24,
                "helpers": 20,
                "detours": 6,
                "depth": 100,
                "nodes": 4000,
                "targets": 35,
                "moves_per_helper": 5
            },
            {
                "name": "diversified-repair",
                "mode": "diversified",
                "seconds": budget,
                "target_seconds": 8,
                "beam": 28,
                "helpers": 22,
                "detours": 5,
                "depth": 100,
                "nodes": 4000,
                "targets": 40,
                "moves_per_helper": 5
            }
        ]

        print("\n" + "=" * 60)
        print("V5.16 PHASE 3:", case)
        print("Seed:", SEED516P3)
        print("Cubes:", p.n)
        print("Budget per profile:", budget)
        print("Historical checkpoint used: NO")

        started = perf_counter()

        try:

            result = repair_solver(
                case, SEED516P3
            )

            # Read and verify newly generated checkpoint.

            path = (
                OUT516P3 / case / "best_moves.npy"
            )

            raw = np.load(
                path, allow_pickle=False
            )

            moves = [
                tuple(map(int, row))
                for row in raw
            ]

            state, score = optimizer.verify(
                p, case, moves
            )

            correct = int(p.overlap(state))

            assert correct >= (
                baseline516[case]["correct"]
            )

            assert score <= (
                baseline516[case]["fitness"] + 1e-10
            )

            assert len(moves) <= p.max_cmds

            report = {
                "version": "V5.16",
                "phase": "topology_repair",
                "case": case,
                "seed": SEED516P3,
                "historical_checkpoint_used": False,
                "initial_correct": int(
                    p.overlap(p.initial)
                ),
                "starting_correct": baseline516[
                    case
                ]["correct"],
                "correct": correct,
                "total": int(p.n),
                "cubes_gained_phase3": (
                    correct -
                    baseline516[case]["correct"]
                ),
                "remaining": int(p.n) - correct,
                "accuracy": 100 * correct / p.n,
                "moves": len(moves),
                "fitness": float(score),
                "elapsed_seconds": (
                    perf_counter() - started
                ),
                "esa_verified": True
            }

            results516p3.append(report)

            report_path = (
                OUT516P3 / case /
                "V516_REPAIR_REPORT.json"
            )

            report_path.write_text(
                json.dumps(report, indent=2)
            )

            print("\n=== V5.16 REPAIR RESULT ===")
            print(json.dumps(report, indent=2))

        except Exception as e:

            print(
                "CASE ERROR:",
                case,
                type(e).__name__,
                str(e),
                flush=True
            )

finally:

    topology.save_best = original_save

    topology.PROFILES515 = original_profiles


# ============================================================
# 5. FINAL SUMMARY
# ============================================================

summary = Path(
    "/kaggle/working/V516_REPAIR_SUMMARY.json"
)

summary.write_text(
    json.dumps(results516p3, indent=2)
)

print("\n=== V5.16 PHASE 3 FINAL SUMMARY ===")

for r in results516p3:

    print(
        r["case"],
        f'{r["correct"]}/{r["total"]}',
        "| Phase 3 gained:",
        r["cubes_gained_phase3"],
        "| Moves:", r["moves"],
        "| Fitness:", r["fitness"],
        "| Time:", round(r["elapsed_seconds"], 2),
        "| Historical checkpoint: NO",
        "| ESA: PASSED"
    )

print("Verified:", len(results516p3), "/", len(CASES))
print("Summary:", summary)
print("=== V5.16 PHASE 3 COMPLETED ===")