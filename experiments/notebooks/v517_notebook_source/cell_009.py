
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.16
# PHASE 3B - ADAPTIVE REPAIR CONTINUATION
# ============================================================

from pathlib import Path
from time import perf_counter

import json
import numpy as np

import placement_v515 as topology
import universal_solver_v5121 as optimizer

ROOT = Path("/kaggle/working/twocube_official_test")

SEED516B = 5164

CASES = ["ISS", "JWST", "Enterprise"]

OUT516P3 = ROOT / "universal_solver_v516_repair"

original_save = topology.save_best
original_profiles = topology.PROFILES515.copy()

results516b = []

# Update isolated runner seed.

repair_env["SEED515"] = SEED516B

print("=== V5.16 ADAPTIVE REPAIR CONTINUATION ===")

try:

    topology.save_best = repair_save

    for case in CASES:

        try:

            p = optimizer.Problem.official(ROOT, case)

            best, state, score, source = (
                load516_repair(p, case)
            )

            before_correct = int(p.overlap(state))
            before_score = float(score)
            before_moves = len(best)

            print("\n" + "=" * 60)
            print("V5.16 PHASE 3B:", case)
            print("=" * 60)

            print("Source:", source)
            print("Seed:", SEED516B)
            print("Starting:", before_correct, "/", p.n)
            print("Moves:", before_moves)
            print("Fitness:", before_score)

            assert source.is_relative_to(OUT516P3)

            if before_correct == p.n:

                print("All cubes already correct.")
                continue

            # Same adaptive formula for every dataset.

            budget = min(
                360.0,
                max(60.0, 40.0 + p.n * 0.20)
            )

            print("Budget per profile:", budget)

            topology.PROFILES515 = [

                {
                    "name": "fast-mobility",
                    "mode": "mobility",
                    "seconds": budget,
                    "target_seconds": 5,
                    "beam": 12,
                    "helpers": 14,
                    "detours": 3,
                    "depth": 75,
                    "nodes": 2400,
                    "targets": 50,
                    "moves_per_helper": 4
                },

                {
                    "name": "adaptive-mobility",
                    "mode": "mobility",
                    "seconds": budget,
                    "target_seconds": 8,
                    "beam": 20,
                    "helpers": 20,
                    "detours": 5,
                    "depth": 95,
                    "nodes": 3500,
                    "targets": 45,
                    "moves_per_helper": 5
                },

                {
                    "name": "deep-blocked-repair",
                    "mode": "blocked",
                    "seconds": budget,
                    "target_seconds": 15,
                    "beam": 24,
                    "helpers": 22,
                    "detours": 6,
                    "depth": 110,
                    "nodes": 4500,
                    "targets": 35,
                    "moves_per_helper": 5
                },

                {
                    "name": "topology-diversified",
                    "mode": "diversified",
                    "seconds": budget,
                    "target_seconds": 8,
                    "beam": 28,
                    "helpers": 22,
                    "detours": 5,
                    "depth": 100,
                    "nodes": 4000,
                    "targets": 45,
                    "moves_per_helper": 5
                }
            ]

            started = perf_counter()

            repair_solver(case, SEED516B)

            # Load the newly generated V5.16 checkpoint.

            path = (
                OUT516P3 / case / "best_moves.npy"
            )

            raw = np.load(path, allow_pickle=False)

            moves = [
                tuple(map(int, row))
                for row in raw
            ]

            state, score = optimizer.verify(
                p, case, moves
            )

            correct = int(p.overlap(state))

            # Protect previously verified results.

            assert correct >= before_correct
            assert score <= before_score + 1e-10
            assert len(moves) <= p.max_cmds

            report = {

                "version": "V5.16",

                "phase": "adaptive_repair_continuation",

                "case": case,

                "seed": SEED516B,

                "historical_checkpoint_used": False,

                "initial_correct": int(
                    p.overlap(p.initial)
                ),

                "starting_correct": before_correct,

                "correct": correct,

                "total": int(p.n),

                "cubes_gained": (
                    correct - before_correct
                ),

                "remaining": int(p.n) - correct,

                "accuracy": 100 * correct / p.n,

                "starting_moves": before_moves,

                "moves": len(moves),

                "starting_fitness": before_score,

                "fitness": float(score),

                "elapsed_seconds": (
                    perf_counter() - started
                ),

                "esa_verified": True
            }

            results516b.append(report)

            report_path = (
                OUT516P3 / case /
                "V516_SEED5164_REPORT.json"
            )

            report_path.write_text(
                json.dumps(report, indent=2)
            )

            print("\n=== PHASE 3B RESULT ===")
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
# FINAL SUMMARY
# ============================================================

summary = Path(
    "/kaggle/working/V516_SEED5164_SUMMARY.json"
)

summary.write_text(
    json.dumps(results516b, indent=2)
)

print("\n=== V5.16 SEED 5164 FINAL SUMMARY ===")

for r in results516b:

    print(
        r["case"],
        f'{r["correct"]}/{r["total"]}',
        "| Gained:", r["cubes_gained"],
        "| Moves:", r["moves"],
        "| Fitness:", r["fitness"],
        "| Time:", round(r["elapsed_seconds"], 2),
        "| Historical checkpoint: NO",
        "| ESA: PASSED"
    )

print("Verified in this run:", len(results516b))
print("Summary:", summary)

print("=== SEED 5164 COMPLETED ===")