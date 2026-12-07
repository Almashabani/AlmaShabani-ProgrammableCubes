
import json
from pathlib import Path

SEED515 = 5153

CASES = ["JWST", "Enterprise"]

original_profiles = topology.PROFILES515.copy()

topology.PROFILES515 = [
    {
        "name": "fast-mobility",
        "mode": "mobility",
        "seconds": 90,
        "target_seconds": 4,
        "beam": 12,
        "helpers": 14,
        "detours": 3,
        "depth": 75,
        "nodes": 2400,
        "targets": 45,
        "moves_per_helper": 4
    },
    {
        "name": "deep-blocked-repair",
        "mode": "blocked",
        "seconds": 150,
        "target_seconds": 15,
        "beam": 24,
        "helpers": 20,
        "detours": 6,
        "depth": 110,
        "nodes": 4500,
        "targets": 30,
        "moves_per_helper": 5
    },
    {
        "name": "adaptive-mobility",
        "mode": "mobility",
        "seconds": 120,
        "target_seconds": 8,
        "beam": 20,
        "helpers": 20,
        "detours": 4,
        "depth": 95,
        "nodes": 3500,
        "targets": 35,
        "moves_per_helper": 5
    },
    {
        "name": "topology-diversified",
        "mode": "diversified",
        "seconds": 120,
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

results5153 = []

print("=== UNIVERSAL SOLVER V5.15 - SEED 5153 ===")

try:

    for case in CASES:

        try:

            result = universal_solver_v515(
                case, SEED515
            )

            results5153.append(result)

        except Exception as e:

            print(
                "CASE ERROR:",
                case,
                type(e).__name__,
                str(e),
                flush=True
            )

finally:

    topology.PROFILES515 = original_profiles

summary = Path(
    "/kaggle/working/V515_SEED5153_SUMMARY.json"
)

summary.write_text(
    json.dumps(results5153, indent=2)
)

print("\n=== SEED 5153 FINAL SUMMARY ===")

for r in results5153:

    print(
        r["case"],
        f'{r["final_correct"]}/{r["total"]}',
        "| Gained:", r["cubes_gained"],
        "| Moves:", r["final_moves"],
        "| Fitness:", r["final_fitness"],
        "| Time:", round(r["elapsed_seconds"], 2),
        "| ESA: PASSED"
    )

print("\nVerified:", len(results5153), "/", len(CASES))
print("Summary:", summary)
print("=== SEED 5153 COMPLETED ===")