
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.17
# FULL INTEGRATED TEST - ALL DATASETS
# ============================================================

from pathlib import Path
from time import perf_counter

import json
import zipfile
import os
import sys

ROOT = Path("/kaggle/working/twocube_official_test")
WORK = Path("/kaggle/working")

sys.path.insert(0, str(ROOT))

from universal_solver_v517 import universal_solver

CASES = ["ISS", "JWST", "Enterprise"]

SEED517 = 5171

OUT517 = ROOT / "universal_solver_v517"

OUT517.mkdir(parents=True, exist_ok=True)

results517 = []
errors517 = []

started = perf_counter()

summary_path = WORK / "V517_FULL_TEST_SUMMARY.json"

print("=== V5.17 FULL INTEGRATED TEST ===")
print("Datasets:", CASES)
print("Seed:", SEED517)
print("Historical checkpoints: DISABLED")


# ============================================================
# 1. SAVE PROGRESS AFTER EACH DATASET
# ============================================================

def save_progress517():

    summary = {
        "version": "V5.17",
        "seed": SEED517,
        "results": results517,
        "errors": errors517,
        "elapsed_seconds": perf_counter() - started
    }

    temp = summary_path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(summary, indent=2)
    )

    os.replace(temp, summary_path)

    backup = WORK / "V517_FULL_TEST_BACKUP.zip"

    temp_zip = WORK / "V517_FULL_TEST_BACKUP.tmp"

    with zipfile.ZipFile(
        temp_zip,
        "w",
        zipfile.ZIP_DEFLATED
    ) as z:

        z.write(
            ROOT / "universal_solver_v517.py",
            "universal_solver_v517.py"
        )

        z.write(
            summary_path,
            summary_path.name
        )

        for file in OUT517.rglob("*"):

            if file.is_file() and file.suffix != ".tmp":

                z.write(
                    file,
                    file.relative_to(ROOT)
                )

    os.replace(temp_zip, backup)

    print("Progress saved:", backup, flush=True)


# ============================================================
# 2. RUN THE SAME SOLVER FOR EVERY DATASET
# ============================================================

for case in CASES:

    try:

        result = universal_solver(
            case=case,
            seed=SEED517,
            root=ROOT,
            output_dir=OUT517,
            time_scale=1.0,
            max_rounds=3,
            command_optimization=True
        )

        assert result["esa_verified"]

        assert not result[
            "historical_checkpoint_used"
        ]

        assert result["moves"] <= result[
            "max_commands"
        ]

        results517.append(result)

        save_progress517()

    except Exception as e:

        error = {
            "case": case,
            "type": type(e).__name__,
            "message": str(e)
        }

        errors517.append(error)

        print("CASE ERROR:", error, flush=True)

        save_progress517()


# ============================================================
# 3. FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("V5.17 FULL TEST - FINAL SUMMARY")
print("=" * 60)

for r in results517:

    print(
        r["case"],
        f'{r["correct"]}/{r["total"]}',
        "| Accuracy:",
        f'{r["accuracy"]:.2f}%',
        "| Moves:", r["moves"],
        "| Fitness:", r["fitness"],
        "| Gained:", r["cubes_gained"],
        "| Time:",
        round(r["elapsed_seconds"], 2),
        "| ESA: PASSED"
    )

total_correct = sum(
    r["correct"] for r in results517
)

total_cubes = sum(
    r["total"] for r in results517
)

total_initial = sum(
    r["initial_correct"] for r in results517
)

total_moves = sum(
    r["moves"] for r in results517
)

print("\n=== OVERALL RESULTS ===")

print("Total correct:", total_correct, "/", total_cubes)

if total_cubes:

    print(
        "Overall accuracy:",
        round(100 * total_correct / total_cubes, 4),
        "%"
    )

print("Total cubes gained:", total_correct - total_initial)

print("Total commands:", total_moves)

print("Verified datasets:", len(results517), "/ 3")

print("Errors:", errors517)

print(
    "Total elapsed seconds:",
    round(perf_counter() - started, 2)
)

save_progress517()

print("Summary:", summary_path)

print("=== V5.17 FULL TEST COMPLETED ===")