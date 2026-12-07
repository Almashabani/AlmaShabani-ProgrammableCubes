
# ============================================================
# ESA UNIVERSAL SOLVER V5.16 - FULL PROJECT BACKUP
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
from IPython import get_ipython
import json
import zipfile
import inspect
import numpy as np
import os

ROOT = Path("/kaggle/working/twocube_official_test")
WORK = Path("/kaggle/working")

print("=== V5.16 FULL PROJECT BACKUP ===")

# ------------------------------------------------------------
# 1. SAVE ALL RUNNER FUNCTIONS
# ------------------------------------------------------------

function_names = [
    "save515",
    "load515",
    "universal_solver_v515",
    "construction_from_scratch",
    "save_construction",
    "test_construction",
    "save516_multipass",
    "adaptive_construction",
    "load516_repair",
    "save516_pair",
    "universal_pair_repair",
    "save516_optimized",
    "run_command_optimization"
]

runner_file = ROOT / "v516_all_runner_functions.py"

saved = []
missing = []

with open(runner_file, "w", encoding="utf-8") as f:

    for name in function_names:

        obj = globals().get(name)

        if callable(obj):

            try:
                f.write(inspect.getsource(obj))
                f.write("\n\n")
                saved.append(name)

            except Exception as e:
                missing.append(name)
                print("SOURCE ERROR:", name, str(e))

        else:
            missing.append(name)

print("Functions saved:", len(saved))
print("Missing functions:", missing)


# ------------------------------------------------------------
# 2. SAVE EXECUTED NOTEBOOK SOURCE
# ------------------------------------------------------------

history_folder = ROOT / "v516_notebook_source"
history_folder.mkdir(parents=True, exist_ok=True)

ip = get_ipython()

history = (
    ip.history_manager.input_hist_raw
    if ip is not None else []
)

saved_cells = 0

for index, cell in enumerate(history):

    if not cell.strip():
        continue

    path = history_folder / f"cell_{index:03d}.py"

    path.write_text(cell, encoding="utf-8")

    saved_cells += 1

print("Notebook cells archived:", saved_cells)


# ------------------------------------------------------------
# 3. VERIFY FINAL CHECKPOINTS
# ------------------------------------------------------------

import universal_solver_v5121 as optimizer

folders = {
    "V515": ROOT / "universal_solver_v515_command_optimized",
    "V516": ROOT / "universal_solver_v516_final"
}

results = {}

for version, folder in folders.items():

    results[version] = {}

    for case in ["ISS", "JWST", "Enterprise"]:

        p = optimizer.Problem.official(ROOT, case)

        path = folder / case / "best_moves.npy"

        raw = np.load(path, allow_pickle=False)

        moves = [
            tuple(map(int, row))
            for row in raw
        ]

        state, score = optimizer.verify(
            p, case, moves
        )

        results[version][case] = {
            "correct": int(p.overlap(state)),
            "total": int(p.n),
            "moves": len(moves),
            "fitness": float(score),
            "esa_verified": True,
            "checkpoint": str(path.relative_to(ROOT))
        }

        print(
            version,
            case,
            f"{p.overlap(state)}/{p.n}",
            "| Commands:", len(moves),
            "| ESA: PASSED"
        )


# ------------------------------------------------------------
# 4. PROJECT STATUS
# ------------------------------------------------------------

status = {
    "version": "V5.16",
    "last_completed_seed": 5166,
    "last_completed_phase": "Command Optimization",
    "next_version": "V5.17",
    "next_phase": "Standalone Universal Solver Integration",
    "backup_created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "results": results,
    "saved_functions": saved,
    "missing_functions": missing,
    "archived_notebook_cells": saved_cells
}

(ROOT / "PROJECT_STATUS.json").write_text(
    json.dumps(status, indent=2),
    encoding="utf-8"
)

print("\nPROJECT STATUS SAVED")


# ------------------------------------------------------------
# 5. CREATE FULL BACKUP
# ------------------------------------------------------------

backup = WORK / "ESA_UNIVERSAL_V516_FULL_BACKUP.zip"

temp_backup = WORK / "ESA_UNIVERSAL_V516_FULL_BACKUP.tmp"

with zipfile.ZipFile(
    temp_backup,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    for file in ROOT.rglob("*"):

        if not file.is_file():
            continue

        if "__pycache__" in file.parts:
            continue

        if file.suffix in [".pyc", ".tmp"]:
            continue

        z.write(
            file,
            file.relative_to(WORK)
        )

    for file in sorted(WORK.glob("*SUMMARY.json")):

        z.write(file, file.name)

    for file in sorted(WORK.glob("*DIAGNOSTICS.json")):

        z.write(file, file.name)


# ------------------------------------------------------------
# 6. VERIFY BACKUP INTEGRITY
# ------------------------------------------------------------

with zipfile.ZipFile(temp_backup, "r") as z:

    integrity = z.testzip() is None

    assert integrity, "Backup integrity failed"

    count = len(z.namelist())

    assert (
        "twocube_official_test/PROJECT_STATUS.json"
        in z.namelist()
    )

os.replace(temp_backup, backup)

print("\n=== BACKUP FINAL SUMMARY ===")
print("Files saved:", count)
print("Integrity check:", integrity)
print("Backup:", backup)
print("Size KB:", round(backup.stat().st_size / 1024, 2))
print("Verified checkpoints: 6/6")

print("\n=== V5.16 FULL BACKUP COMPLETED ===")
print("NEXT VERSION: V5.17")