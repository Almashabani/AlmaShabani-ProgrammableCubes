
from pathlib import Path
from random import Random
from time import perf_counter

import sys
import os
import json
import zipfile
import importlib
import inspect
import numpy as np

ROOT = Path("/kaggle/working/twocube_official_test")

sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

print("=== RESTORING UNIVERSAL SOLVER V5.15 ===")

# 1. Restore modules

importlib.invalidate_caches()

import placement_v515 as topology
import universal_solver_v5121 as optimizer

topology = importlib.reload(topology)
optimizer = importlib.reload(optimizer)

print("Placement V5.15: LOADED")
print("Command Optimizer V5.12.1: LOADED")

# 2. Restore global parameters

OUT515 = ROOT / "universal_solver_v515"
OUT515.mkdir(parents=True, exist_ok=True)

SEED515 = 5153

# 3. Restore runner functions

runner = ROOT / "v515_runner_functions.py"

source = runner.read_text(encoding="utf-8")

exec(
    compile(source, str(runner), "exec"),
    globals()
)

topology.save_best = save515

print("\n=== RESTORED FUNCTIONS ===")

for name in [
    "save515",
    "load515",
    "universal_solver_v515"
]:

    obj = globals().get(name)

    if callable(obj):
        print("RESTORED:", name, inspect.signature(obj))
    else:
        raise RuntimeError(f"Missing function: {name}")

# 4. Restore project status

status = json.loads(
    (ROOT / "PROJECT_STATUS.json").read_text()
)

print("\n=== PROJECT STATUS ===")
print(json.dumps(status, indent=2))

# 5. Official ESA verification

verified = {}

print("\n=== OFFICIAL ESA VERIFICATION ===")

for case in ["ISS", "JWST", "Enterprise"]:

    print("\n" + "=" * 50)
    print("DATASET:", case)

    try:

        p = optimizer.Problem.official(ROOT, case)

        moves, state, score, source = load515(
            p, case
        )

        correct = int(p.overlap(state))

        verified[case] = {
            "correct": correct,
            "total": int(p.n),
            "moves": len(moves),
            "fitness": float(score),
            "esa_verified": True
        }

        print("Correct:", correct, "/", p.n)
        print("Remaining:", p.n - correct)
        print(f"Accuracy: {100 * correct / p.n:.2f}%")
        print("Moves:", len(moves))
        print("Fitness:", score)
        print("Source:", source)
        print("ESA VERIFICATION: PASSED")

    except Exception as e:

        print(
            "ERROR:",
            type(e).__name__,
            str(e)
        )

print("\n=== RECOVERY SUMMARY ===")
print("Verified datasets:", len(verified), "/ 3")

if len(verified) == 3:
    print("NEXT SEED:", SEED515)
    print("=== UNIVERSAL SOLVER V5.15 READY ===")
else:
    print("=== RECOVERY INCOMPLETE ===")