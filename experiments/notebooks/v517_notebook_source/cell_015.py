
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.17
# STEP 1 - INTEGRATION ANALYSIS
# ============================================================

from pathlib import Path
import inspect
import ast
import sys

ROOT = Path("/kaggle/working/twocube_official_test")

sys.path.insert(0, str(ROOT))

import cube_core as core
import route_planner as route
import coupled_planner as coupled
import placement_v515 as topology
import universal_solver_v5121 as optimizer

print("=== V5.17 INTEGRATION ANALYSIS ===")


# ------------------------------------------------------------
# 1. CHECK REQUIRED MODULES
# ------------------------------------------------------------

modules = [
    "cube_core.py",
    "route_planner.py",
    "coupled_planner.py",
    "placement_v515.py",
    "universal_solver_v5121.py",
    "RUN_OFFICIAL_TRO.py",
    "v515_runner_functions.py",
    "v516_all_runner_functions.py"
]

print("\n=== REQUIRED MODULES ===")

for name in modules:

    path = ROOT / name

    print(
        name,
        "FOUND" if path.exists() else "MISSING"
    )


# ------------------------------------------------------------
# 2. TOPOLOGY ENGINE FUNCTIONS
# ------------------------------------------------------------

print("\n=== TOPOLOGY ENGINE FUNCTIONS ===")

for name, obj in inspect.getmembers(
    topology, inspect.isfunction
):

    if obj.__module__ == topology.__name__:

        print(
            name,
            inspect.signature(obj)
        )


# ------------------------------------------------------------
# 3. CORE PLACEMENT FUNCTIONS
# ------------------------------------------------------------

wanted = [
    "placement_round",
    "apply_profile515",
    "select_targets",
    "select_helpers",
    "save_best",
    "verify"
]

for name in wanted:

    obj = getattr(topology, name, None)

    if callable(obj):

        print("\n" + "=" * 60)
        print("FUNCTION:", name)
        print("=" * 60)

        print(inspect.getsource(obj))


# ------------------------------------------------------------
# 4. ORIGINAL V5.15 RUNNER
# ------------------------------------------------------------

runner_path = ROOT / "v515_runner_functions.py"

print("\n=== ORIGINAL V5.15 RUNNER ===")

source = runner_path.read_text(
    encoding="utf-8"
)

tree = ast.parse(source)

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        if node.name == "universal_solver_v515":

            print(
                ast.get_source_segment(
                    source, node
                )
            )


# ------------------------------------------------------------
# 5. PROFILE SETTINGS
# ------------------------------------------------------------

print("\n=== TOPOLOGY PROFILES ===")

for profile in topology.PROFILES515:

    print(profile)


# ------------------------------------------------------------
# 6. COMMAND OPTIMIZER
# ------------------------------------------------------------

print("\n=== COMMAND OPTIMIZER SETTINGS ===")

for name in [
    "SECONDS_PER_CASE",
    "SECONDS_PER_SEARCH",
    "MAX_WINDOWS",
    "MAX_ACTIVE_CUBES",
    "WINDOW_SIZES"
]:

    print(
        name,
        "=",
        getattr(optimizer, name, "MISSING")
    )


# ------------------------------------------------------------
# 7. PROBLEM LOADER
# ------------------------------------------------------------

print("\n=== PROBLEM LOADER ===")

print(
    inspect.getsource(
        core.Problem.official
    )
)


# ------------------------------------------------------------
# 8. BACKUP CHECK
# ------------------------------------------------------------

backup = Path(
    "/kaggle/working/"
    "ESA_UNIVERSAL_V516_FULL_BACKUP.zip"
)

print("\n=== BACKUP CHECK ===")

print("Exists:", backup.exists())

if backup.exists():

    print(
        "Size KB:",
        round(backup.stat().st_size / 1024, 2)
    )

print("\n=== V5.17 INTEGRATION ANALYSIS COMPLETED ===")