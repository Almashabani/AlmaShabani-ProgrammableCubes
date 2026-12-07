
from pathlib import Path
import inspect
import ast

import universal_solver_v5121 as optimizer

ROOT = Path("/kaggle/working/twocube_official_test")

print("=== V5.16 PHASE 5 - COMMAND OPTIMIZATION ===")

path = ROOT / "universal_solver_v5121.py"

source = path.read_text(encoding="utf-8")
tree = ast.parse(source)

print("\n=== AVAILABLE FUNCTIONS ===")

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        print(
            node.name,
            "(" + ast.unparse(node.args) + ")"
        )

print("\n=== OPTIMIZATION FUNCTIONS SOURCE ===")

keywords = [
    "optim",
    "cycle",
    "short",
    "prun",
    "remov",
    "cancel",
    "window",
    "compress",
    "simplif",
    "reduc",
    "rewrit"
]

for node in tree.body:

    if not isinstance(node, ast.FunctionDef):
        continue

    if any(
        keyword in node.name.lower()
        for keyword in keywords
    ):

        print("\n" + "=" * 60)
        print("FUNCTION:", node.name)
        print("=" * 60)

        print(
            ast.get_source_segment(source, node)
        )

print("\n=== CURRENT V5.16 CHECKPOINTS ===")

for case in ["ISS", "JWST", "Enterprise"]:

    path = (
        ROOT
        / "universal_solver_v516_pair_repair"
        / case
        / "best_moves.npy"
    )

    print(
        case,
        "FOUND" if path.exists() else "MISSING"
    )

print("\n=== COMMAND OPTIMIZER ANALYSIS COMPLETED ===")