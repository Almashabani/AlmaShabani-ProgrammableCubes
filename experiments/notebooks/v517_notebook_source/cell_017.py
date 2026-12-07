from pathlib import Path
import sys
import importlib
import py_compile

ROOT = Path("/kaggle/working/twocube_official_test")

sys.path.insert(0, str(ROOT))

module_path = ROOT / "universal_solver_v517.py"

print("=== V5.17 MODULE VALIDATION ===")

py_compile.compile(
    str(module_path),
    doraise=True
)

print("Python syntax: PASSED")

importlib.invalidate_caches()

import universal_solver_v517 as solver517

solver517 = importlib.reload(solver517)

print("Module import: PASSED")

print(
    "Universal solver:",
    callable(solver517.universal_solver)
)

print("Module size:", module_path.stat().st_size)

print("=== V5.17 READY FOR TESTING ===")