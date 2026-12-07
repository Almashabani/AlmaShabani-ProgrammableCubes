from pathlib import Path
import zipfile

WORK = Path("/kaggle/working")

print("=== RESTORING ESA UNIVERSAL V5.15 ===")

backups = list(
    Path("/kaggle/input").rglob(
        "ESA_UNIVERSAL_V515_FULL_BACKUP.zip"
    )
)

if not backups:
    raise FileNotFoundError(
        "Backup not found. Add saved notebook as Input."
    )

backup = backups[0]

print("BACKUP FOUND:", backup)

with zipfile.ZipFile(backup, "r") as z:

    if z.testzip() is not None:
        raise RuntimeError("Corrupted backup")

    print("Integrity check: PASSED")

    z.extractall(WORK)

    print("Files restored:", len(z.namelist()))

ROOT = WORK / "twocube_official_test"

print("\n=== RESTORED MODULES ===")

for name in [
    "cube_core.py",
    "route_planner.py",
    "placement_v514.py",
    "placement_v515.py",
    "universal_solver_v5121.py",
    "v515_runner_functions.py",
    "PROJECT_STATUS.json"
]:

    print(
        name,
        "RESTORED" if (ROOT / name).exists()
        else "MISSING"
    )

print("\n=== RESTORED CHECKPOINTS ===")

for case in ["ISS", "JWST", "Enterprise"]:

    path = (
        ROOT / "universal_solver_v515"
        / case / "best_moves.npy"
    )

    print(
        case,
        "RESTORED" if path.exists()
        else "MISSING"
    )

print("\n=== RECOVERY COMPLETED ===")