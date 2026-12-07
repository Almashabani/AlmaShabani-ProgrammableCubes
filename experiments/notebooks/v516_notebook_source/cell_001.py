from pathlib import Path

print("=== ESA V5.15 RECOVERY CHECK ===")

backup_name = "ESA_UNIVERSAL_V515_FULL_BACKUP.zip"

found = []

for root in ["/kaggle/input", "/kaggle/working"]:

    print("\nSearching:", root)

    for file in Path(root).rglob(backup_name):

        found.append(file)

        print("BACKUP FOUND:", file)
        print("Size:", file.stat().st_size, "bytes")

print("\n=== EXISTING MODULES ===")

root = Path("/kaggle/working/twocube_official_test")

for name in [
    "cube_core.py",
    "route_planner.py",
    "placement_v514.py",
    "placement_v515.py",
    "universal_solver_v5121.py",
    "v515_runner_functions.py",
    "PROJECT_STATUS.json"
]:

    path = root / name

    print(
        name,
        "FOUND" if path.exists() else "MISSING"
    )

print("\nTotal backups found:", len(found))

print("=== RECOVERY CHECK COMPLETED ===")