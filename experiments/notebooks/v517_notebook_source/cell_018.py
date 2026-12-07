
from pathlib import Path
from universal_solver_v517 import universal_solver

ROOT = Path("/kaggle/working/twocube_official_test")

result517_test = universal_solver(
    case="ISS",
    seed=5171,
    output_dir=ROOT / "v517_smoke_test",
    time_scale=0.25,
    max_rounds=1,
    command_optimization=True
)

print("\n=== V5.17 SMOKE TEST SUMMARY ===")

print("Correct:",
      result517_test["correct"],
      "/",
      result517_test["total"])

print("Accuracy:", result517_test["accuracy"])
print("Moves:", result517_test["moves"])
print("Fitness:", result517_test["fitness"])

print("Statistics:", result517_test["stats"])

print("Elapsed seconds:",
      result517_test["elapsed_seconds"])

print("ESA verified:",
      result517_test["esa_verified"])

print("Historical checkpoint used:",
      result517_test["historical_checkpoint_used"])

print("=== SMOKE TEST COMPLETED ===")