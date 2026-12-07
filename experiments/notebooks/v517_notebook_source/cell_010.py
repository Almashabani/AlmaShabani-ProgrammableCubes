
from pathlib import Path
import inspect
import coupled_planner as coupled

print("=== V5.16 PHASE 4 - PAIR REPAIR ANALYSIS ===")

print("\n=== PAIR RESULT ===")
print(inspect.getsource(coupled.PairResult))

print("\n=== CANDIDATE PAIRS ===")
print(inspect.getsource(coupled._candidate_pairs))

print("\n=== PAIR ROUTE ===")
print(inspect.getsource(coupled._pair_route))

print("\n=== PAIR REPAIR ===")
print(inspect.getsource(coupled.pair_repair))

print("\n=== COORDINATED RESULT ===")
print(inspect.getsource(coupled.CoordinatedResult))

print("\n=== COORDINATED SOLVE ===")
print(inspect.getsource(coupled.coordinated_solve))

print("\n=== ANALYSIS COMPLETED ===")