# ESA SpOC3 - Programmable Cubes

## Universal Hybrid Optimization Solver

**Author:** Arlind Shabani

**University:** University of Prishtina - FIEK

**Course:** Design and Analysis of Algorithms

## Project Overview

This project addresses the Programmable Cubes
optimization problem from the European Space
Agency's Space Optimization Competition (SpOC3).

The objective is to transform an initial
three-dimensional cube configuration into a
target configuration while respecting movement,
collision, connectivity and command constraints.

The solver combines graph algorithms and
heuristic optimization techniques to maximize
correctly positioned cubes and minimize commands.

## Algorithms

- Greedy Construction
- Breadth-First Search (BFS)
- Tarjan Articulation Point Detection
- Beam Search
- Macro Route Planning
- Coordinated Cube Repair
- Iterated Local Search (ILS)
- Adaptive Perturbation
- Elite Population Search
- Dynamic Helper Transport
- Neutral State Exploration
- Persistent Elite Exploration
- Diversified Target Selection
- Exact Loop Erasure
- Local Path Replacement

## Universal Architecture

The solver reads cube positions, cube types,
target configurations and command limits from
the problem datasets.

The optimization logic is shared across
different problem sizes.

The final results were obtained through
incremental optimization of verified checkpoints,
rather than one execution from scratch.

## Final Results

| Dataset | Correct | Commands | Fitness |
|---------|---------|----------|---------|
| ISS | 148/148 | 485 | -0.989450323339 |
| JWST | 608/643 | 4551 | -0.908323755556 |
| Enterprise | 1446/1472 | 9938 | -0.962804444444 |

- Total cubes: 2263
- Correct cubes: 2202
- Total commands: 14974
- Overall accuracy: 97.304463%
- Mean fitness: -0.953526174446
- ESA evaluator verification: ALL PASSED

Mean fitness is an internal aggregate metric,
not the official competition ranking score.

## Installation and execution

```bash
python -m pip install -r requirements.txt
python verify_results.py
python main.py --case ISS --mode fresh
python main.py --case JWST --mode refine --seconds 60
python main.py --case ISS --mode compress --seconds 30
```

`solver/` contains the active implementation; `experiments/` preserves historical code and checkpoints; `problems/` contains specifications and input arrays; `results/` contains published records; `reports/` contains historical metrics; `docs/` contains documentation. New CLI runs write to the ignored `runs/` directory. See `docs/USER_GUIDE.md`.

## Complexity

BFS and Tarjan have O(V + E) graph traversal
complexity and O(V) auxiliary space.

Exact Loop Erasure requires O(MN) state
processing and storage in the implemented
full-state representation.

The complete hybrid solver depends on the
number of iterations, candidate evaluations,
graph searches, perturbations and replay costs.

See docs/ALGORITHMIC_ANALYSIS.md for details.

## Limitations

- Global optimality is not guaranteed.
- Search uses time and iteration budgets.
- The published records were obtained incrementally; fresh construction is also available.
- Results were verified in Kaggle and re-verified on Linux after reorganizing the repository.
- See docs/PORTABILITY_TESTS.md for tests performed on this reorganized export.
- The official leaderboard position is not confirmed.

## Original Challenge

https://optimize.esa.int/challenge/spoc-3-programmable-cubes/

Original challenge datasets and evaluator remain
subject to their respective licensing terms.
