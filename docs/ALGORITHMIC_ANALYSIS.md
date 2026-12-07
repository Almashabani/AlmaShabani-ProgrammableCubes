# Algorithmic Analysis

## 1. Problem Representation

Each configuration contains N cube positions
in three-dimensional space.

Each cube also has a fixed type.

The objective is to maximize correctly placed
cube types and minimize the command sequence.

## 2. Fitness Function

R = 0.9 * (C / N) + 0.1 * (1 - M / Mmax)

F = -(R - f0) / (1 - f0)

Where:

- N: total number of cubes
- C: correctly positioned cubes
- M: executed commands
- Mmax: maximum permitted commands
- f0: initial normalization reference
- F: normalized fitness to minimize

## 3. Greedy Construction

Selects promising local moves according to
overlap, distance and structural criteria.

Greedy selection over K evaluated candidates
requires O(K) time.

Candidate generation and evaluation introduce
additional computational costs.

## 4. Breadth-First Search

Finds shortest legal routes in the defined
single-cube movement graph.

Time: O(V + E)
Auxiliary space: O(V)

These bounds assume constant-cost neighbor
processing. Actual legal-move generation
and occupancy construction add overhead.

## 5. Tarjan Articulation Points

Identifies cubes critical to graph connectivity.

Time: O(V + E)
Auxiliary space: O(V)

For the physical cube contact graph, each
vertex has at most six face-adjacent neighbors.

Therefore E <= 3N, giving linear graph
traversal complexity in N.

## 6. Beam Search

Retains a limited number of promising states.

For depth D, beam width W and branching B,
candidate generation is approximately O(DWB).

Sorting introduces additional logarithmic cost.
Full configuration evaluation and storage
must also be considered.

## 7. Iterated Local Search

The solver repeatedly perturbs a configuration
and reconstructs it using local graph searches.

Simplified complexity:

O(T * (Cp + Cs + Ce))

T: number of iterations
Cp: perturbation cost
Cs: local search cost
Ce: evaluation cost

## 8. Elite and Neutral State Exploration

The global champion is preserved while
alternative configurations are explored.

The Gamma.4 family uses a bounded population
of up to 32 alternative configurations.

Persistent storage allows the exploration
population to be recovered between runs.

## 9. Exact Loop Erasure

Repeated full configurations identify
removable cycles in the command sequence.

With M commands and N cubes:

State-processing time: O(MN)
Worst-case state storage: O(MN)

Additional replay and movement validation
costs are not included in this bound.

## 10. Local Path Replacement

Consecutive commands for one cube are examined.

BFS attempts to find a shorter route to the
same endpoint while other cubes remain fixed.

The complete final configuration must remain
identical after replacement.

## 11. Correctness and Verification

Accepted solutions are checked using replay,
fitness evaluation and the official ESA evaluator.

Heuristic search does not establish global
optimality or a proof of minimum command count.

## 12. Final Experimental Results

ISS: 148/148, 485 commands
JWST: 608/643, 4551 commands
Enterprise: 1446/1472, 9938 commands

Overall accuracy: 97.304463%

All three final solutions passed official
evaluator verification in Kaggle.