"""Self-contained implementation of ESA SpOC3 (2024) published cube moveset.

Sources:
  https://github.com/esa/SpOC3/blob/main/Challenge%203%20Programmable%20Cubes/CubeMoveset.py
  https://github.com/esa/SpOC3/blob/main/Challenge%203%20Programmable%20Cubes/programmable_cubes_UDP.py

The 16 occupied/empty patterns, 6 command mappings and displacement tables are
transcribed from the publicly available ESA source. The connectivity test is
implemented independently as an articulation-point test on the 6-neighbor graph.
Official UDP replay is provided separately to detect implementation errors.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import sys
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

Point = tuple[int, int, int]
Positions = tuple[Point, ...]
Action = tuple[int, int, Point]  # cube ID, ESA command 0..5, validated new position
AXIS_DIRECTIONS: tuple[Point, ...] = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
OCC = ([7,8],[6,11],[15,16],[12,17],[6,7],[11,15],[16,17],[8,12],
       [16],[7],[11],[12],[12],[11],[16],[7])
EMPTY = ([12,16,17],[7,8,12],[6,7,11],[11,15,16],[11,15,16],[12,16,17],
         [7,8,12],[6,7,11],[14,15,10,11,6,7],[8,9,12,13,16,17],
         [12,6,7,8,1,2],[11,15,16,17,21,22],[11,6,7,8,2,3],
         [12,15,16,17,20,21],[17,18,12,13,7,8],[5,6,10,11,15,16])
DIFFS = ([1,0],[0,1],[-1,0],[0,-1],[-1,0],[0,-1],[1,0],[0,1],
         [-1,-1],[1,1],[-1,1],[1,-1],[1,1],[-1,-1],[1,-1],[-1,1])
PATTERNS = (tuple([0,1,2,3,8,9,10,11]),tuple([4,5,6,7,12,13,14,15]))


def _lift(axis: int, horizontal: int, vertical: int) -> Point:
    if axis == 0:
        return horizontal, vertical, 0  # x-y plane
    if axis == 1:
        return 0, horizontal, vertical  # y-z plane
    return horizontal, 0, vertical      # x-z plane

SURROUND: tuple[tuple[Point, ...], ...] = tuple(
    tuple(_lift(axis, j, i) for i in (2,1,0,-1,-2)
          for j in (-2,-1,0,1,2) if i or j)
    for axis in range(3)
)
DISPLACEMENTS: tuple[tuple[Point, ...], ...] = tuple(
    tuple(_lift(axis, *d) for d in DIFFS) for axis in range(3)
)
REQUIRED = tuple(sum(1 << k for k in occupied) for occupied in OCC)
FORBIDDEN = tuple(sum(1 << k for k in empty) for empty in EMPTY)


def add(a: Point, b: Point) -> Point:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def as_positions(data: Iterable[Iterable[int]]) -> Positions:
    return tuple(tuple(int(v) for v in p) for p in data)


def connected_graph(positions: Positions) -> bool:
    if not positions:
        return False
    occupied = set(positions)
    seen = {positions[0]}
    stack = [positions[0]]
    while stack:
        pos = stack.pop()
        for d in AXIS_DIRECTIONS:
            v = add(pos, d)
            if v in occupied and v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(positions)


def articulation_points(positions: Positions, occupancy: dict[Point, int] | None = None) -> set[int]:
    """Tarjan O(n+m), precondition: 6-neighbor graph initially connected."""
    n = len(positions)
    if n < 3:
        return set()
    if occupancy is None:
        occupancy = {p: i for i,p in enumerate(positions)}
    adj = [[occupancy[q] for d in AXIS_DIRECTIONS if (q := add(p,d)) in occupancy]
           for p in positions]
    disc = [-1]*n
    low = [0]*n
    parent = [-1]*n
    found: set[int] = set()
    counter = 0
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 3*n+100))

    def dfs(u: int):
        nonlocal counter
        disc[u] = low[u] = counter
        counter += 1
        children = 0
        for v in adj[u]:
            if disc[v] == -1:
                parent[v] = u
                children += 1
                dfs(v)
                low[u] = min(low[u], low[v])
                if parent[u] != -1 and low[v] >= disc[u]:
                    found.add(u)
            elif v != parent[u]:
                low[u] = min(low[u], disc[v])
        if parent[u] == -1 and children > 1:
            found.add(u)

    dfs(0)
    return found


def _mask_at(p: Point, axis: int, occupied: set[Point]) -> int:
    mask = 0
    for j, offset in enumerate(SURROUND[axis]):
        if add(p, offset) in occupied:
            mask |= 1 << j
    return mask


def _pattern_for(mask: int, rotation: int) -> int | None:
    for k in PATTERNS[rotation]:
        if (mask & REQUIRED[k]) == REQUIRED[k] and (mask & FORBIDDEN[k]) == 0:
            return k
    return None


def legal_actions(positions: Positions, allowed_ids: set[int] | None = None) -> list[Action]:
    occupancy = {p: i for i,p in enumerate(positions)}
    if len(occupancy) != len(positions):
        raise ValueError('Two cubes occupy the same position')
    occupied = set(occupancy)
    articulated = articulation_points(positions, occupancy)
    actions: list[Action] = []
    for i,p in enumerate(positions):
        if i in articulated or (allowed_ids is not None and i not in allowed_ids):
            continue
        for axis in range(3):
            mask = _mask_at(p, axis, occupied)
            for direction in range(2):
                pattern = _pattern_for(mask, direction)
                if pattern is not None:
                    new_pos = add(p, DISPLACEMENTS[axis][pattern])
                    if new_pos not in occupied:
                        actions.append((i, 2*axis+direction, new_pos))
    return actions


def advance(positions: Positions, action: Action) -> Positions:
    i, _cmd, destination = action
    return positions[:i] + (destination,) + positions[i+1:]


def action_for_command(positions: Positions, cube_id: int, cmd: int) -> Action | None:
    if not (0 <= cube_id < len(positions) and 0 <= cmd < 6):
        return None
    occupancy = {p: i for i,p in enumerate(positions)}
    if cube_id in articulation_points(positions, occupancy):
        return None
    axis, direction = divmod(cmd,2)
    mask = _mask_at(positions[cube_id], axis, set(occupancy))
    k = _pattern_for(mask, direction)
    if k is None:
        return None
    destination = add(positions[cube_id], DISPLACEMENTS[axis][k])
    if destination in occupancy:
        return None
    return cube_id, cmd, destination


def replay(initial: Positions, commands: list[tuple[int,int]], require_all_legal: bool = True):
    positions = initial
    states = [initial]
    illegal = []
    for t, (i, cmd) in enumerate(commands):
        candidate = action_for_command(positions, i, cmd)
        if candidate is None:
            illegal.append(t)
            if require_all_legal:
                raise ValueError(f'Illegal move #{t}: cube={i}, command={cmd}')
        else:
            positions = advance(positions, candidate)
        states.append(positions)
    return positions, states, illegal


def distance_star(p: Point, q: Point) -> int:
    delta = [abs(p[k]-q[k]) for k in range(3)]
    return max(max(delta), (sum(delta)+1)//2)


@dataclass
class Problem:
    name: str
    initial: Positions
    types: tuple[int,...]
    target: Positions
    target_types: tuple[int,...]
    max_cmds: int
    witness: tuple[tuple[int,int], ...] = ()

    def __post_init__(self):
        n = len(self.initial)
        if n != len(self.types) or n != len(self.target) or n != len(self.target_types):
            raise ValueError('Initial and target sizes and types must agree')
        if sorted(self.types) != sorted(self.target_types):
            raise ValueError('Initial and target type inventories do not match')
        if len(set(self.initial)) != n or len(set(self.target)) != n:
            raise ValueError('Overlapping cube positions')
        if not connected_graph(self.initial) or not connected_graph(self.target):
            raise ValueError('Configurations must be face-connected')
        self.target_pos_types = {p: t for p,t in zip(self.target,self.target_types)}
        self.target_by_type = {
            ty: np.array([p for p,t in zip(self.target,self.target_types) if t == ty],dtype=np.int32)
            for ty in set(self.types)
        }
        self.indices_by_type = {
            ty: np.flatnonzero(np.asarray(self.types)==ty)
            for ty in set(self.types)
        }
        self.nearest_cache = {}
        self.transport_cache = {}
        self.c_initial = self.overlap(self.initial)
        self.f0 = 0.9*(self.c_initial/n) + 0.1

    @property
    def n(self):
        return len(self.initial)

    def overlap(self, positions: Positions) -> int:
        return sum(self.target_pos_types.get(p, -1) == self.types[i]
                   for i,p in enumerate(positions))

    def nearest_distance(self, ty: int, p: Point) -> int:
        key = (ty,p)
        cache = self.nearest_cache
        if key not in cache:
            points = self.target_by_type[ty]
            diff = np.abs(points - np.asarray(p,dtype=np.int32))
            vals = np.maximum(np.max(diff,axis=1), (np.sum(diff,axis=1)+1)//2)
            cache[key] = int(vals.min())
        return cache[key]

    def nearest_potential(self, positions: Positions) -> int:
        return sum(self.nearest_distance(self.types[i],p) for i,p in enumerate(positions))

    def transport(self, positions: Positions) -> int:
        """Exact min-cost matching using SciPy for each type; not a feasible-move distance."""
        if positions in self.transport_cache:
            return self.transport_cache[positions]
        result = 0
        a = np.asarray(positions,dtype=np.int32)
        for ty, idx in self.indices_by_type.items():
            b = self.target_by_type[ty]
            diff = np.abs(a[idx,None,:] - b[None,:,:])
            dist = np.maximum(diff.max(axis=2), (diff.sum(axis=2)+1)//2)
            row,col = linear_sum_assignment(dist)
            result += int(dist[row,col].sum())
        if len(self.transport_cache) > 3000:
            self.transport_cache.clear()
        self.transport_cache[positions] = result
        return result

    def fitness(self, positions: Positions, length: int) -> float:
        raw = 0.9*self.overlap(positions)/self.n + 0.1*(1-length/self.max_cmds)
        return -(raw-self.f0)/(1-self.f0)

    def frontier(self, positions: Positions) -> int:
        """Cheap proxy for target accessibility: currently empty target cells adjacent to the assembly."""
        occupied = set(positions)
        return sum(p not in occupied and any(add(p,d) in occupied for d in AXIS_DIRECTIONS)
                   for p in self.target_pos_types)

    @classmethod
    def official(cls, root: str | Path, name: str) -> 'Problem':
        base = Path(root).expanduser().resolve()
        problem_json = base/'problems'/f'{name.upper()}.json'
        if not problem_json.exists():
            matches = [f for f in (base/'problems').glob('*.json') if f.stem.casefold() == name.casefold()]
            if len(matches) != 1:
                raise FileNotFoundError(f'Unknown or ambiguous problem: {name}')
            problem_json = matches[0]
        spec = json.loads(problem_json.read_text())
        # Honor the configured ESA path, including user-customized absolute paths.
        folder = Path(spec['path']).expanduser()
        if not folder.is_absolute():
            folder = base/folder
        if not folder.is_dir():
            raise FileNotFoundError(f'ESA problem data directory not found: {folder}')
        def arr(stem):
            return np.load(folder/f'{stem}.npy',allow_pickle=False)
        p = cls(name.upper(), as_positions(arr('Initial_Config')),
                tuple(map(int,arr('Initial_Cube_Types').flatten())),
                as_positions(arr('Target_Config')),
                tuple(map(int,arr('Target_Cube_Types').flatten())),
                int(spec['max_cmds']))
        if p.n != int(spec['num_cubes']):
            raise ValueError('ESA num_cubes does not match loaded data')
        if len(set(p.types)) != int(spec['num_cube_types']):
            raise ValueError('ESA num_cube_types does not match loaded data')
        if not np.isclose(p.f0,float(spec['fitness_offset']),rtol=0,atol=1e-10):
            raise ValueError('ESA fitness offset does not match loaded initial data')
        return p

    @classmethod
    def rail(cls, columns: int, swaps: tuple[int,...], name: str | None = None) -> 'Problem':
        if columns < 2:
            raise ValueError('Need at least two rail positions')
        init = tuple((x,y,0) for x in (0,1) for y in range(columns)) + tuple(
            (0,y,-1) for y in range(columns))
        types = tuple([0]*(2*columns) + [1+(y%2) for y in range(columns)])
        target_type = list(types)
        witness = []
        # type swap on *fixed positions*; witness uses identity bookkeeping.
        positions = init
        for j in swaps:
            if not 0 <= j < columns-1:
                raise ValueError('Swap index outside rail')
            occupants = {p:i for i,p in enumerate(positions)}
            a,b = occupants[(0,j,-1)],occupants[(0,j+1,-1)]
            for idx, cmd in [(a,4),(a,2),(b,3),(a,5)]:
                act = action_for_command(positions,idx,cmd)
                if act is None:
                    raise AssertionError(f'Rail witness failed at {j}, id {idx}, command {cmd}')
                positions = advance(positions,act)
                witness.append((idx,cmd))
        # The final configuration is the witness's position / type-occupation mapping.
        ptypes = {p: types[i] for i,p in enumerate(positions)}
        tgt_types = tuple(ptypes[p] for p in init)
        return cls(name or f'rail{columns}',init,types,init,tgt_types,
                   max(80,columns*50),tuple(witness))

    @classmethod
    def randomwalk(cls, columns: int, steps: int, seed: int = 0) -> 'Problem':
        import random
        rng = random.Random(seed)
        init = cls.rail(columns,()).initial
        types = tuple([0]*(2*columns)+[1+(j%3) for j in range(columns)])
        state = init
        actions: list[tuple[int,int]] = []
        for _ in range(steps):
            movable = set(range(2*columns,3*columns))
            candidates = legal_actions(state,movable)
            if not candidates:
                break
            # Avoid immediate reversals and reward exploring unoccupied positions
            selected = rng.choice(candidates)
            state = advance(state,selected)
            actions.append((selected[0],selected[1]))
        # Use sorted positions so target IDs are not assumed to match inventory identity.
        targets = tuple(sorted(state))
        map_id = {p:types[i] for i,p in enumerate(state)}
        tt = tuple(map_id[p] for p in targets)
        return cls(f'walk{columns}_s{steps}_seed{seed}',init,types,targets,tt,
                   max(100,columns*50),tuple(actions))
