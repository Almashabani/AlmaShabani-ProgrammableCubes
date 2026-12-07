"""Target-directed single-cube macro planner for ESA SpOC3.

Uses exact ESA movement patterns as transcribed in cube_core.py, and
computes the articulation set once per macro selection. For a fixed moving
cube, removing it leaves the same static connected component at every route
step; the per-step legality therefore reduces to local pattern checks.

Does NOT guarantee a score or completeness. Authoritative ESA replay required.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from random import Random
from time import perf_counter
from typing import Sequence
from cube_core import (
    Problem, Point, Positions, SURROUND, PATTERNS, REQUIRED, FORBIDDEN,
    DISPLACEMENTS, articulation_points, add, action_for_command, advance, replay
)


@dataclass
class MacroResult:
    commands: list[tuple[int,int]]
    positions: Positions
    overlap: int
    runtime: float
    explored: int
    candidates: int


def static_moves(p: Point, static: set[Point]):
    """All one-cube ESA-legal successors with other cube positions frozen.

    Precondition: the static set is nonempty and face-connected, and the
    moving cube is attached to it at p. Collision constraints are checked
    against the static set; a moving cube cannot collide with itself.
    """
    for axis in range(3):
        mask=0
        for bit,offset in enumerate(SURROUND[axis]):
            if add(p,offset) in static:
                mask|=1<<bit
        for direction in range(2):
            for k in PATTERNS[direction]:
                if mask&REQUIRED[k]==REQUIRED[k] and mask&FORBIDDEN[k]==0:
                    q=add(p,DISPLACEMENTS[axis][k])
                    if q not in static:
                        yield 2*axis+direction,q
                    break


def route_to_targets(problem:Problem, positions:Positions, i:int, goals:set[Point],
                     max_depth:int=26, max_nodes:int=1000,
                     deadline:float|None=None, avoid:set[Point]|None=None):
    """Breadth-first shortest feasible route of cube i to any goal (static rest).

    No assignment to a particular target is fixed: nearest *reachable* target
    is found in the actual movement graph. Positions in avoid are disallowed
    as intermediate route cells, except the starting cell.
    """
    start=positions[i]
    fixed=set(positions)
    fixed.remove(start)
    avoid=avoid or set()
    if start in goals:
        return [],start,0
    visited={start:(None,None,0)}
    queue=deque([start])
    expanded=0
    while queue and expanded<max_nodes:
        if deadline is not None and perf_counter()>=deadline:
            break
        p=queue.popleft()
        parent,command,d=visited[p]
        if d>=max_depth:
            continue
        expanded+=1
        for cmd,q in static_moves(p,fixed):
            if q in visited or (q in avoid and q not in goals):
                continue
            visited[q]=(p,cmd,d+1)
            if q in goals:
                route=[]
                cur=q
                while cur!=start:
                    prev,m,_=visited[cur]
                    route.append((i,m))
                    cur=prev
                route.reverse()
                return route,q,expanded
            queue.append(q)
    return None,None,expanded


def solve_macros(problem:Problem,seconds:float=30.,seed:int=0,
                 max_depth:int=32,max_nodes:int=1200, max_routes:int=100,
                 max_commands:int|None=None, mode:str='balanced',
                 initial:Positions|None=None, prefix_length:int=0) -> MacroResult:
    """Repeatedly choose a shortest target-reaching path; verify every move.

    For efficient search, candidates are selected using optimistic distance and
    type match, then exact BFS is run on each selected cube. The planner is
    incomplete; stalled instances need multi-cube detour search.
    """
    if mode not in ('shortest','balanced','support'):
        raise ValueError(mode)
    start_clock=perf_counter()
    deadline=start_clock+seconds
    rng=Random(seed)
    state=problem.initial if initial is None else initial
    initial_state=state
    commands=[]
    visited_global={state}
    expanded_total=0
    candidates_total=0
    cap=min(problem.max_cmds,max_commands or problem.max_cmds)
    best_f=problem.fitness(state,prefix_length)
    best_idx=0
    best_state=state
    # Precompute target neighbors: proxy for structural support added by a placement.
    target_all=set(problem.target)
    degree={p:sum(add(p,d) in target_all for d in
                  ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)))
            for p in target_all}
    while prefix_length+len(commands)<cap and perf_counter()<deadline:
        occupancy={p:i for i,p in enumerate(state)}
        arts=articulation_points(state,occupancy)
        remaining={ty:{tuple(q) for q in arr if tuple(q) not in occupancy}
                   for ty,arr in problem.target_by_type.items()}
        active=[]
        for i,p in enumerate(state):
            if i in arts or problem.target_pos_types.get(p,-1)==problem.types[i]:
                continue
            ty=problem.types[i]
            if not remaining[ty]:
                continue
            # distance to remaining (still empty) target, not nearest filled target
            d=min(max(max(abs(p[j]-q[j]) for j in range(3)),
                      (sum(abs(p[j]-q[j]) for j in range(3))+1)//2)
                  for q in remaining[ty])
            active.append((d,rng.random(),i))
        if not active:
            break
        active.sort()
        ids=[item[2] for item in active[:max_routes]]
        proposals=[]
        for i in ids:
            if perf_counter()>=deadline:
                break
            ty=problem.types[i]
            goals=remaining[ty]
            result,q,exp=route_to_targets(problem,state,i,goals,
                                          max_depth,max_nodes,deadline)
            expanded_total+=exp
            candidates_total+=1
            if result and prefix_length+len(commands)+len(result)<=cap:
                d=len(result)
                if mode=='shortest':
                    rank=d
                elif mode=='support':
                    rank=d-2.0*degree[q]
                else:
                    rank=d-0.45*degree[q]
                proposals.append((rank,rng.random(),i,result,q))
        if not proposals:
            break
        proposals.sort()
        accepted=False
        for rank,_,i,path,q in proposals:
            candidate,state_path,bad=replay(state,path)
            if bad or candidate[i]!=q:
                raise AssertionError('Macro mismatch with full rule checker')
            if candidate in visited_global:
                continue
            accepted=True
            for action,s in zip(path,state_path[1:]):
                commands.append(action)
                f=problem.fitness(s,prefix_length+len(commands))
                if f<best_f:
                    best_f=f
                    best_idx=len(commands)
                    best_state=s
            state=candidate
            visited_global.add(state)
            break
        if not accepted:
            break
    if len(commands)!=best_idx:
        commands=commands[:best_idx]
        state=best_state
    result,_,bad=replay(initial_state,commands)
    assert result==state and not bad
    return MacroResult(commands,result,problem.overlap(result),
                       perf_counter()-start_clock,expanded_total,candidates_total)
