"""Backbone-certified, bounded two-cube repair for ESA pivoting cubes.

A fixed face-connected core B, with at least one mobile cube attached directly to B,
remains connected after either mobile cube is removed. Thus the published
collision-pattern tables suffice to enumerate moves within this restricted
pair-state graph; global articulation computations are unnecessary inside BFS.

This is an EXACT shortest-path search in a *restricted* pair graph, NOT a
completeness/optimality assertion for unconstrained reconfiguration.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from random import Random
from time import perf_counter
from typing import Optional
from cube_core import (Problem, Positions, Point, AXIS_DIRECTIONS, add, connected_graph,
                       articulation_points, replay, distance_star, SURROUND, PATTERNS,
                       REQUIRED, FORBIDDEN, DISPLACEMENTS)
from route_planner import solve_macros


@dataclass
class PairResult:
    commands: list[tuple[int,int]]
    positions: Positions
    overlap: int
    searched_pairs: int
    states_expanded: int
    runtime: float


def _neighbor_surface(core: set[Point]) -> set[Point]:
    return {add(p,d) for p in core for d in AXIS_DIRECTIONS if add(p,d) not in core}


def _pair_moves(pos:Point,other:Point,core:set[Point]):
    """Exact ESA collision patterns using a *static* core and one mobile.

    Crucially avoids the O(|B|) temporary `core | {other}` set allocation
    at every graph-search state; collision checks are O(1) expected time.
    """
    for axis in range(3):
        mask=0
        for bit,offset in enumerate(SURROUND[axis]):
            q=add(pos,offset)
            if q==other or q in core:
                mask|=1<<bit
        for direction in range(2):
            for k in PATTERNS[direction]:
                if mask&REQUIRED[k]==REQUIRED[k] and mask&FORBIDDEN[k]==0:
                    q=add(pos,DISPLACEMENTS[axis][k])
                    if q!=other and q not in core:
                        yield (2*axis+direction,q)
                    break


def _pair_route(problem: Problem, state: Positions, i: int, j: int,
                max_depth: int, max_states: int, deadline: float,
                min_gain: int=1):
    """BFS of the exact feasible two-mobile-cube transition graph with fixed B.

    Restricts both mobile cubes to the face-adjacent surface of the SAME fixed
    connected core, which is a sufficient condition for global connectivity.
    The target is any typed placement improving the pair's correct count.
    Returns shortest path satisfying that goal within max_depth, if found.
    """
    if i == j:
        raise ValueError('Distinct cube indices required')
    pos_i, pos_j = state[i], state[j]
    core = set(state)
    core.remove(pos_i);core.remove(pos_j)
    if not connected_graph(tuple(core)):
        return None,0
    surface = _neighbor_surface(core)
    if pos_i not in surface and pos_j not in surface:
        return None,0
    # If a mobile cube is not directly attached to the fixed core, it must
    # be face-adjacent to the other mobile cube (otherwise S disconnects).
    if pos_i not in surface and sum(abs(pos_i[k]-pos_j[k]) for k in range(3)) != 1:
        return None,0
    if pos_j not in surface and sum(abs(pos_i[k]-pos_j[k]) for k in range(3)) != 1:
        return None,0
    ti,tj=problem.types[i],problem.types[j]
    tgt=problem.target_pos_types
    base=int(tgt.get(pos_i,-1)==ti)+int(tgt.get(pos_j,-1)==tj)
    if base==2:
        return None,0
    origin=(pos_i,pos_j)
    parent:dict[tuple[Point,Point], tuple[tuple[Point,Point]|None,tuple[int,int]|None,int]]={origin:(None,None,0)}
    queue=deque([origin])
    expanded=0
    while queue and expanded<max_states:
        if perf_counter()>=deadline:
            break
        pi,pj=queue.popleft()
        _,_,d=parent[(pi,pj)]
        if d>=max_depth:
            continue
        expanded+=1
        for moving,coord,other in ((i,pi,pj),(j,pj,pi)):
            # Removing moving must not disconnect the other mobile from B.
            # This is necessary and sufficient because B is connected.
            if other not in surface:
                continue
            for cmd,newp in _pair_moves(coord,other,core):
                # Permit either direct reattachment to B or indirect
                # attachment through the other mobile cube.
                if newp not in surface and sum(abs(newp[k]-other[k]) for k in range(3)) != 1:
                    continue
                newpair=(newp,pj) if moving==i else (pi,newp)
                if newpair in parent:
                    continue
                parent[newpair]=((pi,pj),(moving,cmd),d+1)
                correct=int(tgt.get(newpair[0],-1)==ti)+int(tgt.get(newpair[1],-1)==tj)
                if correct>=base+min_gain:
                    path=[]
                    cur=newpair
                    while cur!=origin:
                        prev,act,_=parent[cur]
                        path.append(act)
                        cur=prev
                    path.reverse()
                    return path,expanded
                queue.append(newpair)
    return None,expanded


def _candidate_pairs(problem:Problem, state: Positions, max_pairs:int,
                     seed:int) -> list[tuple[int,int]]:
    """Prioritize wrong cubes and nearby right/wrong support cubes.

    Pair selection is heuristic but search within selected pair is exact.
    The network supplies only ranking; the actual move checks are exact.
    """
    rng=Random(seed)
    occupancy={p:i for i,p in enumerate(state)}
    nonart= set(range(problem.n))-articulation_points(state,occupancy)
    wrong=[i for i,p in enumerate(state)
           if problem.target_pos_types.get(p,-1)!=problem.types[i] and i in nonart]
    if not wrong:
        return []
    wrong_set=set(wrong)
    # Favor cubes close to a currently empty goal, then wrong-with-wrong pairs.
    # Incorrectly typed occupied targets matter too: an all-occupied type
    # permutation has zero empty targets but may be solvable by two-cube swaps.
    empty={ty:[tuple(p) for p in arr if
               (tuple(p) not in occupancy or
                problem.types[occupancy[tuple(p)]] != ty)]
           for ty,arr in problem.target_by_type.items()}
    scored=[]
    for i in wrong:
        goals=empty[problem.types[i]]
        if not goals:
            continue
        pi=state[i]
        # prioritize nearby currently unmet goals, even if occupied by wrong type
        goals=sorted(goals,key=lambda q:distance_star(pi,q))[:5]
        for j,pj in enumerate(state):
            if i==j or j not in nonart:
                continue
            # Cube j must be near the mover or an initially empty target,
            # or itself be wrong and near source; long range pairs are omitted.
            proximity=min(distance_star(pj,pi),
                          min(distance_star(pj,q) for q in goals))
            if proximity>5:
                continue
            # A pair containing two wrong cubes is generally more valuable.
            score=(proximity + (0 if j in wrong_set else 1.4),
                   distance_star(pi,goals[0]),rng.random())
            scored.append((score,(i,j)))
    scored.sort()
    # avoid spending the entire budget on multiple orderings of the same pair
    seen=set(); result=[]
    for _,pair in scored:
        key=frozenset(pair)
        if key in seen: continue
        seen.add(key)
        result.append(pair)
        if len(result)>=max_pairs:break
    return result


def pair_repair(problem:Problem, state:Positions, *, seconds:float,
                seed:int=0,max_pairs:int=50,max_depth:int=12,
                max_states:int=1000) -> PairResult:
    clock=perf_counter()
    deadline=clock+seconds
    baseline=problem.overlap(state)
    chosen=None
    bestkey=None
    expanded=0;count=0
    for i,j in _candidate_pairs(problem,state,max_pairs,seed):
        if perf_counter()>=deadline:
            break
        path,nodes=_pair_route(problem,state,i,j,max_depth,max_states,deadline)
        expanded+=nodes;count+=1
        if not path:
            continue
        # Uniform-cost BFS optimal for this pair, but select among pairs using
        # a lexicographic preference for gain and few commands.
        candidate,_,bad=replay(state,path)
        if bad:
            raise AssertionError('A certified pair move failed the full checker')
        gain=problem.overlap(candidate)-baseline
        if gain<=0:
            raise AssertionError('Non-improving pair repair')
        key=(-gain,len(path))
        if chosen is None or key<bestkey:
            bestkey=key
            chosen=(path,candidate)
            if gain>=2 and len(path)<=3:
                break
    if chosen is None:
        return PairResult([],state,baseline,count,expanded,perf_counter()-clock)
    path,candidate=chosen
    return PairResult(path,candidate,problem.overlap(candidate),count,expanded,perf_counter()-clock)


@dataclass
class CoordinatedResult:
    commands:list[tuple[int,int]]
    positions:Positions
    overlap:int
    fitness:float
    runtime:float
    repair_events:int
    searched_pairs:int
    expanded_pair_states:int


def coordinated_solve(problem:Problem, *, seconds:float, seed:int=0,
                     baseline: list[tuple[int,int]]|None=None,
                     max_depth:int=36,max_nodes:int=1000,max_routes:int=50,
                     mode:str='shortest',repair_fraction:float=0.35,
                     max_pair_depth:int=12,max_pair_states:int=1000,
                     max_pairs:int=50) -> CoordinatedResult:
    """Construct a macro plan, then interleave safe two-cube repairs and macros.

    A new incumbent is accepted only if its full ESA fitness improves.
    When baseline is provided, its full sequence is replayed and verified.
    """
    t0=perf_counter(); deadline=t0+seconds
    if baseline is None:
        build=solve_macros(problem,seconds=max(0.01,seconds*(1-repair_fraction)),seed=seed,
                           max_depth=max_depth,max_nodes=max_nodes,
                           max_routes=max_routes,mode=mode)
        incumbent=list(build.commands);inc_state=build.positions
    else:
        incumbent=list(baseline)
        inc_state,_,bad=replay(problem.initial,incumbent)
        if bad:raise AssertionError('Invalid baseline')
    inc_fit=problem.fitness(inc_state,len(incumbent))
    # Pair repair mutates endpoint, then standard macro planner can place more cubes.
    events=0;pairs=0;expanded=0
    trials=0
    while perf_counter()<deadline and len(incumbent)<problem.max_cmds:
        remain=deadline-perf_counter()
        if remain<0.02:break
        trial=pair_repair(problem,inc_state,seconds=min(remain*0.55, max(0.04,remain-0.05)),
                          seed=seed+trials*193,max_pairs=max_pairs,
                          max_depth=max_pair_depth,max_states=max_pair_states)
        pairs+=trial.searched_pairs;expanded+=trial.states_expanded
        if not trial.commands:
            break
        steps=list(trial.commands)
        source=trial.positions
        # Try single-cube routing after pair repair with remaining time.
        rem=deadline-perf_counter()
        if rem>0.02:
            after=solve_macros(problem,seconds=rem*0.85,seed=seed+trials*331+17,
                               max_depth=max_depth,max_nodes=max_nodes,
                               max_routes=max_routes,mode=mode,
                               initial=source,
                               prefix_length=len(incumbent)+len(steps))
            steps+=after.commands
            source=after.positions
        combined=incumbent+steps
        if len(combined)>problem.max_cmds:
            break
        f=problem.fitness(source,len(combined))
        if f>=inc_fit-1e-12:
            break
        inc_fit=f;incumbent=combined;inc_state=source;events+=1;trials+=1
    actual,_,bad=replay(problem.initial,incumbent)
    assert not bad and actual==inc_state
    return CoordinatedResult(incumbent,inc_state,problem.overlap(inc_state),
                             problem.fitness(inc_state,len(incumbent)),
                             perf_counter()-t0,events,pairs,expanded)
