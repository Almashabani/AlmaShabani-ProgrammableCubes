"""Run coordinated pivoting algorithm on UNMODIFIED ESA SpOC3 benchmarks.

PyCharm/macOS: edit USER SETTINGS and click Run. No CLI flags.
This code never reports an achieved score without ESA's original UDP replay.
"""
from __future__ import annotations
import csv,json,os,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from cube_core import Problem, replay
from route_planner import solve_macros
from coupled_planner import coordinated_solve

def chromosome(commands,max_cmds):
    if len(commands)>max_cmds:
        raise ValueError('Movement limit exceeded')
    x=np.full(2*max_cmds+1,-1,dtype=np.int32)
    for j,(i,m) in enumerate(commands):
        x[2*j:2*j+2]=(int(i),int(m))
    return x


def official_verify(root,case,p,commands):
    """Full authoritative replay through ESA's unmodified published UDP."""
    local_state,_,bad=replay(p.initial,commands)
    if bad:
        raise ValueError('The independent checker rejected the sequence')
    x=chromosome(commands,p.max_cmds)
    before=Path.cwd()
    sys.path.insert(0,str(root))
    try:
        os.chdir(root)
        from programmable_cubes_UDP import programmable_cubes_UDP
        udp=programmable_cubes_UDP(case)
        score=float(udp.fitness(x)[0])
        official_state=np.asarray(udp.final_cube_positions,dtype=np.int64)
        assert official_state.shape==(p.n,3)
        if not np.array_equal(official_state,np.asarray(local_state,dtype=np.int64)):
            raise AssertionError('Original ESA coordinates disagree with independent replay')
        expected=p.fitness(local_state,len(commands))
        if not np.isclose(score,expected,atol=1e-9,rtol=0):
            raise AssertionError(f'Fitness mismatch: ESA={score} local={expected}')
        return score,x
    finally:
        os.chdir(before)
        sys.path.pop(0)


# ============================= USER SETTINGS ============================
ESA_ROOT=Path.home()/'Desktop'/'SpOC3'/'Challenge 3 Programmable Cubes'
CASES=('ISS',)                         # then add 'JWST' / 'Enterprise'
SEEDS=tuple(range(20))
SECONDS_PER_SEED=25.0
TARGET_FITNESS=-0.98
INITIAL_BEST_CHROMOSOME=None           # optional full validated ESA chromosome .npy
RESULTS=Path(__file__).resolve().parent/'official_results'
# =======================================================================


def parse_chromosome(path:Path,max_cmds:int):
    x=np.load(path,allow_pickle=False).ravel()
    if len(x)!=2*max_cmds+1 or x[-1]!=-1:
        raise ValueError('ESA chromosome shape or terminal -1 is wrong')
    at=np.flatnonzero(x==-1)
    if not len(at) or at[0]%2:
        raise ValueError('Chromosome termination is malformed')
    n=int(at[0]//2)
    return [(int(x[2*k]),int(x[2*k+1])) for k in range(n)]


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    root=ESA_ROOT.expanduser().resolve()
    if not (root/'programmable_cubes_UDP.py').is_file():
        raise FileNotFoundError('ESA reference UDP is missing: '+str(root))
    for case in CASES:
        p=Problem.official(root,case)
        val,_=official_verify(root,case,p,[])
        if abs(val)>1e-9:
            raise AssertionError(f'ESA baseline should have fitness zero; got {val}')
        best=[];score=val
        if INITIAL_BEST_CHROMOSOME:
            old=parse_chromosome(Path(INITIAL_BEST_CHROMOSOME),p.max_cmds)
            score,_=official_verify(root,case,p,old)
            best=old
        history=[]
        for trial,seed in enumerate(SEEDS):
            t0=perf_counter()
            mode=('shortest','support','balanced')[trial%3]
            # Alternate fresh construction with incumbent-based neighborhood search.
            if trial%4==3 and best:
                approach='incumbent_pair_repair'
                output=coordinated_solve(p,seconds=SECONDS_PER_SEED,seed=seed,
                                         baseline=best,mode=mode,
                                         max_depth=38,max_nodes=1400,max_routes=65,
                                         max_pair_depth=16,max_pair_states=1600,
                                         max_pairs=65)
            else:
                approach='fresh_macro_plus_pair'
                output=coordinated_solve(p,seconds=SECONDS_PER_SEED,seed=seed,
                                         mode=mode,repair_fraction=0.55,
                                         max_depth=38,max_nodes=1400,max_routes=65,
                                         max_pair_depth=16,max_pair_states=1600,
                                         max_pairs=65)
            cmds=output.commands
            official_score,x=official_verify(root,case,p,cmds)
            final,_,bad=replay(p.initial,cmds)
            assert not bad
            row=dict(case=case,trial=trial,seed=seed,method=approach,mode=mode,
                     correct=p.overlap(final),total=p.n,moves=len(cmds),
                     score=official_score,verified_with_unmodified_ESA=True,
                     repairs=output.repair_events,pair_expansions=output.expanded_pair_states,
                     runtime=round(perf_counter()-t0,3),
                     target_reached=bool(official_score<=TARGET_FITNESS))
            history.append(row)
            with (RESULTS/f'{case}_trials.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader();writer.writerows(history)
            print(row,flush=True)
            if official_score<score-1e-12:
                score=official_score;best=list(cmds)
                np.save(RESULTS/f'{case}_best_chromosome.npy',x)
                (RESULTS/f'{case}_best_report.json').write_text(json.dumps(row,indent=2))
            if score<=TARGET_FITNESS:
                print(f'GATE PASS: ESA confirms score={score:+.9f}',flush=True)
                break
        else:
            print(f'TARGET NOT MET: best ESA score={score:+.9f}',flush=True)

if __name__=='__main__':
    main()
