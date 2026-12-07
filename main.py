"""Portable entry point; published results remain unchanged."""
from pathlib import Path
import argparse, sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'solver'))
sys.setrecursionlimit(20000)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', choices=['ISS','JWST','Enterprise','all'], default='all')
    ap.add_argument('--mode', choices=['fresh','refine','compress'], default='fresh')
    ap.add_argument('--seed', type=int, default=5171)
    ap.add_argument('--seconds', type=float, default=60, help='Search budget for refine/compress')
    ap.add_argument('--time-scale', type=float, default=0.1, help='Scale fresh construction stage budgets')
    ap.add_argument('--rounds', type=int, default=1)
    args = ap.parse_args()
    if args.seconds <= 0 or args.time_scale <= 0 or args.rounds < 1:
        ap.error('Positive budgets required')
    import performance_v5182 as fast2
    (ROOT/'runs').mkdir(exist_ok=True)
    for case in (['ISS','JWST','Enterprise'] if args.case=='all' else [args.case]):
        if args.mode == 'fresh':
            from universal_solver_v517 import universal_solver
            with fast2.optimized_movement_engine():
                universal_solver(case, seed=args.seed, root=ROOT, output_dir=ROOT/'runs'/'fresh', time_scale=args.time_scale, max_rounds=args.rounds)
        elif args.mode == 'refine':
            from universal_gamma42 import topology_repair
            with fast2.optimized_movement_engine():
                topology_repair(case, seed=args.seed, seconds=args.seconds, max_trials=300)
        else:
            from universal_final_loop import exact_loop_erasure
            from universal_final_compress import compress_paths
            exact_loop_erasure(case)
            compress_paths(case, seconds=args.seconds)

if __name__ == '__main__':
    main()
