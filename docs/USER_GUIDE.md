# User guide

Use Python 3.13 in a virtual environment (tested with 3.13.5). Install dependencies with `python -m pip install -r requirements.txt`.

- `python verify_results.py`: independently replay all published solutions and compare ESA fitness and final coordinates.
- `python main.py --case ISS --mode fresh`: V5.17 hybrid construction from scratch. `--time-scale` scales stage budgets; `--rounds` controls rounds.
- `python main.py --case JWST --mode refine --seconds 60`: Gamma.4.2 topology repair starting from the published solution (or a saved refinement).
- `python main.py --case ISS --mode compress --seconds 30`: exact loop erasure and path replacement.
- `--case all` selects all three benchmarks. CLI outputs are under `runs/`. Published `results/` remain unchanged.

Fresh runs are not expected to reproduce the accumulated final records with a single seed or short budget. Historical scripts in `experiments/` are archived, not supported portable entry points. Search budgets exclude verification and other overhead.
