# Portability checks

Tested on Linux with Python 3.13.5 and the versions in requirements.txt (preinstalled).

- All 14 active Python modules and both root scripts compile.
- `verify_results.py` run from `/tmp`: all three ESA scores and final states passed.
- All saved result files, historical reports, input NPY arrays and two ESA evaluator source files preserved byte-for-byte.
- Duplicate Enterprise specification removed only after byte equality; JSON data paths relocated. No case-insensitive filename collisions remain.
- Fresh ISS smoke test: 118/148, 271 moves, fitness -0.7560099941211053, ESA passed; no historical checkpoint used.
- ISS compression smoke test: 148/148, 485 moves, ESA passed.
- JWST and ISS refinement smoke tests completed; no new record.

See reports/PORTABILITY_VERIFICATION.txt for actual output. These smoke tests do not establish equivalent final performance or full reproducibility from scratch. Windows/macOS, clean dependency installation and long-running fresh/refine tests on all benchmarks were not tested. Historical experimental scripts retain their original notebook assumptions and are not supported entry points.
