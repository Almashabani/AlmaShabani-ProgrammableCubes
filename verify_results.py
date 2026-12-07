from pathlib import Path
import sys
import os
import json
import numpy as np

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT

sys.path.insert(0, str(ROOT / "solver"))
sys.setrecursionlimit(20000)



from cube_core import Problem, replay
from RUN_OFFICIAL_TRO import official_verify
import performance_v5182 as fast2

status = json.loads(
    (PROJECT / "results" / "final_results.json").read_text()
)

for record in status["records"]:

    case = record["case"]

    path = (
        PROJECT / "results" / case / "best_moves.npy"
    )

    moves = [
        tuple(map(int, row))
        for row in np.load(path, allow_pickle=False)
    ]

    p = Problem.official(ROOT, case)

    with fast2.optimized_movement_engine():

        state, _, bad = replay(p.initial, moves)

    assert not bad
    assert len(moves) <= p.max_cmds
    assert len(moves) == record["moves"]

    correct = int(p.overlap(state))

    assert correct == record["correct"]

    score, _ = official_verify(ROOT, case, p, moves)

    assert np.isclose(
        score,
        record["fitness"],
        atol=1e-9,
        rtol=0
    )

    print(
        case,
        "|", correct, "/", p.n,
        "| Moves:", len(moves),
        "| Fitness:", score,
        "| PASSED"
    )

print("ALL FINAL RESULTS VERIFIED")