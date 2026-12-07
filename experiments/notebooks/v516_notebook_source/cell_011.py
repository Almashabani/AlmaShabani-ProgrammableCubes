
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.16
# PHASE 4 - ADAPTIVE COORDINATED PAIR REPAIR
# ============================================================

from pathlib import Path
from time import perf_counter

import json
import os
import zipfile
import numpy as np

from cube_core import Problem
from coupled_planner import pair_repair
from route_planner import solve_macros
from RUN_OFFICIAL_TRO import official_verify

import universal_solver_v5121 as optimizer

ROOT = Path("/kaggle/working/twocube_official_test")

SOURCE516P4 = ROOT / "universal_solver_v516_repair"

OUT516P4 = ROOT / "universal_solver_v516_pair_repair"

OUT516P4.mkdir(parents=True, exist_ok=True)

SEED516P4 = 5165

CASES = ["ISS", "JWST", "Enterprise"]


# ============================================================
# 1. SAVE VERIFIED CHECKPOINT
# ============================================================

def save516_pair(case, moves, chromosome, report):

    folder = OUT516P4 / case
    folder.mkdir(parents=True, exist_ok=True)

    temp = folder / "best_moves.tmp"

    with open(temp, "wb") as f:

        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(temp, folder / "best_moves.npy")

    np.save(
        folder / "ESA_chromosome.npy",
        chromosome
    )

    (folder / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    backup = Path(
        f"/kaggle/working/V516_{case}_PAIR_REPAIR.zip"
    )

    temp_zip = Path(str(backup) + ".tmp")

    with zipfile.ZipFile(
        temp_zip, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for file in folder.iterdir():

            if file.is_file():
                z.write(file, file.name)

    os.replace(temp_zip, backup)

    print("Checkpoint saved:", folder, flush=True)


# ============================================================
# 2. UNIVERSAL PAIR REPAIR
# ============================================================

def universal_pair_repair(case, seed):

    started = perf_counter()

    p = Problem.official(ROOT, case)

    source = (
        SOURCE516P4 / case / "best_moves.npy"
    )

    raw = np.load(source, allow_pickle=False)

    best = [
        tuple(map(int, row))
        for row in raw
    ]

    state, score = optimizer.verify(
        p, case, best
    )

    esa, chromosome = official_verify(
        ROOT, case, p, best
    )

    assert abs(esa - score) < 1e-8

    starting_correct = int(p.overlap(state))
    starting_moves = len(best)
    starting_score = float(score)

    initial_correct = int(
        p.overlap(p.initial)
    )

    history = []

    stats = {
        "pair_improvements": 0,
        "macro_improvements": 0,
        "pair_cubes_gained": 0,
        "macro_cubes_gained": 0,
        "searched_pairs": 0,
        "expanded_states": 0
    }

    print("\n" + "=" * 60)
    print("V5.16 COORDINATED PAIR REPAIR:", case)
    print("=" * 60)

    print("Starting:", starting_correct, "/", p.n)
    print("Moves:", starting_moves)
    print("Fitness:", starting_score)
    print("Historical V5.15 checkpoint: NO")

    # Same adaptive formula for every dataset.

    budget = min(
        300.0,
        max(45.0, 30.0 + p.n * 0.15)
    )

    profiles = [
        {
            "name": "fast-pair-search",
            "seconds": budget,
            "pairs": 60,
            "depth": 12,
            "states": 1500,
            "passes": 3
        },
        {
            "name": "deep-pair-search",
            "seconds": budget,
            "pairs": 100,
            "depth": 20,
            "states": 3500,
            "passes": 3
        },
        {
            "name": "extended-pair-search",
            "seconds": budget,
            "pairs": 160,
            "depth": 28,
            "states": 6000,
            "passes": 3
        }
    ]


    def make_report():

        correct = int(p.overlap(state))

        return {
            "version": "V5.16",
            "phase": "coordinated_pair_repair",
            "case": case,
            "seed": seed,
            "historical_checkpoint_used": False,
            "initial_correct": initial_correct,
            "starting_correct": starting_correct,
            "correct": correct,
            "total": int(p.n),
            "cubes_gained": (
                correct - starting_correct
            ),
            "remaining": int(p.n) - correct,
            "accuracy": 100 * correct / p.n,
            "starting_moves": starting_moves,
            "moves": len(best),
            "starting_fitness": starting_score,
            "fitness": float(score),
            "stats": stats,
            "history": history,
            "elapsed_seconds": (
                perf_counter() - started
            ),
            "esa_verified": True
        }


    # Protect the current verified solution.

    save516_pair(
        case, best, chromosome, make_report()
    )


    # ========================================================
    # 3. VERIFIED ACCEPTANCE
    # ========================================================

    def consider(extra, method):

        nonlocal best, state, score, chromosome

        if not extra:
            return False

        candidate = best + [
            tuple(map(int, a))
            for a in extra
        ]

        if len(candidate) > p.max_cmds:
            return False

        before = int(p.overlap(state))

        candidate_state, candidate_score = (
            optimizer.verify(p, case, candidate)
        )

        correct = int(
            p.overlap(candidate_state)
        )

        if not (
            correct >= before
            and candidate_score < score - 1e-12
        ):

            print("Candidate rejected.")
            return False

        esa, candidate_chromosome = official_verify(
            ROOT, case, p, candidate
        )

        assert abs(
            esa - candidate_score
        ) < 1e-8

        best = candidate
        state = candidate_state
        score = float(esa)
        chromosome = candidate_chromosome

        gain = correct - before

        stats[f"{method}_improvements"] += 1
        stats[f"{method}_cubes_gained"] += gain

        save516_pair(
            case, best, chromosome, make_report()
        )

        print(
            "NEW ESA VERIFIED:",
            f"{correct}/{p.n}",
            "| Method:", method,
            "| Gained:", gain,
            "| Moves:", len(best),
            "| Fitness:", score,
            flush=True
        )

        return True


    # ========================================================
    # 4. ADAPTIVE PAIR SEARCH
    # ========================================================

    for profile_id, profile in enumerate(profiles):

        if p.overlap(state) == p.n:
            break

        print("\nPROFILE:", profile["name"])
        print("Budget:", profile["seconds"])
        print("Max pairs:", profile["pairs"])
        print("Max depth:", profile["depth"])
        print("Max states:", profile["states"])

        deadline = (
            perf_counter() + profile["seconds"]
        )

        for pass_id in range(profile["passes"]):

            if p.overlap(state) == p.n:
                break

            remaining_time = (
                deadline - perf_counter()
            )

            if remaining_time <= 0:
                break

            trial_seed = (
                seed
                + profile_id * 100
                + pass_id * 193
            )

            before = int(p.overlap(state))

            record = {
                "profile": profile["name"],
                "pass": pass_id + 1,
                "seed": trial_seed,
                "before": before,
                "pair_accepted": False,
                "macro_accepted": False
            }

            try:

                trial = pair_repair(
                    p,
                    state,
                    seconds=remaining_time,
                    seed=trial_seed,
                    max_pairs=profile["pairs"],
                    max_depth=profile["depth"],
                    max_states=profile["states"]
                )

                stats["searched_pairs"] += int(
                    trial.searched_pairs
                )

                stats["expanded_states"] += int(
                    trial.states_expanded
                )

                print(
                    "\nPASS:", pass_id + 1,
                    "| Pairs:", trial.searched_pairs,
                    "| Expanded:", trial.states_expanded,
                    "| Commands:", len(trial.commands),
                    flush=True
                )

                record["searched_pairs"] = int(
                    trial.searched_pairs
                )

                record["expanded_states"] = int(
                    trial.states_expanded
                )

                if not trial.commands:

                    print(
                        "No pair improvement found."
                    )

                elif consider(
                    trial.commands, "pair"
                ):

                    record["pair_accepted"] = True

                    # Try additional macro construction
                    # after successful pair repair.

                    macro_budget = min(
                        90.0,
                        max(15.0, p.n * 0.05),
                        max(0.0, deadline - perf_counter())
                    )

                    if (
                        p.overlap(state) < p.n
                        and macro_budget > 0.1
                    ):

                        print(
                            "Trying macro continuation..."
                        )

                        after = solve_macros(
                            problem=p,
                            seconds=macro_budget,
                            seed=trial_seed + 17,
                            max_depth=65,
                            max_nodes=2200,
                            max_routes=100,
                            max_commands=p.max_cmds,
                            mode="support",
                            initial=state,
                            prefix_length=len(best)
                        )

                        record["macro_accepted"] = (
                            consider(
                                after.commands,
                                "macro"
                            )
                        )

            except Exception as e:

                record["error"] = str(e)

                print(
                    "PAIR SEARCH ERROR:",
                    type(e).__name__,
                    str(e),
                    flush=True
                )

            record["after"] = int(
                p.overlap(state)
            )

            history.append(record)

            save516_pair(
                case,
                best,
                chromosome,
                make_report()
            )

            # Try the next pass/profile even if
            # no improvement was found.


    # ========================================================
    # 5. FINAL VERIFICATION
    # ========================================================

    state, score = optimizer.verify(
        p, case, best
    )

    esa, chromosome = official_verify(
        ROOT, case, p, best
    )

    assert abs(esa - score) < 1e-8

    assert int(p.overlap(state)) >= starting_correct

    assert score <= starting_score + 1e-10

    assert len(best) <= p.max_cmds

    report = make_report()

    save516_pair(
        case, best, chromosome, report
    )

    print("\n=== V5.16 PAIR REPAIR RESULT ===")
    print("Dataset:", case)
    print("Starting:", starting_correct)
    print("Correct:", report["correct"], "/", p.n)
    print("Cubes gained:", report["cubes_gained"])
    print("Remaining:", report["remaining"])
    print("Moves:", report["moves"])
    print("Fitness:", report["fitness"])
    print("Statistics:", stats)
    print("Time:", round(report["elapsed_seconds"], 2))
    print("ESA VERIFICATION: PASSED")

    return report


# ============================================================
# 6. RUN ALL DATASETS
# ============================================================

results516p4 = []

print("=== V5.16 PHASE 4 - COORDINATED PAIR REPAIR ===")

for case in CASES:

    try:

        result = universal_pair_repair(
            case, SEED516P4
        )

        results516p4.append(result)

    except Exception as e:

        print(
            "CASE ERROR:",
            case,
            type(e).__name__,
            str(e),
            flush=True
        )

summary = Path(
    "/kaggle/working/V516_PAIR_REPAIR_SUMMARY.json"
)

summary.write_text(
    json.dumps(results516p4, indent=2)
)

print("\n=== V5.16 PHASE 4 FINAL SUMMARY ===")

for r in results516p4:

    print(
        r["case"],
        f'{r["correct"]}/{r["total"]}',
        "| Gained:", r["cubes_gained"],
        "| Pair gain:", r["stats"]["pair_cubes_gained"],
        "| Macro gain:", r["stats"]["macro_cubes_gained"],
        "| Moves:", r["moves"],
        "| Fitness:", r["fitness"],
        "| Time:", round(r["elapsed_seconds"], 2),
        "| ESA: PASSED"
    )

print("Verified:", len(results516p4), "/", len(CASES))
print("Summary:", summary)

print("=== V5.16 PHASE 4 COMPLETED ===")