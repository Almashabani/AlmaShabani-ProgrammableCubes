
from pathlib import Path
from time import perf_counter

import json
import numpy as np

from cube_core import Problem, replay
from RUN_OFFICIAL_TRO import official_verify

import performance_v5182 as fast2


ROOT = Path(__file__).resolve().parent


def exact_loop_erasure(case):

    started = perf_counter()

    p = Problem.official(ROOT, case)

    print("\n" + "=" * 60, flush=True)
    print("GAMMA.1:", case, flush=True)

    # ======================================
    # FIND AVAILABLE BASELINES
    # ======================================

    sources = [
        ROOT / "verified_shorter"
        / case / "best_moves.npy"
    ]

    for version in [
        "verified_elite_v4",
        "verified_gamma1",
        "verified_gamma2",
        "verified_gamma3",
        "verified_gamma4",
        "verified_gamma41",
        "verified_gamma42",
        "verified_final_compressed",

        "verified_elite_v4_beta",
        "verified_elite_v4_beta2",
        "verified_elite_v4_beta3",
        "verified_final_loop"
    ]:

        sources.append(
            ROOT / version
            / case / "checkpoint.npz"
        )

    candidates = []
    seen_commands = set()

    with fast2.optimized_movement_engine():

        for path in sources:

            if not path.exists():
                continue

            if path.suffix == ".npy":

                raw = np.load(
                    path,
                    allow_pickle=False
                )

            else:

                with np.load(
                    path,
                    allow_pickle=False
                ) as d:

                    raw = d["moves"].copy()

            commands = [
                tuple(map(int, row))
                for row in raw
            ]

            fingerprint = tuple(commands)

            if fingerprint in seen_commands:
                continue

            seen_commands.add(fingerprint)

            print(
                "Checking:",
                path.parent.parent.name,
                "| Commands:", len(commands),
                flush=True
            )

            state, _, bad = replay(
                p.initial, commands
            )

            assert not bad

            candidates.append({
                "source": str(
                    path.relative_to(ROOT)
                ),
                "commands": commands,
                "correct": int(p.overlap(state)),
                "fitness": float(
                    p.fitness(state, len(commands))
                )
            })

        assert candidates, "No baseline available"

        best = min(
            candidates,
            key=lambda x: (
                -x["correct"],
                x["fitness"]
            )
        )

        commands = best["commands"]

        initial_moves = len(commands)
        initial_correct = best["correct"]
        initial_fitness = best["fitness"]

        print("\nBASELINE", flush=True)
        print("Correct:", initial_correct)
        print("Commands:", initial_moves)
        print("Fitness:", initial_fitness)

        print(
            "Replaying full trajectory...",
            flush=True
        )

        final, states, bad = replay(
            p.initial, commands
        )

        assert not bad

        assert len(states) == len(commands) + 1

        # ======================================
        # EXACT LOOP ERASURE
        # ======================================

        stack_states = [tuple(states[0])]
        stack_commands = []

        state_index = {
            stack_states[0]: 0
        }

        loops = 0
        removed = 0

        for index, cmd in enumerate(commands):

            state = tuple(states[index + 1])

            if state in state_index:

                previous = state_index[state]

                removed_now = (
                    len(stack_commands)
                    + 1 - previous
                )

                removed += removed_now
                loops += 1

                for old_state in (
                    stack_states[previous + 1:]
                ):

                    state_index.pop(
                        old_state, None
                    )

                del stack_states[previous + 1:]
                del stack_commands[previous:]

                print(
                    "LOOP FOUND",
                    "| Original step:", index + 1,
                    "| Removed:", removed_now,
                    "| Total saved:", removed,
                    flush=True
                )

            else:

                stack_commands.append(cmd)
                stack_states.append(state)

                state_index[state] = (
                    len(stack_states) - 1
                )

        shortened = list(stack_commands)

        # Free trajectory memory

        del states
        del stack_states
        del state_index

        print("\n=== COMPRESSION RESULT ===")
        print("Loops found:", loops)
        print("Before:", initial_moves)
        print("After:", len(shortened))
        print("Commands saved:", removed)

        assert (
            initial_moves - len(shortened)
            == removed
        )

        # ======================================
        # EXACT FINAL STATE VERIFICATION
        # ======================================

        compressed_final, _, bad = replay(
            p.initial, shortened
        )

        assert not bad

        assert (
            tuple(compressed_final) == tuple(final)
        ), "Final configuration changed"

        new_correct = int(
            p.overlap(compressed_final)
        )

        new_fitness = float(
            p.fitness(
                compressed_final,
                len(shortened)
            )
        )

        assert new_correct == initial_correct

        assert new_fitness <= initial_fitness + 1e-12

    # ======================================
    # OFFICIAL ESA VERIFICATION
    # ======================================

    score, chromosome = official_verify(
        ROOT, case, p, shortened
    )

    assert np.isclose(
        score,
        new_fitness,
        atol=1e-9,
        rtol=0
    )

    # ======================================
    # INDEPENDENT GAMMA CHECKPOINT
    # ======================================

    folder = ROOT / "verified_final_loop" / case

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = folder / "checkpoint.npz"
    temp = folder / "checkpoint.tmp.npz"

    np.savez_compressed(
        temp,
        moves=np.asarray(
            shortened,
            dtype=np.int32
        ).reshape(-1, 2),
        chromosome=chromosome,
        correct=new_correct,
        fitness=score
    )

    temp.replace(checkpoint)

    report = {
        "version": "Final Loop Erasure",
        "algorithm": "Exact Loop Erasure",
        "case": case,
        "source": best["source"],
        "total": int(p.n),
        "starting_correct": initial_correct,
        "correct": new_correct,
        "starting_moves": initial_moves,
        "moves": len(shortened),
        "moves_saved": removed,
        "loops_removed": loops,
        "compression_percent": (
            100 * removed / max(1, initial_moves)
        ),
        "starting_fitness": initial_fitness,
        "fitness": float(score),
        "fitness_improvement": (
            initial_fitness - float(score)
        ),
        "final_state_identical": True,
        "elapsed": perf_counter() - started,
        "esa": "PASSED"
    }

    (folder / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== GAMMA.1 VERIFIED ===")
    print(json.dumps(report, indent=2))

    return report
