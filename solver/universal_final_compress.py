
from pathlib import Path
from time import perf_counter
from collections import Counter

import json
import numpy as np

from cube_core import (
    Problem,
    replay,
    action_for_command,
    advance
)

from route_planner import route_to_targets
from RUN_OFFICIAL_TRO import official_verify

import performance_v5182 as fast2

ROOT = Path(__file__).resolve().parents[1]


def compress_paths(case, seconds=180):

    started = perf_counter()

    p = Problem.official(ROOT, case)

    source = (
        ROOT / "runs" / "verified_final_loop"
        / case / "checkpoint.npz"
    )

    output = (
        ROOT / "runs" / "verified_final_compressed"
        / case / "checkpoint.npz"
    )

    assert source.exists()

    with np.load(source, allow_pickle=False) as d:

        commands = [
            tuple(map(int, row))
            for row in d["moves"]
        ]

    stats = Counter()

    print("\n=== GAMMA.2:", case, "===",
          flush=True)

    with fast2.optimized_movement_engine():

        final, states, bad = replay(
            p.initial, commands
        )

        assert not bad

        starting_correct = int(p.overlap(final))
        starting_moves = len(commands)

        starting_fitness = float(
            p.fitness(final, starting_moves)
        )

        print("Starting correct:", starting_correct)
        print("Starting moves:", starting_moves)
        print("Starting fitness:", starting_fitness)

        # Find consecutive moves of the same cube

        segments = []

        i = 0

        while i < len(commands):

            cube = commands[i][0]
            j = i + 1

            while (
                j < len(commands)
                and commands[j][0] == cube
            ):

                j += 1

            if j - i >= 2:

                segments.append((i, j, cube))

            i = j

        print(
            "Candidate segments:", len(segments),
            flush=True
        )

        stats["candidate_segments"] = len(segments)

        # Search longer paths first

        segments.sort(
            key=lambda x: x[1] - x[0],
            reverse=True
        )

        replacements = []

        deadline = perf_counter() + seconds

        for start, end, cube in segments:

            if perf_counter() >= deadline:
                break

            old_length = end - start

            initial_state = states[start]
            expected_state = states[end]

            goal = expected_state[cube]

            stats["bfs_attempts"] += 1

            # A strictly shorter path is required

            route, target, expanded = route_to_targets(
                p,
                initial_state,
                cube,
                {goal},
                max_depth=old_length - 1,
                max_nodes=10000,
                deadline=min(
                    deadline,
                    perf_counter() + 3
                )
            )

            stats["bfs_expanded"] += expanded

            if route is None:
                continue

            if len(route) >= old_length:
                continue

            try:

                checked, _, bad = replay(
                    initial_state,
                    list(route)
                )

            except (ValueError, AssertionError):

                stats["invalid_routes"] += 1
                continue

            if bad:
                continue

            if tuple(checked) != tuple(expected_state):
                continue

            saved = old_length - len(route)

            replacements.append(
                (start, end, list(route))
            )

            stats["successful_replacements"] += 1
            stats["commands_saved"] += saved

            print(
                "SHORTER PATH",
                "| Cube:", cube,
                "| Before:", old_length,
                "| After:", len(route),
                "| Saved:", saved,
                "| Total:", stats["commands_saved"],
                flush=True
            )

        # Replace from end to start so indices stay valid

        compressed = list(commands)

        for start, end, route in sorted(
            replacements,
            key=lambda x: x[0],
            reverse=True
        ):

            compressed[start:end] = route

        # Full configuration verification

        checked, _, bad = replay(
            p.initial,
            compressed
        )

        assert not bad
        assert tuple(checked) == tuple(final)

        correct = int(p.overlap(checked))

        fitness = float(
            p.fitness(checked, len(compressed))
        )

        assert correct == starting_correct

        assert len(compressed) <= starting_moves

        assert fitness <= starting_fitness + 1e-12

    # Official ESA verification

    score, chromosome = official_verify(
        ROOT,
        case,
        p,
        compressed
    )

    assert np.isclose(
        score,
        fitness,
        atol=1e-9,
        rtol=0
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = output.with_name(
        "checkpoint.tmp.npz"
    )

    np.savez_compressed(
        temp,
        moves=np.asarray(
            compressed,
            dtype=np.int32
        ).reshape(-1, 2),
        chromosome=chromosome,
        correct=correct,
        fitness=score
    )

    temp.replace(output)

    improvement = starting_fitness - float(score)

    if abs(improvement) < 1e-12:

        improvement = 0.0

    report = {
        "version": "Final Path Compression",
        "algorithm": "Local Path Replacement",
        "case": case,
        "total": int(p.n),
        "correct": correct,
        "starting_moves": starting_moves,
        "moves": len(compressed),
        "moves_saved": starting_moves - len(compressed),
        "starting_fitness": starting_fitness,
        "fitness": float(score),
        "fitness_improvement": improvement,
        "statistics": dict(stats),
        "final_state_identical": True,
        "elapsed": perf_counter() - started,
        "esa": "PASSED"
    }

    (output.parent / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== GAMMA.2 VERIFIED ===")

    print(json.dumps(report, indent=2))

    return report