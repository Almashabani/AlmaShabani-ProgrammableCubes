from pathlib import Path
from time import perf_counter
import json
import numpy as np
from cube_core import Problem, replay
from RUN_OFFICIAL_TRO import official_verify

root = Path(__file__).resolve().parent

def shorten_solution(case, seconds=120):
    # Lexuesi lokal kërkon emrin me shkronja të mëdha.
    # Verifikuesi ESA përdor emrin origjinal të rastit.
    config = root / "problems" / f"{case}.json"
    uppercase_config = config.with_name(f"{case.upper()}.json")
    if not uppercase_config.exists():
        uppercase_config.write_bytes(config.read_bytes())

    problem = Problem.official(root, case)
    saved = root / "verified_shorter" / case
    candidates = [
        root / "universal_solver_v515_command_optimized" / case / "best_moves.npy",
        saved / "best_moves.npy",
    ]

    # Zgjidh pikën më të mirë të nisjes sipas fitness-it të rillogaritur.
    best = None
    for path in candidates:
        if not path.is_file():
            continue
        array = np.load(path, allow_pickle=False)
        commands = [tuple(map(int, row)) for row in array]
        final, states, _ = replay(problem.initial, commands)
        score = problem.fitness(final, len(commands))
        if best is None or score < best[0]:
            best = (score, commands, states, problem.overlap(final))

    if best is None:
        raise FileNotFoundError(f"Nuk u gjet checkpoint për {case}")

    score, commands, states, correct = best
    start_moves = len(commands)
    start_correct = correct
    print(f"\n{case} | Nisja: {correct}/{problem.n} | {start_moves} lëvizje",
          flush=True)

    # Si provë të parë, shqyrto komandën e fundit të secilit kub.
    # Pas çdo shkurtimi, indekset dhe gjendjet llogariten sipas sekuencës së re.
    deadline = perf_counter() + seconds
    attempts = 0
    while perf_counter() < deadline:
        seen = set()
        improved = False

        for index in range(len(commands) - 1, -1, -1):
            if perf_counter() >= deadline:
                break
            cube, _ = commands[index]
            if cube in seen:
                continue
            seen.add(cube)
            attempts += 1

            # states[index] është gjendja pak para komandës që po provojmë ta heqim.
            try:
                final, suffix_states, _ = replay(
                    states[index], commands[index + 1:]
                )
            except ValueError:
                continue

            new_correct = problem.overlap(final)
            new_score = problem.fitness(final, len(commands) - 1)
            if new_correct < correct or new_score >= score:
                continue

            del commands[index]
            states = states[:index] + suffix_states
            correct, score = new_correct, new_score
            improved = True
            print(f"  Përmirësim: {correct}/{problem.n} | "
                  f"{len(commands)} lëvizje", flush=True)
            break

        if not improved:
            break

    esa_score, chromosome = official_verify(root, case, problem, commands)
    if not np.isclose(esa_score, score, atol=1e-9, rtol=0):
        raise ValueError(f"Fitness-i lokal dhe ai ESA ndryshojnë për {case}")

    report = {
        "case": case,
        "total": int(problem.n),
        "starting_correct": int(start_correct),
        "correct": int(correct),
        "starting_moves": start_moves,
        "moves": len(commands),
        "moves_saved": start_moves - len(commands),
        "attempts": attempts,
        "fitness": float(esa_score),
        "esa_verified": True,
    }

    saved.mkdir(parents=True, exist_ok=True)
    np.save(saved / "best_moves.npy", np.asarray(commands, dtype=np.int32))
    np.save(saved / "ESA_chromosome.npy", chromosome)
    (saved / "report.json").write_text(json.dumps(report, indent=2))
    print(f"  ESA PASSED | {correct}/{problem.n} | "
          f"{len(commands)} lëvizje | u kursyen {report['moves_saved']}",
          flush=True)
    return report
