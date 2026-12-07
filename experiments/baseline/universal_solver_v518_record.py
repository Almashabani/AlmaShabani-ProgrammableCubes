
# ============================================================
# ESA SpOC-3 Programmable Cubes
# V5.18 - Advanced Adaptive Optimization Engine
# ============================================================

from pathlib import Path
from random import Random
from time import perf_counter
from math import sqrt, log

import json
import os
import zipfile
import numpy as np

from cube_core import Problem
from route_planner import solve_macros
from coupled_planner import pair_repair
from RUN_OFFICIAL_TRO import official_verify

from universal_solver_v517 import (
    isolated_engine,
    save_solution
)

import placement_v515 as topology
import universal_solver_v5121 as optimizer


DEFAULT_ROOT = Path(__file__).resolve().parent


# ============================================================
# 1. ADAPTIVE SEARCH PROFILES
# ============================================================

def build_profiles(level=0):

    level = min(3, max(0, level))

    return {

        "fast_mobility": {
            "name": "fast_mobility",
            "mode": "mobility",
            "target_seconds": 4 + level * 2,
            "beam": 12 + level * 4,
            "helpers": 14 + level * 4,
            "detours": 3 + level,
            "depth": 75 + level * 10,
            "nodes": 2400 + level * 800,
            "targets": 50 + level * 10,
            "moves_per_helper": 4 + level
        },

        "deep_mobility": {
            "name": "deep_mobility",
            "mode": "mobility",
            "target_seconds": 8 + level * 3,
            "beam": 24 + level * 8,
            "helpers": 20 + level * 4,
            "detours": 5 + level,
            "depth": 100 + level * 15,
            "nodes": 4000 + level * 1200,
            "targets": 45 + level * 10,
            "moves_per_helper": 5 + level
        },

        "blocked_repair": {
            "name": "blocked_repair",
            "mode": "blocked",
            "target_seconds": 12 + level * 4,
            "beam": 28 + level * 8,
            "helpers": 24 + level * 4,
            "detours": 6 + level,
            "depth": 110 + level * 15,
            "nodes": 5000 + level * 1500,
            "targets": 40 + level * 10,
            "moves_per_helper": 5 + level
        },

        "diversified": {
            "name": "diversified",
            "mode": "diversified",
            "target_seconds": 8 + level * 3,
            "beam": 32 + level * 8,
            "helpers": 24 + level * 4,
            "detours": 5 + level,
            "depth": 100 + level * 15,
            "nodes": 4500 + level * 1500,
            "targets": 60 + level * 10,
            "moves_per_helper": 5 + level
        }
    }


# ============================================================
# 2. STRATEGY PERFORMANCE TRACKING
# ============================================================

def new_strategy_stats():

    return {
        "attempts": 0,
        "successes": 0,
        "gain": 0,
        "seconds": 0.0,
        "commands_added": 0,
        "fitness_gain": 0.0
    }


def choose_strategy(metrics, rng):

    untested = [
        name
        for name, s in metrics.items()
        if s["attempts"] == 0
    ]

    if untested:
        return rng.choice(untested)

    total_attempts = sum(
        s["attempts"]
        for s in metrics.values()
    )

    priorities = {}

    for name, s in metrics.items():

        reward = (
            60.0 * s["gain"]
            / max(s["seconds"], 1.0)
        )

        exploration = 1.5 * sqrt(
            log(1 + total_attempts)
            / s["attempts"]
        )

        priorities[name] = (
            reward
            + exploration
            + rng.random() * 0.05
        )

    return max(
        priorities,
        key=priorities.get
    )


# ============================================================
# 3. UNIVERSAL OPTIMIZATION
# ============================================================

def adaptive_optimize(
    case,
    seed=5181,
    root=None,
    source_seed=5171,
    search_seconds=1800,
    max_trials=60,
    stagnation_limit=12,
    resume=True
):

    root = (
        DEFAULT_ROOT
        if root is None
        else Path(root).resolve()
    )

    if search_seconds <= 0:
        raise ValueError("Invalid search budget")

    p = Problem.official(root, case)

    rng = Random(seed)

    source = (
        root
        / "universal_solver_v517"
        / case
        / f"seed_{source_seed}"
        / "best_moves.npy"
    )

    folder = (
        root
        / "universal_solver_v518"
        / case
        / f"seed_{seed}"
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    resume_path = folder / "best_moves.npy"

    # Only V5.17 and V5.18 solutions are allowed.
    # Never load historical V5.15 solutions.

    source = root / "universal_solver_v515_command_optimized" / case / "best_moves.npy"
    if not source.is_file():
        raise FileNotFoundError(source)
    candidates = [source]

    if resume and resume_path.exists():
        candidates.append(resume_path)

    moves = None
    state = None
    score = None
    selected_source = None

    with isolated_engine(optimizer):

        optimizer.ROOT = root

        for path in candidates:

            if not path.exists():
                continue

            raw = np.load(
                path,
                allow_pickle=False
            )

            candidate = [
                tuple(map(int, row))
                for row in raw
            ]

            s, f = optimizer.verify(
                p, case, candidate
            )

            if (
                moves is None
                or (
                    p.overlap(s) >= p.overlap(state)
                    and f < score
                )
            ):

                moves = candidate
                state = s
                score = float(f)
                selected_source = path

    if moves is None:
        raise FileNotFoundError(source)

    started = perf_counter()

    deadline = started + search_seconds

    starting_correct = int(
        p.overlap(state)
    )

    starting_moves = len(moves)
    starting_score = float(score)

    names = [
        "fast_mobility",
        "deep_mobility",
        "blocked_repair",
        "diversified",
        "pair_bfs",
        "macro_support",
        "macro_balanced"
    ]

    metrics = {
        name: new_strategy_stats()
        for name in names
    }

    history = []

    stagnant = 0
    level = 0
    trials = 0

    pair_states = 0
    topology_states = 0
    pairs_tested = 0

    stop_reason = "search_budget"

    print("\n" + "=" * 60)
    print("V5.18 ADAPTIVE OPTIMIZATION:", case)
    print("=" * 60)
    print("Starting:", starting_correct, "/", p.n)
    print("Moves:", starting_moves)
    print("Fitness:", starting_score)
    print("Source:", selected_source)
    print("Search budget:", search_seconds)
    print("Historical V5.15 checkpoint: YES")


    # ========================================================
    # 4. REPORTS AND CHECKPOINTS
    # ========================================================

    def report():

        correct = int(p.overlap(state))

        return {
            "version": "V5.18",
            "case": case,
            "seed": seed,
            "source": str(selected_source),
            "historical_checkpoint_used": True,
            "resumed": selected_source == resume_path,
            "initial_correct": int(
                p.overlap(p.initial)
            ),
            "starting_correct": starting_correct,
            "correct": correct,
            "total": int(p.n),
            "remaining": int(p.n) - correct,
            "accuracy": 100 * correct / p.n,
            "cubes_gained": (
                correct - starting_correct
            ),
            "starting_moves": starting_moves,
            "moves": len(moves),
            "starting_fitness": starting_score,
            "fitness": float(score),
            "fitness_improvement": (
                starting_score - score
            ),
            "search_level": level,
            "trials": trials,
            "pair_states": pair_states,
            "pairs_tested": pairs_tested,
            "topology_states": topology_states,
            "strategy_metrics": metrics,
            "history": history,
            "stop_reason": stop_reason,
            "elapsed_seconds": (
                perf_counter() - started
            ),
            "esa_verified": True
        }


    def checkpoint():

        save_solution(
            root,
            folder,
            p,
            case,
            moves,
            state,
            score,
            report()
        )

        backup = root.parent / (
            f"V518_{case}_SEED{seed}_LATEST.zip"
        )

        temp = Path(str(backup) + ".tmp")

        with zipfile.ZipFile(
            temp,
            "w",
            zipfile.ZIP_DEFLATED
        ) as z:

            z.write(
                root / "universal_solver_v518_record.py",
                "universal_solver_v518_record.py"
            )

            for file in folder.iterdir():

                if (
                    file.is_file()
                    and file.suffix != ".tmp"
                ):

                    z.write(file, file.name)

        os.replace(temp, backup)


    def consider(candidate):

        nonlocal moves, state, score

        if len(candidate) > p.max_cmds:
            return False

        new_state, new_score = optimizer.verify(
            p,
            case,
            candidate
        )

        if p.overlap(new_state) < p.overlap(state):
            return False

        if new_score >= score - 1e-12:
            return False

        moves = list(candidate)
        state = new_state
        score = float(new_score)

        return True


    # ========================================================
    # 5. ADAPTIVE OPTIMIZATION LOOP
    # ========================================================

    with isolated_engine(topology), \
         isolated_engine(optimizer):

        topology.ROOT = root
        optimizer.ROOT = root

        topology.save_best = (
            lambda *args, **kwargs: None
        )

        optimizer.save_best = (
            lambda *args, **kwargs: None
        )

        checkpoint()

        for trial_id in range(max_trials):

            remaining_time = (
                deadline - perf_counter()
            )

            if remaining_time <= 0:
                stop_reason = "search_budget"
                break

            if p.overlap(state) == p.n:
                stop_reason = "all_cubes_correct"
                break

            if len(moves) >= p.max_cmds:
                stop_reason = "command_limit"
                break

            if stagnant >= stagnation_limit:
                stop_reason = "stagnation_limit"
                break

            trials = trial_id + 1

            # Increase the search neighborhood
            # after consecutive failed attempts.

            level = min(
                3,
                stagnant // 3
            )

            profiles = build_profiles(level)

            method = choose_strategy(
                metrics, rng
            )

            # A new random seed for every trial.

            trial_seed = (
                seed + trial_id * 193
            )

            trial_rng = Random(trial_seed)

            slot = min(
                remaining_time,
                min(
                    150.0,
                    max(
                        25.0,
                        20.0 + p.n * 0.06
                    )
                ) * (1 + level * 0.20)
            )

            local_deadline = (
                perf_counter() + slot
            )

            before = int(p.overlap(state))
            old_moves = len(moves)
            old_score = float(score)

            t0 = perf_counter()

            accepted = False

            print(
                "\nTRIAL:", trials,
                "| Strategy:", method,
                "| Level:", level,
                "| Correct:", before,
                "| Budget:", round(slot, 2),
                flush=True
            )


            # -----------------------------------------------
            # A. Topology repair with variable neighborhoods
            # -----------------------------------------------

            if method in profiles:

                profile = dict(profiles[method])

                profile["seconds"] = slot

                profile["target_seconds"] = min(
                    slot,
                    profile["target_seconds"]
                )

                topology.apply_profile515(
                    profile
                )

                passes = 0

                while (
                    perf_counter() < local_deadline
                    and passes < 15 + level * 5
                    and p.overlap(state) < p.n
                ):

                    new_moves, new_state, new_score, info = (
                        topology.placement_round(
                            p,
                            case,
                            moves,
                            state,
                            score,
                            folder,
                            trial_rng,
                            local_deadline
                        )
                    )

                    topology_states += int(
                        info.get("expansions", 0)
                    )

                    passes += 1

                    if info["improvements"] == 0:
                        break

                    if p.overlap(new_state) < p.overlap(state):
                        break

                    if new_score >= score - 1e-12:
                        break

                    moves = list(new_moves)
                    state = new_state
                    score = float(new_score)

                    accepted = True

                    checkpoint()


            # -----------------------------------------------
            # B. Coordinated Pair Repair
            # -----------------------------------------------

            elif method == "pair_bfs":

                pair = pair_repair(
                    p,
                    state,
                    seconds=slot,
                    seed=trial_seed,
                    max_pairs=120 + level * 100,
                    max_depth=20 + level * 8,
                    max_states=3500 + level * 2500
                )

                pair_states += int(
                    pair.states_expanded
                )

                pairs_tested += int(
                    pair.searched_pairs
                )

                if pair.commands:

                    accepted = consider(
                        moves + list(pair.commands)
                    )

                    if accepted:
                        checkpoint()


            # -----------------------------------------------
            # C. Macro construction continuation
            # -----------------------------------------------

            else:

                mode = (
                    "support"
                    if method == "macro_support"
                    else "balanced"
                )

                result = solve_macros(
                    problem=p,
                    seconds=slot,
                    seed=trial_seed,
                    max_depth=75 + level * 15,
                    max_nodes=2800 + level * 1500,
                    max_routes=150 + level * 30,
                    max_commands=p.max_cmds,
                    mode=mode,
                    initial=state,
                    prefix_length=len(moves)
                )

                if result.commands:

                    accepted = consider(
                        moves + list(result.commands)
                    )

                    if accepted:
                        checkpoint()


            # -----------------------------------------------
            # D. Measure performance
            # -----------------------------------------------

            after = int(
                p.overlap(state)
            )

            gain = after - before

            elapsed = (
                perf_counter() - t0
            )

            s = metrics[method]

            s["attempts"] += 1
            s["seconds"] += elapsed
            s["gain"] += gain

            s["commands_added"] += (
                len(moves) - old_moves
            )

            s["fitness_gain"] += (
                old_score - score
            )

            if accepted:

                s["successes"] += 1
                stagnant = 0

            else:

                stagnant += 1

            history.append({
                "trial": trials,
                "strategy": method,
                "level": level,
                "before": before,
                "after": after,
                "gain": gain,
                "seconds": elapsed,
                "moves": len(moves),
                "fitness": float(score),
                "accepted": accepted
            })

            print(
                "TRIAL RESULT:",
                f"{after}/{p.n}",
                "| Gain:", gain,
                "| Fitness:", score,
                "| Time:", round(elapsed, 2),
                "| Stagnant:", stagnant,
                flush=True
            )

            checkpoint()

        else:

            stop_reason = "max_trials"


        # ====================================================
        # 6. FINAL VERIFICATION
        # ====================================================

        final, final_score = optimizer.verify(
            p,
            case,
            moves
        )

        assert final == state

        assert abs(
            final_score - score
        ) < 1e-8

        assert p.overlap(final) >= starting_correct

        assert final_score <= starting_score + 1e-10

        assert len(moves) <= p.max_cmds

        state = final
        score = float(final_score)

        checkpoint()


    final_report = report()

    print("\n=== V5.18 FINAL RESULT ===")
    print("Dataset:", case)
    print("Correct:", p.overlap(state), "/", p.n)
    print("Gained:", p.overlap(state) - starting_correct)
    print("Moves:", len(moves))
    print("Fitness:", score)
    print("Stop reason:", stop_reason)

    print("\n=== STRATEGY PERFORMANCE ===")

    for name, s in metrics.items():

        print(
            name,
            "| Attempts:", s["attempts"],
            "| Successes:", s["successes"],
            "| Gain:", s["gain"],
            "| Seconds:", round(s["seconds"], 2)
        )

    print("ESA VERIFICATION: PASSED")

    return final_report
