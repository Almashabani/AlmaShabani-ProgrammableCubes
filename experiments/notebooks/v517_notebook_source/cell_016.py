
%%writefile /kaggle/working/twocube_official_test/universal_solver_v517.py

# ============================================================
# ESA SpOC-3 Programmable Cubes
# Universal Adaptive Hybrid Solver V5.17
# ============================================================

from pathlib import Path
from random import Random
from time import perf_counter
from contextlib import contextmanager

import json
import os
import numpy as np

from cube_core import Problem
from route_planner import solve_macros
from coupled_planner import pair_repair
from RUN_OFFICIAL_TRO import official_verify

import placement_v515 as topology
import universal_solver_v5121 as optimizer


DEFAULT_ROOT = Path(__file__).resolve().parent


# ============================================================
# 1. ISOLATE LEGACY ENGINE SETTINGS
# ============================================================

@contextmanager
def isolated_engine(module):

    settings = {
        key: value
        for key, value in vars(module).items()
        if key.isupper() or key == "save_best"
    }

    try:
        yield module

    finally:

        for key in list(vars(module)):

            if key.isupper() and key not in settings:
                delattr(module, key)

        for key, value in settings.items():
            setattr(module, key, value)


# ============================================================
# 2. VERIFIED CHECKPOINT SAVING
# ============================================================

def save_solution(root, folder, p, case,
                  moves, state, score, report):

    folder.mkdir(parents=True, exist_ok=True)

    esa, chromosome = official_verify(
        root, case, p, moves
    )

    if abs(float(esa) - float(score)) > 1e-8:
        raise ValueError("ESA fitness mismatch")

    if len(moves) > p.max_cmds:
        raise ValueError("Command limit exceeded")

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

    temp_report = folder / "report.tmp"

    temp_report.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    os.replace(
        temp_report,
        folder / "report.json"
    )


# ============================================================
# 3. UNIVERSAL ADAPTIVE HYBRID SOLVER
# ============================================================

def universal_solver(
    case,
    seed=5171,
    root=None,
    output_dir=None,
    time_scale=1.0,
    max_rounds=3,
    command_optimization=True
):

    if time_scale <= 0:
        raise ValueError("time_scale must be positive")

    if max_rounds < 1:
        raise ValueError("max_rounds must be positive")

    root = (
        DEFAULT_ROOT
        if root is None
        else Path(root).resolve()
    )

    output_dir = (
        root / "universal_solver_v517"
        if output_dir is None
        else Path(output_dir).resolve()
    )

    folder = output_dir / case / f"seed_{seed}"

    # --------------------------------------------------------
    # Load problem. Never load historical best_moves.npy.
    # --------------------------------------------------------

    p = Problem.official(root, case)

    rng = Random(seed)
    started = perf_counter()

    moves = []
    state = p.initial

    score = float(
        p.fitness(state, 0)
    )

    initial_correct = int(p.overlap(state))

    history = []

    stats = {
        "construction_gain": 0,
        "topology_gain": 0,
        "pair_gain": 0,
        "macro_gain": 0,
        "commands_saved": 0,
        "pair_states_expanded": 0,
        "pairs_tested": 0,
        "topology_expansions": 0
    }

    print("\n" + "=" * 60)
    print("UNIVERSAL HYBRID SOLVER V5.17:", case)
    print("=" * 60)

    print("Seed:", seed)
    print("Cubes:", p.n)
    print("Types:", len(set(p.types)))
    print("Maximum commands:", p.max_cmds)
    print("Initial correct:", initial_correct)
    print("Initial commands: 0")
    print("Historical checkpoint used: NO")
    print("Time scale:", time_scale)
    print("Maximum adaptive rounds:", max_rounds)


    def budget(value):

        return max(
            0.1,
            float(value) * time_scale
        )


    def make_report(verified=False):

        correct = int(p.overlap(state))

        return {
            "version": "V5.17",
            "algorithm": "Adaptive Hybrid Solver",
            "case": case,
            "seed": seed,
            "time_scale": time_scale,
            "max_rounds": max_rounds,
            "historical_checkpoint_used": False,
            "initial_correct": initial_correct,
            "correct": correct,
            "total": int(p.n),
            "remaining": int(p.n) - correct,
            "accuracy": 100 * correct / p.n,
            "cubes_gained": correct - initial_correct,
            "moves": len(moves),
            "max_commands": int(p.max_cmds),
            "fitness": float(score),
            "stats": dict(stats),
            "history": list(history),
            "elapsed_seconds": (
                perf_counter() - started
            ),
            "esa_verified": verified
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
            make_report(verified=True)
        )


    # --------------------------------------------------------
    # Accept only verified non-degrading solutions.
    # --------------------------------------------------------

    def consider(extra, method):

        nonlocal moves, state, score

        extra = [
            tuple(map(int, a))
            for a in extra
        ]

        if not extra:
            return False

        candidate = moves + extra

        if len(candidate) > p.max_cmds:
            return False

        before = int(p.overlap(state))

        new_state, new_score = optimizer.verify(
            p, case, candidate
        )

        correct = int(p.overlap(new_state))

        if (
            correct < before
            or new_score >= score - 1e-12
        ):
            return False

        moves = candidate
        state = new_state
        score = float(new_score)

        gain = correct - before

        stats[f"{method}_gain"] += gain

        history.append({
            "method": method,
            "before": before,
            "after": correct,
            "gain": gain,
            "moves": len(moves),
            "fitness": score
        })

        print(
            "NEW ESA VERIFIED:",
            f"{correct}/{p.n}",
            "| Method:", method,
            "| Gain:", gain,
            "| Moves:", len(moves),
            "| Fitness:", score,
            flush=True
        )

        checkpoint()

        return True


    # --------------------------------------------------------
    # Macro construction and continuation.
    # --------------------------------------------------------

    def run_macro(mode, seconds, trial_seed,
                  method="construction"):

        if p.overlap(state) == p.n:
            return False

        if len(moves) >= p.max_cmds:
            return False

        result = solve_macros(
            problem=p,
            seconds=seconds,
            seed=trial_seed,
            max_depth=65,
            max_nodes=2200,
            max_routes=120,
            max_commands=p.max_cmds,
            mode=mode,
            initial=state,
            prefix_length=len(moves)
        )

        return consider(
            result.commands,
            method
        )


    # --------------------------------------------------------
    # Run all engines without notebook global variables.
    # --------------------------------------------------------

    with isolated_engine(topology), \
         isolated_engine(optimizer):

        topology.ROOT = root
        optimizer.ROOT = root

        # Redirect legacy engine writes.
        # Verified outputs are saved by our controller.

        topology.save_best = (
            lambda *args, **kwargs: None
        )

        optimizer.save_best = (
            lambda *args, **kwargs: None
        )


        # ====================================================
        # PHASE A - CONSTRUCTION FROM SCRATCH
        # ====================================================

        print("\n=== PHASE A: CONSTRUCTION ===")

        construction_budget = budget(
            min(
                600.0,
                max(60.0, 40.0 + p.n * 0.20)
            )
        )

        run_macro(
            "balanced",
            construction_budget,
            seed
        )

        support_budget = budget(
            min(
                600.0,
                max(60.0, 40.0 + p.n * 0.35)
            )
        )

        run_macro(
            "support",
            support_budget,
            seed + 1
        )

        print(
            "Construction completed:",
            p.overlap(state), "/", p.n
        )


        # ====================================================
        # PHASE B - ADAPTIVE REPAIR CONTROLLER
        # ====================================================

        stagnant_rounds = 0

        for round_id in range(max_rounds):

            if p.overlap(state) == p.n:
                break

            if len(moves) >= p.max_cmds:
                break

            round_before = int(p.overlap(state))

            print(
                "\n=== ADAPTIVE ROUND",
                round_id + 1,
                "==="
            )

            # -----------------------------------------------
            # B1. Topology-Aware Repair
            # -----------------------------------------------

            profile_budget = budget(
                min(
                    360.0,
                    max(60.0, 40.0 + p.n * 0.20)
                )
            )

            profiles = [

                {
                    "name": "mobility",
                    "mode": "mobility",
                    "seconds": profile_budget,
                    "target_seconds": budget(6),
                    "beam": 16,
                    "helpers": 16,
                    "detours": 4,
                    "depth": 85,
                    "nodes": 3000,
                    "targets": 45,
                    "moves_per_helper": 4
                },

                {
                    "name": "blocked",
                    "mode": "blocked",
                    "seconds": profile_budget,
                    "target_seconds": budget(12),
                    "beam": 24,
                    "helpers": 22,
                    "detours": 6,
                    "depth": 110,
                    "nodes": 4500,
                    "targets": 35,
                    "moves_per_helper": 5
                },

                {
                    "name": "diversified",
                    "mode": "diversified",
                    "seconds": profile_budget,
                    "target_seconds": budget(8),
                    "beam": 28,
                    "helpers": 22,
                    "detours": 5,
                    "depth": 100,
                    "nodes": 4000,
                    "targets": 45,
                    "moves_per_helper": 5
                }
            ]

            for profile in profiles:

                if p.overlap(state) == p.n:
                    break

                topology.apply_profile515(
                    profile
                )

                deadline = (
                    perf_counter()
                    + profile["seconds"]
                )

                print(
                    "\nTOPOLOGY PROFILE:",
                    profile["name"]
                )

                passes = 0

                while (
                    perf_counter() < deadline
                    and passes < 12
                    and p.overlap(state) < p.n
                    and len(moves) < p.max_cmds
                ):

                    before = int(p.overlap(state))

                    old_score = float(score)

                    new_moves, new_state, new_score, info = (
                        topology.placement_round(
                            p,
                            case,
                            moves,
                            state,
                            score,
                            folder,
                            rng,
                            deadline
                        )
                    )

                    passes += 1

                    stats["topology_expansions"] += int(
                        info.get("expansions", 0)
                    )

                    print(
                        "PASS:", passes,
                        "| Statistics:", info,
                        flush=True
                    )

                    if info["improvements"] == 0:
                        break

                    correct = int(
                        p.overlap(new_state)
                    )

                    assert correct >= before

                    assert (
                        new_score
                        < old_score - 1e-12
                    )

                    assert (
                        len(new_moves)
                        <= p.max_cmds
                    )

                    moves = list(new_moves)
                    state = new_state
                    score = float(new_score)

                    gain = correct - before

                    stats["topology_gain"] += gain

                    history.append({
                        "method": "topology",
                        "profile": profile["name"],
                        "round": round_id + 1,
                        "before": before,
                        "after": correct,
                        "gain": gain,
                        "moves": len(moves),
                        "fitness": score
                    })

                    checkpoint()


            # -----------------------------------------------
            # B2. Coordinated Pair Repair
            # -----------------------------------------------

            if p.overlap(state) < p.n:

                print("\n=== COORDINATED PAIR REPAIR ===")

                pair_budget = budget(
                    min(
                        300.0,
                        max(45.0, 30.0 + p.n * 0.15)
                    )
                )

                pair_profiles = [
                    (60, 12, 1500),
                    (100, 20, 3500),
                    (160, 28, 6000)
                ]

                for index, (pairs, depth, nodes) in enumerate(
                    pair_profiles
                ):

                    if p.overlap(state) == p.n:
                        break

                    trial = pair_repair(
                        p,
                        state,
                        seconds=pair_budget,
                        seed=seed + round_id * 1000 + index,
                        max_pairs=pairs,
                        max_depth=depth,
                        max_states=nodes
                    )

                    stats["pairs_tested"] += int(
                        trial.searched_pairs
                    )

                    stats["pair_states_expanded"] += int(
                        trial.states_expanded
                    )

                    print(
                        "Pair profile:", index + 1,
                        "| Pairs:", trial.searched_pairs,
                        "| States:", trial.states_expanded,
                        "| Commands:", len(trial.commands)
                    )

                    accepted = consider(
                        trial.commands,
                        "pair"
                    )

                    # Try macros after opening new routes.

                    if accepted:

                        run_macro(
                            "support",
                            budget(
                                min(
                                    90.0,
                                    max(15.0, p.n * 0.05)
                                )
                            ),
                            seed + round_id * 1000 + index + 17,
                            method="macro"
                        )


            # -----------------------------------------------
            # B3. Adaptive progress control
            # -----------------------------------------------

            round_after = int(p.overlap(state))

            round_gain = round_after - round_before

            print(
                "\nROUND COMPLETED:",
                round_id + 1,
                "| Gain:", round_gain,
                "| Correct:", round_after, "/", p.n
            )

            if round_gain == 0:

                stagnant_rounds += 1

            else:

                stagnant_rounds = 0

                # Revisit construction after repairs.

                run_macro(
                    "balanced",
                    budget(
                        min(120.0, 20.0 + p.n * 0.08)
                    ),
                    seed + 2000 + round_id,
                    method="macro"
                )

            if stagnant_rounds >= 2:

                print(
                    "Stopping: two rounds "
                    "without cube improvement."
                )

                break


        # ====================================================
        # PHASE C - COMMAND OPTIMIZATION
        # ====================================================

        if command_optimization and moves:

            print("\n=== PHASE C: COMMAND OPTIMIZATION ===")

            optimizer.SECONDS_PER_CASE = budget(
                min(
                    240.0,
                    max(60.0, 45.0 + p.n * 0.10)
                )
            )

            optimizer.SECONDS_PER_SEARCH = budget(0.8)

            optimizer.MAX_WINDOWS = 300

            optimizer.MAX_ACTIVE_CUBES = 4

            optimizer.WINDOW_SIZES = [
                4, 6, 8, 10, 12, 16, 20
            ]

            previous_moves = len(moves)
            previous_state = tuple(state)
            previous_score = float(score)

            new_moves, new_state, new_score, opt_stats = (
                optimizer.optimize(
                    p,
                    case,
                    moves,
                    state,
                    score,
                    seed + 5000
                )
            )

            assert tuple(new_state) == previous_state

            assert len(new_moves) <= previous_moves

            assert new_score <= previous_score + 1e-10

            moves = list(new_moves)
            state = new_state
            score = float(new_score)

            stats["commands_saved"] = (
                previous_moves - len(moves)
            )

            print(
                "Command optimization:",
                opt_stats
            )


        # ====================================================
        # PHASE D - FINAL ESA VERIFICATION
        # ====================================================

        print("\n=== PHASE D: FINAL VERIFICATION ===")

        final_state, final_score = optimizer.verify(
            p, case, moves
        )

        assert final_state == state

        assert abs(
            final_score - score
        ) < 1e-8

        assert len(moves) <= p.max_cmds

        state = final_state
        score = float(final_score)

        report = make_report(verified=True)

        save_solution(
            root,
            folder,
            p,
            case,
            moves,
            state,
            score,
            report
        )

    print("\n=== V5.17 FINAL RESULT ===")
    print(json.dumps(report, indent=2))

    print("Output:", folder)
    print("Historical checkpoint used: NO")
    print("ESA VERIFICATION: PASSED")

    return report