def save515(folder, case, p, moves, state, score):

    final, verified_score = optimizer.verify(
        p, case, moves
    )

    assert final == state
    assert abs(verified_score - score) < 1e-8

    folder.mkdir(parents=True, exist_ok=True)

    temp = folder / "best_moves.tmp"

    with open(temp, "wb") as f:

        np.save(
            f,
            np.asarray(
                moves,
                dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(temp, folder / "best_moves.npy")

    report = {
        "version": "V5.15",
        "seed": SEED515,
        "case": case,
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(score),
        "esa_verified": True
    }

    topology.write_json(
        folder / "report.json",
        report
    )

    backup = Path(
        f"/kaggle/working/V515_{case}_LATEST_BACKUP.zip"
    )

    temp_zip = Path(str(backup) + ".tmp")

    with zipfile.ZipFile(
        temp_zip, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for file in folder.iterdir():

            if file.is_file():
                z.write(file, file.name)

    os.replace(temp_zip, backup)


def load515(p, case):

    winner = None

    for version in [
        "universal_solver_v515",
        "universal_solver_v514",
        "universal_solver_v5121",
        "universal_solver_v512_command"
    ]:

        path = ROOT / version / case / "best_moves.npy"

        if not path.exists():
            continue

        try:

            moves = optimizer.read_moves(path)

            state, score = optimizer.verify(
                p, case, moves
            )

            if winner is None or score < winner[2]:

                winner = (
                    moves, state, score, str(path)
                )

        except Exception as e:

            print("SKIPPED:", path, str(e))

    if winner is None:

        raise FileNotFoundError(
            f"No verified checkpoint for {case}"
        )

    return winner


def universal_solver_v515(case, seed):

    p = optimizer.Problem.official(ROOT, case)

    rng = Random(seed)

    moves, state, score, source = load515(
        p, case
    )

    folder = OUT515 / case

    start_correct = int(p.overlap(state))
    start_moves = len(moves)
    start_score = float(score)

    started = perf_counter()

    print("\n" + "=" * 60)
    print("UNIVERSAL SOLVER V5.15:", case)
    print("=" * 60)

    print("Source:", source)
    print("Seed:", seed)
    print("Starting:", start_correct, "/", p.n)
    print("Moves:", start_moves)
    print("Fitness:", start_score)

    save515(
        folder, case, p, moves, state, score
    )

    history = []

    for profile in topology.PROFILES515:

        if p.overlap(state) == p.n:
            break

        topology.apply_profile515(profile)

        deadline = (
            perf_counter() + profile["seconds"]
        )

        print("\nPROFILE:", profile["name"])
        print(
            "Target budget:",
            profile["target_seconds"],
            "seconds",
            flush=True
        )

        passes = 0

        while (
            perf_counter() < deadline
            and passes < 8
            and p.overlap(state) < p.n
        ):

            moves, state, score, stats = (
                topology.placement_round(
                    p, case, moves, state,
                    score, folder, rng, deadline
                )
            )

            passes += 1

            history.append({
                "profile": profile["name"],
                "pass": passes,
                **stats
            })

            print(
                f"PASS {passes}:",
                stats,
                flush=True
            )

            if stats["improvements"] == 0:
                break

    # Final verification

    state, score = optimizer.verify(
        p, case, moves
    )

    correct = int(p.overlap(state))

    assert correct >= start_correct
    assert score <= start_score + 1e-12
    assert len(moves) <= p.max_cmds

    result = {
        "version": "V5.15",
        "case": case,
        "seed": seed,
        "initial_correct": start_correct,
        "final_correct": correct,
        "total": int(p.n),
        "cubes_gained": correct - start_correct,
        "initial_moves": start_moves,
        "final_moves": len(moves),
        "initial_fitness": start_score,
        "final_fitness": float(score),
        "accuracy": 100 * correct / p.n,
        "elapsed_seconds": perf_counter() - started,
        "placement_history": history,
        "esa_verified": True
    }

    history_path = folder / "history.json"

    previous = (
        json.loads(history_path.read_text())
        if history_path.exists()
        else []
    )

    previous.append(result)

    topology.write_json(history_path, previous)

    save515(
        folder, case, p, moves, state, score
    )

    print("\n=== V5.15 FINAL CHECKPOINT ===")
    print("Dataset:", case)
    print("Correct:", correct, "/", p.n)
    print("Cubes gained:", result["cubes_gained"])
    print("Moves:", len(moves))
    print("Fitness:", score)
    print("Accuracy:", result["accuracy"])
    print(
        "Time:",
        round(result["elapsed_seconds"], 2),
        "seconds"
    )
    print("ESA VERIFICATION: PASSED")

    return result


def construction_from_scratch(problem, seed):

    # Adaptive budget based on problem size.
    # Same formula for every dataset.

    seconds = min(
        300.0,
        max(60.0, 40.0 + problem.n * 0.15)
    )

    print("Construction budget:", seconds)
    print("Initial cubes correct:",
          problem.overlap(problem.initial))

    print("Initial commands: 0")
    print("Checkpoint used: NO")
    print("Mode: balanced", flush=True)

    result = solve_macros(
        problem=problem,
        seconds=seconds,
        seed=seed,
        max_depth=55,
        max_nodes=1600,
        max_routes=100,
        max_commands=problem.max_cmds,
        mode="balanced",
        initial=problem.initial,
        prefix_length=0
    )

    moves = [
        tuple(map(int, action))
        for action in result.commands
    ]

    return moves


def save_construction(case, moves, chromosome, report):

    folder = OUT516 / case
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
        f"/kaggle/working/V516_{case}_CONSTRUCTION.zip"
    )

    temp_zip = Path(str(backup) + ".tmp")

    with zipfile.ZipFile(
        temp_zip, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for file in folder.iterdir():

            if file.is_file():
                z.write(file, file.name)

    os.replace(temp_zip, backup)

    print("Checkpoint saved:", folder)
    print("Backup saved:", backup)


def test_construction(case, seed):

    print("\n" + "=" * 60)
    print("V5.16 CONSTRUCTION:", case)
    print("=" * 60)

    p = Problem.official(ROOT, case)

    print("Cubes:", p.n)
    print("Cube types:", len(set(p.types)))
    print("Max commands:", p.max_cmds)
    print("Seed:", seed)

    initial_correct = int(
        p.overlap(p.initial)
    )

    started = perf_counter()

    moves = construction_from_scratch(
        p, seed
    )

    construction_time = (
        perf_counter() - started
    )

    print("\n=== CONSTRUCTION FINISHED ===")
    print("Generated commands:", len(moves))

    # Official verification

    state, fitness = optimizer.verify(
        p, case, moves
    )

    esa, chromosome = official_verify(
        ROOT, case, p, moves
    )

    assert abs(esa - fitness) < 1e-8
    assert len(moves) <= p.max_cmds

    correct = int(p.overlap(state))

    result = {
        "version": "V5.16",
        "phase": "construction",
        "case": case,
        "seed": seed,
        "checkpoint_used": False,
        "initial_correct": initial_correct,
        "correct": correct,
        "total": int(p.n),
        "cubes_gained": correct - initial_correct,
        "remaining": int(p.n) - correct,
        "accuracy": 100 * correct / p.n,
        "moves": len(moves),
        "max_commands": int(p.max_cmds),
        "fitness": float(fitness),
        "construction_seconds": construction_time,
        "elapsed_seconds": perf_counter() - started,
        "esa_verified": True
    }

    save_construction(
        case, moves, chromosome, result
    )

    print("\n=== V5.16 CONSTRUCTION RESULT ===")
    print("Dataset:", case)
    print("Initial correct:", initial_correct)
    print("Final correct:", correct, "/", p.n)
    print("Cubes gained:", result["cubes_gained"])
    print("Remaining:", result["remaining"])
    print("Accuracy:", result["accuracy"])
    print("Moves:", len(moves))
    print("ESA fitness:", fitness)
    print("Construction time:", round(construction_time, 2))
    print("Total time:", round(result["elapsed_seconds"], 2))
    print("Previous checkpoint used: NO")
    print("ESA VERIFICATION: PASSED", flush=True)

    return result


def save516_multipass(case, moves, chromosome, report):

    folder = OUT516P2 / case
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
        f"/kaggle/working/V516_{case}_MULTIPASS.zip"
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


def adaptive_construction(case, seed):

    started = perf_counter()

    p = Problem.official(ROOT, case)

    # Load ONLY results generated by V5.16 Phase 1.

    source = (
        SOURCE516 / case / "best_moves.npy"
    )

    raw = np.load(source, allow_pickle=False)

    best = [
        tuple(map(int, row))
        for row in raw
    ]

    state, score = optimizer.verify(
        p, case, best
    )

    starting_correct = int(p.overlap(state))
    starting_moves = len(best)
    starting_score = float(score)

    initial_correct = int(
        p.overlap(p.initial)
    )

    print("\n" + "=" * 60)
    print("V5.16 MULTI-PASS:", case)
    print("=" * 60)

    print("Cubes:", p.n)
    print("Starting:", starting_correct, "/", p.n)
    print("Starting moves:", starting_moves)
    print("Starting fitness:", starting_score)
    print("V5.15 checkpoint used: NO")

    # Same adaptive parameters for every dataset.

    seconds = min(
        600.0,
        max(60.0, 40.0 + p.n * 0.35)
    )

    profiles = [
        {
            "name": "support-construction",
            "mode": "support",
            "seconds": seconds,
            "depth": 65,
            "nodes": 2200,
            "routes": 120
        },
        {
            "name": "balanced-continuation",
            "mode": "balanced",
            "seconds": seconds,
            "depth": 75,
            "nodes": 2800,
            "routes": 150
        }
    ]

    history = []

    # Build an initial verified checkpoint.

    esa, chromosome = official_verify(
        ROOT, case, p, best
    )

    assert abs(esa - score) < 1e-8

    def make_report():

        correct = int(p.overlap(state))

        return {
            "version": "V5.16",
            "phase": "adaptive_multipass",
            "case": case,
            "seed": seed,
            "historical_checkpoint_used": False,
            "initial_correct": initial_correct,
            "starting_correct": starting_correct,
            "correct": correct,
            "total": int(p.n),
            "cubes_gained_phase2": (
                correct - starting_correct
            ),
            "cubes_gained_from_scratch": (
                correct - initial_correct
            ),
            "remaining": int(p.n) - correct,
            "accuracy": 100 * correct / p.n,
            "starting_moves": starting_moves,
            "moves": len(best),
            "starting_fitness": starting_score,
            "fitness": float(score),
            "elapsed_seconds": (
                perf_counter() - started
            ),
            "esa_verified": True,
            "history": history
        }

    save516_multipass(
        case, best, chromosome, make_report()
    )

    # Execute the same profiles for all datasets.

    for i, profile in enumerate(profiles):

        if p.overlap(state) == p.n:

            print("All cubes correct. Stopping.")
            break

        print("\nPROFILE:", profile["name"])
        print("Mode:", profile["mode"])
        print("Budget:", profile["seconds"])

        before = int(p.overlap(state))
        pass_started = perf_counter()

        record = {
            "profile": profile["name"],
            "before": before,
            "accepted": False
        }

        try:

            result = solve_macros(
                problem=p,
                seconds=profile["seconds"],
                seed=seed + i,
                max_depth=profile["depth"],
                max_nodes=profile["nodes"],
                max_routes=profile["routes"],
                max_commands=p.max_cmds,
                mode=profile["mode"],
                initial=state,
                prefix_length=len(best)
            )

            extra = [
                tuple(map(int, action))
                for action in result.commands
            ]

            candidate = best + extra

            print("Additional commands:", len(extra))

            if extra and len(candidate) <= p.max_cmds:

                candidate_state, candidate_score = (
                    optimizer.verify(
                        p, case, candidate
                    )
                )

                correct = int(
                    p.overlap(candidate_state)
                )

                record["candidate_correct"] = correct
                record["candidate_fitness"] = float(
                    candidate_score
                )

                print(
                    "Candidate:",
                    correct, "/", p.n,
                    "| Fitness:", candidate_score
                )

                if (
                    correct >= before
                    and candidate_score < score - 1e-12
                ):

                    esa, candidate_chromosome = (
                        official_verify(
                            ROOT, case, p, candidate
                        )
                    )

                    assert abs(
                        esa - candidate_score
                    ) < 1e-8

                    best = candidate
                    state = candidate_state
                    score = float(esa)

                    chromosome = candidate_chromosome

                    record["accepted"] = True

                    print(
                        "NEW ESA VERIFIED:",
                        correct, "/", p.n,
                        "| Gained:", correct - before,
                        "| Moves:", len(best),
                        "| Fitness:", score,
                        flush=True
                    )

                else:

                    print("Candidate rejected.")

            else:

                print("No valid continuation found.")

        except Exception as e:

            record["error"] = str(e)

            print(
                "PROFILE ERROR:",
                type(e).__name__,
                str(e),
                flush=True
            )

        record["after"] = int(p.overlap(state))

        record["elapsed_seconds"] = (
            perf_counter() - pass_started
        )

        history.append(record)

        save516_multipass(
            case, best, chromosome, make_report()
        )

    # Final official verification.

    state, score = optimizer.verify(
        p, case, best
    )

    esa, chromosome = official_verify(
        ROOT, case, p, best
    )

    assert abs(esa - score) < 1e-8

    report = make_report()

    save516_multipass(
        case, best, chromosome, report
    )

    print("\n=== V5.16 MULTI-PASS RESULT ===")

    print("Dataset:", case)
    print("Initial correct:", initial_correct)
    print("Phase 1 correct:", starting_correct)
    print("Phase 2 correct:", report["correct"])
    print("Phase 2 gained:", report["cubes_gained_phase2"])

    print(
        "Total gained from scratch:",
        report["cubes_gained_from_scratch"]
    )

    print("Remaining:", report["remaining"])
    print("Accuracy:", report["accuracy"])
    print("Moves:", report["moves"])
    print("Fitness:", report["fitness"])
    print("Time:", round(report["elapsed_seconds"], 2))
    print("V5.15 checkpoint used: NO")
    print("ESA VERIFICATION: PASSED", flush=True)

    return report


def load516_repair(p, case):

    candidates = [
        OUT516P3 / case / "best_moves.npy",
        SOURCE516P3 / case / "best_moves.npy"
    ]

    best = None

    for path in candidates:

        if not path.exists():
            continue

        raw = np.load(path, allow_pickle=False)

        moves = [
            tuple(map(int, row))
            for row in raw
        ]

        state, score = optimizer.verify(
            p, case, moves
        )

        correct = int(p.overlap(state))

        if best is None or (
            correct >= best[4]
            and score < best[2]
        ):

            best = (
                moves,
                state,
                score,
                path,
                correct
            )

    if best is None:

        raise FileNotFoundError(
            f"No V5.16 solution found for {case}"
        )

    print(
        "V5.16 source:",
        best[3],
        flush=True
    )

    return best[:4]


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


def save516_optimized(version, p, case,
                      moves, state, score):

    folder = OUTPUTS[version] / case

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    esa, chromosome = official_verify(
        ROOT, case, p, moves
    )

    assert abs(esa - score) < 1e-8

    report = {
        "version": version,
        "phase": "command_optimization",
        "case": case,
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(esa),
        "esa_verified": True
    }

    temp = folder / "best_moves.tmp"

    with open(temp, "wb") as f:
        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(
        temp,
        folder / "best_moves.npy"
    )

    np.save(
        folder / "ESA_chromosome.npy",
        chromosome
    )

    (folder / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    backup = WORK / (
        f"{version}_{case}_COMMAND_OPTIMIZED.zip"
    )

    temp_zip = Path(str(backup) + ".tmp")

    with zipfile.ZipFile(
        temp_zip, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for file in folder.iterdir():

            if file.is_file():
                z.write(file, file.name)

    os.replace(temp_zip, backup)


def run_command_optimization(version, case, seed):

    started = perf_counter()

    p = Problem.official(ROOT, case)

    source = (
        SOURCES[version]
        / case
        / "best_moves.npy"
    )

    raw = np.load(
        source, allow_pickle=False
    )

    moves = [
        tuple(map(int, row))
        for row in raw
    ]

    state, score = optimizer.verify(
        p, case, moves
    )

    initial_correct = int(p.overlap(state))
    initial_moves = len(moves)
    initial_score = float(score)
    initial_state = tuple(state)

    print("\n" + "=" * 60)
    print("COMMAND OPTIMIZATION:", version, case)
    print("=" * 60)

    print("Source:", source)
    print("Correct:", initial_correct, "/", p.n)
    print("Starting commands:", initial_moves)
    print("Starting fitness:", initial_score)

    # Same adaptive formula for every dataset.

    budget = min(
        240.0,
        max(60.0, 45.0 + p.n * 0.10)
    )

    optimizer.SECONDS_PER_CASE = budget

    optimizer.SECONDS_PER_SEARCH = 0.8

    optimizer.MAX_WINDOWS = 300

    optimizer.MAX_ACTIVE_CUBES = 4

    optimizer.WINDOW_SIZES = [
        4, 6, 8, 10, 12, 16, 20
    ]

    print("Search budget:", budget)
    print("Max windows:", optimizer.MAX_WINDOWS)
    print("Max active cubes:",
          optimizer.MAX_ACTIVE_CUBES)

    # Redirect all optimizer checkpoint writes.

    optimizer.save_best = (
        lambda p, case, moves, state, score:
        save516_optimized(
            version, p, case,
            moves, state, score
        )
    )

    # Save baseline before optimization.

    save516_optimized(
        version, p, case,
        moves, state, score
    )

    # Execute existing command optimizer.

    moves, state, score, stats = (
        optimizer.optimize(
            p, case,
            moves, state,
            score, seed
        )
    )

    # Final independent replay and ESA verification.

    state, score = optimizer.verify(
        p, case, moves
    )

    esa, chromosome = official_verify(
        ROOT, case, p, moves
    )

    assert abs(esa - score) < 1e-8

    assert tuple(state) == initial_state

    assert int(p.overlap(state)) == initial_correct

    assert len(moves) <= initial_moves

    assert score <= initial_score + 1e-10

    assert len(moves) <= p.max_cmds

    commands_saved = (
        initial_moves - len(moves)
    )

    reduction = (
        100 * commands_saved / initial_moves
        if initial_moves else 0
    )

    report = {
        "version": version,
        "phase": "command_optimization",
        "case": case,
        "seed": seed,
        "correct": initial_correct,
        "total": int(p.n),
        "starting_moves": initial_moves,
        "moves": len(moves),
        "commands_saved": commands_saved,
        "reduction_percent": reduction,
        "starting_fitness": initial_score,
        "fitness": float(score),
        "fitness_improvement": (
            initial_score - float(score)
        ),
        "same_final_configuration": True,
        "elapsed_seconds": (
            perf_counter() - started
        ),
        "stats": {
            k: int(v)
            for k, v in stats.items()
        },
        "esa_verified": True
    }

    save516_optimized(
        version, p, case,
        moves, state, score
    )

    report_path = (
        OUTPUTS[version]
        / case
        / "COMMAND_OPTIMIZATION_REPORT.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== OPTIMIZATION RESULT ===")
    print(json.dumps(report, indent=2))

    print("ESA VERIFICATION: PASSED")

    return report


