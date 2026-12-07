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


