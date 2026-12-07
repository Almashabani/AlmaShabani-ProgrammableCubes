def iterated_local_search(
    case,
    seconds=600,
    seed=5201,
    max_trials=60
):

    p = Problem.official(ROOT, case)
    rng = Random(seed)

    output = (
        ROOT / "verified_ils"
        / case / "checkpoint.npz"
    )

    sources = [
        ROOT / "verified_shorter"
        / case / "best_moves.npy",

        ROOT / "verified_rebuild"
        / case / "checkpoint.npz",

        ROOT / "verified_multi_helper"
        / case / "checkpoint.npz",

        output
    ]

    candidates = []

    for path in sources:

        if not path.exists():
            continue

        if path.suffix == ".npz":

            with np.load(path, allow_pickle=False) as saved:
                raw = saved["moves"].copy()

        else:

            raw = np.load(path, allow_pickle=False)

        commands = [
            tuple(map(int, row))
            for row in raw
        ]

        state, _, _ = replay(
            p.initial, commands
        )

        score = p.fitness(
            state, len(commands)
        )

        candidates.append((
            score,
            commands,
            tuple(state)
        ))

    best_score, best_moves, best_state = min(
        candidates,
        key=lambda item: item[0]
    )

    best_correct = int(
        p.overlap(best_state)
    )

    starting_correct = best_correct

    deadline = perf_counter() + seconds
    started = perf_counter()

    history = []
    stagnant = 0

    print("=== ITERATED LOCAL SEARCH V1 ===")
    print("Case:", case)
    print("Starting:", best_correct, "/", p.n)
    print("Moves:", len(best_moves))
    print("Fitness:", best_score)

    for trial in range(1, max_trials + 1):

        if perf_counter() >= deadline:
            break

        if best_correct == p.n:
            break

        # Increase perturbation strength
        # when the search stagnates.

        strength = min(
            8,
            2 + stagnant // 3
        )

        current = best_state
        perturbation = []

        wrong = [
            i for i, pos in enumerate(current)
            if p.target_pos_types.get(pos) != p.types[i]
        ]

        empty_goals = [
            pos for pos in p.target_pos_types
            if pos not in set(current)
        ]

        if not wrong:
            break

        # Alternate between focusing on blocked
        # donors and empty target regions.

        blocked = articulation_points(current)

        blocked_wrong = [
            i for i in wrong
            if i in blocked
            or not list(
                fast2.fast_static_moves(
                    current[i],
                    set(current) - {current[i]}
                )
            )
        ]

        if trial % 2 and blocked_wrong:

            focus_id = rng.choice(blocked_wrong)
            focus = current[focus_id]

        elif empty_goals:

            focus = rng.choice(empty_goals)

        else:

            focus = current[rng.choice(wrong)]

        visited = {current}

        # ====================================================
        # TARGET-AWARE PERTURBATION
        # ====================================================

        for step in range(strength):

            if perf_counter() >= deadline:
                break

            occupied = set(current)
            articulation = articulation_points(current)

            local_cubes = [
                i for i, pos in enumerate(current)
                if i not in articulation
                and max(
                    abs(a-b)
                    for a,b in zip(pos, focus)
                ) <= 3
            ]

            actions = []

            for i in local_cubes:

                origin = current[i]

                old_correct = int(
                    p.target_pos_types.get(origin)
                    == p.types[i]
                )

                options = fast2.fast_static_moves(
                    origin,
                    occupied - {origin}
                )

                for cmd, destination in options:

                    shifted = tuple(
                        advance(
                            current,
                            (i, cmd, destination)
                        )
                    )

                    if shifted in visited:
                        continue

                    new_correct = int(
                        p.target_pos_types.get(destination)
                        == p.types[i]
                    )

                    delta = new_correct - old_correct

                    # Prefer opening local space,
                    # but permit temporary loss.

                    priority = (
                        2 * delta
                        - 0.15 * distance_star(
                            destination, focus
                        )
                        + rng.random() * 3
                    )

                    actions.append((
                        priority,
                        i,
                        cmd,
                        shifted
                    ))

            if not actions:
                break

            actions.sort(
                key=lambda item: item[0],
                reverse=True
            )

            _, i, cmd, shifted = rng.choice(
                actions[:min(8, len(actions))]
            )

            # Limit temporary degradation.

            if p.overlap(shifted) < best_correct - 5:
                break

            if (
                len(best_moves)
                + len(perturbation)
                + 1 > p.max_cmds
            ):
                break

            perturbation.append((i, cmd))

            current = shifted
            visited.add(current)

        if not perturbation:

            stagnant += 1
            continue

        perturbed_correct = int(
            p.overlap(current)
        )

        # ====================================================
        # RECONSTRUCTION
        # ====================================================

        remaining = deadline - perf_counter()

        if remaining <= 0:
            break

        branch = solve_macros(
            p,
            initial=current,
            prefix_length=(
                len(best_moves)
                + len(perturbation)
            ),
            seconds=min(15, remaining),
            seed=seed + trial * 193,
            mode=(
                "support" if trial % 2
                else "balanced"
            ),
            max_depth=80,
            max_nodes=6000,
            max_routes=150
        )

        candidate = (
            best_moves
            + perturbation
            + list(branch.commands)
        )

        final = tuple(branch.positions)

        correct = int(p.overlap(final))

        score = p.fitness(
            final, len(candidate)
        )

        print(
            f"Trial {trial}/{max_trials}"
            f" | Strength: {strength}"
            f" | Perturbed: {perturbed_correct}"
            f" | Rebuilt: {correct}"
            f" | Best: {best_correct}"
            f" | Moves: {len(candidate)}",
            flush=True
        )

        accepted = False

        # ====================================================
        # ACCEPT ONLY VERIFIED GLOBAL IMPROVEMENTS
        # ====================================================

        if (
            correct >= best_correct
            and score < best_score
            and len(candidate) <= p.max_cmds
        ):

            checked, _, _ = replay(
                p.initial, candidate
            )

            assert tuple(checked) == final

            esa_score, chromosome = official_verify(
                ROOT, case, p, candidate
            )

            assert np.isclose(
                esa_score, score,
                atol=1e-9, rtol=0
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
                    candidate, dtype=np.int32
                ),
                chromosome=chromosome,
                correct=correct,
                fitness=esa_score
            )

            temp.replace(output)

            best_moves = candidate
            best_state = final
            best_correct = correct
            best_score = float(esa_score)

            accepted = True
            stagnant = 0

            backup = WORK / (
                f"ESA_ILS_{case}_"
                f"{best_correct}correct_"
                f"{len(best_moves)}moves.zip"
            )

            tmp_zip = backup.with_suffix(".tmp")

            with ZipFile(
                tmp_zip, "w", ZIP_DEFLATED
            ) as z:

                z.write(
                    output,
                    output.relative_to(ROOT)
                )

            with ZipFile(tmp_zip) as z:
                assert z.testzip() is None

            tmp_zip.replace(backup)

            print(
                f"NEW RECORD | {best_correct}/{p.n}"
                f" | {len(best_moves)} moves"
                f" | ESA PASSED",
                flush=True
            )

        else:

            stagnant += 1

        history.append({
            "trial": trial,
            "strength": strength,
            "perturbed_correct": perturbed_correct,
            "rebuilt_correct": correct,
            "accepted": accepted,
            "best": best_correct
        })

        report = {
            "case": case,
            "seed": seed,
            "starting_correct": starting_correct,
            "best_correct": best_correct,
            "moves": len(best_moves),
            "fitness": best_score,
            "history": history,
            "elapsed_seconds": (
                perf_counter() - started
            )
        }

        (WORK / f"ILS_{case}_SUMMARY.json").write_text(
            json.dumps(report, indent=2)
        )

    print("\n=== ILS FINAL SUMMARY ===")
    print("Case:", case)
    print("Starting:", starting_correct)
    print("Final:", best_correct)
    print("Gain:", best_correct - starting_correct)
    print("Moves:", len(best_moves))
    print("Fitness:", best_score)
    print("Elapsed:", perf_counter() - started)

    return {
        "correct": best_correct,
        "moves": len(best_moves),
        "fitness": best_score,
        "history": history
    }
