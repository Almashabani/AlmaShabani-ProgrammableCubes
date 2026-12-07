
# ============================================================
# ESA SpOC-3 - UNIVERSAL SOLVER V5.10
# PLACEMENT + REPAIR + COMMAND OPTIMIZATION
# ONE ALGORITHM FOR ALL DATASETS
# ============================================================

from pathlib import Path
from random import Random
from time import perf_counter
import sys, os, json, zipfile
import numpy as np

ROOT = Path("/kaggle/working/twocube_official_test")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from cube_core import Problem, replay
from route_planner import route_to_targets, static_moves
from RUN_OFFICIAL_TRO import official_verify

CASES = ["ISS", "JWST", "Enterprise"]
OUT = ROOT / "universal_solver_v510"
OUT.mkdir(parents=True, exist_ok=True)

# Common parameters for every dataset
SEED_START = 5100
PLACEMENT_SECONDS = 100
OPTIMIZATION_SECONDS = 40

TARGET_LIMIT = 20
HELPER_LIMIT = 12
BEAM_WIDTH = 12
MAX_DETOURS = 3
MOVES_PER_HELPER = 3
ROUTE_DEPTH = 75
ROUTE_NODES = 2200

WINDOWS = [2, 4, 6, 8, 12, 20, 32, 48, 80]


# ============================================================
# 1. FILE HANDLING AND ESA VERIFICATION
# ============================================================

def read_moves(path):
    raw = np.load(path, allow_pickle=False)
    return [
        tuple(map(int, x))
        for x in raw.reshape(-1, 2)
    ]


def safe_replay(initial, moves):
    try:
        state, states, bad = replay(initial, moves)
        if bad:
            return None
        return state, states
    except (ValueError, AssertionError, IndexError):
        return None


def verify(p, case, moves):
    if len(moves) > p.max_cmds:
        raise ValueError("Command limit exceeded")

    result = safe_replay(p.initial, moves)

    if result is None:
        raise ValueError("Invalid command sequence")

    state, _ = result

    esa, _ = official_verify(
        ROOT, case, p, moves
    )

    local = p.fitness(state, len(moves))

    if abs(esa - local) > 1e-8:
        raise ValueError("ESA fitness mismatch")

    return state, float(esa)


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def save_best(folder, case, p, moves, state, fitness):
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / "best_moves.npy"
    tmp = path.with_name(path.name + ".tmp")

    with open(tmp, "wb") as f:
        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(tmp, path)

    write_json(folder / "report.json", {
        "case": case,
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(fitness),
        "esa_verified": True
    })

    backup = Path(
        f"/kaggle/working/V510_{case}_LATEST_BACKUP.zip"
    )

    temp = backup.with_name(backup.name + ".tmp")

    with zipfile.ZipFile(
        temp, "w", zipfile.ZIP_DEFLATED
    ) as z:
        for file in folder.iterdir():
            if file.is_file():
                z.write(file, arcname=file.name)

    os.replace(temp, backup)


def load_best(p, case):
    folders = [
        OUT / case,
        ROOT / "universal_solver_v59" / case,
        ROOT / "universal_solver_v58" / case,
        ROOT / "recovered_checkpoints" / case
    ]

    winner = None

    for folder in folders:
        path = folder / "best_moves.npy"

        if not path.exists():
            continue

        try:
            moves = read_moves(path)
            state, score = verify(p, case, moves)

            if winner is None or score < winner[2]:
                winner = (
                    moves, state, score, str(path)
                )

        except Exception as e:
            print(
                "SKIPPED:", path,
                type(e).__name__, str(e)[:100]
            )

    if winner is None:
        raise FileNotFoundError(
            f"No valid checkpoint for {case}"
        )

    return winner


# ============================================================
# 2. PLACEMENT AND MULTI-CUBE REPAIR
# ============================================================

def distance(a, b):
    return sum(abs(a[k] - b[k]) for k in range(3))


def goals_for(p, state, i):
    occupied = set(state)

    return {
        tuple(q)
        for q in p.target_by_type[p.types[i]]
        if tuple(q) not in occupied
    }


def correct_cube(p, state, i):
    return (
        p.target_pos_types.get(state[i], -1)
        == p.types[i]
    )


def select_targets(p, state, rng):
    candidates = []

    for i in range(p.n):
        if correct_cube(p, state, i):
            continue

        goals = goals_for(p, state, i)

        if not goals:
            continue

        d = min(distance(state[i], q) for q in goals)
        candidates.append((d, rng.random(), i))

    candidates.sort()

    half = TARGET_LIMIT // 2
    near = [x[2] for x in candidates[:half]]
    other = [x[2] for x in candidates[half:]]

    rng.shuffle(other)

    return near + other[:TARGET_LIMIT - len(near)]


def corridor_distance(point, start, goal):
    total = 0

    for k in range(3):
        low = min(start[k], goal[k])
        high = max(start[k], goal[k])

        if point[k] < low:
            total += low - point[k]
        elif point[k] > high:
            total += point[k] - high

    return total


def helpers_for(p, state, target, used, rng):
    goals = goals_for(p, state, target)

    if not goals:
        return []

    nearest = sorted(
        goals,
        key=lambda q: distance(state[target], q)
    )[:3]

    ranked = []

    for j, pos in enumerate(state):
        if j == target:
            continue

        corridor = min(
            corridor_distance(
                pos, state[target], q
            )
            for q in nearest
        )

        penalty = 1.5 if j in used else 0

        ranked.append((
            2 * corridor + penalty + rng.random(),
            j
        ))

    ranked.sort()

    return [j for _, j in ranked[:HELPER_LIMIT]]


def legal_detours(state, helper, rng):
    occupied = set(state)
    occupied.remove(state[helper])

    options = list(
        static_moves(state[helper], occupied)
    )

    rng.shuffle(options)
    result = []

    for cmd, _ in options:
        step = (helper, int(cmd))
        checked = safe_replay(state, [step])

        if checked is not None:
            next_state, _ = checked
            result.append((step, next_state))

        if len(result) >= MOVES_PER_HELPER:
            break

    return result


def find_route(p, state, i, goals, deadline):
    if not goals or perf_counter() >= deadline:
        return None

    try:
        moves, goal, _ = route_to_targets(
            p, state, i, goals,
            max_depth=ROUTE_DEPTH,
            max_nodes=ROUTE_NODES,
            deadline=deadline
        )

        if moves is None:
            return None

        checked = safe_replay(state, moves)

        if checked is None:
            return None

        next_state, _ = checked

        if next_state[i] != goal:
            return None

        return moves, next_state

    except (ValueError, AssertionError, IndexError):
        return None


def placement_round(
    p, case, best, state, fitness,
    folder, rng, deadline
):
    stats = {
        "targets": 0,
        "expansions": 0,
        "routes": 0,
        "improvements": 0
    }

    baseline = state
    baseline_correct = p.overlap(state)

    for target in select_targets(p, baseline, rng):

        if perf_counter() >= deadline:
            break

        stats["targets"] += 1

        beam = [(baseline, [], ())]
        visited = {baseline}

        for depth in range(1, MAX_DETOURS + 1):

            if perf_counter() >= deadline:
                break

            expanded = []

            for beam_state, steps, used in beam:

                if perf_counter() >= deadline:
                    break

                helpers = helpers_for(
                    p, beam_state, target, used, rng
                )

                for helper in helpers:

                    if perf_counter() >= deadline:
                        break

                    for move, s1 in legal_detours(
                        beam_state, helper, rng
                    ):

                        if perf_counter() >= deadline:
                            break

                        stats["expansions"] += 1

                        if s1 in visited:
                            continue

                        visited.add(s1)

                        new_steps = steps + [move]
                        new_used = used + (helper,)

                        if len(best) + len(new_steps) >= p.max_cmds:
                            continue

                        result = find_route(
                            p, s1, target,
                            goals_for(p, s1, target),
                            deadline
                        )

                        if result is not None:
                            target_moves, target_state = result
                            stats["routes"] += 1

                            prefix = new_steps + target_moves

                            # Evaluate placement and restoration.
                            candidates = [
                                (prefix, target_state, "placement")
                            ]

                            for order in (
                                list(dict.fromkeys(reversed(new_used))),
                                list(dict.fromkeys(new_used))
                            ):
                                rs = target_state
                                rm = []

                                for h in order:
                                    if perf_counter() >= deadline:
                                        break

                                    if rs[h] == baseline[h]:
                                        continue

                                    restore = find_route(
                                        p, rs, h,
                                        {baseline[h]},
                                        deadline
                                    )

                                    if restore is None:
                                        break

                                    m, rs = restore
                                    rm += m

                                    candidates.append((
                                        prefix + rm,
                                        rs,
                                        "placement-restore"
                                    ))

                            for suffix, candidate_state, method in candidates:
                                candidate = best + suffix

                                if len(candidate) > p.max_cmds:
                                    continue

                                local = p.fitness(
                                    candidate_state,
                                    len(candidate)
                                )

                                if local >= fitness - 1e-12:
                                    continue

                                try:
                                    final, esa = verify(
                                        p, case, candidate
                                    )
                                except Exception:
                                    continue

                                if esa < fitness - 1e-12:
                                    best = candidate
                                    state = final
                                    fitness = esa

                                    stats["improvements"] += 1

                                    save_best(
                                        folder, case, p,
                                        best, state, fitness
                                    )

                                    print(
                                        f"NEW ESA VERIFIED [{case}] "
                                        f"{p.overlap(state)}/{p.n} "
                                        f"| method={method} "
                                        f"| moves={len(best)} "
                                        f"| fitness={fitness:.9f}",
                                        flush=True
                                    )

                                    return (
                                        best, state,
                                        fitness, stats
                                    )

                        correct = p.overlap(s1)
                        loss = max(
                            0, baseline_correct - correct
                        )

                        rank = (
                            4.0 * loss
                            + 0.1 * len(new_steps)
                            + rng.random()
                        )

                        expanded.append((
                            rank, rng.random(),
                            s1, new_steps, new_used
                        ))

            if not expanded:
                break

            expanded.sort(key=lambda x: (x[0], x[1]))

            beam = [
                (s, steps, used)
                for _, _, s, steps, used
                in expanded[:BEAM_WIDTH]
            ]

    return best, state, fitness, stats


# ============================================================
# 3. COMMAND OPTIMIZATION
# ============================================================

def optimize_commands(
    p, case, best, state, fitness,
    folder, rng, deadline
):
    stats = {
        "cycles_removed": 0,
        "segments_replaced": 0,
        "windows_tested": 0
    }

    def accept(candidate, method):
        nonlocal best, state, fitness

        if len(candidate) >= len(best):
            return False

        try:
            final, esa = verify(p, case, candidate)
        except Exception:
            return False

        if final != state:
            return False

        if esa >= fitness - 1e-12:
            return False

        old = len(best)
        best = candidate
        state = final
        fitness = esa

        save_best(
            folder, case, p,
            best, state, fitness
        )

        print(
            f"NEW ESA VERIFIED [{case}] "
            f"| method={method} "
            f"| commands={old}->{len(best)} "
            f"| fitness={fitness:.9f}",
            flush=True
        )

        return True

    # Phase A: Remove repeated-state cycles.
    while perf_counter() < deadline:

        checked = safe_replay(p.initial, best)
        if checked is None:
            break

        _, states = checked
        seen = {}
        improved = False

        for index, s in enumerate(states):
            if s in seen:
                start = seen[s]

                candidate = (
                    best[:start] + best[index:]
                )

                if accept(candidate, "cycle-removal"):
                    stats["cycles_removed"] += 1
                    improved = True
                    break
            else:
                seen[s] = index

        if not improved:
            break

    # Phase B: Replace windows with shorter exact routes.
    while (
        perf_counter() < deadline
        and stats["windows_tested"] < 250
    ):
        checked = safe_replay(p.initial, best)
        if checked is None:
            break

        _, states = checked
        n = len(best)

        if n < 3:
            break

        window = rng.choice(WINDOWS)

        if window >= n:
            continue

        a = rng.randrange(n - window + 1)
        b = a + window

        stats["windows_tested"] += 1

        start = states[a]
        finish = states[b]

        changed = [
            i for i in range(p.n)
            if start[i] != finish[i]
        ]

        if len(changed) != 1:
            continue

        cube = changed[0]

        result = find_route(
            p, start, cube,
            {finish[cube]}, deadline
        )

        if result is None:
            continue

        replacement, replaced_state = result

        if (
            len(replacement) >= window
            or replaced_state != finish
        ):
            continue

        candidate = (
            best[:a]
            + list(replacement)
            + best[b:]
        )

        if accept(candidate, "segment-replacement"):
            stats["segments_replaced"] += 1

    return best, state, fitness, stats


# ============================================================
# 4. UNIVERSAL EXECUTION
# ============================================================

print("=== UNIVERSAL SOLVER V5.10 ===", flush=True)

for case in CASES:

    print("\n" + "=" * 55)
    print("UNIVERSAL V5.10:", case)
    print("=" * 55, flush=True)

    try:
        p = Problem.official(ROOT, case)
        folder = OUT / case
        folder.mkdir(parents=True, exist_ok=True)

        best, state, fitness, source = load_best(p, case)

        history_path = folder / "history.json"

        history = (
            json.loads(history_path.read_text())
            if history_path.exists() else []
        )

        completed = {
            int(x["seed"])
            for x in history
            if x.get("completed", False)
        }

        seed = SEED_START
        while seed in completed:
            seed += 1

        rng = Random(seed)

        initial_correct = p.overlap(state)
        initial_moves = len(best)
        initial_fitness = fitness

        print("Source:", source)
        print("Starting:", initial_correct, "/", p.n)
        print("Moves:", initial_moves)
        print("ESA fitness:", initial_fitness)
        print("Seed:", seed, flush=True)

        save_best(
            folder, case, p, best, state, fitness
        )

        # Phase 1: Placement + Multi-cube repair.
        placement_stats = []

        if p.overlap(state) < p.n:
            deadline = perf_counter() + PLACEMENT_SECONDS

            while perf_counter() < deadline:
                best, state, fitness, stats = placement_round(
                    p, case, best, state, fitness,
                    folder, rng, deadline
                )

                placement_stats.append(stats)

                print(
                    f"PLACEMENT PASS: "
                    f"targets={stats['targets']} "
                    f"| expansions={stats['expansions']} "
                    f"| routes={stats['routes']} "
                    f"| improvements={stats['improvements']}",
                    flush=True
                )

                if stats["improvements"] == 0:
                    break
        else:
            print("Placement skipped: all cubes correct")

        # Phase 2: Command optimization.
        deadline = perf_counter() + OPTIMIZATION_SECONDS

        best, state, fitness, optimization_stats = (
            optimize_commands(
                p, case, best, state,
                fitness, folder, rng, deadline
            )
        )

        # Final independent ESA verification.
        state, fitness = verify(p, case, best)

        record = {
            "seed": seed,
            "completed": True,
            "initial_correct": initial_correct,
            "initial_moves": initial_moves,
            "initial_fitness": initial_fitness,
            "final_correct": int(p.overlap(state)),
            "final_moves": len(best),
            "final_fitness": fitness,
            "placement": placement_stats,
            "optimization": optimization_stats
        }

        history.append(record)
        write_json(history_path, history)

        save_best(
            folder, case, p,
            best, state, fitness
        )

        print("\n=== V5.10 CHECKPOINT ===")
        print("Correct:", p.overlap(state), "/", p.n)
        print("Moves:", len(best))
        print("ESA fitness:", fitness)
        print("Net commands change:",
              len(best) - initial_moves)
        print("Placement:", placement_stats)
        print("Optimization:", optimization_stats)
        print("ESA Verification: PASSED", flush=True)

    except Exception as e:
        print(
            "CASE ERROR:",
            type(e).__name__,
            str(e),
            flush=True
        )

print("\n=== V5.10 TEST COMPLETED ===")
