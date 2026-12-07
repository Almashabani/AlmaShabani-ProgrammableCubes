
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

    overall_deadline = deadline

    for target in select_targets(p, baseline, rng):

        if perf_counter() >= overall_deadline:
            break

        deadline = min(
            overall_deadline,
            perf_counter() + TARGET_SECONDS
        )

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

                                if (p.overlap(candidate_state) < baseline_correct or local >= fitness - 1e-12):
                                    continue

                                try:
                                    final, esa = verify(
                                        p, case, candidate
                                    )
                                except Exception:
                                    continue

                                if (p.overlap(final) >= baseline_correct and esa < fitness - 1e-12):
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




# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.11
# ADAPTIVE BEAM SEARCH + MULTI-CUBE REPAIR
# ISS / JWST / ENTERPRISE
# ============================================================

from pathlib import Path
from random import Random
from time import perf_counter
import json
import os
import zipfile
import numpy as np

ROOT = Path("/kaggle/working/twocube_official_test")
OUT511 = ROOT / "universal_solver_v511"
OUT511.mkdir(parents=True, exist_ok=True)

CASES511 = ["ISS", "JWST", "Enterprise"]
SEED_START511 = 5110

# Functions inherited from the previously executed V5.10 cell.
required = [
    "Problem", "replay", "official_verify",
    "read_moves", "verify", "write_json",
    "placement_round", "optimize_commands",
    "legal_detours", "find_route"
]

missing = [name for name in required if name not in globals()]
if missing:
    raise RuntimeError(
        "V5.10 functions are not loaded. "
        "Run the V5.10 cell first. Missing: "
        + ", ".join(missing)
    )


# ------------------------------------------------------------
# 1. More diverse selection of targets
# ------------------------------------------------------------

def select_targets(p, state, rng):
    candidates = []
    occupied = set(state)

    for i in range(p.n):
        if correct_cube(p, state, i):
            continue

        goals = [
            tuple(q)
            for q in p.target_by_type[p.types[i]]
            if tuple(q) not in occupied
        ]

        if not goals:
            continue

        nearest = min(
            distance(state[i], q)
            for q in goals
        )

        candidates.append((nearest, rng.random(), i))

    if not candidates:
        return []

    candidates.sort()

    # Mix short routes and harder / randomized targets.
    near_count = min(TARGET_LIMIT // 3, len(candidates))
    near = [v[2] for v in candidates[:near_count]]

    remaining = [v[2] for v in candidates[near_count:]]
    rng.shuffle(remaining)

    return (
        near + remaining[:max(0, TARGET_LIMIT - len(near))]
    )


# ------------------------------------------------------------
# 2. Adaptive helper selection
# ------------------------------------------------------------

def helpers_for(p, state, target, used, rng):
    goals = goals_for(p, state, target)

    if not goals:
        return []

    near_goals = sorted(
        goals,
        key=lambda q: distance(state[target], q)
    )[:4]

    ranked = []

    for j, pos in enumerate(state):
        if j == target:
            continue

        corridor = min(
            corridor_distance(
                pos, state[target], q
            )
            for q in near_goals
        )

        nearby = distance(pos, state[target])

        # Vary helper preference between runs.
        score = (
            corridor * rng.uniform(1.0, 3.0)
            + nearby * rng.uniform(0.0, 0.3)
            + len(used) * 0.15
            + rng.random() * 2.0
        )

        if j in used:
            score += rng.uniform(0.5, 3.0)

        ranked.append((score, j))

    ranked.sort()
    return [j for _, j in ranked[:HELPER_LIMIT]]


# ------------------------------------------------------------
# 3. Store and validate checkpoints
# ------------------------------------------------------------

def save511(folder, case, p, moves, state, fitness):
    folder.mkdir(parents=True, exist_ok=True)

    # Verify immediately before saving.
    checked_state, checked_fitness = verify(
        p, case, moves
    )

    if checked_state != state:
        raise ValueError("State mismatch during save")

    if abs(checked_fitness - fitness) > 1e-8:
        raise ValueError("Fitness mismatch during save")

    filename = folder / "best_moves.npy"
    tmp = folder / "best_moves.tmp"

    with open(tmp, "wb") as f:
        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(tmp, filename)

    write_json(folder / "report.json", {
        "case": case,
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(fitness),
        "ESA_Verification": "PASSED"
    })

    backup = Path(
        f"/kaggle/working/V511_{case}_LATEST_BACKUP.zip"
    )
    tmp_backup = backup.with_name(
        backup.name + ".tmp"
    )

    with zipfile.ZipFile(
        tmp_backup, "w", zipfile.ZIP_DEFLATED
    ) as z:
        for file in folder.iterdir():
            if file.is_file():
                z.write(file, arcname=file.name)

    os.replace(tmp_backup, backup)


def load511(p, case):
    folders = [
        OUT511 / case,
        ROOT / "universal_solver_v510" / case,
        ROOT / "universal_solver_v59" / case,
        ROOT / "universal_solver_v58" / case,
        ROOT / "recovered_checkpoints" / case
    ]

    winner = None

    for folder in folders:
        file = folder / "best_moves.npy"

        if not file.exists():
            continue

        try:
            moves = read_moves(file)
            state, fitness = verify(p, case, moves)

            if winner is None or fitness < winner[2]:
                winner = (
                    moves, state, fitness, str(file)
                )

        except Exception as e:
            print("SKIPPED:", file, str(e)[:100])

    if winner is None:
        raise FileNotFoundError(
            f"No verified checkpoint found for {case}"
        )

    return winner


# ------------------------------------------------------------
# 4. Adaptive profiles - same profiles for all cases
# ------------------------------------------------------------

PROFILES511 = [
    {
        "name": "wide-beam",
        "seconds": 45,
        "beam": 20,
        "helpers": 16,
        "detours": 3,
        "depth": 80,
        "nodes": 2600,
        "targets": 22,
        "moves_per_helper": 4
    },
    {
        "name": "deep-repair",
        "seconds": 45,
        "beam": 14,
        "helpers": 14,
        "detours": 4,
        "depth": 90,
        "nodes": 3200,
        "targets": 18,
        "moves_per_helper": 3
    },
    {
        "name": "diversified-search",
        "seconds": 45,
        "beam": 24,
        "helpers": 18,
        "detours": 3,
        "depth": 75,
        "nodes": 2400,
        "targets": 25,
        "moves_per_helper": 5
    }
]


def apply_profile(profile):
    global TARGET_LIMIT, HELPER_LIMIT
    global BEAM_WIDTH, MAX_DETOURS
    global MOVES_PER_HELPER, ROUTE_DEPTH, ROUTE_NODES

    TARGET_LIMIT = profile["targets"]
    HELPER_LIMIT = profile["helpers"]
    BEAM_WIDTH = profile["beam"]
    MAX_DETOURS = profile["detours"]
    MOVES_PER_HELPER = profile["moves_per_helper"]
    ROUTE_DEPTH = profile["depth"]
    ROUTE_NODES = profile["nodes"]


# ------------------------------------------------------------
# 5. Universal optimization execution
# ------------------------------------------------------------





TARGET_SECONDS = 8
SEARCH_MODE = "mobility"


def mobility(state, i, occupied=None):

    if occupied is None:
        occupied = set(state)

    return len(list(
        static_moves(
            state[i],
            occupied - {state[i]}
        )
    ))


def select_targets(p, state, rng):

    occupied = set(state)

    free_by_type = {
        t: {
            tuple(q) for q in goals
            if tuple(q) not in occupied
        }
        for t, goals in p.target_by_type.items()
    }

    candidates = []

    for i in range(p.n):

        if correct_cube(p, state, i):
            continue

        goals = free_by_type.get(p.types[i], set())

        if not goals:
            continue

        d = min(
            distance(state[i], q)
            for q in goals
        )

        m = mobility(state, i, occupied)

        if SEARCH_MODE == "mobility":

            rank = (
                1.0 * d
                + (8 if m == 0 else 0)
                - 0.20 * min(m, 10)
                + rng.random() * 3
            )

        elif SEARCH_MODE == "blocked":

            rank = (
                0.7 * d
                + (0 if m == 0 else 8)
                + rng.random() * 4
            )

        else:

            rank = (
                0.5 * d
                + rng.random() * 12
            )

        candidates.append((rank, i))

    candidates.sort()

    near_count = min(
        TARGET_LIMIT * 2 // 3,
        len(candidates)
    )

    selected = [
        i for _, i in candidates[:near_count]
    ]

    others = [
        i for _, i in candidates[near_count:]
    ]

    rng.shuffle(others)

    return selected + others[
        :max(0, TARGET_LIMIT - len(selected))
    ]


def helpers_for(p, state, target, used, rng):

    goals = goals_for(p, state, target)

    if not goals:
        return []

    occupied = set(state)

    nearest = sorted(
        goals,
        key=lambda q: distance(state[target], q)
    )[:4]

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

        nearby = distance(
            pos, state[target]
        )

        correct_penalty = (
            2.0 if correct_cube(p, state, j)
            else 0.0
        )

        repeat_penalty = (
            1.5 if j in used else 0.0
        )

        rank = (
            1.5 * corridor
            + 0.25 * nearby
            + correct_penalty
            + repeat_penalty
            + rng.random() * 2
        )

        ranked.append((rank, j))

    ranked.sort()

    # Test mobility only for promising helpers.
    selected = []

    for rank, j in ranked[:HELPER_LIMIT * 3]:

        m = mobility(state, j, occupied)

        if m == 0:
            continue

        selected.append((
            rank - 0.15 * min(m, 10),
            j
        ))

    selected.sort()

    return [
        j for _, j in selected[:HELPER_LIMIT]
    ]


PROFILES515 = [
    {
        "name": "mobility-first",
        "mode": "mobility",
        "seconds": 120,
        "target_seconds": 8,
        "beam": 16,
        "helpers": 16,
        "detours": 3,
        "depth": 90,
        "nodes": 3200,
        "targets": 30,
        "moves_per_helper": 4
    },
    {
        "name": "blocked-repair",
        "mode": "blocked",
        "seconds": 120,
        "target_seconds": 12,
        "beam": 20,
        "helpers": 18,
        "detours": 5,
        "depth": 100,
        "nodes": 4000,
        "targets": 25,
        "moves_per_helper": 4
    },
    {
        "name": "topology-diversified",
        "mode": "diversified",
        "seconds": 120,
        "target_seconds": 8,
        "beam": 24,
        "helpers": 20,
        "detours": 4,
        "depth": 90,
        "nodes": 3500,
        "targets": 35,
        "moves_per_helper": 5
    }
]


def apply_profile515(profile):

    global TARGET_SECONDS, SEARCH_MODE

    apply_profile(profile)

    TARGET_SECONDS = profile["target_seconds"]
    SEARCH_MODE = profile["mode"]

