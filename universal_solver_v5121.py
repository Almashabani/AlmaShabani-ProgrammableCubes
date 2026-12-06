
# ============================================================
# ESA SpOC-3 UNIVERSAL SOLVER V5.12.1
# FASTER LOCAL COMMAND OPTIMIZATION
# ISS / JWST / ENTERPRISE - SAME ALGORITHM
# ============================================================

from pathlib import Path
from random import Random
from time import perf_counter
import sys, os, json, zipfile, heapq
import numpy as np

ROOT = Path("/kaggle/working/twocube_official_test")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from cube_core import Problem, replay
from route_planner import static_moves
from RUN_OFFICIAL_TRO import official_verify

CASES = ["Enterprise"]
OUT = ROOT / "universal_solver_v5121"
OUT.mkdir(parents=True, exist_ok=True)

SEED_START = 5121

# Shared parameters - independent of cube count
SECONDS_PER_CASE = 45
MAX_WINDOWS = 600
WINDOW_SIZES = [4, 6, 8, 10, 12, 16]
MAX_ACTIVE_CUBES = 4
MAX_SEARCH_DEPTH = 7
MAX_EXPANSIONS = 200
SECONDS_PER_SEARCH = 0.15


# ------------------------------------------------------------
# CHECKPOINTS
# ------------------------------------------------------------

def read_moves(path):
    data = np.load(path, allow_pickle=False)
    return [
        tuple(map(int, row))
        for row in data.reshape(-1, 2)
    ]


def simulate(initial, commands):
    end, states, bad = replay(initial, commands)

    if bad:
        raise ValueError("Invalid command sequence")

    return end, states


def verify(p, case, commands):
    if len(commands) > p.max_cmds:
        raise ValueError("Command limit exceeded")

    state, _ = simulate(p.initial, commands)

    esa, _ = official_verify(ROOT, case, p, commands)
    local = p.fitness(state, len(commands))

    if abs(float(esa) - float(local)) > 1e-8:
        raise ValueError("ESA fitness mismatch")

    return state, float(esa)


def load_best(p, case):
    folders = [
        OUT / case,
        ROOT / "universal_solver_v512_command" / case,
        ROOT / "universal_solver_v511" / case,
        ROOT / "universal_solver_v510" / case,
        ROOT / "universal_solver_v59" / case,
        ROOT / "universal_solver_v58" / case,
        ROOT / "recovered_checkpoints" / case
    ]

    best = None

    for folder in folders:
        path = folder / "best_moves.npy"

        if not path.exists():
            continue

        try:
            moves = read_moves(path)
            state, score = verify(p, case, moves)

            if best is None or score < best[2]:
                best = (moves, state, score, str(path))

        except Exception as e:
            print("SKIPPED:", path, str(e)[:100])

    if best is None:
        raise FileNotFoundError(
            f"No valid checkpoint for {case}"
        )

    return best


def save_best(p, case, moves, state, score):
    folder = OUT / case
    folder.mkdir(parents=True, exist_ok=True)

    check_state, check_score = verify(
        p, case, moves
    )

    if check_state != state:
        raise ValueError("Checkpoint state mismatch")

    if abs(check_score - score) > 1e-8:
        raise ValueError("Checkpoint fitness mismatch")

    temp = folder / "best_moves.tmp"

    with open(temp, "wb") as f:
        np.save(
            f,
            np.asarray(
                moves, dtype=np.int64
            ).reshape(-1, 2)
        )

    os.replace(temp, folder / "best_moves.npy")

    report = {
        "case": case,
        "correct": int(p.overlap(state)),
        "total": int(p.n),
        "moves": len(moves),
        "fitness": float(score),
        "esa_verified": True
    }

    (folder / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    backup = Path(
        f"/kaggle/working/V5121_{case}_LATEST_BACKUP.zip"
    )
    temp_zip = Path(str(backup) + ".tmp")

    with zipfile.ZipFile(
        temp_zip, "w", zipfile.ZIP_DEFLATED
    ) as z:
        z.write(
            folder / "best_moves.npy",
            "best_moves.npy"
        )
        z.write(
            folder / "report.json",
            "report.json"
        )

    os.replace(temp_zip, backup)


# ------------------------------------------------------------
# BOUNDED MULTI-CUBE LOCAL SEARCH
# ------------------------------------------------------------

def heuristic(state, goal, active):
    return sum(
        sum(
            abs(state[i][axis] - goal[i][axis])
            for axis in range(3)
        )
        for i in active
    )


def local_replan(start, goal, active, old_len, deadline):
    if start == goal:
        return []

    max_depth = min(
        MAX_SEARCH_DEPTH,
        old_len - 1
    )

    if max_depth < 1:
        return None

    queue = []
    visited = {start: 0}
    counter = 0
    expanded = 0

    heapq.heappush(
        queue,
        (
            heuristic(start, goal, active),
            0, counter, start, ()
        )
    )

    while queue and expanded < MAX_EXPANSIONS:

        if perf_counter() >= deadline:
            break

        _, depth, _, state, path = heapq.heappop(queue)

        if state == goal:
            return list(path)

        if depth >= max_depth:
            continue

        if depth > visited.get(state, depth):
            continue

        expanded += 1
        occupied = set(state)

        for cube in active:

            if perf_counter() >= deadline:
                break

            free = occupied - {state[cube]}

            for command, _ in static_moves(
                state[cube], free
            ):
                move = (cube, int(command))

                try:
                    nxt, _, bad = replay(
                        state, [move]
                    )
                except (
                    ValueError,
                    AssertionError,
                    IndexError
                ):
                    continue

                if bad:
                    continue

                nd = depth + 1

                if nd >= visited.get(nxt, 10**9):
                    continue

                visited[nxt] = nd
                new_path = path + (move,)

                if nxt == goal:
                    return list(new_path)

                counter += 1
                priority = (
                    nd + heuristic(nxt, goal, active)
                )

                heapq.heappush(
                    queue,
                    (
                        priority,
                        nd,
                        counter,
                        nxt,
                        new_path
                    )
                )

    return None


# ------------------------------------------------------------
# OPTIMIZATION
# ------------------------------------------------------------

def optimize(p, case, moves, state, score, seed):
    rng = Random(seed)
    deadline = perf_counter() + SECONDS_PER_CASE

    start_moves = len(moves)

    stats = {
        "windows_tested": 0,
        "local_searches": 0,
        "replacements": 0,
        "cycles_removed": 0
    }

    # Replay once, then update only after accepted changes.
    _, states = simulate(p.initial, moves)

    def accept(candidate, method):
        nonlocal moves, state, score, states

        if len(candidate) >= len(moves):
            return False

        try:
            new_state, new_score = verify(
                p, case, candidate
            )
        except Exception:
            return False

        if new_state != state:
            return False

        if new_score >= score - 1e-12:
            return False

        old_len = len(moves)

        moves = candidate
        state = new_state
        score = new_score

        _, states = simulate(p.initial, moves)

        save_best(
            p, case, moves, state, score
        )

        print(
            f"NEW ESA VERIFIED [{case}] "
            f"| {method} "
            f"| commands={old_len}->{len(moves)} "
            f"| fitness={score:.9f}",
            flush=True
        )

        return True

    # Phase 1: remove exact repeated-state cycles
     # Phase 1: Remove exact repeated-state cycles
    cycle_deadline = min(deadline, perf_counter() + 5)

    while perf_counter() < cycle_deadline:
        seen = {}
        removed = False

        for index, s in enumerate(states):
            if s in seen:
                a = seen[s]
                candidate = moves[:a] + moves[index:]

                if accept(candidate, "cycle-removal"):
                    stats["cycles_removed"] += 1
                    removed = True
                    break
            else:
                seen[s] = index

        if not removed:
            break

    # Phase 2: Prioritized local segment search
    attempted = set()

    while (
        perf_counter() < deadline
        and stats["windows_tested"] < MAX_WINDOWS
    ):
        n = len(moves)

        if n < 4:
            break

        # Generate several candidate windows.
        choices = []

        for _ in range(40):
            window = rng.choice(WINDOW_SIZES)

            if window >= n:
                continue

            a = rng.randrange(n - window + 1)
            b = a + window
            key = (a, b)

            if key in attempted:
                continue

            active = sorted({
                int(cmd[0])
                for cmd in moves[a:b]
            })

            if len(active) > MAX_ACTIVE_CUBES:
                continue

            changes = sum(
                states[a][i] != states[b][i]
                for i in active
            )

            # Prefer smaller local interactions.
            rank = (
                len(active),
                changes,
                rng.random()
            )

            choices.append(
                (rank, a, b, active)
            )

        if not choices:
            break

        choices.sort(key=lambda item: item[0])

        _, a, b, active = choices[0]
        attempted.add((a, b))

        stats["windows_tested"] += 1

        begin = states[a]
        finish = states[b]
        window = b - a

        if begin == finish:
            replacement = []
        else:
            stats["local_searches"] += 1

            replacement = local_replan(
                begin,
                finish,
                active,
                window,
                min(
                    deadline,
                    perf_counter() + SECONDS_PER_SEARCH
                )
            )

        if replacement is None:
            continue

        if len(replacement) >= window:
            continue

        try:
            new_end, _ = simulate(
                begin, replacement
            )
        except Exception:
            continue

        if new_end != finish:
            continue

        candidate = (
            moves[:a]
            + replacement
            + moves[b:]
        )

        if accept(candidate, "local-replanning"):
            stats["replacements"] += 1
            attempted.clear()

    stats["commands_saved"] = start_moves - len(moves)

    return moves, state, score, stats


# ------------------------------------------------------------
# RUN UNIVERSAL OPTIMIZER
# ------------------------------------------------------------

