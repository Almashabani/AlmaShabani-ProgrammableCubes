
# ============================================================
# V5.18.2 - FAST MOVEMENT ENGINE
# Reduced Bitmask + Cached Pattern Lookup
# Selective Articulation Caching
# ============================================================

from functools import lru_cache
from contextlib import contextmanager

import sys

import cube_core as core
import route_planner as route
import coupled_planner as coupled
import placement_v515 as topology

import performance_v5181 as fast1


ORIGINAL_STATIC = route.static_moves
ORIGINAL_PAIR = coupled._pair_moves
ORIGINAL_DETOURS = topology.legal_detours


# ============================================================
# 1. PRECOMPUTE RELEVANT BITS
# ============================================================

RELEVANT_MASK = 0

for k in range(len(core.REQUIRED)):

    RELEVANT_MASK |= core.REQUIRED[k]
    RELEVANT_MASK |= core.FORBIDDEN[k]


ACTIVE_SURROUND = tuple(

    tuple(
        (1 << bit, dx, dy, dz)

        for bit, (dx, dy, dz)
        in enumerate(core.SURROUND[axis])

        if RELEVANT_MASK & (1 << bit)
    )

    for axis in range(3)
)


PATTERN_RULES = tuple(

    tuple(
        (
            k,
            core.REQUIRED[k],
            core.FORBIDDEN[k]
        )

        for k in core.PATTERNS[direction]
    )

    for direction in range(2)
)


# ============================================================
# 2. CACHED PATTERN LOOKUP
# ============================================================

@lru_cache(maxsize=65536)
def lookup_patterns(mask):

    result = []

    for direction, rules in enumerate(PATTERN_RULES):

        for k, required, forbidden in rules:

            if (
                mask & required == required
                and mask & forbidden == 0
            ):

                result.append((direction, k))

                # Preserve original pattern order.
                break

    return tuple(result)


# ============================================================
# 3. FAST STATIC MOVES
# ============================================================

def fast_static_moves(p, static):

    x, y, z = p

    contains = static.__contains__

    for axis, offsets in enumerate(ACTIVE_SURROUND):

        mask = 0

        for bit, dx, dy, dz in offsets:

            if contains(
                (x + dx, y + dy, z + dz)
            ):

                mask |= bit

        for direction, k in lookup_patterns(mask):

            dx, dy, dz = core.DISPLACEMENTS[axis][k]

            q = (
                x + dx,
                y + dy,
                z + dz
            )

            if not contains(q):

                yield 2 * axis + direction, q


# ============================================================
# 4. FAST COORDINATED PAIR MOVES
# ============================================================

def fast_pair_moves(pos, other, fixed_core):

    x, y, z = pos

    contains = fixed_core.__contains__

    for axis, offsets in enumerate(ACTIVE_SURROUND):

        mask = 0

        for bit, dx, dy, dz in offsets:

            q = (
                x + dx,
                y + dy,
                z + dz
            )

            if q == other or contains(q):

                mask |= bit

        for direction, k in lookup_patterns(mask):

            dx, dy, dz = core.DISPLACEMENTS[axis][k]

            q = (
                x + dx,
                y + dy,
                z + dz
            )

            if q != other and not contains(q):

                yield 2 * axis + direction, q


# ============================================================
# 5. SELECTIVE CACHE FOR LOCAL DETOURS
# ============================================================

def fast_legal_detours(state, helper, rng):

    occupied = set(state)

    occupied.remove(state[helper])

    options = list(
        fast_static_moves(
            state[helper],
            occupied
        )
    )

    # Keep the original randomized ordering.

    rng.shuffle(options)

    result = []

    for cmd, _ in options:

        step = (helper, int(cmd))

        # Use cache only for local move validation.
        # Do not patch full replay globally.

        action = fast1.fast_action_for_command(
            state,
            helper,
            int(cmd)
        )

        if action is not None:

            next_state = core.advance(
                state,
                action
            )

            result.append(
                (step, next_state)
            )

        if len(result) >= topology.MOVES_PER_HELPER:

            break

    return result


# ============================================================
# 6. TEMPORARY ENGINE ACTIVATION
# ============================================================

@contextmanager
def optimized_movement_engine():

    replacements = (

        (
            ORIGINAL_STATIC,
            fast_static_moves
        ),

        (
            ORIGINAL_PAIR,
            fast_pair_moves
        ),

        (
            ORIGINAL_DETOURS,
            fast_legal_detours
        )
    )

    changed = []

    lookup_patterns.cache_clear()

    fast1.cached_articulation.cache_clear()

    try:

        for module in list(sys.modules.values()):

            if module is None:

                continue

            module_name = getattr(
                module,
                "__name__",
                ""
            )

            if not module_name.startswith(
                (
                    "cube_core",
                    "route_planner",
                    "coupled_planner",
                    "placement_",
                    "universal_solver_"
                )
            ):

                continue

            for key, value in list(
                vars(module).items()
            ):

                for original, optimized in replacements:

                    if value is original:

                        changed.append(
                            (module, key, value)
                        )

                        setattr(
                            module,
                            key,
                            optimized
                        )

        yield

    finally:

        for module, key, original in reversed(changed):

            setattr(
                module,
                key,
                original
            )

        lookup_patterns.cache_clear()

        fast1.cached_articulation.cache_clear()


# ============================================================
# 7. ENGINE STATISTICS
# ============================================================

def movement_statistics():

    info = lookup_patterns.cache_info()

    total = info.hits + info.misses

    return {

        "original_bits": [
            len(x) for x in core.SURROUND
        ],

        "active_bits": [
            len(x) for x in ACTIVE_SURROUND
        ],

        "pattern_cache_hits": info.hits,

        "pattern_cache_misses": info.misses,

        "pattern_cache_size": info.currsize,

        "pattern_cache_hit_rate": (
            100.0 * info.hits / total
            if total else 0.0
        ),

        "articulation_cache": (
            fast1.cache_statistics()
        )
    }
