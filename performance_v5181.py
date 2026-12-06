
# ============================================================
# V5.18.1 - COMPUTATIONAL PERFORMANCE ENGINE
# Early Pruning + Bounded LRU Cache
# ============================================================

from functools import lru_cache
from contextlib import contextmanager

import sys

import cube_core as core


ORIGINAL_ARTICULATION = core.articulation_points
ORIGINAL_ACTION = core.action_for_command


# ============================================================
# 1. CACHED ARTICULATION POINTS
# ============================================================

@lru_cache(maxsize=512)
def cached_articulation(positions):

    return frozenset(
        ORIGINAL_ARTICULATION(positions)
    )


def fast_articulation_points(
    positions,
    occupancy=None
):

    positions = tuple(positions)

    # Preserve compatibility when a caller supplies
    # an explicit occupancy mapping.

    if occupancy is not None:

        expected = {
            p: i
            for i, p in enumerate(positions)
        }

        if occupancy != expected:

            return ORIGINAL_ARTICULATION(
                positions,
                occupancy
            )

    return set(
        cached_articulation(positions)
    )


# ============================================================
# 2. EARLY PRUNING
# ============================================================

def fast_action_for_command(
    positions,
    cube_id,
    cmd
):

    if not (
        0 <= cube_id < len(positions)
        and 0 <= cmd < 6
    ):

        return None

    occupancy = {
        p: i
        for i, p in enumerate(positions)
    }

    axis, direction = divmod(cmd, 2)

    mask = core._mask_at(
        positions[cube_id],
        axis,
        set(occupancy)
    )

    k = core._pattern_for(
        mask,
        direction
    )

    if k is None:
        return None

    destination = core.add(
        positions[cube_id],
        core.DISPLACEMENTS[axis][k]
    )

    if destination in occupancy:
        return None

    # Expensive graph analysis is performed last.

    if cube_id in cached_articulation(
        tuple(positions)
    ):

        return None

    return cube_id, cmd, destination


# ============================================================
# 3. TEMPORARY ENGINE ACTIVATION
# ============================================================

@contextmanager
def optimized_engine():

    replacements = (
        (
            ORIGINAL_ARTICULATION,
            fast_articulation_points
        ),
        (
            ORIGINAL_ACTION,
            fast_action_for_command
        )
    )

    changed = []

    cached_articulation.cache_clear()

    try:

        # Update direct imports in existing solver modules.

        for module in list(sys.modules.values()):

            if module is None:
                continue

            module_name = getattr(
                module, "__name__", ""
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

        for module, key, value in reversed(
            changed
        ):

            setattr(module, key, value)

        cached_articulation.cache_clear()


# ============================================================
# 4. CACHE STATISTICS
# ============================================================

def cache_statistics():

    info = cached_articulation.cache_info()

    total = info.hits + info.misses

    return {
        "hits": info.hits,
        "misses": info.misses,
        "maxsize": info.maxsize,
        "current_size": info.currsize,
        "hit_rate": (
            100.0 * info.hits / total
            if total else 0.0
        )
    }
