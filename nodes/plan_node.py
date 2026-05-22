import random
from typing import List

from config import (
    DAMAGE_CLAIMS, DAMAGE_COMBOS, GENERATORS,
    RESOLUTIONS, GENERATOR_MAX_RES, OUTPUT_DIR, TOTAL_IMAGES,
)


def make_plan_node(output_dir: str = OUTPUT_DIR):
    """
    Returns a LangGraph node that builds the full task list.
    Distribution is calculated from state["total"] so --count works correctly.
    """

    def node(state: dict) -> dict:
        target = state.get("total") or TOTAL_IMAGES

        # Calculate per-category count from the requested total
        n_singles = len(DAMAGE_CLAIMS)
        n_combos  = len(DAMAGE_COMBOS)
        per_cat   = max(1, target // (n_singles + n_combos))

        tasks: List[dict] = []
        gen_cycle = GENERATORS.copy()
        idx = 0

        # ── Single-damage tasks ───────────────────────────────────────────────
        for damage_type in DAMAGE_CLAIMS:
            for _ in range(per_cat):
                gen = gen_cycle[idx % len(gen_cycle)]
                w, h = _pick_resolution(gen)
                tasks.append(_make_task(idx, [damage_type], gen, w, h))
                idx += 1

        # ── Dual-damage combo tasks ───────────────────────────────────────────
        for d1, d2 in DAMAGE_COMBOS:
            for _ in range(per_cat):
                gen = gen_cycle[idx % len(gen_cycle)]
                w, h = _pick_resolution(gen)
                tasks.append(_make_task(idx, [d1, d2], gen, w, h))
                idx += 1

        random.shuffle(tasks)
        return {
            "tasks":     tasks,
            "output_dir": output_dir,
            "total":     len(tasks),
            "progress":  0,
            "generated": [],
            "failed":    [],
            "status":    "planned",
        }

    return node


def _pick_resolution(generator: str) -> tuple:
    max_w, max_h = GENERATOR_MAX_RES[generator]
    res = random.choice(RESOLUTIONS)
    return min(res[0], max_w), min(res[1], max_h)


def _make_task(idx: int, damage_types: List[str], generator: str, width: int, height: int) -> dict:
    name_part = "_".join(damage_types)
    filename  = f"car_{name_part}_{generator}_{idx:04d}.jpg"
    claim     = ", ".join(DAMAGE_CLAIMS[dt] for dt in damage_types)
    return {
        "id":           idx,
        "damage_types": damage_types,
        "generator":    generator,
        "width":        width,
        "height":       height,
        "filename":     filename,
        "claim":        claim,
        "seed":         random.randint(1, 99999),
    }
