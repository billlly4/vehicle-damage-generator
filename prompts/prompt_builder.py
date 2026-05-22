"""
Reads the knowledge-base txt files once, then uses random.choice to
assemble varied, realistic prompts for each image task.
"""

import re
import random
from pathlib import Path
from typing import List, Dict, Tuple

from config import NEGATIVE_PROMPT, KNOWLEDGE_DIR


class PromptBuilder:
    def __init__(self, knowledge_dir: str = KNOWLEDGE_DIR):
        base = Path(knowledge_dir)
        self.cars   = self._load(base / "car_models.txt")
        self.colors = self._load(base / "colors.txt")
        self.scenes = self._load(base / "scenes.txt")
        self.angles = self._load(base / "angles.txt")
        self.damage: Dict[str, List[str]] = self._load_damage(base / "damage_context.txt")

    # ── Loaders ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load(path: Path) -> List[str]:
        return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    @staticmethod
    def _load_damage(path: Path) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^\[(\w+)\]\s*(.*)", line)
            if m:
                result.setdefault(m.group(1), []).append(m.group(2))
        return result

    # ── Builder ───────────────────────────────────────────────────────────────

    def build(self, damage_types: List[str], seed: int = None) -> Tuple[str, str]:
        """Return (positive_prompt, negative_prompt) for the given damage types."""
        rng = random.Random(seed)

        car   = rng.choice(self.cars)
        color = rng.choice(self.colors)
        scene = rng.choice(self.scenes)
        angle = rng.choice(self.angles)

        damage_descs = []
        for dt in damage_types:
            options = self.damage.get(dt, [dt.replace("_", " ")])
            damage_descs.append(rng.choice(options))

        damage_phrase = " and ".join(damage_descs)

        prompt = (
            f"Photorealistic DSLR photograph: {damage_phrase}, "
            f"clearly visible on a {color} {car}. "
            f"{angle}, {scene}. "
            f"The damage is prominent and realistic. "
            f"Sharp focus, natural lighting, high detail, no filters, real photo."
        )
        return prompt, NEGATIVE_PROMPT
