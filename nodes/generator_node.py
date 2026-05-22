import asyncio
import os
from typing import List

from config import DEBUG
from generators import HuggingFaceGenerator

_RATE_DELAY = 2.0

_GENERATOR = HuggingFaceGenerator()


async def _run_batch(tasks: List[dict], output_dir: str):
    results, failures = [], []

    for task in tasks:
        try:
            img_bytes = await _GENERATOR.generate(
                prompt=task["prompt"],
                negative_prompt=task["negative_prompt"],
                width=task["width"],
                height=task["height"],
                seed=task["seed"],
            )
            path = os.path.join(output_dir, task["filename"])
            with open(path, "wb") as f:
                f.write(img_bytes)

            results.append({
                "filename":     task["filename"],
                "path":         path,
                "damage_types": task["damage_types"],
                "claim":        task["claim"],
                "generator":    "huggingface",
                "width":        task["width"],
                "height":       task["height"],
            })
            if DEBUG:
                print(f"[huggingface] saved {task['filename']}")

        except Exception as e:
            print(f"[huggingface] FAILED {task['filename']}: {e}")
            failures.append({**task, "error": str(e)})

        await asyncio.sleep(_RATE_DELAY)

    return results, failures


def make_generator_node():
    async def node(state: dict) -> dict:
        enriched_tasks = state["enriched_tasks"]
        output_dir     = state["output_dir"]
        os.makedirs(output_dir, exist_ok=True)

        print(f"\nGenerating {len(enriched_tasks)} images via HuggingFace...")

        results, failures = await _run_batch(enriched_tasks, output_dir)

        print(f"\nGenerated: {len(results)} | Failed: {len(failures)}")
        return {
            "generated": results,
            "failed":    failures,
            "progress":  len(results),
            "status":    "generated",
        }

    return node
