"""
MCP server for the car-damage AI image generation pipeline.
Follows the same FastMCP pattern as TruthMCP/truthful_memory_server.py.

Run:  python mcp_server.py
      or register in Claude Desktop / claude_desktop_config.json
"""

import asyncio
import json
import logging
import os
import sys

from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("car-damage-generator")

mcp = FastMCP("car-damage-image-generator")

# ── Lazy graph — imported on first use to avoid slow startup ──────────────────
_graph = None

def _get_graph(output_dir: str = "output/images", csv_path: str = "output/dataset.csv"):
    global _graph
    if _graph is None:
        from graph import build_graph
        _graph = build_graph(output_dir=output_dir)
    return _graph


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
async def generate_dataset(
    count: str = "500",
    output_dir: str = "output/images",
    csv_path: str = "output/dataset.csv",
) -> str:
    """
    Run the full pipeline: plan → RAG prompt enrichment → generate images →
    validate → write CSV. Returns a summary when complete.

    Args:
        count:      Total images to generate (default 500)
        output_dir: Directory to save images
        csv_path:   Path for the output CSV file
    """
    try:
        from config import TOTAL_IMAGES
        target = int(count) if count.strip().isdigit() else TOTAL_IMAGES

        logger.info(f"Starting dataset generation: {target} images → {output_dir}")

        graph = _get_graph(output_dir=output_dir, csv_path=csv_path)

        result = await graph.ainvoke({
            "tasks":          [],
            "output_dir":     output_dir,
            "total":          target,
            "progress":       0,
            "enriched_tasks": [],
            "generated":      [],
            "failed":         [],
            "valid_images":   [],
            "csv_path":       csv_path,
            "total_generated": 0,
            "status":         "init",
            "error":          None,
        })

        generated = result.get("total_generated", 0)
        failed    = len(result.get("failed", []))
        csv_out   = result.get("csv_path", csv_path)

        return (
            f"Dataset generation complete.\n"
            f"  Images generated: {generated}\n"
            f"  Failed:           {failed}\n"
            f"  CSV:              {csv_out}\n"
            f"  Status:           {result.get('status', 'unknown')}"
        )

    except Exception as e:
        logger.error(f"generate_dataset error: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def preview_prompts(
    damage_type: str = "dent",
    count: str = "3",
) -> str:
    """
    Preview what RAG-enriched prompts would be generated for a damage type,
    without actually calling any image generation API.

    Args:
        damage_type: One of: dent, scratch, crack, glass_shatter, lamp_broken, tire_flat
        count:       How many prompt examples to show (default 3)
    """
    try:
        from config import DAMAGE_CLAIMS
        from prompts import PromptBuilder
        import random

        valid_types = list(DAMAGE_CLAIMS.keys())
        if damage_type not in valid_types:
            return f"Invalid damage type. Choose from: {', '.join(valid_types)}"

        builder = PromptBuilder()
        n       = max(1, min(int(count), 10))

        lines = [f"Sample prompts for damage type: [{damage_type}]\n"]
        for i in range(n):
            prompt, _ = builder.build([damage_type], seed=random.randint(1, 99999))
            lines.append(f"Prompt {i+1}:\n{prompt}\n")

        return "\n".join(lines)

    except Exception as e:
        logger.error(f"preview_prompts error: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def generate_single_image(
    damage_type: str = "dent",
    output_dir: str = "output/images",
) -> str:
    """
    Generate a single test image for a given damage type via HuggingFace.

    Args:
        damage_type: One of: dent, scratch, crack, glass_shatter, lamp_broken, tire_flat
        output_dir:  Where to save the image
    """
    try:
        import random
        from config import DAMAGE_CLAIMS, RESOLUTIONS
        from prompts import PromptBuilder
        from generators import HuggingFaceGenerator

        valid_types = list(DAMAGE_CLAIMS.keys())
        if damage_type not in valid_types:
            return f"Invalid damage type. Choose from: {', '.join(valid_types)}"

        gen     = HuggingFaceGenerator()
        builder = PromptBuilder()
        seed    = random.randint(1, 99999)
        prompt, neg = builder.build([damage_type], seed=seed)

        w, h = random.choice(RESOLUTIONS)
        img_bytes = await gen.generate(
            prompt=prompt, negative_prompt=neg,
            width=w, height=h, seed=seed,
        )

        os.makedirs(output_dir, exist_ok=True)
        filename = f"test_{damage_type}_huggingface_{seed}.jpg"
        path     = os.path.join(output_dir, filename)
        with open(path, "wb") as f:
            f.write(img_bytes)

        return (
            f"Image generated successfully.\n"
            f"  File:   {path}\n"
            f"  Size:   {len(img_bytes):,} bytes\n"
            f"  Prompt: {prompt[:120]}..."
        )

    except Exception as e:
        logger.error(f"generate_single_image error: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def get_dataset_status(output_dir: str = "output/images", csv_path: str = "output/dataset.csv") -> str:
    """
    Check the current state of the output directory and CSV.
    Shows how many images exist, CSV row count, and generator distribution.

    Args:
        output_dir: Directory where images are saved
        csv_path:   Path to the CSV file
    """
    try:
        import glob

        lines = ["Dataset Status\n" + "─" * 40]

        # Image counts
        if os.path.isdir(output_dir):
            images = glob.glob(os.path.join(output_dir, "*.jpg")) + \
                     glob.glob(os.path.join(output_dir, "*.png"))
            lines.append(f"Images in {output_dir}: {len(images)}")

            # Breakdown by generator
            by_gen = {}
            for p in images:
                name = os.path.basename(p)
                for gen in ["huggingface"]:
                    if gen in name:
                        by_gen[gen] = by_gen.get(gen, 0) + 1
                        break
            for gen, cnt in sorted(by_gen.items()):
                lines.append(f"  {gen}: {cnt}")
        else:
            lines.append(f"Output directory not found: {output_dir}")

        # CSV
        if os.path.exists(csv_path):
            with open(csv_path, encoding="utf-8") as f:
                rows = sum(1 for _ in f) - 1  # subtract header
            lines.append(f"\nCSV rows: {rows} ({csv_path})")
        else:
            lines.append(f"\nCSV not found: {csv_path}")

        return "\n".join(lines)

    except Exception as e:
        logger.error(f"get_dataset_status error: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def list_damage_types() -> str:
    """List all supported damage types and their canonical claim strings."""
    from config import DAMAGE_CLAIMS, DAMAGE_COMBOS
    lines = ["Supported damage types:\n"]
    for k, v in DAMAGE_CLAIMS.items():
        lines.append(f"  {k:15s} → \"{v}\"")
    lines.append("\nSupported combos (dual damage):")
    for d1, d2 in DAMAGE_COMBOS:
        lines.append(f"  {d1} + {d2}")
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
