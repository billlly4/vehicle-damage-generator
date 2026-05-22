"""
CLI entry point for the car-damage AI image generation pipeline.

Usage:
    python pipeline.py                      # generate 500 images (default)
    python pipeline.py --count 50           # quick test with 50 images
    python pipeline.py --preview dent       # preview prompts for a damage type
    python pipeline.py --test huggingface   # test generator (generates 1 image)
"""

import argparse
import asyncio
import sys

from dotenv import load_dotenv

load_dotenv()


async def run_full_pipeline(count: int, output_dir: str, csv_path: str):
    from graph import build_graph

    graph = build_graph(output_dir=output_dir)

    print(f"\nPipeline starting — target: {count} images")
    print(f"Output dir : {output_dir}")
    print(f"CSV path   : {csv_path}\n")

    result = await graph.ainvoke({
        "tasks":           [],
        "output_dir":      output_dir,
        "total":           count,
        "progress":        0,
        "enriched_tasks":  [],
        "generated":       [],
        "failed":          [],
        "valid_images":    [],
        "csv_path":        csv_path,
        "total_generated": 0,
        "retry_count":     0,
        "status":          "init",
        "error":           None,
    })

    print("\n" + "═" * 50)
    print("PIPELINE COMPLETE")
    print("═" * 50)
    print(f"Images generated : {result.get('total_generated', 0)}")
    print(f"Failed tasks     : {len(result.get('failed', []))}")
    print(f"CSV saved to     : {result.get('csv_path', csv_path)}")
    print(f"Status           : {result.get('status', 'unknown')}")


def preview_prompts(damage_type: str, count: int = 3):
    from config import DAMAGE_CLAIMS
    from prompts import PromptBuilder
    import random

    valid = list(DAMAGE_CLAIMS.keys())
    if damage_type not in valid:
        print(f"Unknown damage type '{damage_type}'. Choose from: {', '.join(valid)}")
        sys.exit(1)

    builder = PromptBuilder()

    print(f"\nSample prompts for [{damage_type}]:\n")
    for i in range(count):
        prompt, neg = builder.build([damage_type], seed=random.randint(1, 99999))
        print(f"--- Prompt {i+1} ---")
        print(prompt)
        print()


async def test_generator(damage_type: str = "dent", hf_model: str = None):
    import random
    from config import RESOLUTIONS
    from prompts import PromptBuilder
    from generators import HuggingFaceGenerator

    if hf_model:
        import config
        config.HF_MODELS = [hf_model]

    gen = HuggingFaceGenerator()

    builder = PromptBuilder()
    seed    = random.randint(1, 99999)
    prompt, neg = builder.build([damage_type], seed=seed)
    w, h    = random.choice(RESOLUTIONS)

    print(f"\nTesting [huggingface] with damage [{damage_type}]")
    print(f"Prompt: {prompt[:120]}...")
    print(f"Resolution: {w}x{h}\n")

    img_bytes = await gen.generate(
        prompt=prompt, negative_prompt=neg,
        width=w, height=h, seed=seed,
    )

    import os
    os.makedirs("output/images", exist_ok=True)
    filename = f"test_{damage_type}_huggingface_{seed}.jpg"
    path     = os.path.join("output/images", filename)
    with open(path, "wb") as f:
        f.write(img_bytes)

    print(f"Saved: {path}  ({len(img_bytes):,} bytes)")


def main():
    parser = argparse.ArgumentParser(description="Car Damage AI Image Generator")
    parser.add_argument("--count",    type=int,  default=500,            help="Number of images to generate")
    parser.add_argument("--output",   type=str,  default="output/images", help="Output directory for images")
    parser.add_argument("--csv",      type=str,  default="output/dataset.csv", help="CSV output path")
    parser.add_argument("--preview",  type=str,  default=None,           help="Preview prompts for a damage type")
    parser.add_argument("--test",     action="store_true",               help="Generate one test image")
    parser.add_argument("--damage",   type=str,  default="dent",         help="Damage type for --test / --preview")
    parser.add_argument("--n",        type=int,  default=3,              help="Number of previews to show")
    parser.add_argument("--hf-model", type=str,  default=None,           help="Pin a specific HuggingFace model for --test")
    parser.add_argument("--update",   nargs=2,   metavar=("FILE", "INSTRUCTION"),
                        help="Rewrite a knowledge file using Claude API. "
                             "FILE: car_models | colors | scenes | angles | damage_context")
    args = parser.parse_args()

    if args.update:
        import os
        from knowledge_updater import update_knowledge_file
        filename, instruction = args.update
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            print("Error: ANTHROPIC_API_KEY not set in .env")
            sys.exit(1)
        print(f"\nAsking Claude to update [{filename}]: {instruction}\n")
        result = update_knowledge_file(filename, instruction, api_key)
        print(result)
    elif args.preview:
        preview_prompts(args.preview, count=args.n)
    elif args.test:
        asyncio.run(test_generator(damage_type=args.damage, hf_model=args.hf_model))
    else:
        asyncio.run(run_full_pipeline(
            count=args.count,
            output_dir=args.output,
            csv_path=args.csv,
        ))


if __name__ == "__main__":
    main()
