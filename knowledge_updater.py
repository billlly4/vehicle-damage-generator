"""
Updates knowledge base files using the Claude API.

Usage:
    python pipeline.py --update car_models "use only European car brands"
    python pipeline.py --update colors "add more metallic and matte finishes"
    python pipeline.py --update scenes "focus on urban street environments"
    python pipeline.py --update angles "add more close-up damage angles"
    python pipeline.py --update damage_context "make scratch descriptions more detailed"
"""

import anthropic
from pathlib import Path

_KNOWLEDGE_DIR = Path("data/knowledge")

# Format rules shown to Claude so it writes valid file content
_FORMATS = {
    "car_models": (
        "One car model per line, no extra text. Example:\n"
        "Honda Civic\n"
        "Ford F-150\n"
        "Toyota Camry"
    ),
    "colors": (
        "One color description per line, no extra text. Example:\n"
        "pearl white\n"
        "midnight black\n"
        "glacier blue metallic"
    ),
    "scenes": (
        "One scene description per line, no extra text. Example:\n"
        "empty parking lot, daytime\n"
        "roadside after accident, overcast sky\n"
        "suburban driveway, golden hour"
    ),
    "angles": (
        "One camera angle per line, no extra text. Example:\n"
        "front three-quarter view\n"
        "close-up of rear bumper\n"
        "driver side, full car visible"
    ),
    "damage_context": (
        "Format: [damage_type] description — one entry per line.\n"
        "Valid types: dent, scratch, crack, glass_shatter, lamp_broken, tire_flat\n"
        "Multiple entries per type are allowed. Example:\n"
        "[dent] broad shallow dent on passenger door\n"
        "[dent] deep crease along the front fender\n"
        "[scratch] long key scratch across the door panel\n"
        "[glass_shatter] spiderweb crack spreading across the windshield\n"
        "[tire_flat] completely deflated tyre, rim touching ground"
    ),
}

_VALID_FILES = list(_FORMATS.keys())


def update_knowledge_file(filename: str, instruction: str, api_key: str) -> str:
    """
    Rewrites a knowledge file using Claude based on the given instruction.
    Returns a summary string of what was written.
    """
    if filename not in _VALID_FILES:
        raise ValueError(f"Unknown file '{filename}'. Choose from: {', '.join(_VALID_FILES)}")

    path = _KNOWLEDGE_DIR / f"{filename}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Knowledge file not found: {path}")

    current_content = path.read_text(encoding="utf-8").strip()
    fmt = _FORMATS[filename]

    client = anthropic.Anthropic(api_key=api_key)

    message = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=(
            "You are a dataset editor for an AI image generation pipeline. "
            "You rewrite knowledge base vocabulary files based on instructions. "
            "You must follow the exact file format rules precisely — "
            "no headers, no comments, no numbering, no extra blank lines. "
            "Return ONLY the raw file content, nothing else."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"Instruction: {instruction}\n\n"
                f"File format rules:\n{fmt}\n\n"
                f"Current file content:\n{current_content}\n\n"
                "Rewrite the file following the instruction. "
                "Keep a similar number of entries unless told otherwise. "
                "Return only the new file content."
            ),
        }],
    )

    new_content = message.content[0].text.strip() + "\n"
    path.write_text(new_content, encoding="utf-8")

    line_count = len([l for l in new_content.splitlines() if l.strip()])
    return f"Updated {filename}.txt — {line_count} entries written."
