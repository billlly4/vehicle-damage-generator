import os
from PIL import Image


def make_validator_node():
    """
    Returns a LangGraph node that validates each generated image.
    Removes corrupt / zero-byte files and records valid ones.
    """

    def node(state: dict) -> dict:
        generated = state["generated"]
        valid = []
        invalid = []

        for item in generated:
            path = item["path"]
            try:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"File missing: {path}")
                if os.path.getsize(path) < 1024:
                    raise ValueError(f"File too small ({os.path.getsize(path)} bytes)")
                with Image.open(path) as img:
                    img.verify()
                valid.append(item)
            except Exception as e:
                print(f"[validator] INVALID {item['filename']}: {e}")
                invalid.append({**item, "error": str(e)})
                if os.path.exists(path):
                    os.remove(path)

        print(f"\nValidation: {len(valid)} valid, {len(invalid)} invalid/removed")
        return {
            "valid_images": state.get("valid_images", []) + valid,
            "failed":       invalid,
            "status":       "validated",
        }

    return node
