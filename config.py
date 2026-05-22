import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
HF_TOKEN = os.getenv("HF_TOKEN", "")

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output/images")
CSV_PATH = os.getenv("CSV_PATH", "output/dataset.csv")
KNOWLEDGE_DIR = "data/knowledge"
TOTAL_IMAGES = int(os.getenv("TOTAL_IMAGES", "500"))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# ── Damage types → canonical claim strings ───────────────────────────────────
DAMAGE_CLAIMS = {
    "dent":         "there is a dent on the car body",
    "scratch":      "there is a visible scratch on the car",
    "crack":        "there is a crack on the car",
    "glass_shatter":"the car window glass is shattered",
    "lamp_broken":  "the car headlight or lamp is broken",
    "tire_flat":    "the tire is flat",
}

# ── Dual-damage combos ───────────────────────────────────────────────────────
DAMAGE_COMBOS = [
    ("dent",         "scratch"),
    ("crack",        "glass_shatter"),
    ("dent",         "tire_flat"),
    ("scratch",      "lamp_broken"),
    ("tire_flat",    "lamp_broken"),
    ("glass_shatter","scratch"),
    ("crack",        "dent"),
]
# ── Image generator ───────────────────────────────────────────────────────────
GENERATORS = ["huggingface"]

# ── Resolution pool (varied, like real photos) ────────────────────────────────
RESOLUTIONS = [
    (256, 256),
    (512, 512),
    (640, 480),
    (480, 640),
    (768, 512),
    (512, 768),
    (800, 600),
    (640, 640),
    (1024, 768),
    (768, 1024),
    (1024, 1024),
    (512, 384),
    (384, 512),
    (720, 480),
    (960, 540),
]

# Per-generator max resolution cap
GENERATOR_MAX_RES = {
    "huggingface": (1024, 1024),
}

# ── HuggingFace models to rotate through ─────────────────────────────────────
HF_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-3-medium-diffusers",
]

# ── Negative prompt ───────────────────────────────────────────────────────────
NEGATIVE_PROMPT = (
    "cartoon, anime, painting, illustration, 3d render, cgi, watermark, "
    "text, logo, blurry, low quality, grainy, distorted, unrealistic, "
    "fake looking, oversaturated"
)
