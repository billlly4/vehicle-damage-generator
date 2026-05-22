# car-damage-dataset-generator

A pipeline that generates synthetic car damage images using HuggingFace's inference API, producing a labelled CSV dataset ready for training AI detection and classification models.

## Background

This project was built to create a synthetic training dataset for a **car insurance fraud detector**. The goal was to train an AI model that can distinguish real car damage photos from AI-generated ones — a growing concern in insurance claims.

To make the dataset useful for training, the images needed to cover a wide variety of conditions: different car models, colors, damage types, shooting angles, lighting environments, and resolutions — mimicking the diversity of real-world claim photos as closely as possible.

The two HuggingFace models were chosen deliberately because they are based on **two different generative architectures** (FLUX uses flow matching, SD3 uses a diffusion transformer). This architectural diversity produces images with different visual characteristics, which is important for training a robust detector that doesn't just learn to spot one generator's artifacts. You can add more models or increase the image count — the pipeline supports it — but time and compute budget were the limiting factors here.

> **Cost note:** The two HuggingFace models used (`FLUX.1-schnell` and `SD3-medium`) are **not free** through the HuggingFace Inference API. Generating 400 images cost approximately **$0.80**. If you want to run this at no cost, replace the models in `config.py` with ones available on HuggingFace's free tier (see [Models](#models)).

## What it does

- Generates images across 6 damage types: `dent`, `scratch`, `crack`, `glass_shatter`, `lamp_broken`, `tire_flat`
- Supports dual-damage combinations (e.g. dent + scratch)
- Varies car models, colors, scenes, angles, and resolutions per image
- Automatically retries failed images up to 3 times before giving up
- Outputs a 3-column CSV: `image_name`, `claim`, `label` (`fake`)
- Knowledge base files can be rewritten via Claude API to customise the prompt vocabulary

## Architecture

```
START → planner → prompt_enricher → generator → validator ─┐
                                         ↑                  │ failures + retries left?
                                    retry_planner ←─────────┘
                                                  no failures / max retries
                                                            ↓
                                                       csv_writer → END
```

Built with **LangGraph** — the retry loop is the reason LangGraph is used here. A conditional edge after `validator` checks for failures and routes back to the generator, accumulating valid images across rounds until all tasks succeed or the retry limit is hit.

```
├── graph.py                  LangGraph StateGraph + conditional retry edge
├── nodes/
│   ├── plan_node.py          builds task list with damage types + resolutions
│   ├── prompt_node.py        assembles prompts from knowledge base files
│   ├── generator_node.py     calls HuggingFace Inference API
│   ├── validator_node.py     validates generated image files
│   ├── retry_node.py         resubmits failed tasks, max 3 rounds
│   └── csv_node.py           writes the output CSV
├── generators/
│   └── huggingface.py        FLUX.1-schnell + SD3-medium, with retry
├── prompts/
│   └── prompt_builder.py     random.choice from knowledge base
├── data/knowledge/           car models, colors, scenes, angles, damage descriptions
├── knowledge_updater.py      rewrites knowledge files using Claude API
└── pipeline.py               CLI entry point
```

## Setup

### Option 1 — Docker (recommended)

```bash
cp .env.example .env
# fill in HF_TOKEN (required) and ANTHROPIC_API_KEY (optional, for --update)
docker compose build
```

### Option 2 — Virtual environment

```bash
python -m venv ai_image
source ai_image/bin/activate  # Windows: ai_image\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## Usage

### Generate the full dataset

```bash
docker compose run --rm pipeline python pipeline.py --count 400
```

### Quick test (1 image)

```bash
docker compose run --rm pipeline python pipeline.py --test --damage dent
```

### Preview prompts without generating

```bash
docker compose run --rm pipeline python pipeline.py --preview scratch --n 5
```

### Pin a specific HuggingFace model

```bash
docker compose run --rm pipeline python pipeline.py --test --hf-model "black-forest-labs/FLUX.1-schnell"
```

### Rewrite a knowledge file using Claude

Requires `ANTHROPIC_API_KEY` in `.env`. After updating, run the pipeline as normal — it picks up the new content automatically.

```bash
docker compose run --rm pipeline python pipeline.py --update car_models "use only European car brands"
docker compose run --rm pipeline python pipeline.py --update colors "add more metallic and matte finishes"
docker compose run --rm pipeline python pipeline.py --update scenes "focus on urban street environments"
docker compose run --rm pipeline python pipeline.py --update damage_context "make descriptions more specific and realistic"
```

## Configuration

Copy `.env.example` to `.env`:

```env
HF_TOKEN=your_hf_token_here
ANTHROPIC_API_KEY=your_anthropic_key_here  # only needed for --update
```

Key settings in `config.py`:

| Setting | Default | Description |
|---|---|---|
| `TOTAL_IMAGES` | `500` | Default image count |
| `HF_MODELS` | FLUX.1-schnell, SD3-medium | Models to rotate through |
| `RESOLUTIONS` | 15 sizes | Resolution pool per image |
| `DAMAGE_CLAIMS` | 6 types | Damage type → claim string mapping |

## Output

```
output/
├── images/
│   ├── car_dent_huggingface_0001.jpg
│   ├── car_scratch_huggingface_0002.jpg
│   └── ...
└── dataset.csv
```

`dataset.csv` format:

```csv
image_name,claim,label
car_dent_huggingface_0001.jpg,there is a dent on the car body,fake
car_scratch_huggingface_0002.jpg,there is a visible scratch on the car,fake
```

## Customising prompts

All prompt vocabulary lives in `data/knowledge/` as plain text files:

| File | Controls |
|---|---|
| `car_models.txt` | Car makes and models |
| `colors.txt` | Paint colors |
| `scenes.txt` | Shooting environments |
| `angles.txt` | Camera angles |
| `damage_context.txt` | Damage descriptions per type |

Edit these files manually or use `--update` to have Claude rewrite them. This makes the pipeline reusable for any synthetic image dataset beyond car damage.

## Models

The two models were chosen for their **different generative architectures**, so the dataset contains images with visually distinct characteristics — important for training a detector that generalises beyond a single generator's style.

| Model | Architecture | Cost |
|---|---|---|
| `black-forest-labs/FLUX.1-schnell` | Flow Matching | ~$0.002/image |
| `stabilityai/stable-diffusion-3-medium-diffusers` | Diffusion Transformer | ~$0.002/image |

To swap models, update `HF_MODELS` in `config.py`. To find free models, check the [HuggingFace model hub](https://huggingface.co/models?pipeline_tag=text-to-image&inference=warm) filtered by `inference: warm`.

## Further extensions

**Dynamic prompt generation** — replace the static knowledge base files with a LangChain chain that calls Claude to generate a unique, contextually varied prompt for each image task at runtime. This would make every prompt genuinely different rather than assembled from word lists, and would be a natural next step for improving dataset diversity.
