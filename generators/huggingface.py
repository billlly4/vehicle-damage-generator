import asyncio
import random

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config import HF_TOKEN, HF_MODELS
from .base import BaseGenerator

_API_BASE = "https://router.huggingface.co/hf-inference/models"


class HuggingFaceGenerator(BaseGenerator):
    """
    Hugging Face Inference API — free tier with HF_TOKEN.
    Rotates across multiple SD / Flux models for variety.
    Models may cold-start (503); handled with retry.
    """
    name = "huggingface"

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=5, max=60))
    async def generate(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
    ) -> bytes:
        if not HF_TOKEN:
            raise ValueError("HF_TOKEN not set")

        model = random.choice(HF_MODELS)
        w, h = self.clamp_resolution(width, height, 1024, 1024)

        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        payload: dict = {
            "inputs": prompt,
            "parameters": {
                "negative_prompt": negative_prompt,
                "width":  w,
                "height": h,
                "seed":   seed,
                "num_inference_steps": 25,
                "guidance_scale": 7.5,
            },
        }

        url = f"{_API_BASE}/{model}"
        async with httpx.AsyncClient(timeout=180) as client:
            resp = await client.post(url, headers=headers, json=payload)

        if resp.status_code == 503:
            # Model loading — wait and retry
            estimated = resp.json().get("estimated_time", 20)
            await asyncio.sleep(min(estimated, 30))
            raise RuntimeError("Model loading (503) — retrying")

        resp.raise_for_status()
        return resp.content
