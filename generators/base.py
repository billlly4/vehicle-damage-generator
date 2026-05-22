from abc import ABC, abstractmethod


class BaseGenerator(ABC):
    name: str = "base"

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
    ) -> bytes:
        """Return raw image bytes (JPEG or PNG)."""
        ...

    def clamp_resolution(self, width: int, height: int, max_w: int, max_h: int):
        w = min(width,  max_w)
        h = min(height, max_h)
        # Keep multiple-of-8 for SD models
        w = (w // 8) * 8
        h = (h // 8) * 8
        return max(w, 64), max(h, 64)
