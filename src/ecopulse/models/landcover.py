"""Классификация земного покрова по фрагментам снимка Sentinel-2.

Модель: ConvNeXt-tiny, дообученная на EuroSAT RGB
(https://huggingface.co/mrm8488/convnext-tiny-finetuned-eurosat).
EuroSAT — 27 000 фрагментов Sentinel-2 размером 64×64 пикселя (10 м),
10 классов: лес, пашня, пастбище, река, водоём, застройка и др.

Мы режем окно анализа на такие же фрагменты 64×64 и классифицируем каждый.
Сравнение классов на двух датах показывает, где лес сменился чем-то другим.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import pick_device, softmax

MODEL_ID = "mrm8488/convnext-tiny-finetuned-eurosat"

# Растяжка яркости для RGB: отражательная способность 0..0.25 → 0..255.
# Близко к тому, как выглядят исходные RGB-фрагменты EuroSAT.
RGB_MAX_REFLECTANCE = 0.25


def to_rgb(bands: dict, max_refl: float = RGB_MAX_REFLECTANCE) -> np.ndarray:
    """Собрать RGB-изображение (uint8, H×W×3) из каналов B04/B03/B02."""
    rgb = np.stack([bands["B04"], bands["B03"], bands["B02"]], axis=-1)
    rgb = np.nan_to_num(rgb, nan=0.0)
    return (np.clip(rgb / max_refl, 0, 1) * 255).astype(np.uint8)


def iter_chips(height: int, width: int, size: int):
    """Координаты непересекающихся фрагментов ``size×size`` (неполные края пропускаем)."""
    for r in range(height // size):
        for c in range(width // size):
            yield r, c, slice(r * size, (r + 1) * size), slice(c * size, (c + 1) * size)


@dataclass
class LandCoverClassifier:
    """Обёртка над моделью EuroSAT из Hugging Face."""

    device: str = field(default_factory=pick_device)
    batch_size: int = 32

    def __post_init__(self):
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            # В конфиге этой модели не задан crop_pct, а новые версии transformers
            # без него падают при ресайзе. 0.875 (224/256) — стандарт для ConvNeXt.
            processor = AutoImageProcessor.from_pretrained(MODEL_ID, crop_pct=0.875)
            model = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(self.device).eval()
            self._model = (processor, model)
        return self._model

    @property
    def labels(self) -> dict[int, str]:
        return self._load()[1].config.id2label

    def predict(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        """Классифицировать список изображений. Возвращает (класс, вероятность)."""
        import torch

        processor, model = self._load()
        out: list[tuple[str, float]] = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i : i + self.batch_size]
            inputs = processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = model(**inputs).logits.cpu().numpy()
            probs = softmax(logits)
            for p in probs:
                k = int(np.argmax(p))
                out.append((model.config.id2label[k], float(p[k])))
        return out
