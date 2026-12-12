"""Анализ кадров фотоловушек: MegaDetector v6 + BioCLIP.

Двухступенчатая схема, стандартная для фотоловушек:

1. MegaDetector находит на кадре объекты трёх классов: животное, человек,
   транспорт. Кадры без объектов (обычно их большинство) сразу отсеиваются.
2. Каждое найденное животное вырезается и классифицируется BioCLIP
   в режиме zero-shot: модель сравнивает изображение с текстовыми
   названиями видов из конфига, поэтому дообучать её под фауну парка не нужно.

Ссылки:
* MegaDetector / Pytorch-Wildlife — https://github.com/microsoft/CameraTraps
* BioCLIP — https://huggingface.co/imageomics/bioclip
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import pick_device, softmax

BIOCLIP_ID = "hf-hub:imageomics/bioclip"


def crop_box(
    img: Image.Image, box: tuple[float, float, float, float], pad: float = 0.1
) -> Image.Image:
    """Вырезать область детекции с небольшим запасом по краям.

    Args:
        box: ``(x1, y1, x2, y2)`` в пикселях.
        pad: доля размера рамки, добавляемая с каждой стороны (контекст помогает классификатору).
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 = max(0, x1 - pad * w)
    y1 = max(0, y1 - pad * h)
    x2 = min(img.width, x2 + pad * w)
    y2 = min(img.height, y2 + pad * h)
    return img.crop((int(x1), int(y1), int(x2), int(y2)))


@dataclass
class CameraTrapAnalyzer:
    """Детектор + классификатор видов. Модели загружаются при первом вызове."""

    species: list[str]
    detector_version: str = "MDV6-yolov9-c"
    threshold: float = 0.2
    device: str = field(default_factory=pick_device)

    def __post_init__(self):
        self._detector = None
        self._clip = None

    # --- загрузка моделей ---------------------------------------------------

    def _load_detector(self):
        if self._detector is None:
            # Отключаем построчный лог ultralytics («0: 1280x1280 1 animal…») для каждого кадра.
            os.environ.setdefault("YOLO_VERBOSE", "False")
            from PytorchWildlife.models import detection as pw_detection

            # Веса (~100 МБ) скачиваются автоматически с Zenodo при первом запуске.
            self._detector = pw_detection.MegaDetectorV6(
                device=self.device, pretrained=True, version=self.detector_version
            )
        return self._detector

    def _load_bioclip(self):
        if self._clip is None:
            import open_clip
            import torch

            model, _, preprocess = open_clip.create_model_and_transforms(BIOCLIP_ID)
            tokenizer = open_clip.get_tokenizer(BIOCLIP_ID)
            model = model.to(self.device).eval()
            # Текстовые эмбеддинги видов считаем один раз и переиспользуем.
            prompts = [f"a photo of {name}." for name in self.species]
            with torch.no_grad():
                text = model.encode_text(tokenizer(prompts).to(self.device))
                text = text / text.norm(dim=-1, keepdim=True)
            self._clip = (model, preprocess, text)
        return self._clip

    # --- инференс -----------------------------------------------------------

    def classify_species(self, crop: Image.Image) -> tuple[str, float]:
        """Zero-shot классификация вырезанного животного. Возвращает (вид, вероятность)."""
        import torch

        model, preprocess, text = self._load_bioclip()
        with torch.no_grad():
            img = model.encode_image(preprocess(crop).unsqueeze(0).to(self.device))
            img = img / img.norm(dim=-1, keepdim=True)
            # Масштаб 100 — стандартная «температура» CLIP-моделей.
            logits = (100.0 * img @ text.T).cpu().numpy()[0]
        probs = softmax(logits)
        best = int(np.argmax(probs))
        return self.species[best], float(probs[best])

    def analyze(self, image_id: str, path: str) -> list[dict]:
        """Обработать один кадр.

        Returns:
            строки для таблицы ``camera_detections``. Пустой кадр даёт одну
            строку с ``det_class = "empty"``.
        """
        detector = self._load_detector()
        img = Image.open(path).convert("RGB")
        res = detector.single_image_detection(
            np.array(img), img_path=path, det_conf_thres=self.threshold
        )
        det = res["detections"]  # объект supervision.Detections
        rows: list[dict] = []
        for i, (box, conf, cls) in enumerate(
            zip(det.xyxy, det.confidence, det.class_id, strict=True)
        ):
            det_class = detector.CLASS_NAMES[int(cls)]
            species, sp_conf = (None, None)
            if det_class == "animal":
                species, sp_conf = self.classify_species(crop_box(img, tuple(box)))
            x1, y1, x2, y2 = (float(v) for v in box)
            rows.append(
                {
                    "image_id": image_id,
                    "det_idx": i,
                    "det_class": det_class,
                    "det_conf": float(conf),
                    "species": species,
                    "species_conf": sp_conf,
                    # Координаты рамки нормируем на размер кадра (0..1).
                    "x1": x1 / img.width,
                    "y1": y1 / img.height,
                    "x2": x2 / img.width,
                    "y2": y2 / img.height,
                }
            )
        if not rows:
            rows.append(
                {"image_id": image_id, "det_idx": -1, "det_class": "empty", "det_conf": None}
            )
        return rows
