"""Обёртки над предобученными моделями.

Все модели используются «как есть», без дообучения:

| Задача                        | Модель                                   | Источник            |
|-------------------------------|------------------------------------------|---------------------|
| Животное / человек / машина   | MegaDetector v6                          | Pytorch-Wildlife    |
| Вид животного                 | BioCLIP (zero-shot)                      | Hugging Face        |
| Голоса птиц                   | BirdNET v2.4 (ONNX)                      | Hugging Face        |
| Звуки угроз                   | Audio Spectrogram Transformer (AudioSet) | Hugging Face        |
| Земной покров                 | ConvNeXt-tiny, дообученный на EuroSAT     | Hugging Face        |

Тяжёлые библиотеки (torch, transformers и т. д.) импортируются внутри
функций, чтобы остальная система работала и без них.
"""

from __future__ import annotations

import numpy as np


def pick_device() -> str:
    """``cuda``, если есть видеокарта, иначе ``cpu``."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Логиты → вероятности для многометочных моделей (BirdNET, AST)."""
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Логиты → вероятности для взаимоисключающих классов (EuroSAT, BioCLIP)."""
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
