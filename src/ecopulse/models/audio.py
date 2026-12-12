"""Анализ звука: BirdNET (виды птиц) и Audio Spectrogram Transformer (угрозы).

* BirdNET v2.4, ONNX-версия: https://huggingface.co/tphakala/BirdNET-v2.4
  Вход — 3 секунды моно-звука 48 кГц (144 000 отсчётов), выход — 6522 логита;
  сигмоида даёт уверенность для каждого вида из ``labels.txt``.
* AST, дообученный на AudioSet: https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
  527 классов звуков, среди них Chainsaw, Gunshot, Engine. Классы не
  взаимоисключающие, поэтому тоже применяем сигмоиду, а не softmax.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np

from . import pick_device, sigmoid

BIRDNET_REPO = "tphakala/BirdNET-v2.4"
BIRDNET_FILE = "BirdNET_v2.4_fp32.onnx"
BIRDNET_SR = 48_000
BIRDNET_WINDOW_S = 3.0

AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_SR = 16_000


def load_audio(path: str, target_sr: int) -> np.ndarray:
    """Прочитать файл, свести в моно и пересэмплировать к ``target_sr``."""
    import soundfile as sf
    from scipy.signal import resample_poly

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        mono = resample_poly(mono, target_sr // g, sr // g).astype("float32")
    return mono


def frame_chunks(signal: np.ndarray, sr: int, seconds: float) -> list[tuple[float, np.ndarray]]:
    """Нарезать сигнал на окна по ``seconds`` секунд без перекрытия.

    Последнее неполное окно дополняется тишиной, если в нём больше половины
    звука; иначе отбрасывается (короткий хвост даёт ненадёжный прогноз).

    Returns:
        список ``(время начала, окно)``.
    """
    n = int(sr * seconds)
    chunks = []
    for start in range(0, len(signal), n):
        piece = signal[start : start + n]
        if len(piece) < n:
            if len(piece) < n // 2 and chunks:
                break
            piece = np.pad(piece, (0, n - len(piece)))
        chunks.append((start / sr, piece.astype("float32")))
    return chunks


def common_name(label: str) -> str:
    """``Parus major_Great Tit`` → ``Great Tit (Parus major)``."""
    sci, _, common = label.partition("_")
    return f"{common} ({sci})" if common else sci


@dataclass
class BirdNet:
    """BirdNET через onnxruntime: работает на CPU, без TensorFlow."""

    threshold: float = 0.5
    top_k: int = 3

    def __post_init__(self):
        self._session = None
        self._labels: list[str] = []

    def _load(self):
        if self._session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(BIRDNET_REPO, BIRDNET_FILE)
            labels_path = hf_hub_download(BIRDNET_REPO, "labels.txt")
            self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            with open(labels_path, encoding="utf-8") as f:
                self._labels = [line.strip() for line in f if line.strip()]
        return self._session

    def predict(self, path: str) -> list[dict]:
        """Найти виды птиц в записи. Возвращает строки для ``audio_detections``."""
        session = self._load()
        signal = load_audio(path, BIRDNET_SR)
        rows = []
        for start_s, chunk in frame_chunks(signal, BIRDNET_SR, BIRDNET_WINDOW_S):
            logits = session.run(["output"], {"input": chunk[None, :]})[0][0]
            probs = sigmoid(logits)
            for idx in np.argsort(probs)[::-1][: self.top_k]:
                if probs[idx] >= self.threshold:
                    rows.append(
                        {
                            "start_s": start_s,
                            "model": "BirdNET-v2.4",
                            "label": common_name(self._labels[idx]),
                            "score": float(probs[idx]),
                        }
                    )
        return rows


@dataclass
class ThreatSoundClassifier:
    """AST (AudioSet) для звуков, указывающих на браконьерство и рубку."""

    threat_labels: list[str]
    threshold: float = 0.3
    device: str = field(default_factory=pick_device)

    def __post_init__(self):
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import ASTForAudioClassification, AutoFeatureExtractor

            extractor = AutoFeatureExtractor.from_pretrained(AST_ID)
            model = ASTForAudioClassification.from_pretrained(AST_ID).to(self.device).eval()
            self._model = (extractor, model)
        return self._model

    def predict(self, path: str) -> list[dict]:
        """Оценить вероятность каждого класса угроз во всей записи."""
        import torch

        extractor, model = self._load()
        signal = load_audio(path, AST_SR)
        inputs = extractor(signal, sampling_rate=AST_SR, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0].cpu().numpy()
        probs = sigmoid(logits)
        id2label = model.config.id2label
        rows = []
        for idx, label in id2label.items():
            if label in self.threat_labels and probs[int(idx)] >= self.threshold:
                rows.append(
                    {
                        "start_s": 0.0,
                        "model": "AST-AudioSet",
                        "label": label,
                        "score": float(probs[int(idx)]),
                    }
                )
        return rows
