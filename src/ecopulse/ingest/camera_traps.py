"""Фотоловушки: демо-набор Caltech Camera Traps из каталога LILA BC.

LILA BC (https://lila.science) публикует размеченные наборы фотоловушек;
метаданные в формате COCO Camera Traps и сами кадры лежат в открытом бакете
Google Cloud Storage, поэтому ключи не нужны.

Из набора получаем две вещи:

1. ``species_observations`` — историю встреч видов по дням и камерам из разметки
   всего набора (около 240 тыс. кадров). На ней работает правило
   «исчезновение вида».
2. Небольшую выборку кадров, которую прогоняем через MegaDetector и BioCLIP,
   чтобы показать работу моделей на реальных снимках.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

from . import download_file, http_get

SOURCE = "caltech_camera_traps"


def load_metadata(url: str, cache_dir: Path) -> dict:
    """Скачать (один раз) и прочитать COCO-метаданные набора."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    zpath = cache_dir / "caltech_camera_traps.json.zip"
    if not zpath.exists():
        download_file(url, zpath)
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        return json.load(io.TextIOWrapper(z.open(name), encoding="utf-8"))


def annotations_frame(meta: dict) -> pd.DataFrame:
    """Свести изображения, аннотации и категории в одну таблицу.

    Returns:
        DataFrame: ``image_id, file_name, location, ts, label``.
    """
    images = pd.DataFrame(meta["images"])[["id", "file_name", "location", "date_captured"]]
    anns = pd.DataFrame(meta["annotations"])[["image_id", "category_id"]]
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    anns["label"] = anns["category_id"].map(cats)
    df = anns.merge(images, left_on="image_id", right_on="id", how="inner")
    # В наборе есть кадры с некорректной датой — такие отбрасываем.
    df["ts"] = pd.to_datetime(df["date_captured"], errors="coerce")
    df = df.dropna(subset=["ts"])
    df["location"] = df["location"].astype(str)
    return df[["image_id", "file_name", "location", "ts", "label"]].reset_index(drop=True)


def daily_observations(ann: pd.DataFrame) -> pd.DataFrame:
    """Число кадров с видом по дням и камерам (без пустых кадров и машин)."""
    animals = ann[~ann["label"].isin(["empty", "car"])]
    out = (
        animals.assign(date=animals["ts"].dt.date)
        .groupby(["date", "location", "label"], as_index=False)
        .size()
        .rename(columns={"label": "species", "size": "n"})
    )
    out["source"] = SOURCE
    return out


def camera_effort(ann: pd.DataFrame) -> pd.DataFrame:
    """Сколько кадров сделала каждая камера за сутки (включая пустые).

    Это «усилие наблюдения»: без него нельзя отличить исчезновение вида
    от того, что камера просто не работала.
    """
    per_image = ann.drop_duplicates("image_id")
    return (
        per_image.assign(date=per_image["ts"].dt.date)
        .groupby(["date", "location"], as_index=False)
        .size()
        .rename(columns={"size": "n_images"})
    )


def demo_position(location: str, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """Условные координаты камеры внутри территории для демонстрации на карте.

    Камеры Caltech стоят в Калифорнии, их реальные координаты не публикуются.
    Чтобы показать набор на карте парка, детерминированно (по хешу номера
    локации) выбираем точку внутри прямоугольника территории.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    h = hashlib.sha256(location.encode()).digest()
    fx, fy = h[0] / 255, h[1] / 255
    # Отступ 10% от краёв, чтобы точки не падали на границу.
    lon = lon_min + (0.1 + 0.8 * fx) * (lon_max - lon_min)
    lat = lat_min + (0.1 + 0.8 * fy) * (lat_max - lat_min)
    return round(lat, 5), round(lon, 5)


def pick_sample(ann: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Выбрать сбалансированную выборку кадров: по несколько на каждую метку.

    Так в демо попадают и пустые кадры (их детектор должен отсеять),
    и люди/машины (повод для оповещения), и разные животные.
    """
    one_per_image = ann.drop_duplicates("image_id")
    labels = one_per_image["label"].unique()
    per_label = max(1, n // max(1, len(labels)))
    parts = [
        g.sample(min(len(g), per_label), random_state=seed)
        for _, g in one_per_image.groupby("label")
    ]
    sample = pd.concat(parts)
    # Добираем до n случайными кадрами, если меток мало.
    if len(sample) < n:
        rest = one_per_image.drop(sample.index)
        sample = pd.concat(
            [sample, rest.sample(min(len(rest), n - len(sample)), random_state=seed)]
        )
    return sample.head(n).reset_index(drop=True)


def download_images(sample: pd.DataFrame, base_url: str, out_dir: Path) -> pd.DataFrame:
    """Скачать кадры выборки. Уже скачанные файлы не перекачиваются.

    Returns:
        выборка с колонкой ``file_path``; кадры, которые не скачались, отброшены.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fname in sample["file_name"]:
        dst = out_dir / Path(fname).name
        if not dst.exists():
            try:
                dst.write_bytes(http_get(base_url + fname).content)
            except Exception as exc:  # сеть может оборваться на одном кадре — не роняем всё
                print(f"  пропущен кадр {fname}: {exc}")
                paths.append(None)
                continue
        paths.append(str(dst))
    return sample.assign(file_path=paths).dropna(subset=["file_path"]).reset_index(drop=True)


def to_camera_images(sample: pd.DataFrame, bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    """Привести выборку к схеме таблицы ``camera_images``."""
    pos = sample["location"].map(lambda loc: demo_position(loc, bbox))
    return pd.DataFrame(
        {
            "image_id": sample["image_id"],
            "file_path": sample["file_path"],
            "location": sample["location"],
            "ts": sample["ts"],
            "true_label": sample["label"],
            "lat": [p[0] for p in pos],
            "lon": [p[1] for p in pos],
        }
    )
