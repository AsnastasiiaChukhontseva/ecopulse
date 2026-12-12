"""Снимки Sentinel-2 L2A из открытого архива AWS (Registry of Open Data).

Сцены лежат в бакете ``sentinel-cogs`` в формате Cloud-Optimized GeoTIFF:
можно читать только нужное окно, не скачивая сцену целиком (~1 ГБ).
Ключи и регистрация не нужны.

Путь к сцене: ``sentinel-s2-l2a-cogs/<зона>/<полоса>/<квадрат>/<год>/<месяц>/<сцена>/``,
например ``.../52/T/FN/2024/5/S2A_52TFN_20240503_0_L2A/B04.tif``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from . import http_get

BUCKET_URL = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
PREFIX = "sentinel-s2-l2a-cogs"

# Каналы, которые нужны для индексов и RGB:
# B02/B03/B04 — синий/зелёный/красный, B08 — ближний ИК (NDVI), B12 — SWIR (NBR, гари).
BANDS = ("B02", "B03", "B04", "B08", "B12")

# Классы карты SCL (Scene Classification), которые маскируем:
# 0 — нет данных, 1 — дефект, 3 — тень облака, 7 — не классифицировано (часто дымка),
# 8/9 — облака средней/высокой вероятности, 10 — перистые, 11 — снег.
SCL_MASKED = (0, 1, 3, 7, 8, 9, 10, 11)
# Края облаков SCL часто пропускает, а они дают ложные «изменения».
# Поэтому расширяем маску на столько пикселей 10 м (200 м).
CLOUD_BUFFER_PX = 20

SCENE_RE = re.compile(r"(S2[ABC])_(\w{5})_(\d{8})_(\d+)_L2A")


@dataclass
class Scene:
    """Найденная сцена Sentinel-2."""

    scene_id: str
    date: date
    cloud_pct: float
    url: str  # папка сцены в бакете, без завершающего «/»
    # Смещение отражательной способности. В исходном формате ESA с версии
    # обработки 04.00 к DN добавлено +1000, но в COG этого бакета значения уже
    # без сдвига: проверено на лесе, где синий канал иначе уходит в минус.
    offset: float = 0.0


def split_mgrs(tile: str) -> tuple[str, str, str]:
    """``52TFN`` → (``52``, ``T``, ``FN``): так устроены папки в бакете."""
    m = re.fullmatch(r"(\d{1,2})([A-Z])([A-Z]{2})", tile.upper())
    if not m:
        raise ValueError(f"Некорректный тайл MGRS: {tile}")
    return m.group(1), m.group(2), m.group(3)


def list_scene_ids(tile: str, year: int, month: int) -> list[str]:
    """Список сцен тайла за месяц (листинг бакета S3 через HTTP)."""
    zone, band, square = split_mgrs(tile)
    prefix = f"{PREFIX}/{zone}/{band}/{square}/{year}/{month}/"
    xml = http_get(BUCKET_URL, params={"list-type": "2", "prefix": prefix, "delimiter": "/"}).text
    return sorted({m.group(0) for m in SCENE_RE.finditer(xml)})


def scene_folder(scene_id: str) -> str:
    """URL папки сцены по её идентификатору."""
    sat, tile, ymd, _seq = SCENE_RE.fullmatch(scene_id).groups()
    zone, band, square = split_mgrs(tile)
    return f"{BUCKET_URL}/{PREFIX}/{zone}/{band}/{square}/{int(ymd[:4])}/{int(ymd[4:6])}/{scene_id}"


def scene_date(scene_id: str) -> date:
    ymd = SCENE_RE.fullmatch(scene_id).group(3)
    return date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:]))


def cloud_mask(scl: np.ndarray) -> np.ndarray:
    """Маска облаков, теней и пропусков по карте SCL с буфером по краям."""
    from scipy import ndimage

    mask = np.isin(scl, SCL_MASKED)
    if CLOUD_BUFFER_PX and mask.any():
        mask = ndimage.binary_dilation(mask, iterations=CLOUD_BUFFER_PX)
    return mask


def clear_fraction(folder: str, bbox: tuple[float, float, float, float]) -> float:
    """Доля ясных пикселей окна: с данными и без облаков (по SCL, разрешение 20 м)."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    with rasterio.open(f"{folder}/SCL.tif") as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        scl = src.read(1, window=from_bounds(*bounds, transform=src.transform), boundless=True)
    if not scl.size:
        return 0.0
    # Буфер на сетке 20 м вдвое меньше в пикселях.
    from scipy import ndimage

    mask = np.isin(scl, SCL_MASKED)
    if mask.any():
        mask = ndimage.binary_dilation(mask, iterations=CLOUD_BUFFER_PX // 2)
    return float(1 - mask.mean())


def find_scene(
    tile: str,
    target: date,
    max_cloud: float,
    bbox: tuple[float, float, float, float] | None = None,
    max_days: int = 30,
    max_checks: int = 8,
) -> Scene:
    """Выбрать сцену около целевой даты с наибольшей долей ясного неба в окне.

    Просматриваем сцены не дальше ``max_days`` дней от цели: сравнивать
    снимки разных сезонов нельзя, весной лес без листвы и NDVI ниже.
    Сначала отсекаем сцены по общей облачности (поле ``eo:cloud_cover``
    в описании сцены 110×110 км), затем для ``max_checks`` ближайших по дате
    считаем ясную долю именно окна ``bbox`` по карте SCL и берём лучшую.
    """
    candidates: list[str] = []
    for shift in (-1, 0, 1):
        m0 = target.month - 1 + shift
        year, month = target.year + m0 // 12, m0 % 12 + 1
        candidates += list_scene_ids(tile, year, month)
    candidates = [c for c in candidates if abs((scene_date(c) - target).days) <= max_days]
    candidates.sort(key=lambda s: abs((scene_date(s) - target).days))

    best: tuple[float, Scene] | None = None
    checked = 0
    for sid in candidates:
        if checked >= max_checks:
            break
        folder = scene_folder(sid)
        item = http_get(f"{folder}/{sid}.json").json()
        cloud = float(item["properties"].get("eo:cloud_cover", 100))
        if cloud > max_cloud:
            continue
        checked += 1
        scene = Scene(sid, scene_date(sid), cloud, folder)
        if bbox is None:
            return scene
        clear = clear_fraction(folder, bbox)
        if best is None or clear > best[0]:
            best = (clear, scene)
        if clear > 0.98:  # окно почти полностью ясное — дальше искать незачем
            break
    if best is None:
        raise RuntimeError(f"Нет сцен {tile} с облачностью ≤{max_cloud}% около {target}")
    return best[1]


def read_window(scene: Scene, bbox: tuple[float, float, float, float]) -> dict:
    """Прочитать каналы ``BANDS`` в окне ``bbox`` (градусы WGS84).

    Все каналы приводятся к сетке 10 м канала B04 (B12 имеет разрешение 20 м
    и пересэмплируется билинейно). Значения переводятся в отражательную
    способность (DN * 0.0001 + смещение), пиксели без данных становятся NaN.

    Returns:
        словарь ``{"B02": array, …, "transform": Affine, "crs": str}``.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    out: dict = {}
    with rasterio.open(f"{scene.url}/B04.tif") as ref:
        bounds = transform_bounds("EPSG:4326", ref.crs, *bbox)
        win = from_bounds(*bounds, transform=ref.transform).round_offsets().round_lengths()
        shape = (int(win.height), int(win.width))
        out["transform"] = ref.window_transform(win)
        out["crs"] = str(ref.crs)
    for band in BANDS:
        with rasterio.open(f"{scene.url}/{band}.tif") as src:
            w = from_bounds(*bounds, transform=src.transform)
            arr = src.read(1, window=w, out_shape=shape, resampling=Resampling.bilinear)
            refl = arr.astype("float32") * 0.0001 + scene.offset
            refl[arr == 0] = np.nan  # 0 — признак отсутствия данных
            out[band] = refl
    # Маска облаков по карте классификации сцены (20 м, без интерполяции).
    with rasterio.open(f"{scene.url}/SCL.tif") as src:
        w = from_bounds(*bounds, transform=src.transform)
        scl = src.read(1, window=w, out_shape=shape, resampling=Resampling.nearest)
    cloudy = cloud_mask(scl)
    for band in BANDS:
        out[band][cloudy] = np.nan
    out["clear_fraction"] = float(1 - cloudy.mean())
    return out


def save_window(data: dict, scene: Scene, path: Path) -> None:
    """Сохранить окно в .npz вместе с метаданными сцены."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **{b: data[b] for b in BANDS},
        transform=np.array(data["transform"])[:6],
        crs=data["crs"],
        scene_id=scene.scene_id,
        date=scene.date.isoformat(),
        cloud_pct=scene.cloud_pct,
        clear_fraction=data.get("clear_fraction", 1.0),
    )


def load_window(path: Path) -> dict:
    """Прочитать окно, сохранённое ``save_window``."""
    z = np.load(path, allow_pickle=False)
    data = {b: z[b] for b in BANDS}
    data.update(
        transform=tuple(z["transform"].tolist()),
        crs=str(z["crs"]),
        scene_id=str(z["scene_id"]),
        date=str(z["date"]),
        cloud_pct=float(z["cloud_pct"]),
        clear_fraction=float(z["clear_fraction"]) if "clear_fraction" in z else 1.0,
    )
    return data
