"""Спектральные индексы и поиск зон изменений между двумя снимками.

* NDVI = (NIR − Red) / (NIR + Red) — «зелёность» растительности.
  Резкое падение NDVI — признак вырубки, гари, ветровала, подтопления.
* NBR = (NIR − SWIR2) / (NIR + SWIR2) — индекс гарей.
  dNBR = NBR_до − NBR_после > 0.27 по шкале USGS — гарь средней и высокой
  тяжести (Key & Benson, 2006).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PIXEL_AREA_HA = 0.01  # пиксель 10×10 м = 100 м² = 0.01 га
DNBR_BURN = 0.27


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a − b) / (a + b) с защитой от деления на ноль (результат NaN)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        nd = (a - b) / (a + b)
    nd[~np.isfinite(nd)] = np.nan
    return nd


def ndvi(bands: dict) -> np.ndarray:
    return normalized_difference(bands["B08"], bands["B04"])


def nbr(bands: dict) -> np.ndarray:
    return normalized_difference(bands["B08"], bands["B12"])


def pixel_to_lonlat(transform: tuple, crs: str, rows: np.ndarray, cols: np.ndarray):
    """Центры пикселей (строка, столбец) → долгота/широта WGS84."""
    from rasterio.transform import Affine, xy
    from rasterio.warp import transform as warp

    aff = Affine(*transform[:6])
    xs, ys = xy(aff, rows, cols, offset="center")
    lons, lats = warp(crs, "EPSG:4326", np.atleast_1d(xs), np.atleast_1d(ys))
    return np.asarray(lons), np.asarray(lats)


def change_zones(
    before: dict,
    after: dict,
    ndvi_drop: float = 0.2,
    min_area_ha: float = 1.0,
) -> pd.DataFrame:
    """Найти связные участки, где NDVI упал больше чем на ``ndvi_drop``.

    Пиксели, закрытые облаками хотя бы на одном снимке (NaN), не участвуют.
    Соседние пиксели объединяются в зоны (связность по 8 соседям), мелкие
    зоны меньше ``min_area_ha`` отбрасываются как шум.

    Returns:
        DataFrame: ``zone_id, area_ha, ndvi_drop, dnbr, kind, lat, lon``.
        ``kind`` = ``burn``, если средний dNBR зоны выше порога гари,
        иначе ``vegetation_loss``.
    """
    from scipy import ndimage

    d_ndvi = ndvi(before) - ndvi(after)
    d_nbr = nbr(before) - nbr(after)
    mask = np.nan_to_num(d_ndvi, nan=0.0) > ndvi_drop
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    rows = []
    for zone in range(1, n + 1):
        idx = labels == zone
        area = idx.sum() * PIXEL_AREA_HA
        if area < min_area_ha:
            continue
        r, c = np.nonzero(idx)
        lon, lat = pixel_to_lonlat(
            after["transform"], after["crs"], np.array([r.mean()]), np.array([c.mean()])
        )
        mean_dnbr = float(np.nanmean(d_nbr[idx]))
        rows.append(
            {
                "zone_id": zone,
                "area_ha": round(float(area), 2),
                "ndvi_drop": round(float(np.nanmean(d_ndvi[idx])), 3),
                "dnbr": round(mean_dnbr, 3),
                "kind": "burn" if mean_dnbr > DNBR_BURN else "vegetation_loss",
                "lat": float(lat[0]),
                "lon": float(lon[0]),
            }
        )
    cols = ["zone_id", "area_ha", "ndvi_drop", "dnbr", "kind", "lat", "lon"]
    return pd.DataFrame(rows, columns=cols).sort_values(
        "area_ha", ascending=False, ignore_index=True
    )
