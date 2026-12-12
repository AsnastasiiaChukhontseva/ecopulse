"""Термоаномалии и пожары из NASA FIRMS (спутники Suomi NPP / VIIRS).

Два режима:

* без ключа — публичный CSV за последние 7 дней по региону «Russia & Asia»;
* с ключом ``FIRMS_MAP_KEY`` (бесплатно: https://firms.modaps.eosdis.nasa.gov/api/map_key/)
  — запрос по прямоугольнику территории за выбранное число дней.
"""

from __future__ import annotations

import io

import pandas as pd

from ..geo import Territory
from . import http_get

API_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_NRT/{bbox}/{days}"


def parse_firms_csv(text: str) -> pd.DataFrame:
    """Разобрать CSV FIRMS в таблицу ``fires`` (без колонки ``in_zone``).

    Время съёмки в FIRMS хранится как дата + ``acq_time`` в формате HHMM (UTC).
    """
    raw = pd.read_csv(io.StringIO(text))
    if raw.empty:
        return pd.DataFrame(columns=["acq_ts", "lat", "lon", "frp", "confidence", "satellite"])
    hhmm = raw["acq_time"].astype(int).astype(str).str.zfill(4)
    acq_ts = pd.to_datetime(raw["acq_date"] + " " + hhmm.str[:2] + ":" + hhmm.str[2:])
    return pd.DataFrame(
        {
            "acq_ts": acq_ts,
            "lat": raw["latitude"].astype(float),
            "lon": raw["longitude"].astype(float),
            "frp": pd.to_numeric(raw.get("frp"), errors="coerce"),
            "confidence": raw.get("confidence", pd.Series(["n"] * len(raw))).astype(str),
            "satellite": raw.get("satellite", pd.Series(["VIIRS"] * len(raw))).astype(str),
        }
    )


def mark_zone(df: pd.DataFrame, territory: Territory, buffer_km: float) -> pd.DataFrame:
    """Добавить флаг ``in_zone``: точка внутри территории или в буфере вокруг неё."""
    df = df.copy()
    df["in_zone"] = [
        territory.within_buffer(la, lo, buffer_km) for la, lo in zip(df.lat, df.lon, strict=True)
    ]
    return df


def fetch_fires(
    territory: Territory,
    buffer_km: float,
    public_csv_url: str,
    map_key: str | None = None,
    days: int = 10,
) -> pd.DataFrame:
    """Загрузить термоточки и оставить только те, что рядом с территорией.

    Чтобы карта показывала обстановку вокруг, сохраняем точки в прямоугольнике
    территории, расширенном на ~1 градус, а флаг ``in_zone`` отмечает угрозы.
    """
    lon_min, lat_min, lon_max, lat_max = territory.bbox
    if map_key:
        bbox = f"{lon_min - 1},{lat_min - 1},{lon_max + 1},{lat_max + 1}"
        text = http_get(API_URL.format(key=map_key, bbox=bbox, days=min(days, 10))).text
    else:
        text = http_get(public_csv_url).text
    df = parse_firms_csv(text)
    near = df[df.lat.between(lat_min - 1, lat_max + 1) & df.lon.between(lon_min - 1, lon_max + 1)]
    return mark_zone(near, territory, buffer_km).reset_index(drop=True)
