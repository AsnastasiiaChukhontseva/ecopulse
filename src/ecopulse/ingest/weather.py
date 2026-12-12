"""Погода и качество воздуха над территорией из Open-Meteo (бесплатно, без ключа).

* Погода: архив ERA5 — https://open-meteo.com/en/docs/historical-weather-api
* Воздух: модель CAMS — https://open-meteo.com/en/docs/air-quality-api
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from . import http_get

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Соответствие «переменная Open-Meteo → колонка в нашей базе».
WEATHER_VARS = {
    "temperature_2m": "temperature_c",
    "precipitation": "precipitation_mm",
    "wind_speed_10m": "wind_speed_kmh",
    "relative_humidity_2m": "humidity_pct",
}
AIR_VARS = {
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "carbon_monoxide": "co",
}


def parse_hourly(payload: dict, mapping: dict[str, str]) -> pd.DataFrame:
    """Превратить блок ``hourly`` ответа Open-Meteo в DataFrame.

    Args:
        payload: JSON-ответ API.
        mapping: какие переменные брать и как переименовать.

    Returns:
        DataFrame с колонкой ``ts`` и колонками из ``mapping.values()``.
    """
    hourly = payload.get("hourly") or {}
    if "time" not in hourly:
        return pd.DataFrame(columns=["ts", *mapping.values()])
    df = pd.DataFrame({"ts": pd.to_datetime(hourly["time"])})
    for src, dst in mapping.items():
        df[dst] = pd.to_numeric(pd.Series(hourly.get(src, [None] * len(df))), errors="coerce")
    # Последние часы архива бывают пустыми: убираем строки, где нет ни одного значения.
    return df.dropna(subset=list(mapping.values()), how="all").reset_index(drop=True)


def fetch_weather(lat: float, lon: float, days: int = 365) -> pd.DataFrame:
    """Почасовая погода за последние ``days`` дней.

    Архив ERA5 отстаёт от текущей даты примерно на 5 дней, поэтому конец периода
    сдвинут на неделю назад.
    """
    end = date.today() - timedelta(days=7)
    start = end - timedelta(days=days)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "Asia/Vladivostok",
    }
    return parse_hourly(http_get(ARCHIVE_URL, params=params).json(), WEATHER_VARS)


def fetch_air(lat: float, lon: float, past_days: int = 92) -> pd.DataFrame:
    """Почасовое качество воздуха (PM2.5, PM10, NO2, CO) за последние дни.

    API отдаёт не больше 92 прошедших дней в одном запросе.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(AIR_VARS),
        "past_days": min(past_days, 92),
        "forecast_days": 1,
        "timezone": "Asia/Vladivostok",
    }
    return parse_hourly(http_get(AIR_URL, params=params).json(), AIR_VARS)
