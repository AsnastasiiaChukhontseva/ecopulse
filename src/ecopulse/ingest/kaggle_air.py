"""Исторический набор качества воздуха с Kaggle.

«Air Quality Data in India (2015–2020)», автор Vopani:
https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

Набор нужен, чтобы показать детектор аномалий на длинном ряду (5 лет суточных
замеров). Скачивание идёт через ``kagglehub``; для него нужен бесплатный
аккаунт Kaggle и токен (``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` в ``.env``
или файл ``~/.kaggle/kaggle.json``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Колонки исходного CSV → колонки таблицы air_daily_kaggle.
COLUMNS = {
    "Date": "date",
    "City": "city",
    "PM2.5": "pm2_5",
    "PM10": "pm10",
    "NO2": "no2",
    "CO": "co",
    "SO2": "so2",
    "O3": "o3",
}


def parse_city_day(path: str | Path, city: str | None = None) -> pd.DataFrame:
    """Прочитать ``city_day.csv`` и привести к схеме базы.

    Args:
        city: если задан, оставить только этот город.
    """
    raw = pd.read_csv(path)
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    if city:
        df = df[df["city"] == city]
    return df.reset_index(drop=True)


def fetch_kaggle_air(dataset: str, file: str, city: str | None) -> pd.DataFrame:
    """Скачать набор с Kaggle (кэшируется kagglehub) и разобрать нужный файл."""
    import kagglehub  # импорт здесь: пакет нужен только для этого шага

    folder = Path(kagglehub.dataset_download(dataset))
    return parse_city_day(folder / file, city)
