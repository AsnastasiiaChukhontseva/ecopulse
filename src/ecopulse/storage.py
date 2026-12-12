"""Единое хранилище на DuckDB.

DuckDB выбран потому, что это один файл без сервера, он быстро считает
агрегаты по временным рядам и читает pandas DataFrame напрямую.
Для промышленной версии тот же SQL переносится на PostgreSQL + PostGIS.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import duckdb
import pandas as pd

# Схема всех таблиц. Каждая таблица соответствует одному блоку архитектуры.
SCHEMA = """
-- Погода и качество воздуха над центром территории (Open-Meteo), почасово.
CREATE TABLE IF NOT EXISTS weather_hourly (
    ts TIMESTAMP PRIMARY KEY,
    temperature_c DOUBLE, precipitation_mm DOUBLE,
    wind_speed_kmh DOUBLE, humidity_pct DOUBLE
);
CREATE TABLE IF NOT EXISTS air_hourly (
    ts TIMESTAMP PRIMARY KEY,
    pm2_5 DOUBLE, pm10 DOUBLE, no2 DOUBLE, co DOUBLE
);
-- Исторический набор Kaggle по качеству воздуха (суточные значения).
CREATE TABLE IF NOT EXISTS air_daily_kaggle (
    date DATE, city VARCHAR, pm2_5 DOUBLE, pm10 DOUBLE, no2 DOUBLE, co DOUBLE, so2 DOUBLE, o3 DOUBLE
);
-- Термоточки NASA FIRMS.
CREATE TABLE IF NOT EXISTS fires (
    acq_ts TIMESTAMP, lat DOUBLE, lon DOUBLE, frp DOUBLE,
    confidence VARCHAR, satellite VARCHAR, in_zone BOOLEAN,
    PRIMARY KEY (acq_ts, lat, lon)
);
-- Фотоловушки: кадры, результаты детектора и классификатора видов.
CREATE TABLE IF NOT EXISTS camera_images (
    image_id VARCHAR PRIMARY KEY, file_path VARCHAR, location VARCHAR,
    ts TIMESTAMP, true_label VARCHAR, lat DOUBLE, lon DOUBLE
);
CREATE TABLE IF NOT EXISTS camera_detections (
    image_id VARCHAR, det_idx INTEGER, det_class VARCHAR, det_conf DOUBLE,
    species VARCHAR, species_conf DOUBLE,
    x1 DOUBLE, y1 DOUBLE, x2 DOUBLE, y2 DOUBLE
);
-- Наблюдения видов во времени (агрегированные по дням и локациям).
CREATE TABLE IF NOT EXISTS species_observations (
    date DATE, location VARCHAR, species VARCHAR, n INTEGER, source VARCHAR
);
-- Дни работы камер: сколько кадров (включая пустые) сделала камера за сутки.
CREATE TABLE IF NOT EXISTS camera_effort (
    date DATE, location VARCHAR, n_images INTEGER
);
-- Аудиорегистраторы: записи и детекции BirdNET / AST.
CREATE TABLE IF NOT EXISTS audio_clips (
    clip_id VARCHAR PRIMARY KEY, file_path VARCHAR, true_class VARCHAR,
    recorder VARCHAR, lat DOUBLE, lon DOUBLE, ts TIMESTAMP
);
CREATE TABLE IF NOT EXISTS audio_detections (
    clip_id VARCHAR, start_s DOUBLE, model VARCHAR, label VARCHAR, score DOUBLE
);
-- Спутник: сцены Sentinel-2, средние индексы и классы земного покрова по фрагментам.
CREATE TABLE IF NOT EXISTS satellite_scenes (
    scene_id VARCHAR PRIMARY KEY, period VARCHAR, date DATE, cloud_pct DOUBLE,
    ndvi_mean DOUBLE, nbr_mean DOUBLE
);
CREATE TABLE IF NOT EXISTS landcover_chips (
    period VARCHAR, row_idx INTEGER, col_idx INTEGER, lat DOUBLE, lon DOUBLE,
    label VARCHAR, score DOUBLE, ndvi DOUBLE, nbr DOUBLE
);
-- Зоны изменений между снимками «до» и «после».
CREATE TABLE IF NOT EXISTS change_zones (
    zone_id INTEGER, area_ha DOUBLE, ndvi_drop DOUBLE, dnbr DOUBLE,
    kind VARCHAR, lat DOUBLE, lon DOUBLE, date_before DATE, date_after DATE
);
-- Срабатывания правила «исчезновение вида» на исторических данных.
CREATE TABLE IF NOT EXISTS species_alerts (
    as_of DATE, species VARCHAR, recent INTEGER, expected DOUBLE, ratio DOUBLE, years INTEGER
);
-- Найденные аномалии во временных рядах.
CREATE TABLE IF NOT EXISTS anomalies (
    series VARCHAR, ts TIMESTAMP, value DOUBLE, score DOUBLE, method VARCHAR
);
-- Журнал событий: всё, что требует внимания человека.
CREATE TABLE IF NOT EXISTS events (
    event_id VARCHAR PRIMARY KEY, ts TIMESTAMP, type VARCHAR, level VARCHAR,
    title VARCHAR, details VARCHAR, lat DOUBLE, lon DOUBLE,
    status VARCHAR DEFAULT 'new', notified BOOLEAN DEFAULT FALSE
);
"""


class Storage:
    """Тонкая обёртка над соединением DuckDB.

    Пример::

        db = Storage("data/ecopulse.duckdb")
        db.replace("fires", fires_df)
        df = db.query("SELECT * FROM fires WHERE in_zone")
    """

    def __init__(self, path: str | Path, read_only: bool = False):
        self.path = Path(path)
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path), read_only=read_only)
        if not read_only:
            self.con.execute(SCHEMA)

    # --- запись -----------------------------------------------------------------

    def _columns(self, table: str) -> list[str]:
        return [r[0] for r in self.con.execute(f"DESCRIBE {table}").fetchall()]

    def replace(self, table: str, df: pd.DataFrame) -> int:
        """Полностью заменить содержимое таблицы. Возвращает число строк."""
        self.con.execute(f"DELETE FROM {table}")
        return self.append(table, df)

    def append(self, table: str, df: pd.DataFrame) -> int:
        """Добавить строки. Лишние колонки отбрасываются, недостающие заполняются NULL."""
        if df is None or df.empty:
            return 0
        cols = self._columns(table)
        aligned = df.reindex(columns=cols)  # noqa: F841 - используется в SQL ниже
        self.con.execute(f"INSERT INTO {table} SELECT * FROM aligned")
        return len(df)

    def upsert(self, table: str, df: pd.DataFrame, key: Iterable[str]) -> int:
        """Вставить строки, заменив существующие с тем же ключом.

        Используется для таблиц с первичным ключом (погода, термоточки, события),
        чтобы повторный запуск загрузчика не плодил дубликаты.
        """
        if df is None or df.empty:
            return 0
        key = list(key)
        cols = self._columns(table)
        aligned = df.reindex(columns=cols).drop_duplicates(subset=key, keep="last")  # noqa: F841
        cond = " AND ".join(f"t.{k} = a.{k}" for k in key)
        self.con.execute(f"DELETE FROM {table} t USING aligned a WHERE {cond}")
        self.con.execute(f"INSERT INTO {table} SELECT * FROM aligned")
        return len(df)

    def insert_new(self, table: str, df: pd.DataFrame, key: str) -> int:
        """Вставить только строки с новым ключом, не трогая существующие.

        Нужно для журнала событий: у уже известного события человек мог
        поменять статус («подтверждено» / «ложное»), и перезаписывать его нельзя.
        Возвращает число реально добавленных строк.
        """
        if df is None or df.empty:
            return 0
        cols = self._columns(table)
        aligned = df.reindex(columns=cols).drop_duplicates(subset=[key])
        existing = set(self.con.execute(f"SELECT {key} FROM {table}").df()[key])
        fresh = aligned[~aligned[key].isin(existing)]  # noqa: F841
        self.con.execute(f"INSERT INTO {table} SELECT * FROM fresh")
        return int(len(fresh))

    def set_event_status(self, event_id: str, status: str) -> None:
        """Отметить событие как подтверждённое или ложное (обратная связь эколога)."""
        self.con.execute("UPDATE events SET status = ? WHERE event_id = ?", [status, event_id])

    # --- чтение -----------------------------------------------------------------

    def query(self, sql: str, params: list | None = None) -> pd.DataFrame:
        """Выполнить SELECT и вернуть DataFrame."""
        return self.con.execute(sql, params or []).df()

    def count(self, table: str) -> int:
        return int(self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
