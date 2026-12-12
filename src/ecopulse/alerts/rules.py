"""Правила, которые превращают результаты анализа в события для журнала.

Каждое правило — отдельная функция: на вход таблица(ы) из базы, на выход
DataFrame со схемой ``events``. У события детерминированный ``event_id``
(хеш типа и ключевых полей), поэтому повторный запуск не создаёт дубликатов
и не сбрасывает статус, который проставил человек.

Пороги берутся из раздела ``alerts`` файла ``config.yaml``.
"""

from __future__ import annotations

import hashlib

import pandas as pd

EVENT_COLUMNS = [
    "event_id",
    "ts",
    "type",
    "level",
    "title",
    "details",
    "lat",
    "lon",
    "status",
    "notified",
]


def make_id(*parts) -> str:
    """Стабильный идентификатор события из его ключевых полей."""
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    df["status"] = "new"
    df["notified"] = False
    return df


def fire_events(fires: pd.DataFrame) -> pd.DataFrame:
    """Термоточка внутри территории или в буфере вокруг неё → критическое событие."""
    hot = fires[fires["in_zone"].astype(bool)] if not fires.empty else fires
    rows = [
        {
            "event_id": make_id("fire", r.acq_ts, round(r.lat, 4), round(r.lon, 4)),
            "ts": r.acq_ts,
            "type": "fire",
            "level": "critical",
            "title": "Термоаномалия на территории",
            "details": (
                f"Спутник {r.satellite}, мощность {r.frp:.1f} МВт, достоверность {r.confidence}"
            ),
            "lat": r.lat,
            "lon": r.lon,
        }
        for r in hot.itertuples()
    ]
    return _frame(rows)


def vegetation_events(zones: pd.DataFrame, scene_date, min_area_ha: float) -> pd.DataFrame:
    """Зона падения NDVI больше порога → высокий уровень (гарь или потеря растительности)."""
    rows = []
    for z in zones.itertuples():
        if z.area_ha < min_area_ha:
            continue
        burn = z.kind == "burn"
        rows.append(
            {
                "event_id": make_id("veg", scene_date, round(z.lat, 4), round(z.lon, 4)),
                "ts": pd.Timestamp(scene_date),
                "type": "burn_scar" if burn else "vegetation_loss",
                "level": "high",
                "title": "Гарь по снимку Sentinel-2" if burn else "Потеря растительности по снимку",
                "details": (
                    f"Площадь {z.area_ha:.1f} га, падение NDVI {z.ndvi_drop:.2f}, dNBR {z.dnbr:.2f}"
                ),
                "lat": z.lat,
                "lon": z.lon,
            }
        )
    return _frame(rows)


def pollution_events(
    air: pd.DataFrame, limits: dict[str, float], hours: int, lat: float, lon: float
):
    """Загрязнитель выше порога ``hours`` часов подряд → высокий уровень.

    Одно событие на каждый непрерывный эпизод превышения.
    """
    rows = []
    air = air.sort_values("ts")
    for col, limit in limits.items():
        if col not in air:
            continue
        above = air[col] > limit
        # Номер эпизода меняется при каждом переходе «ниже → выше порога».
        episode = (above != above.shift()).cumsum()
        for _, grp in air[above].groupby(episode[above]):
            if len(grp) < hours:
                continue
            start, peak = grp["ts"].iloc[0], grp[col].max()
            rows.append(
                {
                    "event_id": make_id("air", col, start),
                    "ts": start,
                    "type": "air_pollution",
                    "level": "high",
                    "title": f"Превышение {col.upper().replace('_', '.')}",
                    "details": f"{len(grp)} ч выше {limit:g} мкг/м³, максимум {peak:.1f}",
                    "lat": lat,
                    "lon": lon,
                }
            )
    return _frame(rows)


def species_events(hits: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Резкое падение встречаемости вида → средний уровень (нужна проверка на месте)."""
    rows = [
        {
            "event_id": make_id("species", r.species, r.as_of),
            "ts": pd.Timestamp(r.as_of),
            "type": "species_drop",
            "level": "medium",
            "title": f"Вид «{r.species}» почти пропал с фотоловушек",
            "details": (
                f"За {window_days} дн. {r.recent} встреч при ожидаемых {r.expected:.0f} "
                f"по {r.years} прошлым годам ({r.ratio:.0%})"
            ),
            "lat": None,
            "lon": None,
        }
        for r in hits.itertuples()
    ]
    return _frame(rows)


def audio_threat_events(dets: pd.DataFrame, clips: pd.DataFrame, min_conf: float) -> pd.DataFrame:
    """Бензопила / выстрел / двигатель с высокой уверенностью → критический уровень."""
    if dets.empty:
        return _frame([])
    threats = dets[(dets["model"] == "AST-AudioSet") & (dets["score"] >= min_conf)]
    merged = threats.merge(clips, on="clip_id", how="left")
    rows = [
        {
            "event_id": make_id("audio", r.clip_id, r.label),
            "ts": r.ts,
            "type": "audio_threat",
            "level": "critical",
            "title": f"Звук угрозы: {r.label}",
            "details": f"Регистратор {r.recorder}, уверенность {r.score:.2f}, запись {r.clip_id}",
            "lat": r.lat,
            "lon": r.lon,
        }
        for r in merged.itertuples()
    ]
    return _frame(rows)


def camera_intrusion_events(
    dets: pd.DataFrame, images: pd.DataFrame, classes: list[str]
) -> pd.DataFrame:
    """Человек или транспорт на фотоловушке → средний уровень (возможное нарушение режима)."""
    if dets.empty:
        return _frame([])
    hits = dets[dets["det_class"].isin(classes)].merge(images, on="image_id", how="left")
    # Одно событие на кадр, даже если на нём несколько людей.
    hits = hits.sort_values("det_conf", ascending=False).drop_duplicates("image_id")
    names = {"person": "Человек", "vehicle": "Транспорт"}
    rows = [
        {
            "event_id": make_id("camera", r.image_id, r.det_class),
            "ts": r.ts,
            "type": "camera_intrusion",
            "level": "medium",
            "title": f"{names.get(r.det_class, r.det_class)} на фотоловушке",
            "details": f"Камера {r.location}, уверенность {r.det_conf:.2f}, кадр {r.image_id}",
            "lat": r.lat,
            "lon": r.lon,
        }
        for r in hits.itertuples()
    ]
    return _frame(rows)


def anomaly_events(anoms: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    """Статистическая аномалия в ряду погоды или воздуха → низкий уровень (для сведения)."""
    names = {
        "temperature_c": "температура",
        "precipitation_mm": "осадки",
        "wind_speed_kmh": "ветер",
        "humidity_pct": "влажность",
        "pm2_5": "PM2.5",
        "pm10": "PM10",
        "no2": "NO2",
        "co": "CO",
    }
    rows = [
        {
            "event_id": make_id("anomaly", r.series, r.ts, r.method),
            "ts": r.ts,
            "type": "anomaly",
            "level": "low",
            "title": f"Необычное значение: {names.get(r.series, r.series)}",
            "details": f"Значение {r.value:.1f}, оценка {r.score:.1f} ({r.method})",
            "lat": lat,
            "lon": lon,
        }
        for r in anoms.itertuples()
    ]
    return _frame(rows)
