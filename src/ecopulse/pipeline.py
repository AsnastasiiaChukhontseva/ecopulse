"""Оркестрация: загрузка → анализ → оповещения.

Каждый шаг — отдельная функция ``(settings, db) -> str``, которая пишет
результат в базу и возвращает короткий отчёт для консоли. Шаги независимы:
если один источник недоступен, остальные продолжают работать.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from PIL import Image

from .alerts import rules
from .alerts.notify import dispatch
from .analysis import anomalies as an
from .analysis import biodiversity as bio
from .analysis import indices
from .config import Settings
from .geo import Territory
from .storage import Storage

Step = Callable[[Settings, Storage], str]


def territory(settings: Settings) -> Territory:
    return Territory.from_geojson(settings.path(settings.section("territory")["geojson"]))


def center(settings: Settings) -> tuple[float, float]:
    c = settings.section("territory")["center"]
    return float(c["lat"]), float(c["lon"])


# =============================================================================
# Загрузка данных
# =============================================================================


def fetch_weather(settings: Settings, db: Storage) -> str:
    from .ingest.weather import fetch_weather as fw

    lat, lon = center(settings)
    df = fw(lat, lon, days=int(settings.section("weather").get("history_days", 365)))
    db.upsert("weather_hourly", df, key=["ts"])
    return f"погода: {len(df)} часов"


def fetch_air(settings: Settings, db: Storage) -> str:
    from .ingest.weather import fetch_air as fa

    lat, lon = center(settings)
    df = fa(lat, lon)
    db.upsert("air_hourly", df, key=["ts"])
    return f"качество воздуха: {len(df)} часов"


def fetch_fires(settings: Settings, db: Storage) -> str:
    from .ingest.fires import fetch_fires as ff

    cfg = settings.section("fires")
    df = ff(
        territory(settings),
        float(settings.section("territory").get("fire_buffer_km", 5)),
        cfg["public_csv_url"],
        map_key=settings.secret("FIRMS_MAP_KEY"),
        days=int(cfg.get("api_days", 10)),
    )
    db.upsert("fires", df, key=["acq_ts", "lat", "lon"])
    return (
        f"термоточки: {len(df)} рядом, из них {int(df['in_zone'].sum()) if len(df) else 0} в зоне"
    )


def fetch_satellite(settings: Settings, db: Storage) -> str:
    from .ingest import satellite as sat

    cfg = settings.section("satellite")
    bbox = tuple(cfg["aoi_bbox"])
    out = []
    for period in ("before", "after"):
        target = date.fromisoformat(cfg[f"date_{period}"])
        scene = sat.find_scene(
            cfg["mgrs_tile"],
            target,
            float(cfg.get("max_cloud_percent", 30)),
            bbox=bbox,
            max_days=int(cfg.get("max_days_from_target", 30)),
        )
        data = sat.read_window(scene, bbox)
        sat.save_window(data, scene, settings.raw_dir / "satellite" / f"{period}.npz")
        out.append(f"{period}={scene.date} (ясно {data['clear_fraction']:.0%})")
    return "спутник: " + ", ".join(out)


def fetch_camera(settings: Settings, db: Storage) -> str:
    from .ingest import camera_traps as ct

    cfg = settings.section("camera_traps")
    raw = settings.raw_dir / "camera"
    meta = ct.load_metadata(cfg["metadata_url"], raw)
    ann = ct.annotations_frame(meta)
    # История встреч и усилия наблюдения — по всему набору (это только метаданные).
    db.replace("species_observations", ct.daily_observations(ann))
    db.replace("camera_effort", ct.camera_effort(ann))
    # Кадры для прогона моделей — небольшая сбалансированная выборка.
    sample = ct.pick_sample(ann, int(cfg.get("sample_size", 60)))
    sample = ct.download_images(sample, cfg["image_base_url"], raw / "images")
    db.replace("camera_images", ct.to_camera_images(sample, territory(settings).bbox))
    return f"фотоловушки: {len(ann)} аннотаций, скачано кадров {len(sample)}"


def fetch_audio(settings: Settings, db: Storage) -> str:
    from .ingest.audio_samples import download_esc50

    cfg = settings.section("audio")
    clips = download_esc50(
        cfg["esc50_url"],
        settings.raw_dir / "audio",
        cfg["esc50_classes"],
        int(cfg.get("clips_per_class", 8)),
    )
    db.replace("audio_clips", clips)
    return f"аудио: {len(clips)} записей"


def fetch_kaggle_air(settings: Settings, db: Storage) -> str:
    from .ingest.kaggle_air import fetch_kaggle_air as fk

    cfg = settings.section("air_quality_kaggle")
    df = fk(cfg["dataset"], cfg["file"], cfg.get("city"))
    db.replace("air_daily_kaggle", df)
    return f"Kaggle, качество воздуха: {len(df)} суток ({cfg.get('city')})"


FETCH_STEPS: dict[str, Step] = {
    "weather": fetch_weather,
    "air": fetch_air,
    "fires": fetch_fires,
    "satellite": fetch_satellite,
    "camera": fetch_camera,
    "audio": fetch_audio,
    "kaggle": fetch_kaggle_air,
}


# =============================================================================
# Анализ
# =============================================================================


def analyze_camera(settings: Settings, db: Storage) -> str:
    from .models.camera import CameraTrapAnalyzer

    cfg = settings.section("camera_traps")
    images = db.query("SELECT * FROM camera_images")
    if images.empty:
        return "фотоловушки: нет кадров, сначала выполните fetch camera"
    analyzer = CameraTrapAnalyzer(
        species=cfg["species_candidates"],
        detector_version=cfg.get("detector_version", "MDV6-yolov9-c"),
        threshold=float(cfg.get("detection_threshold", 0.2)),
    )
    rows = []
    for r in images.itertuples():
        rows += analyzer.analyze(r.image_id, r.file_path)
    det = pd.DataFrame(rows)
    db.replace("camera_detections", det)
    # Простая проверка качества: доля пустых кадров, которые детектор тоже счёл пустыми.
    truth_empty = set(images.loc[images["true_label"] == "empty", "image_id"])
    pred_empty = set(det.loc[det["det_class"] == "empty", "image_id"])
    hit = len(truth_empty & pred_empty) / max(1, len(truth_empty))
    return f"фотоловушки: {len(images)} кадров, {len(det)} детекций; пустые распознаны: {hit:.0%}"


def analyze_audio(settings: Settings, db: Storage) -> str:
    from .models.audio import BirdNet, ThreatSoundClassifier

    cfg = settings.section("audio")
    clips = db.query("SELECT * FROM audio_clips")
    if clips.empty:
        return "аудио: нет записей, сначала выполните fetch audio"
    birdnet = BirdNet(threshold=float(cfg.get("birdnet_threshold", 0.5)))
    threats = ThreatSoundClassifier(
        cfg["threat_labels"], threshold=float(cfg.get("threat_threshold", 0.3))
    )
    rows = []
    for c in clips.itertuples():
        for det in birdnet.predict(c.file_path) + threats.predict(c.file_path):
            rows.append({"clip_id": c.clip_id, **det})
    det = pd.DataFrame(rows, columns=["clip_id", "start_s", "model", "label", "score"])
    db.replace("audio_detections", det)
    return f"аудио: {len(clips)} записей, {len(det)} детекций"


def analyze_satellite(settings: Settings, db: Storage, with_landcover: bool = True) -> str:
    from .ingest.satellite import load_window

    cfg = settings.section("satellite")
    acfg = settings.section("alerts")
    folder = settings.raw_dir / "satellite"
    if not (folder / "before.npz").exists():
        return "спутник: нет снимков, сначала выполните fetch satellite"
    scenes = {p: load_window(folder / f"{p}.npz") for p in ("before", "after")}

    # 1. Средние индексы по сценам.
    db.replace(
        "satellite_scenes",
        pd.DataFrame(
            [
                {
                    "scene_id": d["scene_id"],
                    "period": p,
                    "date": d["date"],
                    "cloud_pct": d["cloud_pct"],
                    "ndvi_mean": float(np.nanmean(indices.ndvi(d))),
                    "nbr_mean": float(np.nanmean(indices.nbr(d))),
                }
                for p, d in scenes.items()
            ]
        ),
    )

    # 2. Зоны изменений «до / после».
    zones = indices.change_zones(
        scenes["before"],
        scenes["after"],
        ndvi_drop=float(acfg.get("ndvi_drop", 0.2)),
        min_area_ha=float(acfg.get("min_change_area_ha", 1.0)),
    )
    zones["date_before"] = scenes["before"]["date"]
    zones["date_after"] = scenes["after"]["date"]
    db.replace("change_zones", zones)
    report = f"спутник: зон изменений {len(zones)}"

    # 3. Земной покров по фрагментам 64×64 (модель EuroSAT).
    if with_landcover:
        try:
            import torch  # noqa: F401 - проверяем, что установлены пакеты [ml]
        except ImportError:
            return report + "; классификация покрова пропущена (нужно pip install -e \".[ml]\")"
        from .models.landcover import LandCoverClassifier, iter_chips, to_rgb

        size = int(cfg.get("chip_size_px", 64))
        clf = LandCoverClassifier()
        rows = []
        for period, d in scenes.items():
            rgb, nd, nb = to_rgb(d), indices.ndvi(d), indices.nbr(d)
            h, w = nd.shape
            chips, meta = [], []
            for r, c, rs, cs in iter_chips(h, w, size):
                # Фрагменты, где больше 20% пикселей закрыты облаками, пропускаем.
                if np.isnan(nd[rs, cs]).mean() > 0.2:
                    continue
                lon, lat = indices.pixel_to_lonlat(
                    d["transform"],
                    d["crs"],
                    np.array([rs.start + size / 2]),
                    np.array([cs.start + size / 2]),
                )
                chips.append(Image.fromarray(rgb[rs, cs]))
                meta.append(
                    (
                        r,
                        c,
                        float(lat[0]),
                        float(lon[0]),
                        float(np.nanmean(nd[rs, cs])),
                        float(np.nanmean(nb[rs, cs])),
                    )
                )
            for (r, c, lat, lon, n1, n2), (label, score) in zip(
                meta, clf.predict(chips), strict=True
            ):
                rows.append(
                    {
                        "period": period,
                        "row_idx": r,
                        "col_idx": c,
                        "lat": lat,
                        "lon": lon,
                        "label": label,
                        "score": score,
                        "ndvi": n1,
                        "nbr": n2,
                    }
                )
        db.replace("landcover_chips", pd.DataFrame(rows))
        report += f", классифицировано фрагментов {len(rows)}"
    return report


def analyze_timeseries(settings: Settings, db: Storage) -> str:
    """Аномалии в погоде, воздухе над парком и в историческом наборе Kaggle."""
    parts = []
    weather = db.query("SELECT * FROM weather_hourly ORDER BY ts")
    if not weather.empty:
        d = an.daily(weather)
        parts.append(
            an.zscore_anomalies(d, "ts", ["temperature_c", "wind_speed_kmh"], threshold=4.0)
        )
    air = db.query("SELECT * FROM air_hourly ORDER BY ts")
    if not air.empty:
        parts.append(an.zscore_anomalies(air, "ts", ["pm2_5", "no2"], threshold=5.0, window=72))
        parts.append(
            an.isolation_forest_anomalies(
                air, "ts", ["pm2_5", "pm10", "no2", "co"], series_name="air_mix"
            )
        )
    kaggle = db.query("SELECT * FROM air_daily_kaggle ORDER BY date")
    if not kaggle.empty:
        k = kaggle.rename(columns={"date": "ts"})
        k["ts"] = pd.to_datetime(k["ts"])
        z = an.zscore_anomalies(k, "ts", ["pm2_5", "no2"], threshold=4.0)
        z["series"] = "kaggle_" + z["series"]
        parts.append(z)
    result = (
        pd.concat([p for p in parts if not p.empty], ignore_index=True) if parts else pd.DataFrame()
    )
    db.replace("anomalies", result)
    return f"временные ряды: аномалий {len(result)}"


def analyze_biodiversity(settings: Settings, db: Storage) -> str:
    acfg = settings.section("alerts")
    obs = db.query("SELECT * FROM species_observations")
    effort = db.query("SELECT * FROM camera_effort")
    if obs.empty:
        return "биоразнообразие: нет данных, сначала выполните fetch camera"
    hits = bio.scan_history(
        obs,
        effort,
        window_days=int(acfg.get("species_window_days", 30)),
        drop_ratio=float(acfg.get("species_drop_ratio", 0.3)),
    )
    db.replace("species_alerts", hits)
    return f"биоразнообразие: срабатываний правила на истории {len(hits)}"


ANALYZE_STEPS: dict[str, Step] = {
    "timeseries": analyze_timeseries,
    "biodiversity": analyze_biodiversity,
    "satellite": analyze_satellite,
    "camera": analyze_camera,
    "audio": analyze_audio,
}


# =============================================================================
# Оповещения
# =============================================================================


def build_events(settings: Settings, db: Storage) -> pd.DataFrame:
    """Применить все правила к текущему состоянию базы."""
    a = settings.section("alerts")
    lat, lon = center(settings)
    zones = db.query("SELECT * FROM change_zones")
    frames = [
        rules.fire_events(db.query("SELECT * FROM fires")),
        rules.vegetation_events(
            zones,
            zones["date_after"].iloc[0] if len(zones) else None,
            float(a.get("min_change_area_ha", 1)),
        ),
        rules.pollution_events(
            db.query("SELECT * FROM air_hourly"),
            {"pm2_5": float(a.get("pm25_limit", 35)), "no2": float(a.get("no2_limit", 40))},
            int(a.get("pollution_hours", 3)),
            lat,
            lon,
        ),
        rules.species_events(
            db.query("SELECT * FROM species_alerts"), int(a.get("species_window_days", 30))
        ),
        rules.audio_threat_events(
            db.query("SELECT * FROM audio_detections"),
            db.query("SELECT * FROM audio_clips"),
            float(a.get("threat_audio_conf", 0.8)),
        ),
        rules.camera_intrusion_events(
            db.query("SELECT * FROM camera_detections"),
            db.query("SELECT * FROM camera_images"),
            list(a.get("restricted_zone_classes", ["person", "vehicle"])),
        ),
        rules.anomaly_events(
            db.query("SELECT * FROM anomalies WHERE series NOT LIKE 'kaggle_%'"), lat, lon
        ),
    ]
    frames = [f for f in frames if not f.empty]
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=rules.EVENT_COLUMNS)
    )


def run_alerts(settings: Settings, db: Storage, recent_days: int = 7) -> str:
    """Записать новые события и разослать важные свежие.

    Рассылаются события уровня «средний» и выше не старше ``recent_days``
    дней. Старые (например, найденные на исторических данных) попадают
    в журнал без рассылки, чтобы не заваливать людей уведомлениями.
    """
    current = build_events(settings, db)
    # События со статусом «new», которые правила больше не порождают (например,
    # после пересчёта спутникового анализа с новыми снимками), устарели — удаляем.
    # Отмеченные человеком («confirmed», «false_alarm») сохраняются всегда.
    db.con.execute(
        "DELETE FROM events WHERE status = 'new' AND event_id NOT IN (SELECT UNNEST(?::VARCHAR[]))",
        [list(current["event_id"])],
    )
    new = db.insert_new("events", current, key="event_id")
    pending = db.query("SELECT * FROM events WHERE NOT notified ORDER BY ts")
    cutoff = pd.Timestamp(datetime.now() - timedelta(days=recent_days))
    to_send = pending[
        pending["level"].isin(["medium", "high", "critical"]) & (pending["ts"] >= cutoff)
    ]
    sent = dispatch(
        to_send, settings.secret("TELEGRAM_BOT_TOKEN"), settings.secret("TELEGRAM_CHAT_ID")
    )
    # Помечаем обработанными все ожидавшие события: отправленные и архивные.
    db.con.execute(
        "UPDATE events SET notified = TRUE WHERE NOT notified AND event_id NOT IN "
        "(SELECT UNNEST(?::VARCHAR[]))",
        [list(set(to_send["event_id"]) - set(sent))],
    )
    return f"события: новых {new}, отправлено {len(sent)}"
