"""Аудио: демо-записи из набора ESC-50.

ESC-50 (K. Piczak, 2015) — 2000 пятисекундных записей 50 классов звуков
окружающей среды, лицензия CC BY-NC. Скачиваем архив из официального
репозитория на GitHub и берём классы, важные для заповедника:
голоса птиц и звуки угроз (бензопила, двигатель, пила).
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import download_file

# Условные аудиорегистраторы на территории (для карты).
# В реальной системе координаты приходят из паспорта устройства.
DEMO_RECORDERS = {
    "AM-01": (43.05, 131.02),
    "AM-02": (43.20, 131.25),
    "AM-03": (42.85, 131.15),
}


def download_esc50(url: str, out_dir: Path, classes: list[str], per_class: int) -> pd.DataFrame:
    """Скачать ESC-50 и извлечь по ``per_class`` записей выбранных классов.

    Архив (~600 МБ) скачивается один раз и кэшируется в ``out_dir``.

    Returns:
        DataFrame со схемой таблицы ``audio_clips``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / "esc50.zip"
    if not zpath.exists():
        print("  скачиваю ESC-50 (~600 МБ, один раз)…")
        download_file(url, zpath)

    with zipfile.ZipFile(zpath) as z:
        meta_name = next(n for n in z.namelist() if n.endswith("meta/esc50.csv"))
        meta = pd.read_csv(io.BytesIO(z.read(meta_name)))
        root = meta_name.rsplit("meta/", 1)[0]
        chosen = (
            meta[meta["category"].isin(classes)]
            .sort_values(["category", "filename"])
            .groupby("category")
            .head(per_class)
        )
        rows = []
        recorders = list(DEMO_RECORDERS)
        start = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(days=1)
        for i, r in enumerate(chosen.itertuples()):
            dst = out_dir / r.filename
            if not dst.exists():
                dst.write_bytes(z.read(f"{root}audio/{r.filename}"))
            rec = recorders[i % len(recorders)]
            lat, lon = DEMO_RECORDERS[rec]
            rows.append(
                {
                    "clip_id": Path(r.filename).stem,
                    "file_path": str(dst),
                    "true_class": r.category,
                    "recorder": rec,
                    "lat": lat,
                    "lon": lon,
                    # Записи ESC-50 без времени: раскладываем их по последним суткам.
                    "ts": start + timedelta(minutes=20 * i),
                }
            )
    return pd.DataFrame(rows)
