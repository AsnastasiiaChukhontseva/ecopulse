"""Сквозная проверка шага оповещений на временной базе без сети."""

import pandas as pd
import yaml

from ecopulse import pipeline
from ecopulse.config import PROJECT_ROOT, load_settings
from ecopulse.storage import Storage


def _settings(tmp_path):
    cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["storage"] = {"db_path": str(tmp_path / "db.duckdb"), "raw_dir": str(tmp_path / "raw")}
    cfg["territory"]["geojson"] = str(PROJECT_ROOT / cfg["territory"]["geojson"])
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return load_settings(p)


def test_alerts_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    s = _settings(tmp_path)
    now = pd.Timestamp.now().floor("h")
    with Storage(s.db_path) as db:
        db.replace(
            "fires",
            pd.DataFrame(
                {
                    "acq_ts": [now],
                    "lat": [43.0],
                    "lon": [131.2],
                    "frp": [15.0],
                    "confidence": ["h"],
                    "satellite": ["N"],
                    "in_zone": [True],
                }
            ),
        )
        assert "новых 1, отправлено 1" in pipeline.run_alerts(s, db)
        # Повторный запуск ничего не дублирует и не шлёт снова.
        assert "новых 0, отправлено 0" in pipeline.run_alerts(s, db)
        # Источник события исчез, а человек его не отмечал — событие удаляется.
        db.replace("fires", pd.DataFrame())
        pipeline.run_alerts(s, db)
        assert db.count("events") == 0


def test_reviewed_event_survives(tmp_path):
    s = _settings(tmp_path)
    with Storage(s.db_path) as db:
        db.replace(
            "fires",
            pd.DataFrame(
                {
                    "acq_ts": [pd.Timestamp("2025-04-01")],
                    "lat": [43.0],
                    "lon": [131.2],
                    "frp": [15.0],
                    "confidence": ["h"],
                    "satellite": ["N"],
                    "in_zone": [True],
                }
            ),
        )
        pipeline.run_alerts(s, db)
        eid = db.query("SELECT event_id FROM events")["event_id"].iloc[0]
        db.set_event_status(eid, "confirmed")
        db.replace("fires", pd.DataFrame())
        pipeline.run_alerts(s, db)
        assert db.query("SELECT status FROM events")["status"].tolist() == ["confirmed"]
