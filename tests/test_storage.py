import pandas as pd


def test_upsert_replaces_same_key(db):
    df = pd.DataFrame(
        {"ts": pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00"]), "pm2_5": [1.0, 2.0]}
    )
    db.upsert("air_hourly", df, key=["ts"])
    db.upsert("air_hourly", df.assign(pm2_5=[5.0, 6.0]), key=["ts"])
    out = db.query("SELECT pm2_5 FROM air_hourly ORDER BY ts")
    assert out["pm2_5"].tolist() == [5.0, 6.0]


def test_insert_new_keeps_human_status(db):
    ev = pd.DataFrame(
        {"event_id": ["a"], "type": ["fire"], "level": ["critical"], "status": ["new"]}
    )
    assert db.insert_new("events", ev, key="event_id") == 1
    db.set_event_status("a", "false_alarm")
    # Повторная вставка того же события не должна сбросить статус.
    assert db.insert_new("events", ev, key="event_id") == 0
    assert db.query("SELECT status FROM events")["status"].tolist() == ["false_alarm"]


def test_append_ignores_extra_columns(db):
    df = pd.DataFrame({"ts": pd.to_datetime(["2025-01-01"]), "pm2_5": [1.0], "junk": ["x"]})
    assert db.append("air_hourly", df) == 1
