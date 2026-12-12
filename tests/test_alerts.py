import pandas as pd

from ecopulse.alerts import rules
from ecopulse.alerts.notify import format_event


def test_pollution_episode_needs_consecutive_hours():
    ts = pd.date_range("2025-01-01", periods=10, freq="h")
    air = pd.DataFrame({"ts": ts, "pm2_5": [10, 50, 50, 10, 50, 50, 50, 50, 10, 10]})
    ev = rules.pollution_events(air, {"pm2_5": 35}, hours=3, lat=43, lon=131)
    # Первый эпизод (2 ч) короче порога, второй (4 ч) — событие.
    assert len(ev) == 1 and ev["ts"].iloc[0] == ts[4]


def test_event_ids_are_stable():
    fires = pd.DataFrame(
        {
            "acq_ts": [pd.Timestamp("2025-04-10 03:45")],
            "lat": [43.5],
            "lon": [131.5],
            "frp": [10.0],
            "confidence": ["n"],
            "satellite": ["N"],
            "in_zone": [True],
        }
    )
    a, b = rules.fire_events(fires), rules.fire_events(fires)
    assert a["event_id"].tolist() == b["event_id"].tolist()
    assert a["level"].iloc[0] == "critical"


def test_fire_outside_zone_ignored():
    fires = pd.DataFrame(
        {
            "acq_ts": [pd.Timestamp("2025-04-10")],
            "lat": [45.0],
            "lon": [135.0],
            "frp": [1.0],
            "confidence": ["l"],
            "satellite": ["N"],
            "in_zone": [False],
        }
    )
    assert rules.fire_events(fires).empty


def test_camera_intrusion_one_event_per_frame():
    dets = pd.DataFrame(
        {
            "image_id": ["x", "x", "y"],
            "det_class": ["person", "person", "animal"],
            "det_conf": [0.9, 0.5, 0.8],
        }
    )
    imgs = pd.DataFrame(
        {
            "image_id": ["x", "y"],
            "ts": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "location": ["1", "2"],
            "lat": [43, 43],
            "lon": [131, 131],
        }
    )
    ev = rules.camera_intrusion_events(dets, imgs, ["person", "vehicle"])
    assert len(ev) == 1 and "Человек" in ev["title"].iloc[0]


def test_audio_threat_threshold():
    dets = pd.DataFrame(
        {
            "clip_id": ["c1", "c2"],
            "start_s": [0, 0],
            "model": ["AST-AudioSet"] * 2,
            "label": ["Chainsaw", "Chainsaw"],
            "score": [0.95, 0.4],
        }
    )
    clips = pd.DataFrame(
        {
            "clip_id": ["c1", "c2"],
            "recorder": ["AM-01"] * 2,
            "lat": [43, 43],
            "lon": [131, 131],
            "ts": pd.to_datetime(["2025-01-01", "2025-01-01"]),
        }
    )
    assert len(rules.audio_threat_events(dets, clips, 0.8)) == 1


def test_format_event_has_map_link():
    ev = rules.fire_events(
        pd.DataFrame(
            {
                "acq_ts": [pd.Timestamp("2025-04-10")],
                "lat": [43.5],
                "lon": [131.5],
                "frp": [10.0],
                "confidence": ["n"],
                "satellite": ["N"],
                "in_zone": [True],
            }
        )
    )
    text = format_event(next(ev.itertuples()))
    assert "КРИТИЧЕСКИЙ" in text and "openstreetmap.org" in text
