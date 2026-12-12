from datetime import date, timedelta

import numpy as np
import pandas as pd

from ecopulse.analysis import anomalies as an
from ecopulse.analysis.biodiversity import species_drop
from ecopulse.analysis.indices import change_zones, ndvi

# Сетка UTM 52N, 10 м — как у Sentinel-2.
TRANSFORM = (10.0, 0.0, 660000.0, 0.0, -10.0, 4770000.0)


def _scene(nir: float, red: float, swir: float, shape=(100, 100)) -> dict:
    return {
        "B04": np.full(shape, red, "float32"),
        "B08": np.full(shape, nir, "float32"),
        "B12": np.full(shape, swir, "float32"),
        "transform": TRANSFORM,
        "crs": "EPSG:32652",
    }


def test_ndvi_range():
    v = ndvi(_scene(0.4, 0.05, 0.1))
    assert np.allclose(v, (0.4 - 0.05) / 0.45)


def test_change_zone_found_and_classified_as_burn():
    before = _scene(0.40, 0.04, 0.10)
    after = _scene(0.40, 0.04, 0.10)
    # Участок 20×20 пикселей = 4 га превратился в гарь: NIR упал, SWIR вырос.
    for b, v in (("B08", 0.15), ("B04", 0.10), ("B12", 0.25)):
        after[b][40:60, 40:60] = v
    zones = change_zones(before, after, ndvi_drop=0.2, min_area_ha=1.0)
    assert len(zones) == 1
    z = zones.iloc[0]
    assert z["area_ha"] == 4.0 and z["kind"] == "burn"
    assert 42 < z["lat"] < 44 and 130 < z["lon"] < 132


def test_clouds_do_not_create_changes():
    before, after = _scene(0.4, 0.04, 0.1), _scene(0.4, 0.04, 0.1)
    for b in ("B04", "B08", "B12"):
        after[b][:50] = np.nan  # половина снимка под облаками
    assert change_zones(before, after).empty


def test_robust_z_finds_spike():
    ts = pd.date_range("2025-01-01", periods=120, freq="D")
    vals = np.sin(np.arange(120) / 10) + np.random.default_rng(0).normal(0, 0.05, 120)
    vals[60] += 5
    res = an.zscore_anomalies(pd.DataFrame({"ts": ts, "x": vals}), "ts", ["x"], threshold=4)
    assert pd.Timestamp("2025-03-02") in set(res["ts"])


def test_isolation_forest_schema():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "ts": pd.date_range("2025-01-01", periods=200, freq="h"),
            "a": rng.normal(size=200),
            "b": rng.normal(size=200),
        }
    )
    df.loc[100, ["a", "b"]] = [8, -8]
    res = an.isolation_forest_anomalies(df, "ts", ["a", "b"], contamination=0.01)
    assert list(res.columns) == ["series", "ts", "value", "score", "method"]
    assert df.loc[100, "ts"] in set(res["ts"])


def _obs_effort(recent_deer: int):
    """Две камеры работают 3 года; олень — 2 встречи в день, в последний месяц — recent_deer."""
    days = [date(2022, 1, 1) + timedelta(d) for d in range(365 * 3)]
    effort = pd.DataFrame(
        [(d, loc, 10) for d in days for loc in ("1", "2")], columns=["date", "location", "n_images"]
    )
    as_of = days[-1]
    obs = []
    for d in days:
        n = 1 if d <= as_of - timedelta(30) else 0
        obs.append((d, "1", "deer", n))
        obs.append((d, "2", "deer", n))
    obs = pd.DataFrame(obs, columns=["date", "location", "species", "n"])
    obs.loc[obs.index[-1], "n"] = recent_deer
    obs["source"] = "test"
    return obs, effort, as_of


def test_species_drop_alerts_when_species_vanishes():
    obs, effort, as_of = _obs_effort(recent_deer=0)
    res = species_drop(obs, effort, as_of)
    row = res.set_index("species").loc["deer"]
    assert bool(row["alert"]) and row["recent"] == 0 and row["years"] == 2


def test_species_drop_quiet_when_species_present():
    obs, effort, as_of = _obs_effort(recent_deer=60)
    res = species_drop(obs, effort, as_of)
    assert not res["alert"].any()
