import json
import zipfile

import pandas as pd

from ecopulse.ingest import camera_traps as ct
from ecopulse.ingest.fires import mark_zone, parse_firms_csv
from ecopulse.ingest.kaggle_air import parse_city_day
from ecopulse.ingest.satellite import scene_date, scene_folder, split_mgrs
from ecopulse.ingest.weather import WEATHER_VARS, parse_hourly


def test_parse_open_meteo_drops_empty_hours():
    payload = {
        "hourly": {
            "time": ["2025-01-01T00:00", "2025-01-01T01:00"],
            "temperature_2m": [-5.0, None],
            "precipitation": [0.0, None],
            "wind_speed_10m": [3.0, None],
            "relative_humidity_2m": [80, None],
        }
    }
    df = parse_hourly(payload, WEATHER_VARS)
    assert len(df) == 1 and df["temperature_c"].iloc[0] == -5.0


def test_parse_firms_and_zone(square):
    csv = (
        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,confidence,version,bright_ti5,frp,daynight\n"
        "43.5,131.5,330,0.4,0.4,2025-04-10,345,N,n,2.0NRT,290,12.3,D\n"
        "45.0,135.0,320,0.4,0.4,2025-04-10,1201,N,l,2.0NRT,285,3.1,N\n"
    )
    df = mark_zone(parse_firms_csv(csv), square, buffer_km=5)
    assert df["acq_ts"].iloc[0] == pd.Timestamp("2025-04-10 03:45")
    assert df["in_zone"].tolist() == [True, False]


def test_kaggle_city_day(tmp_path):
    p = tmp_path / "city_day.csv"
    p.write_text(
        "City,Date,PM2.5,PM10,NO,NO2,NOx,NH3,CO,SO2,O3,Benzene,Toluene,Xylene,AQI,AQI_Bucket\n"
        "Delhi,2020-01-01,300,400,1,50,1,1,2,10,30,1,1,1,400,Severe\n"
        "Mumbai,2020-01-01,50,80,1,20,1,1,1,5,20,1,1,1,90,Satisfactory\n"
    )
    df = parse_city_day(p, "Delhi")
    assert len(df) == 1 and df["pm2_5"].iloc[0] == 300


def test_sentinel_paths():
    assert split_mgrs("52TFN") == ("52", "T", "FN")
    sid = "S2B_52TFN_20240518_0_L2A"
    assert scene_date(sid).isoformat() == "2024-05-18"
    assert scene_folder(sid).endswith("/52/T/FN/2024/5/S2B_52TFN_20240518_0_L2A")


def _meta():
    images = [
        {
            "id": f"i{i}",
            "file_name": f"i{i}.jpg",
            "location": str(i % 2),
            "date_captured": f"2013-0{1 + i % 3}-05 10:00:00",
        }
        for i in range(6)
    ]
    cats = [{"id": 0, "name": "empty"}, {"id": 1, "name": "deer"}, {"id": 2, "name": "car"}]
    anns = [{"image_id": f"i{i}", "category_id": i % 3} for i in range(6)]
    return {"images": images, "annotations": anns, "categories": cats}


def test_camera_trap_tables(tmp_path):
    zpath = tmp_path / "caltech_camera_traps.json.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("meta.json", json.dumps(_meta()))
    meta = ct.load_metadata("http://unused", tmp_path)  # файл уже в кэше, сеть не нужна
    ann = ct.annotations_frame(meta)
    obs = ct.daily_observations(ann)
    assert set(obs["species"]) == {"deer"}  # пустые кадры и машины не считаются видами
    assert ct.camera_effort(ann)["n_images"].sum() == 6
    sample = ct.pick_sample(ann, 3)
    assert len(sample) == 3 and set(sample["label"]) == {"empty", "deer", "car"}


def test_demo_position_inside_bbox(square):
    lat, lon = ct.demo_position("42", square.bbox)
    assert square.contains(lat, lon)
