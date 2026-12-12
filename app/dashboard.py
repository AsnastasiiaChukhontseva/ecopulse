"""Дашборд ЭкоПульса (Streamlit).

Запуск:  streamlit run app/dashboard.py

Дашборд только читает базу, которую наполняют команды ``ecopulse fetch /
analyze / alerts``. Единственная запись — статус события («подтверждено» /
«ложное»), чтобы эколог давал системе обратную связь.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

from ecopulse.alerts import LEVELS
from ecopulse.analysis import indices
from ecopulse.analysis.biodiversity import monthly_counts
from ecopulse.config import load_settings
from ecopulse.geo import Territory
from ecopulse.storage import Storage

st.set_page_config(page_title="ЭкоПульс", page_icon="🌲", layout="wide")

SETTINGS = load_settings()
TERRITORY = Territory.from_geojson(SETTINGS.path(SETTINGS.section("territory")["geojson"]))
LEVEL_COLORS = {"critical": "#d62728", "high": "#ff7f0e", "medium": "#e6b800", "low": "#7f7f7f"}
LEVEL_ORDER = ["critical", "high", "medium", "low"]


# --- доступ к данным ----------------------------------------------------------


@st.cache_data(ttl=60, show_spinner=False)
def q(sql: str) -> pd.DataFrame:
    """Выполнить запрос; соединение открывается на время запроса.

    DuckDB допускает одного писателя, поэтому не держим соединение открытым,
    пока работает дашборд: так команды ``ecopulse`` могут писать в базу.
    """
    if not SETTINGS.db_path.exists():
        return pd.DataFrame()
    with Storage(SETTINGS.db_path) as db:
        return db.query(sql)


def set_status(event_id: str, status: str) -> None:
    with Storage(SETTINGS.db_path) as db:
        db.set_event_status(event_id, status)
    q.clear()


@st.cache_data(show_spinner=False)
def satellite_pair() -> dict | None:
    """Снимки «до / после», если они скачаны."""
    from ecopulse.ingest.satellite import load_window

    folder = SETTINGS.raw_dir / "satellite"
    if not (folder / "before.npz").exists() or not (folder / "after.npz").exists():
        return None
    return {p: load_window(folder / f"{p}.npz") for p in ("before", "after")}


# --- шапка --------------------------------------------------------------------

st.title("🌲 ЭкоПульс")
st.caption(f"{TERRITORY.name}. Мониторинг на открытых данных и предобученных моделях.")

if not SETTINGS.db_path.exists():
    st.warning("База ещё пуста. Выполните `ecopulse run` (см. README), затем обновите страницу.")
    st.stop()

events = q("SELECT * FROM events ORDER BY ts DESC")
fires = q("SELECT * FROM fires ORDER BY acq_ts DESC")

with st.sidebar:
    st.header("Фильтры")
    levels = st.multiselect(
        "Уровень событий",
        LEVEL_ORDER,
        default=["critical", "high", "medium"],
        format_func=lambda x: LEVELS[x],
    )
    show_closed = st.checkbox("Показывать отмеченные как ложные", value=False)
    st.divider()
    st.caption("Данные обновляются командой `ecopulse run` или по расписанию (cron).")

ev = events[events["level"].isin(levels)] if not events.empty else events
if not show_closed and not ev.empty:
    ev = ev[ev["status"] != "false_alarm"]

# Ключевые показатели.
c1, c2, c3, c4 = st.columns(4)
open_ev = events[events["status"] == "new"] if not events.empty else events
c1.metric("Критических событий", int((open_ev["level"] == "critical").sum()) if len(open_ev) else 0)
c2.metric("Высоких", int((open_ev["level"] == "high").sum()) if len(open_ev) else 0)
c3.metric("Термоточек в зоне", int(fires["in_zone"].sum()) if len(fires) else 0)
scenes = q("SELECT * FROM satellite_scenes ORDER BY date")
if len(scenes) == 2:
    c4.metric(
        "Средний NDVI окна",
        f"{scenes['ndvi_mean'].iloc[1]:.2f}",
        f"{scenes['ndvi_mean'].iloc[1] - scenes['ndvi_mean'].iloc[0]:+.2f} "
        f"к {scenes['date'].iloc[0]:%Y}",
    )
else:
    c4.metric("Средний NDVI окна", "—")

tab_map, tab_sat, tab_bio, tab_audio, tab_air, tab_log = st.tabs(
    ["Карта", "Спутник", "Фотоловушки и виды", "Звук", "Погода и воздух", "Журнал событий"]
)

# --- карта ---------------------------------------------------------------------

with tab_map:
    fig = go.Figure()
    ring = TERRITORY.ring
    fig.add_trace(
        go.Scattermap(
            lon=[p[0] for p in ring],
            lat=[p[1] for p in ring],
            mode="lines",
            line={"width": 2, "color": "#2ca02c"},
            name="Граница (упрощённая)",
        )
    )
    aoi = SETTINGS.section("satellite")["aoi_bbox"]
    fig.add_trace(
        go.Scattermap(
            lon=[aoi[0], aoi[2], aoi[2], aoi[0], aoi[0]],
            lat=[aoi[1], aoi[1], aoi[3], aoi[3], aoi[1]],
            mode="lines",
            line={"width": 1, "color": "#1f77b4"},
            name="Окно спутникового анализа",
        )
    )
    cams = q(
        "SELECT location, AVG(lat) lat, AVG(lon) lon, COUNT(*) n "
        "FROM camera_images GROUP BY location"
    )
    if len(cams):
        fig.add_trace(
            go.Scattermap(
                lon=cams["lon"],
                lat=cams["lat"],
                mode="markers",
                marker={"size": 10, "color": "#9467bd"},
                text=[
                    f"Камера {r.location}: {r.n} кадров (демо-размещение)"
                    for r in cams.itertuples()
                ],
                name="Фотоловушки",
            )
        )
    recs = q(
        "SELECT recorder, AVG(lat) lat, AVG(lon) lon, COUNT(*) n FROM audio_clips GROUP BY recorder"
    )
    if len(recs):
        fig.add_trace(
            go.Scattermap(
                lon=recs["lon"],
                lat=recs["lat"],
                mode="markers",
                marker={"size": 10, "color": "#17becf"},
                text=[f"Регистратор {r.recorder}: {r.n} записей" for r in recs.itertuples()],
                name="Аудиорегистраторы",
            )
        )
    if len(fires):
        fig.add_trace(
            go.Scattermap(
                lon=fires["lon"],
                lat=fires["lat"],
                mode="markers",
                marker={"size": 8, "color": np.where(fires["in_zone"], "#d62728", "#ffbb78")},
                text=[f"{r.acq_ts:%d.%m %H:%M}, FRP {r.frp:.1f} МВт" for r in fires.itertuples()],
                name="Термоточки FIRMS",
            )
        )
    geo_ev = ev.dropna(subset=["lat", "lon"]) if len(ev) else ev
    for level in LEVEL_ORDER:
        part = geo_ev[geo_ev["level"] == level] if len(geo_ev) else geo_ev
        if len(part):
            fig.add_trace(
                go.Scattermap(
                    lon=part["lon"],
                    lat=part["lat"],
                    mode="markers",
                    marker={"size": 14, "color": LEVEL_COLORS[level], "opacity": 0.8},
                    text=[f"{r.title}<br>{r.details}" for r in part.itertuples()],
                    name=f"События: {LEVELS[level]}",
                )
            )
    c = SETTINGS.section("territory")["center"]
    fig.update_layout(
        map={"style": "open-street-map", "center": {"lat": c["lat"], "lon": c["lon"]}, "zoom": 8},
        height=620,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={"x": 0.01, "y": 0.99},
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Точки фотоловушек и аудиорегистраторов размещены условно: демо-наборы "
        "Caltech Camera Traps и ESC-50 записаны не в парке (см. README)."
    )

# --- спутник -------------------------------------------------------------------

with tab_sat:
    pair = satellite_pair()
    if pair is None:
        st.info("Снимков нет. Выполните `ecopulse fetch satellite` и `ecopulse analyze satellite`.")
    else:
        from ecopulse.models.landcover import to_rgb

        b, a = pair["before"], pair["after"]
        d_ndvi = indices.ndvi(b) - indices.ndvi(a)
        drop = np.nan_to_num(d_ndvi) > float(SETTINGS.section("alerts").get("ndvi_drop", 0.2))
        overlay = to_rgb(a).copy()
        overlay[drop] = [255, 0, 0]
        col1, col2, col3 = st.columns(3)
        col1.image(to_rgb(b), caption=f"До: {b['date']}", width="stretch")
        col2.image(to_rgb(a), caption=f"После: {a['date']}", width="stretch")
        col3.image(overlay, caption="Красным — падение NDVI больше порога", width="stretch")

        zones = q("SELECT * FROM change_zones ORDER BY area_ha DESC")
        st.subheader("Зоны изменений")
        if len(zones):
            st.dataframe(zones, hide_index=True, width="stretch")
        else:
            st.write("Существенных изменений растительности не найдено.")

        chips = q("SELECT * FROM landcover_chips")
        st.subheader("Земной покров (ConvNeXt, EuroSAT)")
        if len(chips):
            share = chips.groupby(["period", "label"]).size().reset_index(name="n")
            share["доля"] = share["n"] / share.groupby("period")["n"].transform("sum")
            st.plotly_chart(
                px.bar(
                    share,
                    x="label",
                    y="доля",
                    color="period",
                    barmode="group",
                    labels={"label": "класс"},
                ),
                width="stretch",
            )
            changed = chips.pivot_table(
                index=["row_idx", "col_idx"], columns="period", values="label", aggfunc="first"
            )
            changed = changed.dropna()
            changed = changed[changed["before"] != changed["after"]]
            st.write(f"Фрагментов 640×640 м, сменивших класс: {len(changed)}")
        else:
            st.write("Классификация фрагментов ещё не запускалась (`ecopulse analyze satellite`).")

# --- фотоловушки и виды -------------------------------------------------------

with tab_bio:
    obs = q("SELECT * FROM species_observations")
    if len(obs):
        st.subheader("Встречаемость видов по месяцам (Caltech Camera Traps)")
        mc = monthly_counts(obs)
        top = mc.groupby("species")["n"].sum().nlargest(8).index.tolist()
        chosen = st.multiselect("Виды", sorted(mc["species"].unique()), default=top[:5])
        st.plotly_chart(
            px.line(
                mc[mc["species"].isin(chosen)],
                x="month",
                y="n",
                color="species",
                labels={"month": "месяц", "n": "кадров с видом"},
            ),
            width="stretch",
        )
        alerts = q("SELECT * FROM species_alerts ORDER BY as_of DESC")
        st.subheader("Срабатывания правила «исчезновение вида»")
        st.dataframe(alerts, hide_index=True, width="stretch")

    det = q("""SELECT i.image_id, i.file_path, i.location, i.true_label, d.det_class, d.det_conf,
                  d.species, d.species_conf, d.x1, d.y1, d.x2, d.y2
           FROM camera_images i LEFT JOIN camera_detections d USING (image_id)""")
    st.subheader("Кадры фотоловушек и результаты моделей")
    if det.empty or det["det_class"].isna().all():
        st.info("Модели ещё не запускались: `ecopulse analyze camera` (нужны пакеты [ml]).")
    else:
        per_img = det.groupby("image_id").first().reset_index()
        st.write(
            f"Кадров: {len(per_img)}. "
            f"Пустые по разметке: {int((per_img.true_label == 'empty').sum())}, "
            f"пустые по MegaDetector: {int((per_img.det_class == 'empty').sum())}."
        )
        only = st.selectbox("Показать", ["все", "животные", "люди и транспорт", "пустые"])
        filt = {
            "животные": ["animal"],
            "люди и транспорт": ["person", "vehicle"],
            "пустые": ["empty"],
        }
        ids = (
            per_img["image_id"]
            if only == "все"
            else det[det["det_class"].isin(filt[only])]["image_id"].unique()
        )
        cols = st.columns(4)
        for i, image_id in enumerate(list(ids)[:12]):
            rows = det[det["image_id"] == image_id]
            path = rows["file_path"].iloc[0]
            if not Path(path).exists():
                continue
            img = Image.open(path).convert("RGB")
            img.thumbnail((640, 640))
            draw = ImageDraw.Draw(img)
            labels = []
            for r in rows.dropna(subset=["x1"]).itertuples():
                box = (r.x1 * img.width, r.y1 * img.height, r.x2 * img.width, r.y2 * img.height)
                draw.rectangle(box, outline="red" if r.det_class != "animal" else "lime", width=3)
                name = r.species if r.det_class == "animal" else r.det_class
                labels.append(f"{name} ({r.det_conf:.2f})")
            cols[i % 4].image(
                img,
                width="stretch",
                caption=(
                    f"Разметка: {rows['true_label'].iloc[0]}. "
                    f"Модели: {', '.join(labels) or 'пусто'}"
                ),
            )

# --- звук -----------------------------------------------------------------------

with tab_audio:
    clips = q("SELECT * FROM audio_clips ORDER BY ts")
    adet = q("SELECT * FROM audio_detections")
    if clips.empty:
        st.info("Записей нет: `ecopulse fetch audio`.")
    else:
        if len(adet):
            top = (
                adet.sort_values("score", ascending=False)
                .groupby(["clip_id", "model"])
                .first()
                .reset_index()
                .pivot(index="clip_id", columns="model", values="label")
            )
            table = clips.merge(top, left_on="clip_id", right_index=True, how="left")
        else:
            table = clips
            st.info("Модели ещё не запускались: `ecopulse analyze audio`.")
        st.dataframe(table.drop(columns=["file_path"]), hide_index=True, width="stretch")
        pick = st.selectbox("Прослушать запись", clips["clip_id"])
        st.audio(clips.set_index("clip_id").loc[pick, "file_path"])
        if len(adet):
            st.dataframe(adet[adet["clip_id"] == pick], hide_index=True)

# --- погода и воздух ----------------------------------------------------------

with tab_air:
    anoms = q("SELECT * FROM anomalies")

    def ts_chart(df: pd.DataFrame, cols: list[str], title: str, ts: str = "ts") -> None:
        if df.empty:
            st.write(f"{title}: данных нет.")
            return
        long = df.melt(id_vars=[ts], value_vars=cols, var_name="ряд", value_name="значение")
        fig = px.line(long, x=ts, y="значение", color="ряд", title=title)
        hits = anoms[anoms["series"].isin(cols)] if len(anoms) else anoms
        if len(hits):
            fig.add_trace(
                go.Scatter(
                    x=hits["ts"],
                    y=hits["value"],
                    mode="markers",
                    name="аномалия",
                    marker={"color": "red", "size": 9, "symbol": "x"},
                )
            )
        st.plotly_chart(fig, width="stretch")

    w = q("SELECT * FROM weather_hourly ORDER BY ts")
    if len(w):
        wd = w.set_index("ts").resample("D").mean().reset_index()
        ts_chart(wd, ["temperature_c"], "Температура, °C (суточная, Open-Meteo)")
        ts_chart(wd, ["wind_speed_kmh"], "Ветер, км/ч")
    ts_chart(
        q("SELECT * FROM air_hourly ORDER BY ts"),
        ["pm2_5", "no2"],
        "PM2.5 и NO2 над парком, мкг/м³ (CAMS)",
    )
    k = q("SELECT * FROM air_daily_kaggle ORDER BY date")
    if len(k):
        k = k.rename(columns={"date": "ts"})
        kz = anoms[anoms["series"].str.startswith("kaggle_")].copy() if len(anoms) else anoms
        long = k.melt(
            id_vars=["ts"], value_vars=["pm2_5", "no2"], var_name="ряд", value_name="значение"
        )
        fig = px.line(
            long,
            x="ts",
            y="значение",
            color="ряд",
            title="Kaggle: качество воздуха (исторический ряд)",
        )
        if len(kz):
            fig.add_trace(
                go.Scatter(
                    x=kz["ts"],
                    y=kz["value"],
                    mode="markers",
                    name="аномалия",
                    marker={"color": "red", "size": 8, "symbol": "x"},
                )
            )
        st.plotly_chart(fig, width="stretch")

# --- журнал событий -----------------------------------------------------------

with tab_log:
    if ev.empty:
        st.info("Событий нет.")
    else:
        view = ev.assign(уровень=ev["level"].map(LEVELS))[
            ["ts", "уровень", "title", "details", "status", "event_id"]
        ]
        st.dataframe(view, hide_index=True, width="stretch")
        st.subheader("Обратная связь")
        options = {f"{r.ts:%Y-%m-%d %H:%M} — {r.title}": r.event_id for r in ev.itertuples()}
        chosen = st.selectbox("Событие", list(options))
        b1, b2, b3 = st.columns(3)
        if b1.button("✅ Подтвердить"):
            set_status(options[chosen], "confirmed")
            st.rerun()
        if b2.button("❌ Ложное срабатывание"):
            set_status(options[chosen], "false_alarm")
            st.rerun()
        if b3.button("↩️ Сбросить"):
            set_status(options[chosen], "new")
            st.rerun()
