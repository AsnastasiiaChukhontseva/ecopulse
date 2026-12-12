"""Тренды встречаемости видов и правило «исчезновение вида».

Идея: если вид регулярно попадал на фотоловушки в этот сезон в прошлые годы,
а за последний месяц его почти нет, это сигнал для проверки (браконьерство,
пожар, смена кормовой базы). Сравниваем с теми же календарными днями прошлых
лет, чтобы не путать исчезновение с сезонной миграцией или спячкой.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd


def shift_years(d: date, years: int) -> date:
    """Сдвинуть дату на ``years`` лет назад; 29 февраля превращается в 28-е."""
    try:
        return d.replace(year=d.year - years)
    except ValueError:
        return d.replace(year=d.year - years, day=28)


def species_drop(
    obs: pd.DataFrame,
    effort: pd.DataFrame,
    as_of: date,
    window_days: int = 30,
    drop_ratio: float = 0.3,
    min_expected: float = 5.0,
    min_years: int = 2,
) -> pd.DataFrame:
    """Сравнить встречаемость вида за последние дни с тем же окном прошлых лет.

    Фотоловушки работают неравномерно (садятся батареи, камеры переносят),
    поэтому сравниваем не абсолютное число встреч, а частоту на
    «камеро-сутки» и только по камерам, работавшим в последнем окне.

    Args:
        obs: ``species_observations`` (date, location, species, n).
        effort: ``camera_effort`` (date, location, n_images) — дни работы камер.
        as_of: дата проверки (обычно «сегодня» или последний день данных).
        min_expected: проверяем вид, только если по прошлым годам ожидалось
            хотя бы столько встреч за окно (иначе выборка слишком мала).
        min_years: сколько прошлых лет с данными нужно для сравнения.

    Returns:
        DataFrame: ``species, recent, expected, ratio, years, alert``.
    """
    cols = ["species", "recent", "expected", "ratio", "years", "alert"]
    empty = pd.DataFrame({c: pd.Series(dtype="bool" if c == "alert" else "object") for c in cols})
    obs = obs.assign(date=pd.to_datetime(obs["date"]).dt.date)
    effort = effort.assign(date=pd.to_datetime(effort["date"]).dt.date)

    def window(df: pd.DataFrame, s: date, e: date) -> pd.DataFrame:
        return df[(df["date"] > s) & (df["date"] <= e)]

    start = as_of - timedelta(days=window_days)
    eff_recent = window(effort, start, as_of)
    if eff_recent.empty:
        return empty
    active = set(eff_recent["location"])  # камеры, работавшие в последнем окне
    camdays_recent = len(eff_recent[["date", "location"]].drop_duplicates())
    recent = window(obs[obs["location"].isin(active)], start, as_of).groupby("species")["n"].sum()

    # Частота встреч на камеро-сутки в том же окне каждого прошлого года.
    rates = []
    for y in sorted({d.year for d in effort["date"]} - {as_of.year}):
        k = as_of.year - y
        s, e = shift_years(start, k), shift_years(as_of, k)
        eff_y = window(effort[effort["location"].isin(active)], s, e)
        camdays = len(eff_y[["date", "location"]].drop_duplicates())
        if camdays == 0:
            continue
        counts = window(obs[obs["location"].isin(active)], s, e).groupby("species")["n"].sum()
        rates.append((counts / camdays).rename(y))
    if not rates:
        return empty

    hist = pd.concat(rates, axis=1).fillna(0)
    res = pd.DataFrame({"expected": (hist.mean(axis=1) * camdays_recent).round(1)})
    res["years"] = hist.shape[1]
    res["recent"] = recent.reindex(res.index).fillna(0).astype(int)
    res["ratio"] = (res["recent"] / res["expected"]).round(2)
    res["alert"] = (
        (res["expected"] >= min_expected)
        & (res["ratio"] < drop_ratio)
        & (res["years"] >= min_years)
    )
    res = res.reset_index().rename(columns={"index": "species"})
    return res[cols].sort_values("ratio", ignore_index=True)


def scan_history(
    obs: pd.DataFrame, effort: pd.DataFrame, freq: str = "MS", **kwargs
) -> pd.DataFrame:
    """Прогнать правило на каждую дату из сетки (по умолчанию — начало месяца).

    Так на исторических данных видно, когда система подняла бы тревогу.

    Returns:
        строки с ``alert = True`` и колонкой ``as_of``.
    """
    dates = pd.to_datetime(effort["date"])
    grid = pd.date_range(dates.min(), dates.max(), freq=freq).date
    hits = []
    for d in grid:
        r = species_drop(obs, effort, d, **kwargs)
        r = r[r["alert"].astype(bool)]
        if not r.empty:
            hits.append(r.assign(as_of=d))
    return pd.concat(hits, ignore_index=True) if hits else pd.DataFrame()


def monthly_counts(obs: pd.DataFrame) -> pd.DataFrame:
    """Число встреч по видам и месяцам — для графика на дашборде."""
    m = obs.assign(month=pd.to_datetime(obs["date"]).dt.to_period("M").dt.to_timestamp())
    return m.groupby(["month", "species"], as_index=False)["n"].sum()
