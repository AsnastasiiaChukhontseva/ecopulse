"""Поиск аномалий во временных рядах (погода, качество воздуха).

Два взаимодополняющих метода:

* **Робастный z-score** относительно скользящей медианы. Хорошо ловит
  одиночные выбросы на фоне сезонного хода и объясним: «значение на N
  медианных отклонений выше обычного для этих дней».
* **Isolation Forest** (scikit-learn) по нескольким признакам сразу.
  Находит необычные сочетания (например, высокий PM2.5 при сильном ветре),
  которые по каждому признаку отдельно выглядят нормально.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# Коэффициент приводит MAD к масштабу стандартного отклонения для нормального распределения.
MAD_TO_STD = 1.4826


def robust_zscore(series: pd.Series, window: int = 30, min_periods: int = 10) -> pd.Series:
    """Отклонение от скользящей медианы в единицах MAD.

    Окно центрировано, поэтому медиана описывает «обычный» уровень вокруг
    точки, а сама точка на неё почти не влияет.
    """
    med = series.rolling(window, center=True, min_periods=min_periods).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=min_periods).median()
    # Если ряд почти постоянный, MAD = 0; подставляем малое число, чтобы не делить на ноль.
    scale = (MAD_TO_STD * mad).replace(0, np.nan).fillna(series.std() or 1.0)
    return (series - med) / scale


def zscore_anomalies(
    df: pd.DataFrame, ts_col: str, value_cols: list[str], threshold: float = 4.0, window: int = 30
) -> pd.DataFrame:
    """Точки, где |z| > ``threshold``, по каждой колонке отдельно.

    Returns:
        DataFrame со схемой таблицы ``anomalies``.
    """
    out = []
    for col in value_cols:
        s = df.set_index(ts_col)[col].astype(float)
        z = robust_zscore(s, window=window)
        hits = z[z.abs() > threshold]
        out.append(
            pd.DataFrame(
                {
                    "series": col,
                    "ts": hits.index,
                    "value": s.loc[hits.index].values,
                    "score": hits.values,
                    "method": "robust_z",
                }
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def isolation_forest_anomalies(
    df: pd.DataFrame,
    ts_col: str,
    feature_cols: list[str],
    contamination: float = 0.01,
    series_name: str = "multivariate",
    random_state: int = 42,
) -> pd.DataFrame:
    """Многомерные аномалии методом Isolation Forest.

    Args:
        contamination: ожидаемая доля аномалий (1% — консервативно, чтобы
            не заваливать эколога ложными тревогами).

    Returns:
        DataFrame со схемой ``anomalies``; ``value`` — значение первой колонки,
        ``score`` — оценка аномальности (чем больше, тем необычнее).
    """
    data = df[[ts_col, *feature_cols]].dropna()
    if len(data) < 20:  # на слишком коротком ряду метод бессмыслен
        return pd.DataFrame(columns=["series", "ts", "value", "score", "method"])
    x = data[feature_cols].to_numpy(dtype=float)
    # Стандартизация, чтобы признаки разного масштаба весили одинаково.
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9)
    model = IsolationForest(contamination=contamination, random_state=random_state)
    flags = model.fit_predict(x)  # -1 — аномалия
    scores = -model.score_samples(x)
    hit = flags == -1
    return pd.DataFrame(
        {
            "series": series_name,
            "ts": data.loc[hit, ts_col].values,
            "value": data.loc[hit, feature_cols[0]].values,
            "score": scores[hit],
            "method": "isolation_forest",
        }
    )


def daily(df: pd.DataFrame, ts_col: str = "ts") -> pd.DataFrame:
    """Почасовой ряд → суточные средние (для погодных аномалий шум часов не нужен)."""
    return df.set_index(ts_col).resample("D").mean(numeric_only=True).reset_index()
