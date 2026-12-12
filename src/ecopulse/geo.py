"""Простая геометрия без тяжёлых GIS-библиотек: контур территории, буфер, расстояния."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Расстояние по дуге большого круга между двумя точками, км."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def point_in_polygon(lat: float, lon: float, ring: list[list[float]]) -> bool:
    """Проверка «точка внутри многоугольника» методом трассировки луча.

    Args:
        ring: внешний контур в порядке GeoJSON: список ``[lon, lat]``.
    """
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        # Луч идёт вправо от точки; считаем пересечения с рёбрами.
        if (y1 > lat) != (y2 > lat):
            x_cross = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x_cross:
                inside = not inside
    return inside


def distance_to_ring_km(lat: float, lon: float, ring: list[list[float]]) -> float:
    """Приближённое расстояние от точки до границы контура, км.

    Каждое ребро аппроксимируется отрезком в локальной равнопромежуточной проекции.
    Для буфера в несколько километров точность более чем достаточная.
    """
    kx = 111.32 * math.cos(math.radians(lat))  # км в градусе долготы на этой широте
    ky = 110.57  # км в градусе широты
    best = float("inf")
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1], strict=True):
        ax, ay = (x1 - lon) * kx, (y1 - lat) * ky
        bx, by = (x2 - lon) * kx, (y2 - lat) * ky
        dx, dy = bx - ax, by - ay
        seg_len2 = dx * dx + dy * dy
        # Параметр проекции начала координат (самой точки) на отрезок.
        t = 0.0 if seg_len2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg_len2))
        px, py = ax + t * dx, ay + t * dy
        best = min(best, math.hypot(px, py))
    return best


@dataclass
class Territory:
    """Охраняемая территория: имя и внешний контур."""

    name: str
    ring: list[list[float]]

    @classmethod
    def from_geojson(cls, path: str | Path) -> Territory:
        """Взять первый полигон из GeoJSON-файла."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        feature = data["features"][0] if data.get("type") == "FeatureCollection" else data
        geom = feature["geometry"]
        if geom["type"] == "MultiPolygon":
            ring = geom["coordinates"][0][0]
        else:
            ring = geom["coordinates"][0]
        name = feature.get("properties", {}).get("name", "territory")
        return cls(name=name, ring=[list(map(float, p)) for p in ring])

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Охватывающий прямоугольник ``(lon_min, lat_min, lon_max, lat_max)``."""
        lons = [p[0] for p in self.ring]
        lats = [p[1] for p in self.ring]
        return min(lons), min(lats), max(lons), max(lats)

    def contains(self, lat: float, lon: float) -> bool:
        return point_in_polygon(lat, lon, self.ring)

    def within_buffer(self, lat: float, lon: float, buffer_km: float) -> bool:
        """Точка внутри территории или не дальше ``buffer_km`` от её границы."""
        return self.contains(lat, lon) or distance_to_ring_km(lat, lon, self.ring) <= buffer_km
