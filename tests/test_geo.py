from ecopulse.geo import haversine_km


def test_haversine_one_degree_latitude():
    # Один градус широты ≈ 111 км.
    assert abs(haversine_km(43, 131, 44, 131) - 111.2) < 0.5


def test_contains(square):
    assert square.contains(43.5, 131.5)
    assert not square.contains(42.5, 131.5)


def test_buffer(square):
    # Точка в ~4 км южнее границы попадает в буфер 5 км, но не в 3 км.
    lat = 43 - 4 / 111.0
    assert square.within_buffer(lat, 131.5, 5)
    assert not square.within_buffer(lat, 131.5, 3)


def test_bbox(square):
    assert square.bbox == (131, 43, 132, 44)
