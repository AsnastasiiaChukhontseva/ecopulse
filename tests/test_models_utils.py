"""Проверки вспомогательных функций моделей. Сами веса здесь не загружаются."""

import numpy as np
from PIL import Image

from ecopulse.models import sigmoid, softmax
from ecopulse.models.audio import common_name, frame_chunks
from ecopulse.models.camera import crop_box
from ecopulse.models.landcover import iter_chips, to_rgb


def test_activations():
    assert np.isclose(sigmoid(np.array([0.0]))[0], 0.5)
    p = softmax(np.array([[1.0, 2.0, 3.0]]))
    assert np.isclose(p.sum(), 1.0) and p.argmax() == 2


def test_frame_chunks_pads_long_tail_and_drops_short():
    sr = 10
    chunks = frame_chunks(np.ones(sr * 7), sr, 3.0)  # 3 + 3 + хвост 1 с (< половины окна)
    assert [c[0] for c in chunks] == [0.0, 3.0]
    chunks = frame_chunks(np.ones(sr * 8), sr, 3.0)  # хвост 2 с (> половины) дополняется тишиной
    assert len(chunks) == 3 and len(chunks[-1][1]) == 30


def test_common_name():
    assert common_name("Parus major_Great Tit") == "Great Tit (Parus major)"


def test_crop_box_stays_inside_image():
    img = Image.new("RGB", (100, 80))
    crop = crop_box(img, (0, 0, 50, 40), pad=0.5)
    assert crop.size == (75, 60)


def test_chips_and_rgb():
    assert len(list(iter_chips(130, 200, 64))) == 2 * 3
    bands = {b: np.full((4, 4), 0.1, "float32") for b in ("B02", "B03", "B04")}
    bands["B02"][0, 0] = np.nan
    rgb = to_rgb(bands)
    assert rgb.dtype == np.uint8 and rgb[1, 1, 0] == 102 and rgb[0, 0, 2] == 0
