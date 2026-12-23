"""(12/23, BEEP c087 f32/f34) the large raised spots' own floor and lift fade out on an outline or a shadow's edge, not on a pimple's shade."""
import numpy as np
import cv2

from contour.retouch import engine as E


def _img():
    h, w = 400, 400
    Y = np.full((h, w), 0.55, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    # a pimple on calm skin, lit from the left: a top and a shade side a few levels deep
    Y += 0.03 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 6.0 ** 2))
    Y -= 0.035 * np.exp(-((xx - 110) ** 2 + (yy - 100) ** 2) / (2 * 6.0 ** 2))
    # an outline: skin against a dark background
    Y[:, 300:] = 0.12
    return cv2.GaussianBlur(Y, (0, 0), 2.0)


def test_calm_on_a_pimple_and_off_on_an_outline():
    Y = _img()
    m = np.zeros_like(Y)
    m[85:116, 85:126] = 1.0           # the pimple
    m[185:216, 285:316] = 1.0         # a "spot" the large pass took on the outline
    c = E._big_bump_calm(Y, m, 300.0)
    assert float(c[100, 105]) > 0.95
    assert float(c[200, 300]) < 0.05


def test_off_leaves_the_mask():
    Y = _img()
    m = np.zeros_like(Y)
    assert float(E._big_bump_calm(Y, m, 300.0).min()) == 1.0
