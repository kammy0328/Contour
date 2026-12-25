"""(12/24, BEEP c038 / c087 / c023) the large raised spots' own floor and lift: on a pimple, not on an outline nor a soft shadow's edge."""
import cv2
import numpy as np

from contour.retouch import engine as E

WF = 300.0


def _img():
    yy, xx = np.mgrid[0:500, 0:700].astype(np.float32)
    Y = 0.45 + 0.0003 * (xx - 350)                                                     # a cheek under side light
    Y += 0.05 * np.exp(-((xx - 120) ** 2 + (yy - 120) ** 2) / (2 * 2.5 ** 2))          # a pimple: its top
    Y -= 0.05 * np.exp(-((xx - 126) ** 2 + (yy - 122) ** 2) / (2 * 2.5 ** 2))          # and its shade
    Y -= 0.15 / (1 + np.exp(-(xx - 350) / 8.0)) * (yy > 250)                           # a soft shadow's edge
    Y = np.where(xx > 600, 0.10, Y)                                                    # an outline against a dark background
    return cv2.GaussianBlur(Y.astype(np.float32), (0, 0), 1.0)


def _disc(m, x, y, r):
    cv2.circle(m, (x, y), r, 1.0, -1)


def test_pimple_yes_edges_no():
    Y = _img(); m = np.zeros_like(Y)
    _disc(m, 122, 121, 24); _disc(m, 350, 380, 24); _disc(m, 600, 120, 20)
    f = E._big_bump_fine(Y, m, WF)
    assert f[121, 122] == 1.0
    assert f[380, 350] == 0.0
    assert f[120, 600] == 0.0
    assert f[121, 200] == 0.0


def test_empty_mask():
    Y = _img()
    assert float(E._big_bump_fine(Y, np.zeros_like(Y), WF).max()) == 0.0
