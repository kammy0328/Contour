"""12/14 (beep c038 f52..f56, the user: "f56 보정된 곳 밝아짐 오류"): a dark spot is darker than the skin on every side of it.
The foot of a shade (the cheek turning away beside the nose) is dark against its lighter side only: filled as a spot,
the shade was lifted as a round light patch."""
import numpy as np
import cv2
import pytest

from contour.retouch import detect as DT


def _skin(h=260, w=320, seed=3):
    rng = np.random.default_rng(seed)
    Y = np.full((h, w), 0.55, np.float32) + cv2.GaussianBlur(rng.normal(0, 0.012, (h, w)).astype(np.float32), (0, 0), 1.0)
    return Y, np.zeros((h, w), np.float32), np.ones((h, w), np.float32)


def _dip(Y, x, y, depth, sig):
    yy, xx = np.mgrid[0:Y.shape[0], 0:Y.shape[1]].astype(np.float32)
    return Y - depth * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))


def _at(m, x, y, r=6):
    return float(m[y - r:y + r + 1, x - r:x + r + 1].max())


def test_a_spot_on_plain_skin_and_on_a_slope_still_counts():
    Y, Cr, sk = _skin()
    xx = np.mgrid[0:Y.shape[0], 0:Y.shape[1]][1].astype(np.float32)
    Y = Y - 0.0006 * (xx - 160)                       # the skin turning away: 0.19 over the picture
    Y = _dip(_dip(Y, 90, 130, 0.07, 3.0), 230, 130, 0.07, 3.0)
    on = DT.spots(Y, Cr, sk, 12.0)["dark"]
    assert _at(on, 90, 130) > 0.8 and _at(on, 230, 130) > 0.8


def test_two_spots_side_by_side_both_count():
    Y, Cr, sk = _skin()
    Y = _dip(_dip(Y, 150, 130, 0.07, 2.5), 162, 130, 0.07, 2.5)
    on = DT.spots(Y, Cr, sk, 12.0)["dark"]
    assert _at(on, 150, 130, 3) > 0.8 and _at(on, 162, 130, 3) > 0.8


def test_the_foot_of_a_shade_is_no_dark_spot(monkeypatch):
    Y, Cr, sk = _skin()
    yy, xx = np.mgrid[0:Y.shape[0], 0:Y.shape[1]].astype(np.float32)
    # a shade's soft edge, bulging round at one place (the dark side reaching into the lit skin as a round tongue)
    edge = 150 + 14 * np.exp(-((yy - 130) ** 2) / (2 * 9.0 ** 2))
    Y = Y * (1 - 0.22 / (1 + np.exp(np.clip((xx - edge) / 5.0, -40, 40))))
    monkeypatch.setattr(DT, "ALL_ROUND", None)
    monkeypatch.setattr(DT, "HOLLOW", None)
    off = DT.spots(Y, Cr, sk, 12.0)["dark"]
    monkeypatch.undo()
    monkeypatch.setattr(DT, "HOLLOW", None)           # the all-round test alone
    on = DT.spots(Y, Cr, sk, 12.0)["dark"]
    box = (slice(100, 160), slice(135, 185))
    assert float(off[box].max()) > 0.3, "the picture does not show the case"
    assert float(on[box].max()) < 0.4 * float(off[box].max())


def test_off_is_as_before(monkeypatch):
    Y, Cr, sk = _skin()
    Y = _dip(Y, 150, 130, 0.07, 3.0)
    on = DT.spots(Y, Cr, sk, 12.0)
    monkeypatch.setattr(DT, "ALL_ROUND", None)
    monkeypatch.setattr(DT, "HOLLOW", None)
    off = DT.spots(Y, Cr, sk, 12.0)
    assert np.array_equal(on["bump"], off["bump"]) and np.array_equal(on["red"], off["red"])
    assert _at(off["dark"], 150, 130) > 0.8


def test_the_deepest_place_of_a_hollow_is_no_dark_spot(monkeypatch):
    # the shade between the nose and the cheek on a turned head: darker than the skin all round it, and the skin goes on
    # getting lighter away from it
    Y, Cr, sk = _skin()
    Y = _dip(Y, 160, 130, 0.06, 13.0)
    monkeypatch.setattr(DT, "HOLLOW", None)
    off = DT.spots(Y, Cr, sk, 12.0)["dark"]
    monkeypatch.undo()
    on = DT.spots(Y, Cr, sk, 12.0)["dark"]
    assert _at(off, 160, 130, 12) > 0.3, "the picture does not show the case"
    assert _at(on, 160, 130, 12) < 0.25 * _at(off, 160, 130, 12)


def test_a_spot_in_a_hollow_still_counts():
    Y, Cr, sk = _skin()
    Y = _dip(_dip(Y, 160, 130, 0.03, 16.0), 160, 130, 0.08, 3.0)
    on = DT.spots(Y, Cr, sk, 12.0)["dark"]
    assert _at(on, 160, 130) > 0.8


def test_a_spot_of_the_largest_size_still_counts():
    Y, Cr, sk = _skin()
    Y = _dip(Y, 160, 130, 0.07, 4.5)                  # about 12 px across
    on = DT.spots(Y, Cr, sk, 12.0)["dark"]
    assert _at(on, 160, 130) > 0.8
