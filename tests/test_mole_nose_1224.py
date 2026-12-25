"""(12/24, ILLIT c053) a shallow mole on the nose is a mole (FINAL_MOLE_NOSE), the same depth anywhere else is not."""
import cv2
import numpy as np

from contour.retouch import engine as E


def _pic(depth, red=0.0):
    Y = np.full((300, 300), 0.6, np.float32)
    Cr = np.zeros_like(Y)
    m = np.zeros_like(Y)
    cv2.circle(m, (150, 150), 3, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    return Y - depth * m, Cr + red * m


def test_shallow_mole_soft_by_depth():
    reg = np.ones((300, 300), np.float32)
    top = []
    for depth in (0.02, 0.05, 0.07):
        Y, Cr = _pic(depth)
        assert E._final_moles(Y, Cr, reg, 300.0) is None            # too shallow anywhere else
        m = E._final_moles(Y, Cr, reg, 300.0, depth=E.FINAL_MOLE_NOSE, soft=True)
        top.append(0.0 if m is None else float(m[150, 150]))
    assert top[0] == 0.0 and top[0] < top[1] < top[2] and top[2] > 0.9


def test_red_spot_is_no_mole():
    Y, Cr = _pic(0.07, red=0.05)
    assert E._final_moles(Y, Cr, np.ones((300, 300), np.float32), 300.0, depth=E.FINAL_MOLE_NOSE, soft=True) is None


def test_a_neutral_mole_counts_shallower():
    """(12/25, ILLIT c012) drawn out by motion to 0.11 deep: kept when it is not redder than the skin (FINAL_MOLE_SURE), a red one of that depth not"""
    reg, (a, b, red) = np.ones((300, 300), np.float32), E.FINAL_MOLE_SURE
    Y, Cr = _pic(0.075, red=-0.02)
    assert E._final_moles(Y, Cr, reg, 300.0, depth=(a, b), soft=True, red=red) is not None
    Y, Cr = _pic(0.075, red=0.01)
    assert E._final_moles(Y, Cr, reg, 300.0, depth=(a, b), soft=True, red=red) is None
