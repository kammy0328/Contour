"""NOSE_SHADE_KEEP (12/08, IZNA IWALY 1207 SEBI_#2): the shade beside the nose wings keeps its shape, the broad tone and the fine texture work stay."""
import numpy as np
import cv2

from contour.retouch import engine as RE


class _J:
    def __init__(self, L):
        self.face = L
        self.wf_src = float(np.hypot(*(L[16, :2] - L[0, :2])))


def _face(w=400.0, cx=300.0, cy=300.0):
    L = np.full((68, 3), np.nan, np.float32)
    L[0, :2] = [cx - w / 2, cy]
    L[16, :2] = [cx + w / 2, cy]
    L[33, :2] = [cx, cy + 40]
    L[31, :2] = [cx - 30, cy + 35]
    L[35, :2] = [cx + 30, cy + 35]
    return L


def _run(Y, Y_in, L):
    w = RE._nose_shade_zone(_J(L), Y.shape, 1.0)
    return Y - w * RE._shade_band(Y - Y_in, w, float(np.hypot(*(L[16, :2] - L[0, :2])))), w


def test_off_by_default():
    assert RE.NOSE_SHADE_KEEP is None


def test_shade_kept_tone_kept(monkeypatch):
    monkeypatch.setattr(RE, "NOSE_SHADE_KEEP", (0.035, 0.075, 0.003, 0.06))
    L = _face()
    h, w = 600, 600
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # the shade beside the left wing: a dark crescent-like blob 10 px wide
    c = L[31, :2] + (L[31, :2] - L[33, :2]) / np.hypot(*(L[31, :2] - L[33, :2])) * 14
    shade = -0.06 * np.exp(-(((xx - c[0]) / 5.0) ** 2 + ((yy - c[1]) / 12.0) ** 2))
    Y_in = (0.5 + shade).astype(np.float32)
    # the stages: the shade lifted away, the whole face 0.01 brighter
    Y = (0.51 + 0.0 * shade).astype(np.float32)
    out, wz = _run(Y, Y_in, L)
    i, j = int(round(c[1])), int(round(c[0]))
    # the shade's depth against its surroundings is back (within 20 %)
    depth_in = Y_in[i, j] - Y_in[i, j + 40]
    depth_out = out[i, j] - out[i, j + 40]
    assert abs(depth_out - depth_in) < 0.2 * abs(depth_in)
    # the broad tone stays: far from the zone nothing changes, and inside the zone the mean level keeps the +0.01
    assert np.allclose(out[50:100, 50:100], Y[50:100, 50:100])
    assert abs(float(out[i - 60:i + 60, j - 60:j + 60].mean() - Y_in[i - 60:i + 60, j - 60:j + 60].mean()) - 0.01) < 0.004


def test_fine_texture_work_stays(monkeypatch):
    monkeypatch.setattr(RE, "NOSE_SHADE_KEEP", (0.035, 0.075, 0.003, 0.06))
    L = _face()
    rng = np.random.default_rng(0)
    Y_in = (0.5 + 0.01 * rng.standard_normal((600, 600))).astype(np.float32)
    Y = cv2.GaussianBlur(Y_in, (0, 0), 1.5)          # a texture smoothing
    out, wz = _run(Y, Y_in, L)
    sel = wz > 0.9
    hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 3)
    # the smoothed texture is not given back to the source's grain (most of the fine change stays)
    assert hp(out)[sel].std() < 0.6 * hp(Y_in)[sel].std()
