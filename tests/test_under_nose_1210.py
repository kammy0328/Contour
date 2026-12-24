"""12/10 (ZB1_KJW_LIVE 016 / 023: the bumps under the nose stayed) UNDER_NOSE: the skin between the nose's base and the upper lip's top levelled
by the 요철 slider; off (None) by default."""
import types

import cv2
import numpy as np

from contour.retouch import engine as E
from test_skin_roi_1205 import _face as _face0


def _face(cx, cy, w):
    """_face0 with the lips in the 68 points' own order (48 / 54 the corners, 49-53 the upper lip's top, 60-64 its inner edge)."""
    L = _face0(cx, cy, w).copy()
    my = cy + 0.28 * w
    xs = np.linspace(cx - 0.18 * w, cx + 0.18 * w, 7)
    L[48:55, 0], L[48:55, 1] = xs, my - 0.05 * w * np.sin(np.linspace(0, np.pi, 7))
    L[54:60, 0] = xs[::-1][:6]
    L[54:60, 1] = my + 0.06 * w * np.sin(np.linspace(0, np.pi, 7))[:6]
    xi = np.linspace(cx - 0.15 * w, cx + 0.15 * w, 5)
    L[60:65, 0], L[60:65, 1] = xi, my - 0.01 * w * np.sin(np.linspace(0, np.pi, 5))
    L[65:68, 0], L[65:68, 1] = xi[1:4][::-1], my + 0.01 * w
    return L


def test_zone_lies_between_the_nose_and_the_lip():
    L = _face(300.0, 300.0, 240.0)[:, :2]
    z = E.under_nose_zone(L, (600, 600), 240.0)
    assert z is not None and z.max() > 0.9
    sub = L[33] + 0.5 * (L[51] - L[33])                      # between the nose's base and the lip's top
    assert z[int(round(sub[1])), int(round(sub[0]))] > 0.8
    assert z[int(round(L[30][1])), int(round(L[30][0]))] < 0.05          # the nose
    lip = L[[50, 51, 52, 61, 62, 63]].mean(0)
    assert z[int(round(lip[1])), int(round(lip[0]))] < 0.05             # the upper lip's red
    assert z[int(round(L[57][1])), int(round(L[57][0]))] < 0.05          # the lower lip
    assert z[int(round(L[8][1])) - 5, int(round(L[8][0]))] < 0.05        # the chin


def _job(L, v):
    return types.SimpleNamespace(face=np.c_[L, np.ones(68, np.float32)].astype(np.float32), masks={}, v=v)


def test_bumps_there_levelled_and_off_by_default(monkeypatch):
    rs = np.random.RandomState(5)
    L = _face(300.0, 300.0, 240.0)[:, :2]
    Y = np.full((600, 600), 0.5, np.float32)
    pts = []
    sub = L[33] + 0.5 * (L[51] - L[33])
    for i in range(12):
        x, y = int(sub[0] + rs.randint(-25, 25)), int(sub[1] + rs.randint(-6, 6))
        cv2.circle(Y, (x, y), 1, 0.56, -1)
        pts.append((x, y))
    Y += rs.normal(0, 0.002, Y.shape).astype(np.float32)
    M = lambda m, sh: m
    assert E.UNDER_NOSE is None
    monkeypatch.setattr(E, "UNDER_NOSE", {"philtrum": None})        # (the bumps here lie on the groove, held since 12/24)
    j = _job(L, {"bumps": 1.0})
    out = E._under_nose(Y, j, Y.shape, 1.0, 240.0, 1.0, M)
    bump = lambda a: float(np.mean([a[y, x] for x, y in pts]) - 0.5)
    assert bump(out) < 0.5 * bump(Y)
    far = (50, 50)
    assert out[far[1], far[0]] == Y[far[1], far[0]]
    assert np.array_equal(out[:150], Y[:150])


def test_philtrum_kept_bumps_taken():
    """(12/24, ZB1 016 / 039) the groove from the nose's base to the lip's bow is the lip's shape: left, the bumps beside it taken"""
    import types
    wf = 1000.0
    L = np.zeros((68, 2), np.float32)
    L[27:31] = [(500, 200), (500, 240), (500, 280), (500, 320)]
    L[31:36] = [(420, 340), (460, 350), (500, 355), (540, 350), (580, 340)]
    L[48:55] = [(340, 480), (400, 465), (460, 455), (500, 460), (540, 455), (600, 465), (660, 480)]
    L[60:65] = [(360, 485), (440, 485), (500, 487), (560, 485), (640, 485)]
    Y = np.full((700, 1000), 0.5, np.float32)
    cv2.line(Y, (500, 365), (500, 440), 0.45, 9)           # the groove
    cv2.circle(Y, (400, 410), 4, 0.55, -1)                 # a bump beside it
    Y = cv2.GaussianBlur(Y, (0, 0), 1.5)
    job = types.SimpleNamespace(face=L, masks={})
    old = E.UNDER_NOSE
    try:
        E.UNDER_NOSE = {}
        a = E._under_nose(Y, job, Y.shape, 1.0, wf, 1.0, None)
        E.UNDER_NOSE = {"philtrum": None}
        b = E._under_nose(Y, job, Y.shape, 1.0, wf, 1.0, None)
    finally:
        E.UNDER_NOSE = old
    assert abs(float(a[400, 500] - Y[400, 500])) < 0.006 < 0.02 < abs(float(b[400, 500] - Y[400, 500]))
    assert float(Y[410, 400] - a[410, 400]) > 0.02
