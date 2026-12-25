"""(12/23, LNGSHOT BEEP c038 f43, user: "볼 여드름 안 지워져 있어 오돌토돌한 것도 남아있고") a pimple on a cheek in side light: its lit top and its
shadow are a step as strong as an outline (protected whole before) and its top is wider than the small bumps (never filled)."""
import numpy as np
import cv2
from contour.retouch import detect as DT, engine as E

WF = 300.0


def _cheek(h=360, w=360, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    Y = 0.32 + 0.04 * (xx / w - 0.5) + cv2.GaussianBlur(rng.normal(0, 0.006, (h, w)).astype(np.float32), (0, 0), 0.7)
    Cb = np.full((h, w), -0.03, np.float32)
    Cr = np.full((h, w), 0.05, np.float32)
    m = np.zeros((h, w), np.float32)
    m[20:h - 20, 20:w - 20] = 1.0
    return Y.astype(np.float32), Cb, Cr, m, xx, yy


def _dome(Y, xx, yy, cx, cy, r=7.0, a=0.09):
    # a raised spot lit from the upper left: a bright cap and a dark side
    g = lambda dx, dy: np.exp(-((xx - cx - dx) ** 2 + (yy - cy - dy) ** 2) / (2 * (0.6 * r) ** 2))
    return (Y + a * g(-0.5 * r, -0.5 * r) - a * g(0.5 * r, 0.5 * r)).astype(np.float32)


def test_a_lit_pimple_is_not_protected_as_an_edge_and_an_outline_still_is(monkeypatch):
    Y, Cb, Cr, m, xx, yy = _cheek()
    Y = _dome(Y, xx, yy, 180, 180, r=3.0, a=0.12)
    Y[:, 290:] *= 0.55                                      # a long outline (the cheek against a dark background)
    monkeypatch.setattr(DT, "STEP_MIN_LEN", None)
    p0 = DT.protect(Y, Cb, Cr, m, WF)
    monkeypatch.setattr(DT, "STEP_MIN_LEN", 0.1)
    p1 = DT.protect(Y, Cb, Cr, m, WF)
    assert p0[172:188, 172:188].max() > 0.9, "before: the pimple was protected"
    assert p1[172:188, 172:188].max() < 0.2, "now it is not"
    assert p1[100:260, 287:293].min() > 0.85, "the outline still is"


def test_a_large_lit_pimple_is_filled_and_a_broad_highlight_is_not(monkeypatch):
    Y, Cb, Cr, m, xx, yy = _cheek()
    Y = _dome(Y, xx, yy, 150, 180, r=9.0, a=0.10)
    Y = (Y + 0.06 * np.exp(-((xx - 250) ** 2 + (yy - 120) ** 2) / (2 * 30.0 ** 2))).astype(np.float32)     # a broad highlight, no dark side
    monkeypatch.setattr(E, "FINAL_BUMP_BIG", None)
    r0 = E._final_bumps(Y, m, WF, None, Y)
    monkeypatch.setattr(E, "FINAL_BUMP_BIG", (0.07, 0.065, 0.09, 0.09))
    r1 = E._final_bumps(Y, m, WF, None, Y, big=True)
    assert r0 is None or r0[0][160:200, 130:170].max() < 0.2, "before: too wide for the small bumps"
    assert r1 is not None and r1[0][165:185, 135:160].max() > 0.8, "now the large raised spot is filled"
    assert r1[0][100:140, 230:270].max() < 0.2, "the broad highlight is left"
