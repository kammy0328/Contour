"""(12/12) FS_EDGE_NOSE: at a light edge on the nose only the bands from FS_EDGE_NOSE on are held; off the nose nothing changes."""
import numpy as np

from contour.retouch import skin as SK


def _scene(k=60):
    rng = np.random.default_rng(3)
    h, w = 260, 420
    x = np.linspace(0, 1, w, dtype=np.float32)[None].repeat(h, 0)
    I = (0.55 - 0.30 / (1.0 + np.exp(-(x - 0.5) * k))).astype(np.float32)        # a light edge down the middle (k 60: hard, a cast shadow; k 14: soft shading)
    bumps = np.zeros((h, w), np.float32)
    for _ in range(500):
        bumps[rng.integers(8, h - 8), rng.integers(8, w - 8)] = 1.0
    import cv2
    I = I + 0.5 * cv2.GaussianBlur(bumps, (0, 0), 2.2)
    return I, np.ones((h, w), np.float32)


def _run(I, m, shape):
    SK._TLS.wf = 900.0
    SK._TLS.sq = 1.0
    SK._TLS.shape = shape
    return SK.smooth_channel(I.copy(), m, 0.65, 0.3, 20, relative=True)


def test_off_the_nose_nothing_changes(monkeypatch):
    I, m = _scene()
    off = np.ones_like(I)                       # the nose hold's map: 1 = not the nose
    a = _run(I, m, off)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE", None)
    b = _run(I, m, off)
    assert float(np.abs(a - b).max()) < 1e-6


def _tex(z):
    import cv2
    return float(np.abs(z - cv2.GaussianBlur(z, (0, 0), 6))[60:200, 195:225].mean())   # the strip on the edge


def test_on_the_nose_the_bumps_at_a_soft_edge_go(monkeypatch):
    I, m = _scene(14)
    on = np.zeros_like(I)                       # all of it the nose
    a = _run(I, m, on)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE", None)
    b = _run(I, m, on)
    assert _tex(a) < 0.8 * _tex(b)


def test_on_the_nose_a_hard_shadow_edge_is_still_held(monkeypatch):
    """(beep_c087_crease f34) a hand's cast shadow across the nose: its edge keeps its bands as off the nose."""
    I, m = _scene(60)
    on = np.zeros_like(I)
    a = _run(I, m, on)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE", None)
    b = _run(I, m, on)
    assert abs(_tex(a) - _tex(b)) < 0.05 * _tex(b)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE", 5)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE_GRAD", None)
    c = _run(I, m, on)
    assert _tex(c) < 0.8 * _tex(b)              # fully released (the first form): the edge's bands went
