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
    SK._TLS.rim = 1.0 - shape              # (engine.NOSE_RIM) here the whole nose is the rim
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


def test_on_the_nose_off_the_rim_the_edge_is_held(monkeypatch):
    """(beep_c087_crease f34) a cast shadow across the bridge: on the nose but off the nostrils' rim, its edge keeps its bands."""
    I, m = _scene(60)
    SK._TLS.wf, SK._TLS.sq, SK._TLS.shape, SK._TLS.rim = 900.0, 1.0, np.zeros_like(I), np.zeros_like(I)
    a = SK.smooth_channel(I.copy(), m, 0.65, 0.3, 20, relative=True)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE", None)
    b = _run(I, m, np.zeros_like(I))
    assert float(np.abs(a - b).max()) < 1e-6


def test_the_hard_edge_threshold_on_the_rim(monkeypatch):
    I, m = _scene(60)
    on = np.zeros_like(I)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE_GRAD", (0.08, 0.18))
    a = _run(I, m, on)
    monkeypatch.setattr(SK, "FS_EDGE_NOSE", None)
    b = _run(I, m, on)
    assert abs(_tex(a) - _tex(b)) < 0.05 * _tex(b)


def test_the_rim_covers_the_nostrils_and_not_the_bridge():
    from contour.retouch import engine as E
    lm = np.full((68, 2), np.nan, np.float64)
    lm[27:31] = [(200, 100 + 30 * i) for i in range(4)]            # the bridge down to the tip (y 100..190)
    lm[31:36] = [(170 + 15 * i, 215) for i in range(5)]            # the nostrils' line (span 60)
    r = E._nose_rim(lm, (400, 400), 1.0, 300.0)
    assert r is not None and r[215, 200] > 0.95 and r[235, 200] > 0.9      # the nostrils and the strip under them
    assert r[215, 245] > 0.5                                              # the wing's base
    assert r[130, 200] < 0.02 and r[160, 200] < 0.05                      # the bridge
