"""(12/30, 1.39.3, BEEP c024 p1) The neck's band ends at sure shoulders however near the chin they are, on a face seen from the front. Before,
shoulders nearer than a quarter of the face width under the chin were taken for no shoulders and the band ran its whole length, onto a pink
hoodie the skin's colour takes: the neck's stages flattened the cloth's folds, up to 20 levels."""
import numpy as np
import pytest

from contour.retouch import engine as RE
from contour.track import skeleton as S


def _face(h=640, w=520):
    lm = np.zeros((68, 3), np.float32)
    for i in range(17):                                   # jaw from (160,150) round the chin (260,290) to (360,150): 200 px wide
        a = np.pi * i / 16
        lm[i, :2] = (260 - 100 * np.cos(a), 150 + 140 * np.sin(a))
    lm[17:27, :2] = [(180 + 18 * k, 120) for k in range(10)]
    lm[27:, 0] = 260
    lm[27:, 1] = np.linspace(140, 260, 41)
    lm[36:42, :2] = [(205 + 6 * k, 150) for k in range(6)]
    lm[42:48, :2] = [(285 + 6 * k, 150) for k in range(6)]
    return lm, (h, w)


def _kp(d_px: float, conf: float = 0.9, half: float = 200.0):
    """shoulders `half` either side of the face's middle, d_px under the chin (y 290)"""
    kp = np.full((17, 3), np.nan, np.float32)
    kp[S.L_SH] = (260 + half, 290 + d_px, conf)
    kp[S.R_SH] = (260 - half, 290 + d_px, conf)
    return kp


def _mask(kp):
    lm, shape = _face()
    return RE.neck_mask(lm, kp, None, shape, 1.0, 1.0, np.ones(shape, np.float32), None, 1.5, None, None, None, _off=(0, 0, None))


def _reach(m) -> float:
    """how far under the chin (y 290) the mask goes, in face widths (200 px)"""
    ys = np.flatnonzero((m > 0.5).any(1))
    return (float(ys.max()) - 290.0) / 200.0 if ys.size else 0.0


def test_the_band_ends_at_sure_shoulders_near_the_chin():
    far = _reach(_mask(None))
    assert far > 0.65                                    # no shoulders: three quarters of a face width, as ever
    near = _reach(_mask(_kp(0.15 * 200)))                 # sure shoulders 0.15 face widths under the chin (c024 p1: 0.15 to 0.18)
    assert near < 0.30, near
    assert _reach(_mask(_kp(0.0))) < 0.20                 # the chin at the shoulders' height: the skin right under the jaw only
    # no shorter than the strip under the jaw
    assert (_mask(_kp(-0.3 * 200)) > 0.5).sum() > 200


def test_as_before_where_the_shoulders_say_little(monkeypatch):
    far = _reach(_mask(None))
    assert abs(_reach(_mask(_kp(0.15 * 200, conf=0.4))) - far) < 0.02          # not sure of them
    assert abs(_reach(_mask(_kp(0.15 * 200, half=80.0))) - far) < 0.02          # too near each other to be shoulders
    assert abs(_reach(_mask(_kp(-0.7 * 200))) - far) < 0.02                     # far above the chin: no shoulders for this
    a = _mask(_kp(0.40 * 200))                                                  # where a neck would end: the rule there was (1.19), unchanged
    monkeypatch.setattr(RE, "NECK_SHOULDERS_NEAR", None)
    assert np.array_equal(a, _mask(_kp(0.40 * 200)))
    assert abs(_reach(_mask(_kp(0.15 * 200))) - far) < 0.02                     # switched off: the whole length again


def test_a_turned_face_is_as_before(monkeypatch):
    """the neck of a face turned to a side lies behind the jaw, and its band is moved there (NECK_TURN): not cut by this rule"""
    monkeypatch.setattr(RE, "face_turn", lambda lm: 0.5)
    on = _mask(_kp(0.15 * 200))
    monkeypatch.setattr(RE, "NECK_SHOULDERS_NEAR", None)
    assert np.array_equal(on, _mask(_kp(0.15 * 200)))
