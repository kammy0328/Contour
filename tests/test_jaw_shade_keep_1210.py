"""12/10 (ZB1_KJW_LIVE 013 / 006, the user: "턱선 음영은 살려") JAW_SHADE_KEEP: along the jaw's line the broad part of the change given back,
the narrow part (bumps, texture) kept; off (None) by default."""
import types

import cv2
import numpy as np

from contour.retouch import engine as E
from test_skin_roi_1205 import _face


def test_band_follows_the_jaw():
    L = _face(300.0, 260.0, 240.0)[:, :2]
    b = E.jaw_band(L, (600, 600), 240.0)
    assert b is not None
    x, y = (int(round(v)) for v in L[8])
    assert b[y + 10, x] > 0.8                       # just under the chin
    nx, ny = (int(round(v)) for v in L[30])
    assert b[ny, nx] < 0.05                          # the nose


def test_broad_given_back_narrow_kept(monkeypatch):
    L = _face(300.0, 260.0, 240.0)[:, :2]
    H = W = 600
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    Y0 = 0.4 + 0.1 * np.clip((yy - L[8][1]) / 40.0, -1, 1)          # the jaw's shading step
    x, y = (int(round(v)) for v in L[8])
    bump = np.zeros_like(Y0)
    cv2.circle(bump, (x + 20, y + 15), 2, 0.05, -1)
    Y0 = Y0 + bump
    Yp = np.full_like(Y0, float(Y0.mean()))                         # the stages flattened the shading and took the bump
    rf = types.SimpleNamespace(jobs=[types.SimpleNamespace(face=np.c_[L, np.ones(68)].astype(np.float32), wf_src=240.0)])
    monkeypatch.setattr(E, "JAW_SHADE_KEEP", {})
    out = E._jaw_shade_keep(Yp, Y0, rf, 1.0)
    # under the chin the shading comes back near the source's, the bump does not
    a = float(abs(out[y + 30, x - 30] - (Y0 - bump)[y + 30, x - 30]))
    assert a < 0.35 * float(abs(Yp[y + 30, x - 30] - (Y0 - bump)[y + 30, x - 30]))
    assert out[y + 15, x + 20] < (Y0 - bump)[y + 15, x + 20] + 0.02
    nx, ny = (int(round(v)) for v in L[30])
    assert out[ny, nx] == Yp[ny, nx]
    assert E.JAW_SHADE_KEEP is not None
    monkeypatch.setattr(E, "JAW_SHADE_KEEP", None)
