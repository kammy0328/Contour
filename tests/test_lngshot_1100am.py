"""The user's own work of 11/29 1100AM on our version 8 (LNGSHOT BEEP BEEP), as rules the project's renders switch on (CONTOUR_ENGINE_CONST); the
engine's defaults stay as they were (2611 IWALY wants its moles and noses given back):

  - CONTOUR_ENGINE_CONST: a project's own constants, set when the engine is imported.
  - FINAL_MOLE_K / FINAL_MOLE_CAP: a mole is measured with a top-hat as wide as it is (c038 f9's mole, 0.04 of the face, measured shallower than a
    pimple's mark at 0.03), and what the stages lightened it by is capped instead of given back whole (the user took 28 levels down to 19).
  - FOLD_HEAL_KEEP_DARK / FOLD_HEAL_KEEP_EDGE / FOLD_HEAL_DEEP: the crease heal's guards loosened (the user healed c087's and c023's sharp creases whole)
    and a nostril held by its own darkness (c023 f13's nostril, seen from below, lay outside the nose landmarks' hull)."""
import json
import os

import numpy as np
import cv2

from contour.retouch import engine as RE


def _lm(cx=300.0, cy=260.0, w=240.0):
    """68 landmarks of a frontal face w wide, with a nose whose wings stand apart (the heal asks for a plausible nose)"""
    lm = np.zeros((68, 3), np.float32)
    for i in range(17):
        a = np.pi * i / 16
        lm[i, :2] = (cx - 0.5 * w * np.cos(a), cy + 0.7 * w * np.sin(a) - 0.05 * w)
    lm[17:27, :2] = [(cx - 0.4 * w + 0.08 * w * k, cy - 0.3 * w) for k in range(10)]
    lm[27:31, 0] = cx
    lm[27:31, 1] = np.linspace(cy - 0.25 * w, cy, 4)
    lm[31:36, 0] = np.linspace(cx - 0.12 * w, cx + 0.12 * w, 5)
    lm[31:36, 1] = [cy + 0.08 * w, cy + 0.095 * w, cy + 0.1 * w, cy + 0.095 * w, cy + 0.08 * w]
    lm[36:48, :2] = [(cx + (-0.25 if k < 6 else 0.25) * w + 0.02 * w * (k % 6), cy - 0.15 * w) for k in range(12)]
    ang = np.linspace(np.pi, 3 * np.pi, 13)[:-1]
    lm[48:60, :2] = np.c_[cx + 0.18 * w * np.cos(ang), cy + 0.3 * w + 0.06 * w * np.sin(ang)]
    ang2 = np.linspace(np.pi, 3 * np.pi, 9)[:-1]
    lm[60:68, :2] = np.c_[cx + 0.12 * w * np.cos(ang2), cy + 0.3 * w + 0.02 * w * np.sin(ang2)]
    return lm


# --------------------------------------------------------------------------- CONTOUR_ENGINE_CONST

def test_a_projects_constants_come_from_the_environment():
    keep = {k: getattr(RE, k) for k in ("MOLE_KEEP", "SPOT_FULL")}
    keep_sk = RE.SK.NOSTRIL_RX
    old = os.environ.get("CONTOUR_ENGINE_CONST")
    try:
        os.environ["CONTOUR_ENGINE_CONST"] = json.dumps({"MOLE_KEEP": 0.0, "SPOT_FULL": [0.25, 0.55], "SK.NOSTRIL_RX": 0.5,
                                                         "NO_SUCH_THING": 1, "lower": 2, "_env_consts": 3})
        done = RE._env_consts()
        assert RE.MOLE_KEEP == 0.0 and RE.SPOT_FULL == (0.25, 0.55), "a list becomes the tuple the engine's constants are"
        assert RE.SK.NOSTRIL_RX == 0.5
        assert set(done) == {"MOLE_KEEP", "SPOT_FULL", "SK.NOSTRIL_RX"}, "only the modules' own constants"
        os.environ["CONTOUR_ENGINE_CONST"] = "not json"
        assert RE._env_consts() == {}
    finally:
        for k, v in keep.items():
            setattr(RE, k, v)
        RE.SK.NOSTRIL_RX = keep_sk
        if old is None:
            os.environ.pop("CONTOUR_ENGINE_CONST", None)
        else:
            os.environ["CONTOUR_ENGINE_CONST"] = old


# --------------------------------------------------------------------------- the moles

def _spots(wf=345.0, n=360):
    """skin 0.6, a mole (sigma 0.016 of the face, 45 % dark at its core: measured 0.18 at a top-hat of 0.03 of the face and 0.31 at 0.045, as c038 f9's)
    and a pimple's mark (sigma 0.007, 24 %: 0.19 and 0.21, as f56's), far apart"""
    Y0 = np.full((n, n), 0.6, np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    for (cx, cy), sg, dp in (((110, 180), 0.016 * wf, 0.45), ((250, 180), 0.007 * wf, 0.24)):
        Y0 -= dp * 0.6 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg ** 2))
    return Y0.astype(np.float32), np.ones((n, n), np.float32)


def test_a_mole_is_measured_with_a_top_hat_as_wide_as_it_is():
    Y0, reg = _spots()
    Cr0 = np.zeros_like(Y0)
    m = RE._final_moles(Y0, Cr0, reg, 345.0)
    assert m is not None and m[180, 110] > 0.5 and m[180, 250] > 0.5, "as before: both taken for moles"
    keep = (RE.FINAL_MOLE_K, RE.FINAL_MOLE_SIZE, RE.FINAL_MOLE_DEPTH)
    try:
        RE.FINAL_MOLE_K, RE.FINAL_MOLE_SIZE, RE.FINAL_MOLE_DEPTH = 0.045, 0.06, (0.09, 0.26)
        m = RE._final_moles(Y0, Cr0, reg, 345.0)
        assert m is not None and m[180, 110] > 0.5, "the mole"
        assert m[180, 250] < 0.05, "the pimple's mark is no mole"
    finally:
        RE.FINAL_MOLE_K, RE.FINAL_MOLE_SIZE, RE.FINAL_MOLE_DEPTH = keep


class _Job:
    def __init__(self, lm, skin, wf):
        self.face = lm
        self.masks = {"skin": skin}
        self.v = {}
        self.wf_src = wf
        self.scale = wf
        self.turn = None
        self.slip = None


class _RF:
    def __init__(self, jobs):
        self.jobs = jobs


def _M(m, shape):
    m = np.asarray(m, np.float32)
    return m if m.shape == tuple(shape) else cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def test_a_moles_lightening_is_capped_not_given_back_whole():
    wf = 345.0
    Y0, reg = _spots(wf)
    Cb0, Cr0 = np.zeros_like(Y0), np.full_like(Y0, 0.02)
    Cr0[165:196, 95:126] = 0.03                                             # the mole's own colour
    lm = _lm(180.0, 120.0, 240.0)
    lm[:, :2] += 1000.0                                                     # the face's features far off this picture: the moles alone count
    rf = _RF([_Job(lm, reg, wf)])
    Y = np.full_like(Y0, 0.6)                                               # every stage filled both
    Cb, Cr = np.zeros_like(Y0), np.full_like(Y0, 0.02)
    keep = {k: getattr(RE, k) for k in ("FINAL_NOSE", "FINAL_CHIN", "FINAL_BUMP", "FINAL_NASO", "FINAL_MOLE", "FINAL_MOLE_CAP", "FINAL_MOLE_K",
                                        "FINAL_MOLE_SIZE", "FINAL_MOLE_DEPTH", "NECK_STRAND")}
    try:
        RE.FINAL_NOSE = RE.FINAL_CHIN = RE.FINAL_BUMP = RE.FINAL_NASO = 0.0
        RE.FINAL_MOLE, RE.NECK_STRAND = 1.0, None
        Yw, _, _ = RE._final_pass(Y.copy(), Cb.copy(), Cr.copy(), Y0, Cb0, Cr0, rf, 1.0, _M)
        assert abs(float(Yw[180, 110] - Y0[180, 110])) < 0.01, "as before: the mole given back whole"
        RE.FINAL_MOLE_CAP, RE.FINAL_MOLE_K, RE.FINAL_MOLE_SIZE, RE.FINAL_MOLE_DEPTH = 0.04, 0.045, 0.06, (0.09, 0.26)
        Yc, _, Crc = RE._final_pass(Y.copy(), Cb.copy(), Cr.copy(), Y0, Cb0, Cr0, rf, 1.0, _M)
        lift = float(Yc[180, 110] - Y0[180, 110])
        assert 0.025 < lift < 0.045, "lightened by about the cap: %.3f" % lift
        assert float(Yc[180, 110]) < 0.6 - 0.1, "the mole stays, fainter"
        assert 0.02 < float(Crc[180, 110]) < 0.03, "its colour partly given back"
        assert abs(float(Yc[180, 250]) - 0.6) < 0.01, "the pimple's mark stays filled"
    finally:
        for k, v in keep.items():
            setattr(RE, k, v)


# --------------------------------------------------------------------------- the crease heal

def _crease(w=240.0, n=560):
    """a face's skin (0.62) with a sharp crease (3 px, 0.16 darker) down from beside the left wing towards the mouth's corner, its band, and a soft
    nostril (half as dark as the skin at its core) beside the crease, outside the nose landmarks' hull (a nostril seen from below, c023 f13)"""
    lm = _lm(280.0, 220.0, w)
    a, b, nos = (244, 234), (220, 292), (228, 262)
    band = np.zeros((n, n), np.float32)
    cv2.line(band, a, b, 1.0, int(0.06 * w), cv2.LINE_AA)
    band = cv2.GaussianBlur(band, (0, 0), 4)
    N = np.zeros((n, n), np.float32)
    cv2.ellipse(N, nos, (7, 4), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    N = cv2.GaussianBlur(N, (0, 0), 3.0)
    C = np.zeros((n, n), np.float32)
    cv2.line(C, a, b, 1.0, 3, cv2.LINE_AA)
    C = cv2.GaussianBlur(C, (0, 0), 0.8)
    Y = (0.62 - 0.5 * N - 0.16 * C).astype(np.float32)
    rim = (N > 0.05) & (N < 0.6)
    away = np.zeros((n, n), np.uint8)
    cv2.line(away, a, b, 255, 9)
    rim &= away == 0
    mid = (int(round(a[0] + 0.85 * (b[0] - a[0]))), int(round(a[1] + 0.85 * (b[1] - a[1]))))      # down the crease, away from the nostril
    return Y, band, lm, mid, rim


def _heal(Y, band, lm, w=240.0):
    Cb, Cr = np.zeros_like(Y), np.zeros_like(Y)
    Yh, _, _ = RE._fold_heal(Y.copy(), Cb, Cr, Y.copy(), band, lm[:, :2], w, 1.0)
    return Yh


def test_a_sharp_crease_is_healed_when_the_guards_are_loosened():
    Y, band, lm, mid, rim = _crease()
    x, y = mid
    depth = 0.62 - float(Y[y - 2:y + 3, x - 2:x + 3].min())
    Yd = _heal(Y, band, lm)
    lift_d = float((Yd - Y)[y - 3:y + 4, x - 3:x + 4].max())
    keep = (RE.FOLD_HEAL_KEEP_DARK, RE.FOLD_HEAL_KEEP_EDGE, RE.FOLD_HEAL_DEEP)
    try:
        RE.FOLD_HEAL_KEEP_DARK, RE.FOLD_HEAL_KEEP_EDGE = 0.32, (0.7, 1.0)
        Yl = _heal(Y, band, lm)
        lift_l = float((Yl - Y)[y - 3:y + 4, x - 3:x + 4].max())
        assert lift_d < 0.35 * depth, "as before: the sharp line kept (%.3f of %.3f)" % (lift_d, depth)
        assert lift_l > 0.5 * depth, "loosened: healed (%.3f of %.3f)" % (lift_l, depth)
        assert float((Yl - Y)[rim].max()) > 0.06, "(without the deep hold the nostril's rim was lifted)"
        RE.FOLD_HEAL_DEEP = (0.5, 0.65, 0.1, 0.02)
        Yn = _heal(Y, band, lm)
        assert float((Yn - Y)[rim].max()) < 0.03, "the nostril and its rim held: %.3f" % float((Yn - Y)[rim].max())
        assert float((Yn - Y)[y - 3:y + 4, x - 3:x + 4].max()) > 0.5 * depth, "the crease still healed"
    finally:
        RE.FOLD_HEAL_KEEP_DARK, RE.FOLD_HEAL_KEEP_EDGE, RE.FOLD_HEAL_DEEP = keep


def test_the_nose_wings_outline_keeps_its_guard():
    """(FOLD_HEAL_NOSE_GUARD) with the guards loosened, a sharp dark line round the wing is lifted like a crease; on the nose's area the first guards hold it"""
    w, n = 240.0, 560
    lm = _lm(280.0, 220.0, w)
    Y = np.full((n, n), 0.62, np.float32)
    wx, wy = int(lm[31, 0]), int(lm[31, 1])
    cv2.ellipse(Y, (wx + 4, wy - 4), (14, 12), 0, 100, 260, 0.44, 3, cv2.LINE_AA)       # the wing's outline, just outside landmark 31
    Y = cv2.GaussianBlur(Y, (0, 0), 0.8)
    band = np.zeros((n, n), np.float32)
    cv2.line(band, (wx - 10, wy - 10), (int(lm[48, 0]) - 10, int(lm[48, 1])), 1.0, int(0.08 * w), cv2.LINE_AA)
    band = cv2.GaussianBlur(band, (0, 0), 4)
    out = np.zeros((n, n), np.uint8)
    cv2.ellipse(out, (wx + 4, wy - 4), (14, 12), 0, 100, 260, 255, 3)
    on = out > 0
    keep = (RE.FOLD_HEAL_KEEP_DARK, RE.FOLD_HEAL_KEEP_EDGE, RE.FOLD_HEAL_NOSE_GUARD, RE.FOLD_HEAL_GROW)
    try:
        RE.FOLD_HEAL_KEEP_DARK, RE.FOLD_HEAL_KEEP_EDGE, RE.FOLD_HEAL_GROW = 0.32, (0.7, 1.0), 0.10
        lift_loose = float((_heal(Y, band, lm) - Y)[on].max())
        RE.FOLD_HEAL_NOSE_GUARD = (0.38, 0.025)
        lift_guard = float((_heal(Y, band, lm) - Y)[on].max())
        assert lift_loose > 0.04, "(loosened, the outline was lifted: %.3f)" % lift_loose
        assert lift_guard < 0.5 * lift_loose, "guarded: %.3f against %.3f" % (lift_guard, lift_loose)
    finally:
        RE.FOLD_HEAL_KEEP_DARK, RE.FOLD_HEAL_KEEP_EDGE, RE.FOLD_HEAL_NOSE_GUARD, RE.FOLD_HEAL_GROW = keep
