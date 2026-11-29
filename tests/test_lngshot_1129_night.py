"""The user's notes of 11/29 night on the 2nd round (LNGSHOT BEEP BEEP):

  - FOREHEAD_FEATHER (c020 f48, f68 "이마 보정이 페더값 있는 부드럽게 적용된게 아니라 너무 헤어라인이 경계선처럼 보이게 보정이 되었고 마스크 라인이
    보여"): the forehead's change fades in from the edge of where it was made (_feather_change), on by default.
  - NECK_FEATHER / NECK_TOP_HOLD / NECK_DEEP_HOLD (c023 f8 "턱선이 사라졌고 마스크 오류"): the neck's change fades in from the neck mask's edge, more
    so from its edge on the face's side, and a dark band as deep as the jaw's shadow keeps its depth. Off by default (it took a part of the neck
    lines' change on other necks): a cut whose chin a hand covers sets it.
  - LIP_FLAKES_GLINT (client's PDF c046 01:41 "오율 입술 튼 부분 클리닝"): a light speck on the lips themselves, however light, is a flake, not a tooth.
  - NOSE_SHADE (client's PDF c047 01:44 "코에 음영진 부분도 살짝 피부 톤 맞게 자연스럽게 펴주세요"): the nose's broad shade lifted by a share, the
    nostrils and shades wider than the nose kept. Off by default."""
from types import SimpleNamespace

import numpy as np
import cv2

from contour.retouch import engine as RE


def test_defaults():
    assert RE.FOREHEAD_FEATHER is not None and RE.FOREHEAD_FEATHER > 0
    assert RE.NECK_FEATHER is None, "the neck's feather is set per cut"
    assert RE.NOSE_SHADE is None, "the nose's shade is lifted only when asked for"
    assert RE.LIP_FLAKES_GLINT is not None


def _planes(h=240, w=320, y=0.5):
    return (np.full((h, w), y, np.float32), np.full((h // 2, w // 2), 0.0, np.float32), np.full((h // 2, w // 2), 0.05, np.float32))


def test_feather_change_fades_in_from_the_regions_edge():
    before = _planes()
    region = np.zeros((240, 320), np.float32)
    region[60:180, 80:240] = 1.0
    after = (before[0] + 0.1 * region, before[1].copy(), before[2] + 0.02 * cv2.resize(region, (160, 120)))
    wf = 400.0
    Y, Cb, Cr = RE._feather_change(before, after, region, wf, 0.08)
    d = Y - before[0]
    assert float(d[120, 160]) > 0.095, "the middle keeps the whole change"
    assert float(d[61, 160]) < 0.02 and float(d[120, 81]) < 0.02, "at the edge next to nothing"
    assert float(d[120, 95]) > float(d[120, 85]), "rising inwards"
    assert float(np.abs(d[:50, :]).max()) < 1e-6, "nothing outside"
    dc = Cr - before[2]
    assert float(dc[60, 80]) > 0.018 and float(dc[31, 80]) < 0.005, "the colour fades with it"


def test_feather_change_holds_more_on_the_side_facing_the_point_and_the_deep_band():
    before = _planes()
    before[0][100:110, :] = 0.3                                     # a deep dark band (a jaw's shadow) inside the region's top
    region = np.zeros((240, 320), np.float32)
    region[90:220, 40:280] = 1.0
    after = (before[0] + 0.1 * region, before[1].copy(), before[2].copy())
    wf = 400.0
    Y0, _, _ = RE._feather_change(before, after, region, wf, 0.02)
    Y1, _, _ = RE._feather_change(before, after, region, wf, 0.02, toward=(160.0, 0.0), reach=(0.03, 0.2))
    Y2, _, _ = RE._feather_change(before, after, region, wf, 0.02, deep=(0.12, 0.12, 0.2))
    d0, d1, d2 = Y0 - before[0], Y1 - before[0], Y2 - before[0]
    assert float(d0[130, 160]) > 0.09 and float(d1[130, 160]) < 0.05, "the top (facing the point) is held over the reach"
    assert float(d1[210, 160]) > 0.09 or float(d1[200, 160]) > 0.09, "the far side is not"
    assert float(d0[105, 160]) > 0.08 and float(d2[105, 160]) < 0.03, "the deep band keeps its depth"
    assert float(d2[160, 160]) > 0.09, "the rest is lifted as before"


def test_a_glint_on_the_lip_is_taken_and_the_teeth_stay():
    h, w = 200, 300
    Y = np.full((h, w), 0.35, np.float32)
    Y[60:100, 60:240] = 0.10                                       # the mouth's opening (dark)
    Y[80:100, 80:220] = 0.75                                       # the teeth in it, by the lip's inner edge
    Y[150:200, :] = 0.45                                           # the skin under the lip
    cv2.circle(Y, (150, 128), 3, 0.60, -1)                         # a glint on the lip: 0.25 over it
    Y = cv2.GaussianBlur(Y, (0, 0), 0.8)
    z = np.zeros((h, w), np.float32)
    z[112:146, 40:260] = 1
    z = cv2.GaussianBlur(z, (0, 0), 1.2)
    band = np.zeros((h, w), np.float32)
    band[100:151, 40:260] = 1
    Cr = np.full((h // 2, w // 2), 0.6, np.float32)
    zc = cv2.resize(z, (w // 2, h // 2))
    old = RE.LIP_FLAKES_GLINT
    try:
        RE.LIP_FLAKES_GLINT = None
        y0, _ = RE._lip_flakes(Y, Cr, z, zc, 600.0, 0.5, 1.0, band=band)
        RE.LIP_FLAKES_GLINT = old
        y1, _ = RE._lip_flakes(Y, Cr, z, zc, 600.0, 0.5, 1.0, band=band)
    finally:
        RE.LIP_FLAKES_GLINT = old
    g0 = float(y0[127:130, 149:152].mean())
    g1 = float(y1[127:130, 149:152].mean())
    assert g0 > 0.5, "before: the glint stood as a tooth"
    assert g1 < 0.40, "now it is taken down to the lip"
    assert float(np.abs(y1 - Y)[78:101, 60:240].max()) < 0.01, "the teeth stay"


def _face_lm(cx=160.0, cy=120.0, w=200.0):
    lm = np.zeros((68, 3), np.float32)
    for i in range(17):
        a = np.pi * i / 16
        lm[i, :2] = (cx - 0.5 * w * np.cos(a), cy + 0.7 * w * np.sin(a) - 0.05 * w)
    lm[17:27, :2] = [(cx - 0.4 * w + 0.08 * w * k, cy - 0.3 * w) for k in range(10)]
    lm[27:31, 0] = cx
    lm[27:31, 1] = np.linspace(cy - 0.25 * w, cy, 4)
    lm[31:36, 0] = np.linspace(cx - 0.12 * w, cx + 0.12 * w, 5)
    lm[31:36, 1] = [cy + 0.08 * w, cy + 0.095 * w, cy + 0.1 * w, cy + 0.095 * w, cy + 0.08 * w]
    lm[36:42, :2] = [(cx - 0.35 * w + 0.03 * w * k, cy - 0.15 * w) for k in range(6)]
    lm[42:48, :2] = [(cx + 0.2 * w + 0.03 * w * k, cy - 0.15 * w) for k in range(6)]
    ang = np.linspace(np.pi, 3 * np.pi, 13)[:-1]
    lm[48:60, :2] = np.c_[cx + 0.18 * w * np.cos(ang), cy + 0.3 * w + 0.06 * w * np.sin(ang)]
    ang2 = np.linspace(np.pi, 3 * np.pi, 9)[:-1]
    lm[60:68, :2] = np.c_[cx + 0.12 * w * np.cos(ang2), cy + 0.3 * w + 0.02 * w * np.sin(ang2)]
    return lm


def test_the_nose_shade_is_lifted_and_the_nostrils_stay():
    h, w = 320, 320
    cx, cy, fw = 160.0, 140.0, 200.0
    lm = _face_lm(cx, cy, fw)
    Y = np.full((h, w), 0.60, np.float32)
    Y[int(cy - 0.2 * fw):int(cy + 0.06 * fw), int(cx + 0.02 * fw):int(cx + 0.09 * fw)] = 0.50   # the side wall turned from the light
    for nx in (cx - 0.07 * fw, cx + 0.07 * fw):
        cv2.ellipse(Y, (int(nx), int(cy + 0.085 * fw)), (6, 3), 0, 0, 360, 0.15, -1)              # the nostrils
    Y = cv2.GaussianBlur(Y, (0, 0), 2.0)
    Cb = np.full((h // 2, w // 2), -0.02, np.float32)
    Cr = np.full((h // 2, w // 2), 0.05, np.float32)
    rf = SimpleNamespace(jobs=[SimpleNamespace(face=lm, wf_src=fw, pid=0)])
    old = RE.NOSE_SHADE
    try:
        RE.NOSE_SHADE = None
        a = RE._nose_shade_pass(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
        RE.NOSE_SHADE = (0.5, 0.14, 0.02, 0.0)
        b = RE._nose_shade_pass(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
        RE.NOSE_SHADE = (0.5, 0.14, 0.02, 0.9)
        c = RE._nose_shade_pass(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    finally:
        RE.NOSE_SHADE = old
    assert float(np.abs(a[0] - Y).max()) == 0.0, "off: nothing"
    wall = (int(cy - 0.1 * fw), int(cx + 0.055 * fw))
    lift = float(b[0][wall] - Y[wall])
    assert 0.015 < lift < 0.06, "the side wall lifted by about half its shade"
    for nx in (cx - 0.07 * fw, cx + 0.07 * fw):
        p = (int(cy + 0.085 * fw), int(nx))
        assert float(b[0][p] - Y[p]) < 0.01, "the nostrils stay dark"
    assert float(np.abs(b[0][:, :int(cx - 0.3 * fw)] - Y[:, :int(cx - 0.3 * fw)]).max()) < 1e-6, "the cheek far off is not touched"
    assert float(np.abs(c[0] - Y).max()) == 0.0, "a face smaller than min_face of the picture is left"
