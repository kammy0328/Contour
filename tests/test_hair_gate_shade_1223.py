"""(12/23, LNGSHOT BEEP c020 f47, the keep set c020_turn) the hair gate gave back the forehead's retouch: its colour test took the forehead in the
sky's shade (hue a little off, a little darker, as smooth as skin) for hair, and its strand tests took the lines across the forehead for strands."""
import numpy as np
import cv2
from contour.retouch import engine as E


def _face(h=300, w=300, seed=0):
    rng = np.random.default_rng(seed)
    Y = np.full((h, w), 0.55, np.float32) + cv2.GaussianBlur(rng.normal(0, 0.004, (h, w)).astype(np.float32), (0, 0), 0.7)
    Cb = np.full((h, w), -0.035, np.float32)
    Cr = np.full((h, w), 0.06, np.float32)
    skin = np.ones((h, w), np.float32)
    return Y, Cb, Cr, skin


def _hue(Cb, Cr, sl, deg, sat=0.7):
    a = np.arctan2(Cr[sl].mean(), Cb[sl].mean()) - np.radians(deg)
    n = float(np.hypot(Cb[sl].mean(), Cr[sl].mean())) * sat
    Cb[sl], Cr[sl] = n * np.cos(a), n * np.sin(a)


def test_skin_in_shade_is_no_hair_and_textured_hair_still_is(monkeypatch):
    Y, Cb, Cr, skin = _face()
    sh = np.s_[20:120, 20:140]                         # the forehead in shade: 17 degrees off, 0.83 of the brightness, smooth
    Y[sh] *= 0.83
    _hue(Cb, Cr, sh, 17.0)
    hr = np.s_[20:120, 160:280]                        # hair over the skin: the same colour, but strands
    Y[hr] *= 0.83
    _hue(Cb, Cr, hr, 17.0)
    xx = np.arange(160, 280)
    Y[hr] *= (1.0 + 0.25 * np.sin(xx / 1.6))[None, :].astype(np.float32)
    skin[:, :] = 1.0
    skin[150:, :] = 1.0
    monkeypatch.setattr(E, "HAIR_GATE_SHADE", None)
    g0 = E._hair_gate_map(Y, Cb, Cr, skin, 300.0)
    monkeypatch.setattr(E, "HAIR_GATE_SHADE", (0.03, 0.06, 25.0, 45.0, 0.7, 0.5))
    g1 = E._hair_gate_map(Y, Cb, Cr, skin, 300.0)
    assert float(np.median(g0[40:100, 40:120])) > 0.5, "before: the shade was taken for hair"
    assert float(np.median(g1[40:100, 40:120])) < 0.2, "now it is not"
    assert float(np.median(g1[40:100, 180:260])) > 0.5, "the textured hair still is"


def test_lines_across_the_forehead_are_its_own_and_a_fringe_is_not(monkeypatch):
    h, w = 600, 600
    Y = np.full((h, w), 0.5, np.float32)
    L = np.zeros((68, 2), np.float64)
    cx, cy = 300.0, 330.0
    ang = np.linspace(np.pi, 0, 17)
    L[:17, 0], L[:17, 1] = cx - 150 * np.cos(ang), cy + 150 * np.sin(ang)
    L[17:27, 0], L[17:27, 1] = np.linspace(cx - 110, cx + 110, 10), cy - 40
    L[27], L[8] = (cx, cy - 20), (cx, cy + 150)
    L[27:36, 0], L[27:36, 1] = cx, cy
    for yy in (230, 250, 270):                          # lines across the forehead
        Y[yy - 1:yy + 2, 180:420] -= 0.08
    for xx in (200, 215, 230):                          # strands down it, left of the middle
        Y[180:285, xx - 1:xx + 2] -= 0.08
    m = E._brow_lines(Y, L, 1.0, 300.0, (0, h, 0, w))
    assert m is not None
    assert float(m[245:256, 300:400].mean()) > 0.7, "the lines across: the forehead's own"
    assert float(m[200:260, 210:222].mean()) < 0.3, "the strands down it: not"


def test_a_line_at_the_skins_edge_is_no_crease():
    # (ILLIT c025: a hat's brim on the forehead, its seam a line across the face at the skin's edge)
    h, w = 600, 600
    Y = np.full((h, w), 0.5, np.float32)
    L = np.zeros((68, 2), np.float64)
    cx, cy = 300.0, 330.0
    ang = np.linspace(np.pi, 0, 17)
    L[:17, 0], L[:17, 1] = cx - 150 * np.cos(ang), cy + 150 * np.sin(ang)
    L[17:27, 0], L[17:27, 1] = np.linspace(cx - 110, cx + 110, 10), cy - 40
    L[27], L[8] = (cx, cy - 20), (cx, cy + 150)
    for yy in (215, 260):
        Y[yy - 1:yy + 2, 180:420] -= 0.08
    skin = np.zeros((h, w), np.float32)
    skin[212:, :] = 1.0                                 # the skin begins just above the first line (the brim)
    m = E._brow_lines(Y, L, 1.0, 300.0, (0, h, 0, w), skin)
    assert float(m[255:266, 300:400].mean()) > 0.7, "the crease inside the skin"
    assert float(m[212:219, 300:400].mean()) < 0.2, "the line at the skin's edge: not"
