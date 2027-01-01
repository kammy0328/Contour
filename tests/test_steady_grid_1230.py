"""(12/30) The steadying's work box can lie on a grid (temporal.STEADY_GRID): a change of a few pixels at the edge of all that was retouched
then no longer cuts and scales the flow's picture anew, which changes the result everywhere a little (BEEP c024: 10 pixels of a sleeve, 5
levels, for a change under an eye 1,500 px away). Off as the program comes (None): at 128 it gave every cut another flow and moved the
places where frames disagree about (R60 and R61's first cases: up to 16 levels on places that are the same without it)."""
import numpy as np
import cv2
import pytest

from contour.retouch import temporal as TM


def _frames(extra_top: bool, n: int = 5, H: int = 720, W: int = 1280):
    """n frames of a textured picture drifting 3 px a frame; a retouch (a lift) on a patch in the middle that differs from frame to frame, and
    another far above it whose top row is there or not (the "edge of all that was retouched")."""
    rng = np.random.default_rng(5)
    base = cv2.GaussianBlur(rng.random((H + 40, W + 40)).astype(np.float32), (0, 0), 4.0)
    base = ((base - base.min()) / (base.max() - base.min()) * 600 + 200)
    src, out = [], []
    for k in range(n):
        s = base[20:20 + H, 20 + 3 * k:20 + 3 * k + W].astype(np.uint16)
        o = s.astype(np.float32).copy()
        # the patch in the middle: a lift that is other on the middle frame (what the steadying takes towards its neighbours)
        yy, xx = np.mgrid[0:H, 0:W]
        blob = np.exp(-(((xx - (640 - 3 * k)) / 30.0) ** 2 + ((yy - 400) / 30.0) ** 2))
        o += blob * (60.0 if k != n // 2 else 20.0)
        # far above: a small retouch whose top rows are there or not
        y_top = 203 if extra_top else 208
        o[y_top:230, 900:940] += 4.0
        src.append([s])
        out.append([np.clip(np.round(o), 0, 1023).astype(np.uint16)])
    return src, out


def test_off_as_the_program_comes():
    assert TM.STEADY_GRID is None


def test_a_few_pixels_at_the_boxs_edge_leave_the_rest_as_it_was(monkeypatch):
    monkeypatch.setattr(TM, "STEADY_GRID", 128)
    a = TM.steady_win(*_frames(True), [(1, 1)], 1023.0)[0].astype(np.int32)
    b = TM.steady_win(*_frames(False), [(1, 1)], 1023.0)[0].astype(np.int32)
    mid = np.s_[330:470, 560:720]
    assert np.array_equal(a[mid], b[mid])                    # the patch in the middle: the same, whatever the far edge does
    assert np.abs(a - _frames(True)[1][2][0].astype(np.int32))[mid].max() > 8      # (and the steadying did work there)
    # to the pixel, as before 1.39.3: the far edge's five rows change the middle
    monkeypatch.setattr(TM, "STEADY_GRID", None)
    a0 = TM.steady_win(*_frames(True), [(1, 1)], 1023.0)[0].astype(np.int32)
    b0 = TM.steady_win(*_frames(False), [(1, 1)], 1023.0)[0].astype(np.int32)
    assert not np.array_equal(a0[mid], b0[mid])


def test_the_box_is_on_the_grid_and_inside_the_picture(monkeypatch):
    monkeypatch.setattr(TM, "STEADY_GRID", 128)
    m = np.zeros((700, 1000), bool)
    m[205:300, 410:500] = True
    y0, y1, x0, x1 = TM._box(m, TM.STEADY_PAD)
    g = TM.STEADY_GRID
    assert (y0 % g, x0 % g) == (0, 0) and y0 <= 205 - TM.STEADY_PAD and x0 <= 410 - TM.STEADY_PAD
    assert y1 >= 300 + TM.STEADY_PAD and x1 >= 500 + TM.STEADY_PAD and y1 % g == 0 and x1 % g == 0
    m[690:, 990:] = True                                     # (at the picture's corner: not past it)
    assert TM._box(m, TM.STEADY_PAD)[1::2] == (700, 1000)
    assert TM._box(np.zeros((10, 10), bool), 4) is None
    # off: to the pixel
    monkeypatch.setattr(TM, "STEADY_GRID", None)
    m = np.zeros((700, 1000), bool)
    m[205:300, 410:500] = True
    assert TM._box(m, 24) == (181, 324, 386, 524)
