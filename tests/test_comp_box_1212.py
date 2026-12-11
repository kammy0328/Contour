"""(1.38.5, the user's test001 12/12: a face 2,420 px wide, _final_moles and _final_bumps were half of a frame's retouch) a component's pixels
are taken from its bounding box (engine._comp), not by comparing the whole picture with its number once for every component: the same values in
the same order, so every result is the same."""
import cv2
import numpy as np
import pytest

from contour.retouch import engine as E


def _labels(seed=0, shape=(90, 140), p=0.22):
    rng = np.random.default_rng(seed)
    return cv2.connectedComponentsWithStats((rng.uniform(size=shape) < p).astype(np.uint8), connectivity=8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_components_box_holds_what_the_whole_picture_gave(seed):
    n, lab, st, _ = _labels(seed)
    rng = np.random.default_rng(100 + seed)
    a = rng.normal(size=lab.shape).astype(np.float32)
    assert n > 50
    for i in range(1, n):
        box, sel = E._comp(lab, st, i)
        assert np.array_equal(a[box][sel], a[lab == i])                     # the same values, the same order
        ys, xs = E._comp_yx(lab, st, i)
        y0, x0 = np.nonzero(lab == i)
        assert np.array_equal(ys, y0) and np.array_equal(xs, x0) and ys.dtype == y0.dtype
    fill = np.zeros(lab.shape, np.float32)
    box, sel = E._comp(lab, st, 7)
    fill[box][sel] = 1.0                                                    # writing through the box writes the picture
    assert np.array_equal(fill > 0, lab == 7)


def _skin(seed=5, H=420, W=520):
    """skin with grain, three moles (dark, round, alone), three raised spots (a light top with a darker side) and a busy corner"""
    rng = np.random.default_rng(seed)
    Y = 0.55 + cv2.GaussianBlur(rng.normal(0, 0.02, (H, W)).astype(np.float32), (0, 0), 1.0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for cx, cy, r, d in ((110, 100, 3.5, 0.14), (300, 160, 4.5, 0.18), (420, 330, 3.0, 0.12)):
        Y -= d * np.exp(-0.5 * (np.hypot(xx - cx, yy - cy) / r) ** 2)
    for cx, cy in ((200, 300), (90, 330), (380, 80)):
        Y += 0.09 * np.exp(-0.5 * (np.hypot(xx - cx, yy - cy) / 2.5) ** 2)
        Y -= 0.05 * np.exp(-0.5 * (np.hypot(xx - cx - 5, yy - cy - 3) / 3.0) ** 2)
    Y[20:70, 440:500] += rng.normal(0, 0.06, (50, 60)).astype(np.float32)      # (many candidates together)
    Cr = np.full((H, W), 0.05, np.float32) + cv2.GaussianBlur(rng.normal(0, 0.003, (H, W)).astype(np.float32), (0, 0), 1.5)
    region = np.zeros((H, W), np.float32)
    region[12:-12, 12:-12] = 1.0
    return Y.astype(np.float32), Cr, region


def _the_whole_picture_way(lab, st, i):
    return (slice(None), slice(None)), lab == i


def test_the_moles_found_are_the_same(monkeypatch):
    Y, Cr, region = _skin()
    new = E._final_moles(Y, Cr, region, 400.0)
    monkeypatch.setattr(E, "_comp", _the_whole_picture_way)
    old = E._final_moles(Y, Cr, region, 400.0)
    assert new is not None and new.max() > 0.9
    assert np.array_equal(new, old)


def test_the_raised_spots_found_and_their_fill_are_the_same(monkeypatch):
    Y, _, region = _skin()
    new = E._final_bumps(Y, region, 400.0, None, Y * 0.98)
    monkeypatch.setattr(E, "_comp", _the_whole_picture_way)
    old = E._final_bumps(Y, region, 400.0, None, Y * 0.98)
    assert new is not None and new[0].max() > 0.9
    assert np.array_equal(new[0], old[0]) and np.array_equal(new[1], old[1])


def test_a_big_face_no_longer_pays_for_the_picture_once_a_candidate(monkeypatch):
    """thousands of candidates on a large picture: each one's own box is looked at (the whole-picture way took 10 ms a candidate on test001's
    7 million pixels, 45 s a frame)"""
    import time
    rng = np.random.default_rng(1)
    H, W = 1400, 1600
    Y = np.full((H, W), 0.55, np.float32)
    for cx, cy in zip(rng.integers(8, W - 8, 3000), rng.integers(8, H - 8, 3000)):
        cv2.circle(Y, (int(cx), int(cy)), 2, 0.40, -1)
    Cr = np.full((H, W), 0.05, np.float32)
    region = np.ones((H, W), np.float32)
    seen = []
    real = E._comp

    def counted(lab, st, i):
        box, sel = real(lab, st, i)
        seen.append(sel.size)
        return box, sel

    monkeypatch.setattr(E, "_comp", counted)
    t0 = time.perf_counter()
    E._final_moles(Y, Cr, region, 1500.0)
    took = time.perf_counter() - t0
    assert len(seen) > 2000 and max(seen) < 60 * 60                       # every candidate, a few pixels each (not 2.2 million)
    assert took < 10.0
