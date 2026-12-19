"""12/09 (ZB1_KJW_LIVE, 4K close-ups with faces 1,589 to 2,970 px wide: 40 to 60 s a frame of apply alone) APPLY_SCALE_WF: a face wider than
the cap has its piece worked at 2 / k of the size and only the change is brought up and added. Off (None) by default: nothing changes."""
import tempfile
import types
from fractions import Fraction
from pathlib import Path

import numpy as np

import baseline_util as BU
from contour.retouch import engine as E


def _job(wf, grain=0.0):
    return types.SimpleNamespace(face=np.zeros((68, 3), np.float32), wf_src=wf, v={"grain": grain})


def test_scale_choice(monkeypatch):
    monkeypatch.setattr(E, "APPLY_SCALE_WF", None)                              # (12/12 m3: 1200 by default, from the user's copy)
    assert E._apply_scale(_job(1589.0), 1.0, (3840, 2880), 2) is None          # off
    monkeypatch.setattr(E, "APPLY_SCALE_WF", 800.0)
    assert E._apply_scale(_job(1589.0), 1.0, (3840, 2880), 2) == Fraction(1, 2)
    assert E._apply_scale(_job(1026.0), 1.0, (3840, 2880), 2) == Fraction(2, 3)
    s = E._apply_scale(_job(2971.0), 1.0, (3840, 2880), 2)
    assert s is not None and 2971.0 * float(s) <= 800.0 and (3840 * s).denominator == 1 and (2880 * s).denominator == 1
    assert E._apply_scale(_job(700.0), 1.0, (3840, 2880), 2) is None           # narrower than the cap: its own size
    assert E._apply_scale(_job(1589.0, grain=0.3), 1.0, (3840, 2880), 2) is None   # grain made at the plane's px: its own size
    j = _job(1589.0)
    j.face = None
    assert E._apply_scale(j, 1.0, (3840, 2880), 2) is None


def test_scaled_box_covers_and_lines_up():
    for s in (Fraction(1, 2), Fraction(2, 3), Fraction(2, 5), Fraction(1, 4)):
        for box in ((101, 57, 2487, 2353), (0, 0, 3840, 2880), (1453, 615, 3840, 2880), (3, 1, 9, 7)):
            got = E._scaled_box(box, s, (3840, 2880), 2)
            assert got is not None, (s, box)
            (a0, b0, a1, b1), (x0, y0, x1, y1) = got
            assert x0 <= box[0] and y0 <= box[1] and x1 >= box[2] and y1 >= box[3]
            assert (x0, y0, x1, y1) == tuple(int(Fraction(v) / s) for v in (a0, b0, a1, b1))
            assert all(v % 2 == 0 for v in (x0, y0, a0, b0))
            assert a1 <= 3840 * s and b1 <= 2880 * s


def test_scaled_piece_adds_the_change_only(monkeypatch):
    """The change made at the small size, brought up, on the full size's piece; outside the box nothing moves."""
    monkeypatch.setattr(E, "roi_frame", lambda rf, j, box, wh, yps: types.SimpleNamespace(jobs=[types.SimpleNamespace(naso_pres=0.5)], box=box))
    H, W = 96, 128
    rng = np.random.default_rng(1)
    planes = [rng.integers(100, 900, (H, W)).astype(np.uint16) for _ in range(3)]
    keep = [p.copy() for p in planes]
    got = {}

    def one(sub, rfs, yps):
        got["shape"], got["yps"] = sub[0].shape, yps
        return [sub[0] + 10.0, sub[1], sub[2]]               # a flat lift of 10 on the luma
    out = [p.copy() for p in planes]
    js = E._scaled_piece(out, None, None, (10, 6, 70, 50), (W, H), 1.0, 2, Fraction(1, 2), one, 1023)
    assert js is not None and js.naso_pres == 0.5
    assert got["yps"] == 0.5 and got["shape"] == (28, 32)          # the box (8, 0, 72, 56) at the full size: on a grid of 4 px at half the size
    d = out[0].astype(np.int32) - keep[0]
    assert (d[0:56, 8:72] == 10).all() and (d[56:] == 0).all() and (d[:, :8] == 0).all() and (d[:, 72:] == 0).all()
    assert np.array_equal(out[1], keep[1]) and np.array_equal(out[2], keep[2])


def test_fixture_off_is_unchanged_and_on_uses_the_small_size(monkeypatch):
    from contour.core.project import Project
    used = []
    real = E._scaled_piece
    monkeypatch.setattr(E, "_scaled_piece", lambda *a, **k: used.append(a[7]) or real(*a, **k))
    out = {}
    for cap in (None, 60.0, 40.0):              # the fixture's face is 51 px wide
        monkeypatch.setattr(E, "APPLY_SCALE_WF", cap)
        used.clear()
        pdir, src = BU.copy_fixture(Path(__file__).resolve().parent / "data" / "baseline_1222", Path(tempfile.mkdtemp()))
        prj = Project.load(str(pdir))
        with BU.NoModels():
            out[cap] = BU.render_planes(prj, prj.cuts[0])
        assert bool(used) == (cap == 40.0)
    assert np.array_equal(out[None], out[60.0])
    d = np.abs(out[None].astype(np.int32) - out[40.0].astype(np.int32))
    assert 0 < d.max() < 64 and d.mean() < 0.5
