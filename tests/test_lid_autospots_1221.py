"""12/21 (ILLIT c008: the pimple under the brow found by LID_SPOTS' finder on half the frames, hair and brows on others): the lids' red spots
followed through the shot (autospots LID_AUTO). A red spot on what the face parser takes for skin, found on enough of the face's frames, is a
removed track of kind "lid" and its mark is healed off the skin masks; the same on hair (the parser's skin low), not red, or found on a few
frames only, is not."""
from types import SimpleNamespace

import numpy as np

from contour.retouch import autospots as AS, engine as RE
import test_autospots_1216 as T


class _Layer:
    def __init__(self, skin):
        self.skin = skin

    def maps(self, pid, t, shape):
        return dict(skin=np.full(shape, self.skin, np.float32), cover=np.ones(shape, np.float32), trust=1.0)


class _Store(T._Store):
    def __init__(self):
        super().__init__()
        for t in range(T.N):                        # brows straight above the eyes
            cx = 200 + 6 * t
            self.face[0, t, 17:22, 0], self.face[0, t, 17:22, 1] = np.linspace(cx - 62, cx - 18, 5), 100.0
            self.face[0, t, 22:27, 0], self.face[0, t, 22:27, 1] = np.linspace(cx + 18, cx + 62, 5), 100.0


def _scan(monkeypatch, skin=0.9, red=1.6, every=2, wf_min=150.0, eye_gap=None, at=(160.0, 112.0)):
    from contour.track import facelayer as FL
    monkeypatch.setattr(FL, "load", lambda tracker: _Layer(skin))
    monkeypatch.setattr(AS, "LID_WF_MIN", wf_min)          # (the test's face is 200 px wide)
    if eye_gap is not None:
        monkeypatch.setattr(AS, "LID_EYE_GAP", eye_gap)
    seen = {"t": 0}

    def found(planes, maxv, pf, rf, disp=None, rng="tv"):
        t = rf.t
        if t % every:
            return []
        return [dict(pid=0, x=at[0] + 6 * t, y=at[1], area=20, depth=7.0, red=red, w=1.0)]
    monkeypatch.setattr(RE, "lid_spots_found", found)

    def prep(t):
        rf = T._rf(t, hair_peak=False)
        rf.jobs[0].det = None                     # (no dark spot maps: only the lids' finder sees the spot)
        rf.src_wh = (T.W, T.H)
        rf.t = t
        return rf
    cut = SimpleNamespace(info=SimpleNamespace(width=T.W, height=T.H, color_range="tv"))
    import tempfile
    d_ = tempfile.mkdtemp()
    tracker = SimpleNamespace(store=_Store(), project=SimpleNamespace(cache_dir=lambda c: d_), cut=None)
    frs = T._frames()
    yy, xx = np.mgrid[0:T.H, 0:T.W]
    for t, f in enumerate(frs):                     # (the lid's spot on the picture too, so that it is followed there)
        y = f[0].astype(np.float32) - 120.0 * np.exp(-((xx - (at[0] + 6 * t)) ** 2 + (yy - at[1]) ** 2) / (2 * 3.0 ** 2))
        f[0] = y.astype(np.uint16)
    fr = iter(frs)
    return AS.scan(cut, tracker, lambda: next(fr, None), "yuv444p10le", 0, T.N, prep)


def test_a_red_spot_on_the_lid_found_on_half_the_frames_is_taken_out_on_all(monkeypatch):
    d = _scan(monkeypatch)
    lid = [tr for tr in d["tracks"] if tr.get("kind") == "lid"]
    assert len(lid) == 1 and AS.removed(lid[0])
    assert lid[0]["frames"] >= 10


def test_on_hair_or_not_red_or_on_few_frames_nothing(monkeypatch):
    for kw in (dict(skin=0.2), dict(red=0.8), dict(every=6)):
        d = _scan(monkeypatch, **kw)
        assert not [tr for tr in d["tracks"] if tr.get("kind") == "lid"], kw


def test_the_lid_mark_carries_its_kind_and_a_smaller_radius(monkeypatch):
    d = _scan(monkeypatch)
    pp = SimpleNamespace(face_marks=[])
    cut = SimpleNamespace(params_for=lambda pid: pp)
    tracker = SimpleNamespace(store=_Store())
    back = AS.put_marks(cut, tracker, d)
    ms = [m for m in pp.face_marks if m.get("lid")]
    assert len(ms) == 1 and abs(ms[0]["r"] - AS.LID_RADIUS) < 1e-6
    from contour.core.project import norm_face_marks
    assert norm_face_marks(ms)[0].get("lid") is True
    AS.restore(back)
    assert pp.face_marks == []


def test_a_lid_mark_is_healed_where_the_skin_masks_are_not():
    from test_mark_follow_1213 import _mark
    L, c, m = _mark()
    rng = np.random.default_rng(1)
    Y = (0.55 + 0.004 * rng.standard_normal((400, 400))).astype(np.float32)
    yy, xx = np.mgrid[0:400, 0:400]
    Y[np.hypot(xx - c[0], yy - c[1]) < 3] -= 0.08
    Cb = np.zeros((400, 400), np.float32)
    Cr = np.full((400, 400), 0.03, np.float32)
    x, y = int(round(c[0])), int(round(c[1]))
    sk = np.ones((400, 400), np.float32)
    sk[y - 30:y + 30, x - 30:x + 30] = 0.0                          # (the lid: out of the skin masks)
    for lid in (False, True):
        mm = dict(m, at=[float(c[0]), float(c[1])])
        if lid:
            mm["lid"] = True
        job = SimpleNamespace(face=L, fmarks=[mm], masks={"skin": sk})
        Y2 = RE._followed_marks_fill(Y, Cb, Cr, job, 1.0, 220.0, lambda a, s: a)[0]
        err = np.abs(Y2[y - 3:y + 4, x - 3:x + 4] - 0.55).max()
        assert (err < 0.02) if lid else (err > 0.06)


def test_small_faces_and_an_eye_s_inner_corner_are_left(monkeypatch):
    assert [tr for tr in _scan(monkeypatch)["tracks"] if tr.get("kind") == "lid"]
    assert not [tr for tr in _scan(monkeypatch, wf_min=400.0)["tracks"] if tr.get("kind") == "lid"]
    # (the spot lies 0.11 face widths from the inner corner 39)
    assert not [tr for tr in _scan(monkeypatch, eye_gap=(0.02, 0.15))["tracks"] if tr.get("kind") == "lid"]


def test_a_red_place_between_the_brows_or_on_the_cheek_is_no_lid_spot(monkeypatch):
    for at in ((200.0, 112.0), (262.0, 165.0)):          # (between the eyes, under an eye)
        assert not [tr for tr in _scan(monkeypatch, at=at)["tracks"] if tr.get("kind") == "lid"], at


def test_lashes_in_a_lid_disk_are_kept():
    from test_mark_follow_1213 import _mark
    L, c, m = _mark()
    rng = np.random.default_rng(2)
    Y = (0.55 + 0.004 * rng.standard_normal((400, 400))).astype(np.float32)
    yy, xx = np.mgrid[0:400, 0:400]
    x, y = int(round(c[0])), int(round(c[1]))
    Y[np.hypot(xx - x, yy - y) < 3] -= 0.08                        # the pimple
    for dx in (-8, -3, 2, 7):                                       # lashes running up from the lid's edge into the disk's lower half
        Y[y + 6:y + 40, x + dx] = 0.15
    z = np.zeros((400, 400), np.float32)
    job = SimpleNamespace(face=L, fmarks=[dict(m, at=[float(c[0]), float(c[1])], lid=True)], masks={"skin": z})
    Y2 = RE._followed_marks_fill(Y, z, z, job, 1.0, 220.0, lambda a, s: a)[0]
    assert np.abs(Y2[y - 2:y + 3, x - 2:x + 3] - 0.55).max() < 0.03          # the pimple went
    for dx in (-8, -3, 2, 7):
        assert np.abs(Y2[y + 7:y + 13, x + dx] - 0.15).max() < 0.02          # the lashes stayed


def test_the_line_under_the_bag_is_lifted_and_a_mole_and_a_strand_are_kept():
    from baseline_util import face68
    L = face68(400.0, 400.0, 600.0)[:, :2].astype(np.float32)
    for i0, cx in ((36, 243.0), (42, 557.0)):                       # the eyes as dlib numbers them: corners 36/39, 37 38 above, 40 41 below
        L[i0:i0 + 6] = [(cx - 47, 465), (cx - 23, 449), (cx + 23, 449), (cx + 47, 465), (cx + 23, 481), (cx - 23, 481)]
    rng = np.random.default_rng(3)
    Y = (0.6 + 0.003 * rng.standard_normal((800, 800))).astype(np.float32)
    lo = L[[41, 40]].mean(0)
    yy, xx = np.mgrid[0:800, 0:800]
    yl = lo[1] + 0.05 * 600
    Y -= 0.06 * np.exp(-((yy - yl) ** 2) / (2 * 9.0 ** 2)) * (np.abs(xx - lo[0]) < 50)          # the line under the bag
    mx, my = int(lo[0]) + 20, int(yl) + 18
    Y[np.hypot(xx - mx, yy - my) < 4] = 0.35                                                       # a mole
    sx = int(lo[0]) - 30
    Y[int(yl) - 30:int(yl) + 30, sx] -= 0.15                                                       # a strand across it
    Y2 = RE._bag_line(Y, L, 600.0, 1.0)
    x0 = int(lo[0])
    assert (0.6 - Y[int(yl), x0]) > 0.05 and (0.6 - Y2[int(yl), x0]) < 0.025       # the line went
    assert abs(Y2[my, mx] - Y[my, mx]) < 0.02                                          # the mole stayed
    assert abs(Y2[int(yl) - 20, sx] - Y[int(yl) - 20, sx]) < 0.02                      # the strand stayed


def test_a_spot_past_the_outer_corner_is_a_lid_spot_and_past_the_inner_corner_not(monkeypatch):
    # (12/21, WANNA GO c094) the fixture's first eye has its outer corner (36) at x 172, its inner (39) at 148, its top at y 127
    assert [tr for tr in _scan(monkeypatch, at=(181.5, 122.0))["tracks"] if tr.get("kind") == "lid"]
    assert not [tr for tr in _scan(monkeypatch, at=(138.5, 122.0))["tracks"] if tr.get("kind") == "lid"]
    # past the outer corner the lid comes down to the corner's height (130), not below it
    assert [tr for tr in _scan(monkeypatch, at=(181.5, 127.8))["tracks"] if tr.get("kind") == "lid"]
    assert not [tr for tr in _scan(monkeypatch, at=(181.5, 134.0))["tracks"] if tr.get("kind") == "lid"]
    monkeypatch.setattr(AS, "LID_ON_OUTER", 0.0)
    assert not [tr for tr in _scan(monkeypatch, at=(181.5, 122.0))["tracks"] if tr.get("kind") == "lid"]


def _bag_face():
    from baseline_util import face68
    L = face68(400.0, 400.0, 600.0)[:, :2].astype(np.float32)
    for i0, cx in ((36, 243.0), (42, 557.0)):
        L[i0:i0 + 6] = [(cx - 47, 465), (cx - 23, 449), (cx + 23, 449), (cx + 47, 465), (cx + 23, 481), (cx - 23, 481)]
    return L


def test_the_line_beside_a_mole_on_it_is_lifted_and_the_mole_keeps_its_darkness_and_colour():
    # (12/21, ILLIT c025: a short dash of the line stayed beside the mole sitting on it)
    L = _bag_face()
    rng = np.random.default_rng(4)
    Y = (0.6 + 0.003 * rng.standard_normal((800, 800))).astype(np.float32)
    lo = L[[41, 40]].mean(0)
    yy, xx = np.mgrid[0:800, 0:800]
    yl = lo[1] + 0.05 * 600
    line = 0.06 * np.exp(-((yy - yl) ** 2) / (2 * 6.0 ** 2)) * (np.abs(xx - lo[0]) < 60)
    Y -= line
    mx, my = int(lo[0]), int(yl)
    Y[np.hypot(xx - mx, yy - my) < 4] = 0.3                                                       # a mole on the line
    Cb = np.zeros((800, 800), np.float32)
    Cr = (0.02 + 0.2 * line).astype(np.float32)                                                    # the line is redder
    Cr[np.hypot(xx - mx, yy - my) < 4] = 0.05
    Y2, Cb2, Cr2 = RE._bag_line(Y, L, 600.0, 1.0, (Cb, Cr))
    for dx in (8, 12, -8, -12):                                                                      # right beside the mole
        assert (0.6 - Y2[my, mx + dx]) < 0.025, dx
        assert abs(Cr2[my, mx + dx] - 0.02) < 0.006, dx
    assert (Y2[np.hypot(xx - mx, yy - my) < 2] < 0.4).all()                                        # the mole stayed dark
    assert abs(float(Cr2[my, mx]) - 0.05) < 0.005                                                   # and kept its colour
    Y3 = RE._bag_line(Y, L, 600.0, 1.0)                                                             # (luma only without chroma)
    assert isinstance(Y3, np.ndarray) and np.allclose(Y3, Y2)


def test_a_mole_is_no_mass_of_hair_for_the_joined_strand_test():
    # (12/21, ILLIT c025: HAIR_GATE_JOINED took the mole under the eye for hair and gave the line beside it back)
    rng = np.random.default_rng(5)
    Y = (0.6 + 0.003 * rng.standard_normal((300, 300))).astype(np.float32)
    yy, xx = np.mgrid[0:300, 0:300]
    Y[np.hypot(xx - 150, yy - 150) < 6] = 0.2                                                       # a mole
    Y[148:152, 80:144] -= 0.05                                                                       # a thin line running into it
    m = np.ones((300, 300), np.float32)
    hj = RE._hair_joined(Y, m, (100, 200, 60, 240), 4.0)
    assert hj is None or float(hj[48:52, 30:80].max()) < 0.2
    Y[60:240, 200:260] = 0.2 + 0.05 * (np.sin(xx[60:240, 200:260] * 1.3) > 0)                    # a mass of hair with strands
    Y[148:152, 144:200] -= 0.05
    hj2 = RE._hair_joined(Y, m, (100, 200, 60, 240), 4.0)
    assert hj2 is not None and float(hj2[48:52, 30:80].max()) > 0.5


def test_a_dark_pimple_wholly_inside_a_lid_disk_is_no_lash():
    # (12/21, WANNA GO c094: in a shaded lid the pimple was as dark as the lash rule's share of the ring and was kept as a lash)
    from test_mark_follow_1213 import _mark
    L, c, m = _mark()
    rng = np.random.default_rng(6)
    Y = (0.55 + 0.004 * rng.standard_normal((400, 400))).astype(np.float32)
    yy, xx = np.mgrid[0:400, 0:400]
    x, y = int(round(c[0])), int(round(c[1]))
    Y[np.hypot(xx - x, yy - y) < 3] = 0.3                          # a dark pimple
    Y[y + 20:y + 40, x - 20:x + 20] = 0.15                          # the eye's dark below, near the disk (the lash rule looks)
    z = np.zeros((400, 400), np.float32)
    job = SimpleNamespace(face=L, fmarks=[dict(m, at=[float(c[0]), float(c[1])], lid=True)], masks={"skin": z})
    Y2 = RE._followed_marks_fill(Y, z, z, job, 1.0, 220.0, lambda a, s: a)[0]
    assert np.abs(Y2[y - 1:y + 2, x - 1:x + 2] - 0.55).max() < 0.05

