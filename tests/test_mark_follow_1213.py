"""(12/13, LNGSHOT BEEP c038) a face mark followed on the picture: retouch.marktrack finds the spot frame by frame, the mark carries the place
found ("path"), is off on a frame it was not found on, and its disk is healed whole."""
import types

import cv2
import numpy as np

from baseline_util import face68
from contour.core.project import norm_face_marks
from contour.retouch import engine as E
from contour.retouch import marktrack as MT


def _skin(seed=3, h=420, w=520):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 2.0) * 0.05 + 0.5
    return g + cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 6.0) * 0.1


def test_the_spot_is_followed_as_the_picture_moves():
    base = _skin()
    moves = {0: (0, 0), 1: (14, -9), 2: (31, -20), 3: (52, -24)}
    frames = {t: np.roll(np.roll(base, dy, 0), dx, 1) for t, (dx, dy) in moves.items()}
    path = MT.follow(lambda t: frames.get(t), lambda t: None, 0, (250.0, 200.0), 0, 3)
    for t, (dx, dy) in moves.items():
        assert abs(path[str(t)][0] - (250 + dx)) <= 1.5 and abs(path[str(t)][1] - (200 + dy)) <= 1.5


def test_following_stops_where_the_picture_is_another():
    frames = {0: _skin(3), 1: _skin(3), 2: _skin(99), 3: _skin(3)}
    path = MT.follow(lambda t: frames.get(t), lambda t: None, 0, (250.0, 200.0), 0, 3)
    assert "1" in path and "2" not in path and "3" not in path      # (lost on 2: not picked up again behind it)


def _mark():
    L = face68(200.0, 200.0, 220.0)[:, :2].astype(np.float32)
    c = L[[1, 29, 41]].mean(0)
    return L, c, E.face_mark_make(L, float(c[0]), float(c[1]), 8.0, 0, "m1")


def test_a_followed_mark_is_on_only_where_it_was_found_and_keeps_its_path_when_saved():
    L, c, m = _mark()
    m["path"] = {"0": [float(c[0]), float(c[1])], "1": [float(c[0]) + 30, float(c[1]) - 12]}
    m2 = norm_face_marks([m])[0]
    assert m2["path"]["1"] == [float(c[0]) + 30, float(c[1]) - 12]
    pp = types.SimpleNamespace(face_marks=[m2])
    on1 = E._face_marks_on(pp, 1)
    assert on1 and on1[0]["at"] == [float(c[0]) + 30, float(c[1]) - 12]
    assert E._face_marks_on(pp, 2) is None                          # not found there: off, not guessed from the landmarks
    job = types.SimpleNamespace(face=L, fmarks=on1)
    d = E.face_mark_disks(job, (400, 400), 1.0, 220.0, 1.0)
    assert d[int(round(c[1])) - 12, int(round(c[0])) + 30] > 0.95 and d[int(round(c[1])), int(round(c[0]))] < 0.05


def test_a_followed_mark_s_disk_is_healed_light_and_dark_alike():
    L, c, m = _mark()
    rng = np.random.default_rng(1)
    Y = (0.55 + 0.004 * rng.standard_normal((400, 400))).astype(np.float32)
    yy, xx = np.mgrid[0:400, 0:400]
    Y[np.hypot(xx - c[0] - 2, yy - c[1]) < 3] += 0.08              # a raised spot: a light top ...
    Y[np.hypot(xx - c[0] + 3, yy - c[1]) < 3] -= 0.08              # ... and its shaded side
    Cb = np.zeros((400, 400), np.float32)
    Cr = np.full((400, 400), 0.03, np.float32)
    job = types.SimpleNamespace(face=L, fmarks=[dict(m, at=[float(c[0]), float(c[1])])], masks={"skin": np.ones((400, 400), np.float32)})
    Y2, _, _, d = E._followed_marks_fill(Y, Cb, Cr, job, 1.0, 220.0, lambda a, s: a)
    x, y = int(round(c[0])), int(round(c[1]))
    assert d is not None and d[y, x] > 0.95
    assert np.abs(Y[y - 4:y + 5, x - 7:x + 8] - 0.55).max() > 0.06
    assert np.abs(Y2[y - 4:y + 5, x - 7:x + 8] - 0.55).max() < 0.02
    far = np.hypot(xx - c[0], yy - c[1]) > 40
    assert np.array_equal(Y2[far], Y[far])                         # nothing beside it is touched


def test_a_mark_without_a_path_is_as_before():
    L, c, m = _mark()
    pp = types.SimpleNamespace(face_marks=[m])
    assert "at" not in E._face_marks_on(pp, 5)[0]
    job = types.SimpleNamespace(face=L, fmarks=[m], masks={})
    Y = np.full((400, 400), 0.5, np.float32)
    assert E._followed_marks_fill(Y, Y, Y, job, 1.0, 220.0, lambda a, s: a)[3] is None


def _textured(monkeypatch, tex):
    monkeypatch.setattr(E, "FACE_MARK_AT_TEX", tex)
    L, c, m = _mark()
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:400, 0:400]
    Y = (0.55 + 0.0004 * (xx - 200) + cv2.GaussianBlur(rng.normal(0, 0.05, (400, 400)).astype(np.float32), (0, 0), 2.0)).astype(np.float32)   # pores
    Y[np.hypot(xx - c[0], yy - c[1]) < 4] -= 0.08
    z = np.zeros((400, 400), np.float32)
    job = types.SimpleNamespace(face=L, fmarks=[dict(m, at=[float(c[0]), float(c[1])])], masks={"skin": np.ones((400, 400), np.float32)})
    Y2 = E._followed_marks_fill(Y, z, z, job, 1.0, 220.0, lambda a, s: a)[0]
    hp = Y2 - cv2.GaussianBlur(Y2, (0, 0), 3.0)
    r = np.hypot(xx - c[0], yy - c[1])
    return float(hp[r < 6].std()), float(hp[(r > 20) & (r < 40)].std()), Y, Y2, r


def test_the_healed_disk_has_the_texture_of_the_skin_beside_it(monkeypatch):
    """(12/14, the user: the mark's patch showed as a round one) with the grain alone the disk was flat on textured skin"""
    flat, ring, *_ = _textured(monkeypatch, 0.0)
    tex, ring2, Y, Y2, r = _textured(monkeypatch, 2.4)
    assert flat < 0.6 * ring                                       # (as it was: a smooth patch)
    assert tex > 0.75 * ring2 and tex < 1.4 * ring2
    assert abs(float(Y2[r < 4].mean()) - float(Y2[(r > 12) & (r < 20)].mean())) < 0.02     # and the spot is gone
    assert np.array_equal(Y2[r > 60], Y[r > 60])


def test_the_path_says_how_much_of_a_spot_is_there_and_nothing_is_healed_where_there_is_none(monkeypatch):
    """(12/14, BEEP c038 f25..f36: the followed place had no spot yet and its disk came out as a round light patch)"""
    rng = np.random.default_rng(2)
    base = (0.5 + cv2.GaussianBlur(rng.normal(0, 0.03, (300, 300)).astype(np.float32), (0, 0), 1.5)).astype(np.float32)
    yy, xx = np.mgrid[0:300, 0:300]
    spot = base.copy()
    spot[np.hypot(xx - 150, yy - 150) < 4] -= 0.12
    assert MT.presence(base * 255, (150, 150), 9.0) < MT.PRESENT[0]
    assert MT.presence(spot * 255, (150, 150), 9.0) > MT.PRESENT[1]
    frames = {0: base, 1: base, 2: base, 3: spot, 4: spot, 5: spot}             # the spot shows from frame 3 on
    path = MT.follow(lambda t: frames.get(t), lambda t: None, 4, (150.0, 150.0), 0, 5, size=9.0)
    assert {"3", "4", "5"} <= set(path) and all(len(v) == 3 for v in path.values())
    assert path["4"][2] == 1.0 and path["5"][2] > 0.9
    th = MT._there({0: 2.0, 1: 2.4, 2: 2.1, 3: 6.0, 4: 7.0, 5: 2.0, 6: 6.5, 7: 7.0})
    assert th[0] == 0.0 and th[1] == 0.0 and th[4] == 1.0 and th[5] == 1.0      # (frame 5: one blurred frame among frames that show it)
    L, c, m = _mark()
    m = dict(m, path={"7": [float(c[0]), float(c[1]), 0.0], "8": [float(c[0]), float(c[1]), 1.0]})
    m = norm_face_marks([m])[0]
    assert m["path"]["7"] == [float(c[0]), float(c[1]), 0.0]
    pp = types.SimpleNamespace(face_marks=[m])
    Y = np.full((400, 400), 0.55, np.float32)
    Y[np.hypot(np.mgrid[0:400, 0:400][1] - c[0], np.mgrid[0:400, 0:400][0] - c[1]) < 4] -= 0.08
    z = np.zeros((400, 400), np.float32)
    for t, healed in ((7, False), (8, True)):
        on = E._face_marks_on(pp, t)
        assert (on is not None) == healed                                      # (no spot there: the mark is off on that frame)
        job = types.SimpleNamespace(face=L, fmarks=on or [], masks={"skin": np.ones((400, 400), np.float32)})
        Y2, _, _, d = E._followed_marks_fill(Y, z, z, job, 1.0, 220.0, lambda a, s: a)
        assert (d is not None) == healed and (not np.array_equal(Y2, Y)) == healed


def test_a_spot_beside_the_nose_is_healed_from_the_cheek_and_the_nose_is_left_alone(monkeypatch):
    # (12/17, ILLIT c027 and the user: "코 옆 잡티 빠지면 안되는데") the spot by the nose wing goes; the nose's highlight is not healed into it or over
    L = face68(200.0, 200.0, 220.0)[:, :2].astype(np.float32)
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:400, 0:400]
    Y = (0.50 + 0.004 * rng.standard_normal((400, 400))).astype(np.float32)
    nz = np.zeros((400, 400), np.uint8)
    cv2.fillConvexPoly(nz, cv2.convexHull(np.round(L[27:36]).astype(np.int32)), 1)
    Y += 0.15 * cv2.GaussianBlur(nz.astype(np.float32), (0, 0), 2.0)
    c = L[31] + (L[31] - L[33]) * 0.55
    Y[np.hypot(xx - c[0], yy - c[1]) < 4] -= 0.08
    m = E.face_mark_make(L, float(c[0]), float(c[1]), 8.0, 0, "m1")
    z = np.zeros((400, 400), np.float32)
    r = np.hypot(xx - c[0], yy - c[1])

    def go(pad):
        monkeypatch.setattr(E, "FACE_MARK_AT_NOSE", pad)
        job = types.SimpleNamespace(face=L, fmarks=[dict(m, at=[float(c[0]), float(c[1])])], masks={"skin": np.ones((400, 400), np.float32)})
        return E._followed_marks_fill(Y, z, z, job, 1.0, 220.0, lambda a, s: a)[0]
    Y0, Y1 = go(0.0), go(0.012)
    assert float(np.abs(Y0 - Y)[nz > 0].max()) > 0.03               # before: the heal ran over the nose
    inner = cv2.erode(nz, np.ones((5, 5), np.uint8)) > 0
    assert float(np.abs(Y1 - Y)[inner].max()) < 0.005               # now the nose is left alone (its very rim softly, under 0.03)
    assert float(np.abs(Y1 - Y)[nz > 0].max()) < 0.03
    assert abs(float(Y1[(r < 3) & (nz == 0)].mean()) - 0.50) < 0.02  # and the spot is gone


def test_a_hand_over_a_followed_mark_is_left_as_it_is():
    # (12/17, the user: "손 겹치거나 보정 이상하게 안 들어가게 조심해") the spot under a hand is not healed into the hand
    L, c, m = _mark()
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:400, 0:400]
    Y = (0.55 + 0.004 * rng.standard_normal((400, 400))).astype(np.float32)
    Y[np.hypot(xx - c[0], yy - c[1]) < 4] -= 0.08
    z = np.zeros((400, 400), np.float32)
    hand = np.zeros((400, 400), np.float32)
    hand[:, int(c[0]) - 30:] = 1.0                                       # a hand over the spot and to its right
    job = types.SimpleNamespace(face=L, fmarks=[dict(m, at=[float(c[0]), float(c[1])])], masks={"skin": np.ones((400, 400), np.float32)},
                                fhands=((400, 400), (0, 400, 0, 400), hand))
    Y2 = E._followed_marks_fill(Y, z, z, job, 1.0, 220.0, lambda a, s: a)[0]
    assert np.array_equal(Y2[hand > 0], Y[hand > 0])
