"""(12/07, the user: "손이 지나가는 구간에 손 메우는 거 자동으로 해") a face mark is held off the hands' area on each frame (engine.FACE_MARK_HANDS): what of a
mark a hand lies over stays as it is, the rest of the mark is filled as before; with no hand (or FACE_MARK_HANDS 0) the fill is the same as before."""
import types

import numpy as np
import pytest

from baseline_util import face68


@pytest.fixture()
def RE():
    from contour.retouch import engine as E
    yield E
    E.use_consts({})


def _scene(RE, hands=None):
    H = W = 400
    L = face68(200.0, 200.0, 220.0)[:, :2].astype(np.float32)
    rng = np.random.default_rng(1)
    Y = (0.55 + 0.004 * rng.standard_normal((H, W))).astype(np.float32)
    Cb = np.zeros((H, W), np.float32)
    Cr = np.full((H, W), 0.03, np.float32)
    c = L[[1, 29, 41]].mean(0)                    # on the cheek, under the eye
    yy, xx = np.mgrid[0:H, 0:W]
    spot = np.hypot(xx - c[0], yy - c[1]) < 6
    Y[spot] -= 0.12
    Cr[spot] += 0.04
    m = RE.face_mark_make(L, float(c[0]), float(c[1]), 8.0)
    assert m is not None
    job = types.SimpleNamespace(fmarks=[m], face=np.c_[L, np.ones(68)], masks={"skin": np.ones((H, W), np.float32)}, fhands=hands, pid=0)
    M = lambda a, shape: a if a.shape == shape else __import__("cv2").resize(a, (shape[1], shape[0]))
    return Y, Cb, Cr, job, M, spot, c


def test_no_hand_fills_the_spot(RE):
    Y, Cb, Cr, job, M, spot, c = _scene(RE)
    Yo, _, _, d = RE._face_marks_fill(Y.copy(), Cb.copy(), Cr.copy(), job, 1.0, 220.0, 1.0, M)
    assert d is not None and float((Yo - Y)[spot].mean()) > 0.03


def test_a_hand_over_the_mark_leaves_it(RE):
    Y, Cb, Cr, job, M, spot, c = _scene(RE)
    area = np.zeros((400, 400), np.float32)
    area[int(c[1]) - 40:int(c[1]) + 40, int(c[0]) - 40:int(c[0]) + 40] = 1.0      # a hand over the mark
    job.fhands = ((400, 400), (0, 400, 0, 400), area)
    Yo, Cbo, Cro, d = RE._face_marks_fill(Y.copy(), Cb.copy(), Cr.copy(), job, 1.0, 220.0, 1.0, M)
    assert np.array_equal(Yo, Y) and np.array_equal(Cro, Cr)


def test_a_hand_elsewhere_changes_nothing(RE):
    Y, Cb, Cr, job, M, spot, c = _scene(RE)
    base = RE._face_marks_fill(Y.copy(), Cb.copy(), Cr.copy(), job, 1.0, 220.0, 1.0, M)[0]
    area = np.zeros((60, 60), np.float32) + 1.0
    job.fhands = ((400, 400), (0, 60, 0, 60), area)                                 # a hand in the corner
    Yo = RE._face_marks_fill(Y.copy(), Cb.copy(), Cr.copy(), job, 1.0, 220.0, 1.0, M)[0]
    assert np.array_equal(Yo, base)


def test_off_is_as_before(RE, monkeypatch):
    Y, Cb, Cr, job, M, spot, c = _scene(RE)
    base = RE._face_marks_fill(Y.copy(), Cb.copy(), Cr.copy(), job, 1.0, 220.0, 1.0, M)[0]
    job.fhands = ((400, 400), (0, 400, 0, 400), np.ones((400, 400), np.float32))
    monkeypatch.setattr(RE, "FACE_MARK_HANDS", 0.0)
    Yo = RE._face_marks_fill(Y.copy(), Cb.copy(), Cr.copy(), job, 1.0, 220.0, 1.0, M)[0]
    assert np.array_equal(Yo, base)


def test_frame_hands_from_the_store(RE):
    """_frame_hands: the hull of a hand's keypoints (and nothing where there is none)."""
    P, N = 1, 3
    st = types.SimpleNamespace(present=np.ones((P, N), bool), has_hands=True,
                               hand=np.full((P, N, 42, 3), np.nan, np.float32), hand_raw=np.full((P, N, 42, 3), np.nan, np.float32),
                               final=np.full((P, N, 17, 3), np.nan, np.float32))
    ang = np.linspace(0, 2 * np.pi, 21, endpoint=False)
    st.hand[0, 1, :21, 0] = 100 + 20 * np.cos(ang)
    st.hand[0, 1, :21, 1] = 120 + 20 * np.sin(ang)
    st.hand[0, 1, :21, 2] = 3.0
    assert RE._frame_hands(st, 0, (300, 300), 1.0, 1.0, 100.0) is None
    (y0, y1, x0, x1), a = RE._frame_hands(st, 1, (300, 300), 1.0, 1.0, 100.0)
    assert y0 <= 120 < y1 and x0 <= 100 < x1 and float(a[120 - y0, 100 - x0]) > 0.9


def test_a_forearm_alone_or_a_few_points_is_not_a_hand(RE):
    """(R21 sunrise c011) the forearm's reach from guessed joints of a close-up lay over the jaw: for the face marks only hands by their own points,
    and a hand of fewer than HAND_MIN_POINTS points is none."""
    P, N = 1, 2
    st = types.SimpleNamespace(present=np.ones((P, N), bool), has_hands=True,
                               hand=np.full((P, N, 42, 3), np.nan, np.float32), hand_raw=np.full((P, N, 42, 3), np.nan, np.float32),
                               final=np.full((P, N, 17, 3), np.nan, np.float32))
    from contour.track import skeleton as S
    st.final[0, 0, S.L_EL, :2] = (50, 250)
    st.final[0, 0, S.L_WR, :2] = (100, 180)
    assert RE._frame_hands(st, 0, (300, 300), 1.0, 1.0, 100.0, arms=False) is None
    assert RE._frame_hands(st, 0, (300, 300), 1.0, 1.0, 100.0) is not None
    st.hand[0, 1, :3, :2] = [[100, 100], [110, 100], [105, 110]]
    st.hand[0, 1, :3, 2] = 3.0
    assert RE._frame_hands(st, 1, (300, 300), 1.0, 1.0, 100.0, arms=False) is None


def test_unsure_whole_body_hand_points_are_not_a_hand(RE):
    """(R22 sunrise c011) no hand tracking in the cut, the whole-body model's hand points 1.7 ~ 2.9 sure on the jaw: not a hand for the marks."""
    P, N = 1, 2
    st = types.SimpleNamespace(present=np.ones((P, N), bool), has_hands=False,
                               hand=np.full((P, N, 42, 3), np.nan, np.float32), hand_raw=np.full((P, N, 42, 3), np.nan, np.float32),
                               final=np.full((P, N, 17, 3), np.nan, np.float32))
    ang = np.linspace(0, 2 * np.pi, 21, endpoint=False)
    for t, cf in ((0, 2.0), (1, 4.5)):
        st.hand_raw[0, t, :21, 0] = 100 + 20 * np.cos(ang)
        st.hand_raw[0, t, :21, 1] = 120 + 20 * np.sin(ang)
        st.hand_raw[0, t, :21, 2] = cf
    assert RE._frame_hands(st, 0, (300, 300), 1.0, 1.0, 100.0, arms=False, raw_sure=RE.HAND_RAW_SURE) is None
    assert RE._frame_hands(st, 1, (300, 300), 1.0, 1.0, 100.0, arms=False, raw_sure=RE.HAND_RAW_SURE) is not None
