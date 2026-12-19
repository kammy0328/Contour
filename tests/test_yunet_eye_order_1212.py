"""(1.38.5, the user's test001 12/12: a close-up with the face 2,850 px wide; the face was lost on 8 of 86 frames and drawn a third of its
size on 14 more while both landmark models had it right on every frame) the face detector's eyes are kept in the body's order of left and
right (orient.fix_left_right swaps them with the body models', which guess on a shot without a body); the face's solve reads them in the
face's own order (track.face.yunet_face), so a swap no longer makes the detector "disagree" with the landmarks (yunet_check) or draws the
face turned over onto swapped eyes (yunet_bridge)."""
import numpy as np
import pytest

from contour.track import face as FA
from contour.track import skeleton as S
from contour.track.store import TrackStore


def _face(cx, cy, w, deg=0.0):
    """68 landmarks (x, y, score) of a face w wide (jaw 0 to 16), its nose tip at (cx, cy), turned deg in the picture"""
    L = np.zeros((68, 2))
    a = np.linspace(0, np.pi, 17)
    L[0:17] = np.c_[-0.5 * np.cos(a), -0.25 + 0.85 * np.sin(a)]
    L[17:22] = np.c_[np.linspace(-0.38, -0.10, 5), [-0.36, -0.40, -0.41, -0.40, -0.37]]
    L[22:27] = np.c_[np.linspace(0.10, 0.38, 5), [-0.37, -0.40, -0.41, -0.40, -0.36]]
    L[27:31] = np.c_[np.zeros(4), np.linspace(-0.26, 0.0, 4)]
    L[31:36] = np.c_[np.linspace(-0.10, 0.10, 5), [0.07, 0.085, 0.09, 0.085, 0.07]]
    for i0, ex in ((36, -0.20), (42, 0.20)):
        L[i0:i0 + 6] = np.c_[ex + np.array([-0.07, -0.03, 0.03, 0.07, 0.03, -0.03]), -0.22 + np.array([0.0, -0.025, -0.025, 0.0, 0.02, 0.02])]
    L[48:55] = np.c_[np.linspace(-0.17, 0.17, 7), 0.27 + np.array([0.0, -0.03, -0.045, -0.04, -0.045, -0.03, 0.0])]
    L[55:60] = np.c_[np.linspace(0.11, -0.11, 5), 0.27 + np.array([0.04, 0.06, 0.065, 0.06, 0.04])]
    L[60:65] = np.c_[np.linspace(-0.12, 0.12, 5), 0.27 + np.array([0.0, -0.012, -0.015, -0.012, 0.0])]
    L[65:68] = np.c_[np.linspace(0.06, -0.06, 3), 0.27 + np.array([0.015, 0.02, 0.015])]
    r = np.deg2rad(deg)
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    out = np.zeros((68, 3), np.float32)
    out[:, :2] = (L * w) @ R.T + [cx, cy]
    out[:, 2] = 0.95
    return out


def _detector(lm, swapped=False, score=0.92):
    """raw["face_yunet"]'s row of a frame for these landmarks: nose, left eye, right eye (in the body's order when swapped)"""
    y = np.full((S.K, 3), np.nan, np.float32)
    le, re = lm[42:48, :2].mean(0), lm[36:42, :2].mean(0)
    y[0, :2], y[1, :2], y[2, :2] = lm[30, :2], (re if swapped else le), (le if swapped else re)
    y[:3, 2] = score
    return y


@pytest.mark.parametrize("deg", [0.0, 35.0, -95.0, 170.0])
def test_the_detectors_eyes_are_read_in_the_faces_own_order(deg):
    lm = _face(900.0, 700.0, 600.0, deg)
    want = np.array([lm[42:48, :2].mean(0), lm[36:42, :2].mean(0), lm[30, :2]])
    for sw in (False, True):
        assert np.allclose(FA.yunet_face(_detector(lm, sw)), want, atol=1e-3)
    assert not FA.bad_regions(lm)                                           # (the face made here is one the solve takes)


def _shot(n=24, swapped=range(5, 13), bare=(), w=600.0):
    """a face moving slowly through n frames, both landmark sources on it, the detector's eyes swapped on some frames; `bare`: frames where
    neither landmark model gave anything (the detector alone saw the face)"""
    st = TrackStore(n, [0])
    st.present[:] = True
    st.facing[:] = 1.0
    st.raw["face_yunet"] = np.full((1, n, S.K, 3), np.nan, np.float32)
    rng = np.random.default_rng(4)
    for t in range(n):
        lm = _face(900.0 + 6.0 * t, 700.0 + 2.0 * t, w, 12.0)
        st.raw["face_yunet"][0, t] = _detector(lm, t in swapped)
        if t in bare:
            continue
        for dst in (st.face_raw, st.face106_raw):
            dst[0, t] = lm
            dst[0, t, :, :2] += rng.normal(0, 0.4, (68, 2))
    return st


def _widths(st):
    return np.hypot(*(st.face[0, :, 16, :2] - st.face[0, :, 0, :2]).T)


def test_swapped_eyes_do_not_cost_the_landmarks_their_frames():
    st = _shot()
    assert np.array_equal(FA.yunet_check(st, st.face_raw), st.face_raw)     # nothing left out: the eyes are where the landmarks have them
    FA.solve_face(st, None, (0, st.n))
    w = _widths(st)
    assert np.isfinite(w).all() and np.abs(w / 600.0 - 1.0).max() < 0.03
    assert st.face_vis.min() > 0.9


def test_as_it_was_the_face_broke_on_those_frames(monkeypatch):
    monkeypatch.setattr(FA, "YUNET_EYE_ORDER", False)
    st = _shot()
    left_out = ~np.isfinite(FA.yunet_check(st, st.face_raw)[0, :, :, :2]).all((1, 2))
    assert left_out[5:13].all() and not left_out[:5].any()                  # 0.4 face sizes "off": the frames with swapped eyes
    FA.solve_face(st, None, (0, st.n))
    w = _widths(st)
    assert np.nanmin(w[5:13]) < 0.6 * 600.0 or not np.isfinite(w[5:13]).all()   # drawn onto the swapped eyes: a fraction of its size, or lost


def test_landmarks_on_another_place_are_still_left_out():
    """(11/30, LNGSHOT WANNA GO teaser: the whole-body model drew the face on the collar a face height below) what the check is for"""
    st = _shot(swapped=())
    for t in range(8, 12):
        st.face_raw[0, t, :, 1] += 0.9 * 600.0
    out = FA.yunet_check(st, st.face_raw)
    gone = ~np.isfinite(out[0, :, :, :2]).all((1, 2))
    assert gone[8:12].all() and gone.sum() == 4
    st2 = _shot(swapped=range(0, 24))                                       # ... whichever way round the detector's eyes are kept
    for t in range(8, 12):
        st2.face_raw[0, t, :, 1] += 0.9 * 600.0
    gone2 = ~np.isfinite(FA.yunet_check(st2, st2.face_raw)[0, :, :, :2]).all((1, 2))
    assert np.array_equal(gone2, gone)


def test_a_frame_the_detector_alone_saw_is_drawn_the_right_way_round():
    st = _shot(swapped=range(9, 14), bare=range(10, 13))
    raw = FA.fuse_sources([(st.face_raw, 1.0), (st.face106_raw, 2.0)])
    out = FA.yunet_bridge(st, raw, (0, st.n))
    for t in range(10, 13):
        want = _face(900.0 + 6.0 * t, 700.0 + 2.0 * t, 600.0, 12.0)
        assert np.isfinite(out[0, t, :, :2]).all()
        assert np.abs(out[0, t, :, :2] - want[:, :2]).max() < 0.02 * 600.0   # the donor's face on the detector's eyes and nose, not turned over
