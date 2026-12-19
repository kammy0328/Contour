"""(12/19, ILLIT POP HOLIDAY c007 c011 c028 c033 c049) members posing still were called pictures (사진) and left out of the retouch."""
import numpy as np
from types import SimpleNamespace
from contour.track import status as STT


def _store(figs, n=30, jitter=None):
    """figs: [(x, y, face_w, moving)]: a body of 17 points and a 68-point face per figure"""
    P = len(figs)
    final = np.full((P, n, 17, 3), np.nan, np.float32)
    face = np.full((P, n, 68, 2), np.nan, np.float32)
    rng = np.random.default_rng(0)
    base_f = rng.uniform(-0.5, 0.5, (68, 2)).astype(np.float32)
    base_f[0], base_f[16] = (-0.5, 0.0), (0.5, 0.0)
    for p, (x, y, w, moving, face_moves) in enumerate(figs):
        body = rng.uniform(-1, 1, (17, 2)).astype(np.float32) * 3 * w
        for t in range(n):
            b = body.copy()
            if moving:
                b = b + rng.normal(0, 0.08 * w, b.shape)
            final[p, t, :, :2] = b + (x, y)
            final[p, t, :, 2] = 1.0
            f = base_f * w
            if face_moves:
                f = f + rng.normal(0, 0.02 * w, f.shape)
            face[p, t] = f + (x, y - 2 * w)
    return SimpleNamespace(pids=np.arange(P), final=final, present=np.ones((P, n), bool), jump=np.zeros(n, bool), face=face,
                           face_vis=np.ones((P, n), np.float32), n=n)


def test_a_poster_beside_a_moving_person_is_still_a_picture():
    st = _store([(500, 900, 120, True, True), (1800, 400, 60, False, False)])
    assert STT.still_pictures(st, 3240.0) == {1}


def test_a_still_close_up_is_a_person():
    st = _store([(1600, 1000, 480, False, False), (500, 400, 40, True, True)])
    assert 0 not in STT.still_pictures(st, 3240.0)


def test_a_still_face_that_blinks_is_a_person():
    st = _store([(800, 1000, 90, False, True), (2400, 1000, 200, True, True)])
    assert STT.still_pictures(st, 3240.0) == set()


def test_no_one_moving_in_the_shot_means_no_pictures():
    st = _store([(700, 700, 86, False, False), (2300, 1750, 101, False, False)])
    assert STT.still_pictures(st, 3240.0) == set()


def test_a_tall_still_figure_is_a_person():
    # (ZB1 007: a player in the foreground, a silhouette with no face seen long enough)
    st = _store([(600, 1000, 30, False, False), (2400, 1000, 120, True, True)])
    st.face[0] = np.nan
    st.final[0, :, :, 1] = 300 + (st.final[0, :, :, 1] - st.final[0, :, :, 1].min()) * (1500 / max(1e-6, float(np.ptp(st.final[0, 0, :, 1]))))
    assert 0 in STT.still_pictures(st, 3840.0)
    assert 0 not in STT.still_pictures(st, 3840.0, 2160.0)
