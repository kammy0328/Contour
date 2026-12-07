"""12/07 (IZNA IWALY 1207 KOKO_#1): FACE_RAMP: the face's retouch fades in where its landmarks come back after a gap and out before one; the
cut's edges, a shot change and a short dip the bridge covers are not gaps; off by default."""
import types

import numpy as np

from contour.retouch import engine as RE


def store(have, cuts=()):
    T = len(have)
    face = np.zeros((1, T, 68, 3), np.float32)
    for t, h in enumerate(have):
        if not h:
            face[0, t] = np.nan
    jump = np.zeros(T, bool)
    for c in cuts:
        jump[c - 1] = True
    return types.SimpleNamespace(present=np.ones((1, T), bool), face=face,
                                 connected=lambda a, b: not jump[min(a, b):max(a, b)].any())


def w(st, R=6):
    return [round(RE._face_ramp(st, 0, t, R), 3) for t in range(st.present.shape[1])]


def test_default_off():
    assert RE.FACE_RAMP == 0


def test_gap_in_middle_ramps_both_sides():
    have = [True] * 20 + [False] * 10 + [True] * 20
    r = w(store(have))
    assert r[:13] == [1.0] * 13 and r[-13:] == [1.0] * 13, "edges of the cut are not gaps"
    assert r[19] < 0.2 and r[30] < 0.2, "next to the gap: a small share"
    assert all(b >= a for a, b in zip(r[30:37], r[31:38])), "rises after the gap"
    assert all(b <= a for a, b in zip(r[13:19], r[14:20])), "falls before the gap"


def test_face_from_a_gap_at_the_start():
    have = [False] * 25 + [True] * 30
    r = w(store(have))
    assert r[25] < 0.2 and r[31] == 1.0


def test_short_dip_and_shot_change_are_not_gaps(monkeypatch):
    monkeypatch.setattr(RE, "FACE_GAP_BRIDGE", 2)
    have = [True] * 15 + [False] * 2 + [True] * 15
    assert min(w(store(have))[i] for i in range(32) if have[i]) == 1.0
    have = [True] * 30
    assert w(store(have, cuts=(15,))) == [1.0] * 30
