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


def _bridge_store(have):
    st = store(have)
    st.has_face = True
    st.face_vis = np.ones(st.present.shape, np.float32)
    for t, h in enumerate(have):
        if h:
            st.face[0, t, :, 0] = t
    return st


def test_edge_bridge_off_by_default():
    assert RE.FACE_EDGE_BRIDGE is False
    assert RE._face_bridge(_bridge_store([False] + [True] * 10), 0, 0, 2) is None


def test_edge_bridge_takes_the_nearest_frame(monkeypatch):
    monkeypatch.setattr(RE, "FACE_EDGE_BRIDGE", True)
    monkeypatch.setattr(RE, "FACE_GAP_BRIDGE", 2)
    st = _bridge_store([False, False] + [True] * 10 + [False])
    b = RE._face_bridge(st, 0, 0, 2)
    assert b is not None and float(b[0][0, 0]) == 2.0
    assert RE._face_bridge(st, 0, 12, 2) is not None
    assert w(st)[2:5] == [1.0, 1.0, 1.0], "no ramp next to a bridged edge"
    st = _bridge_store([False] * 3 + [True] * 10)
    assert RE._face_bridge(st, 0, 0, 2) is None, "more than the bridge: still a gap"


def test_row_morphology_same_as_opencv():
    import cv2
    from contour.retouch import gpuops as G
    rng = np.random.default_rng(5)
    a = cv2.GaussianBlur(rng.random((700, 520)).astype(np.float32), (0, 0), 4)
    b = (rng.random((700, 520)) > 0.97).astype(np.uint8) * 255
    old = G.CPU_ROWS_AREA
    try:
        G.CPU_ROWS_AREA = (1, 1)
        for ks in [(121, 121), (161, 101), (80, 141)]:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ks)
            for src in (a, b):
                assert np.array_equal(G._morph_rows_cpu(src, k, None, 1, None, "max"), cv2.dilate(src, k))
                assert np.array_equal(G._morph_rows_cpu(src, k, None, 1, None, "min"), cv2.erode(src, k))
        n = a.copy()
        n[10, 10] = np.nan
        import pytest
        with pytest.raises(LookupError):
            G._morph_rows_cpu(n, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121)), None, 1, None, "max")
    finally:
        G.CPU_ROWS_AREA = old
