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


def test_binary_morphology_same_as_opencv():
    import cv2
    import pytest
    from contour.retouch import gpuops as G
    rng = np.random.default_rng(11)
    old = G.CPU_BIN_AREA
    G.CPU_BIN_AREA = 0
    try:
        _binary_cases(G, cv2, rng)
    finally:
        G.CPU_BIN_AREA = old
    with pytest.raises(LookupError):            # small elements stay with OpenCV
        G._morph_binary_cpu(np.zeros((50, 50), np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101)), None, 1, None, "max")


def _binary_cases(G, cv2, rng):
    import pytest
    for t in range(24):
        H, W = int(rng.integers(40, 220)), int(rng.integers(40, 220))
        src = np.zeros((H, W), np.uint8)
        for _ in range(int(rng.integers(0, 5))):
            cv2.ellipse(src, (int(rng.integers(0, W)), int(rng.integers(0, H))), (int(rng.integers(1, 30)), int(rng.integers(1, 30))),
                        float(rng.integers(0, 180)), 0, 360, 255, -1)
        if t % 4 == 0:
            src = ((rng.random((H, W)) > 0.97) * 255).astype(np.uint8)
        if t % 6 == 0:
            src[src > 0] = 1
        k = cv2.getStructuringElement([cv2.MORPH_ELLIPSE, cv2.MORPH_RECT, cv2.MORPH_CROSS][t % 3],
                                      (int(rng.integers(31, 260)) | 1, int(rng.integers(31, 260)) | 1))
        for op, f in (("max", cv2.dilate), ("min", cv2.erode)):
            assert np.array_equal(G._morph_binary_cpu(src, k, None, 1 + t % 2, None, op), f(src, k, iterations=1 + t % 2))
    with pytest.raises(LookupError):
        G._morph_binary_cpu(np.array([[0, 1, 2]] * 40, np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)), None, 1, None, "max")


def test_blur_crop_same_as_opencv():
    import cv2
    from contour.retouch import gpuops as G
    rng = np.random.default_rng(5)
    old = G.MIN_PIX
    G.MIN_PIX = 0
    try:
        crop = 0
        for t in range(160):
            H, W = int(rng.integers(30, 500)), int(rng.integers(30, 500))
            ch = (None, 3)[t % 2] if t % 5 == 0 else None
            dt = np.uint8 if t % 3 == 0 else np.float32
            f = np.zeros((H, W) if ch is None else (H, W, ch), dt)
            for _ in range(int(rng.integers(0, 3))):
                v = int(rng.integers(1, 256)) if dt == np.uint8 else float(rng.random())
                cv2.ellipse(f, (int(rng.integers(-40, W + 40)), int(rng.integers(-40, H + 40))), (int(rng.integers(1, 50)), int(rng.integers(1, 50))),
                            0, 0, 360, (v,) * (ch or 1), -1)
            sig = float(rng.choice([2.0, 5.0, 12.0, 30.0]))
            k = (0, 0) if t % 4 else (int(sig * 5) | 1, int(sig * 3) | 1)
            sy = 0 if t % 7 else sig * 0.6
            want = cv2.GaussianBlur(f, k, sig, sigmaY=sy)
            got = G.gaussian_blur(f, k, sig, sigmaY=sy)
            crop = G._state.get("blur_crop", 0)
            assert got.shape == want.shape and got.dtype == want.dtype
            assert float(np.abs(got.astype(np.float64) - want).max()) <= (1 if dt == np.uint8 else 1e-6)
        assert crop > 20
    finally:
        G.MIN_PIX = old


def test_morph_crop_same_as_opencv():
    import cv2
    from contour.retouch import gpuops as G
    rng = np.random.default_rng(8)
    n0 = G._state.get("morph_crop", 0)
    for t in range(200):
        H, W = int(rng.integers(40, 420)), int(rng.integers(40, 420))
        dt = np.uint8 if t % 2 else np.float32
        f = np.zeros((H, W), dt)
        for _ in range(int(rng.integers(0, 3))):
            v = int(rng.integers(1, 256)) if dt == np.uint8 else float(rng.random())
            cv2.ellipse(f, (int(rng.integers(-30, W + 30)), int(rng.integers(-30, H + 30))), (int(rng.integers(1, 40)), int(rng.integers(1, 40))), 0, 0, 360, v, -1)
        if t % 5 == 0:
            f = cv2.GaussianBlur(f, (0, 0), 4)
        if t % 9 == 0 and dt == np.float32:
            f[H // 2, W // 2] = -0.5                       # below 0: OpenCV
        k = cv2.getStructuringElement([cv2.MORPH_ELLIPSE, cv2.MORPH_RECT, cv2.MORPH_CROSS][t % 3], (int(rng.integers(15, 90)), int(rng.integers(15, 90))))
        it = 1 + (t % 4 == 0)
        anc = None if t % 6 else (min(3, k.shape[1] - 1), min(5, k.shape[0] - 1))
        for op, fcv in (("max", cv2.dilate), ("min", cv2.erode)):
            kw = {} if anc is None else {"anchor": anc}
            want = fcv(f, k, iterations=it, **kw)
            got = (G.dilate if op == "max" else G.erode)(f, k, iterations=it, **kw)
            assert np.array_equal(got, want), (t, op)
    assert G._state.get("morph_crop", 0) - n0 > 50


def test_blur_fft_same_as_opencv():
    import cv2
    from contour.retouch import gpuops as G
    rng = np.random.default_rng(2)
    n0 = G._state.get("blur_fft", 0)
    for t in range(16):
        H, W = int(rng.integers(40, 400)), int(rng.integers(40, 400))
        sh = (H, W) if t % 3 else (H, W, 3)
        f = rng.random(sh).astype(np.float32)
        sig = float(rng.choice([20.0, 45.0, 120.0]))
        k = (0, 0) if t % 4 else (int(sig * 5) | 1, 0)
        sy = 0 if t % 5 else sig * 0.5
        want = cv2.GaussianBlur(f, k, sig, sigmaY=sy)
        got = G._gauss_cpu(f, k, sig, sy, None)
        assert got.shape == want.shape and got.dtype == want.dtype
        assert float(np.abs(got - want).max()) < 1e-5
    assert G._state.get("blur_fft", 0) - n0 == 16


def test_grey_ring_morphology_same_as_opencv():
    import cv2
    from contour.retouch import gpuops as G
    rng = np.random.default_rng(4)
    old = G.CPU_BIN_AREA
    G.CPU_BIN_AREA = 0
    try:
        for t in range(30):
            H, W = int(rng.integers(40, 260)), int(rng.integers(40, 260))
            f = np.zeros((H, W), np.uint8)
            pts = (rng.random((5, 2)) * [W, H] * 4).astype(np.int32)
            cv2.fillPoly(f, [pts], 255, lineType=cv2.LINE_AA, shift=2)
            if t % 5 == 0:
                f = (f * 0.6).astype(np.uint8)
            k = cv2.getStructuringElement([cv2.MORPH_ELLIPSE, cv2.MORPH_RECT, cv2.MORPH_CROSS][t % 3],
                                          (int(rng.integers(31, 160)) | 1, int(rng.integers(31, 160)) | 1))
            it = 1 + (t % 4 == 0)
            for op, fc in (("max", cv2.dilate), ("min", cv2.erode)):
                assert np.array_equal(G._morph_grey_ring(f, k, None, it, None, op), fc(f, k, iterations=it)), (t, op)
    finally:
        G.CPU_BIN_AREA = old
