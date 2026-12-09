import numpy as np


def test_keep_marks_kept_apart_from_remove_marks():
    from contour.core.project import norm_face_marks
    from contour.retouch import engine as RE
    ms = norm_face_marks([{"kind": "keep", "tri": [27, 39, 42], "bary": [0.4, 0.3, 0.3], "r": 0.02, "t0": 3, "t1": 9},
                          {"kind": "remove", "tri": [31, 35, 33], "bary": [0.2, 0.3, 0.5], "r": 0.01},
                          {"kind": "exclude", "tri": [1, 2, 3], "bary": [1, 0, 0]}])
    assert [m["kind"] for m in ms] == ["keep", "remove"]

    class PP:
        face_marks = ms
    assert [m["kind"] for m in RE._face_marks_on(PP, 5)] == ["remove"]
    assert [m["kind"] for m in RE._face_marks_on(PP, 5, "keep")] == ["keep"]
    assert RE._face_marks_on(PP, 12, "keep") is None


def test_fold_valley_caps_a_slope_keeps_a_crease():
    from contour.retouch import engine as RE
    old = RE.FOLD_VALLEY
    RE.FOLD_VALLEY = (0.12, 1.0, 0.002)
    try:
        h, w = 160, 300
        x = np.arange(w, dtype=np.float32)
        slope = np.tile(np.where(x < 150, 0.6, 0.6 - ((x - 150) / 150) ** 2 * 0.5).astype(np.float32), (h, 1))
        lift = np.zeros_like(slope)
        lift[:, 120:200] = 0.03
        out = RE._valley_cap(slope, slope + lift, (lift > 0).astype(np.float32), 500.0)
        assert float((out - slope).max()) <= 0.0021              # the cheek's shading slope: no plateau
        g = np.exp(-((x - 150) / 12) ** 2).astype(np.float32)
        crease = np.tile(0.6 - 0.04 * g, (h, 1))
        out2 = RE._valley_cap(crease, crease + 0.035 * g, (lift > 0).astype(np.float32), 500.0)
        assert abs(float((out2 - crease).max()) - 0.035) < 1e-4  # a real crease: filled as before
        assert float(out2.max()) <= 0.6 + 1e-5                     # never past its rims
        dark = crease - 0.01 * g
        out3 = RE._valley_cap(crease, dark, (lift > 0).astype(np.float32), 500.0)
        assert np.allclose(out3, dark)                             # darkening untouched
    finally:
        RE.FOLD_VALLEY = old
