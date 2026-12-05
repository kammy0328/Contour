"""(12/05) soft_paint's join and face_prior worked on their box: the same as over the whole picture."""
import numpy as np, cv2
from contour.retouch import skin as SK
from test_skin_roi_1205 import _face


def _scene(seed=0):
    rs = np.random.RandomState(seed)
    H, W = 1440, 2560
    cx, cy, wf = 1250.0, 620.0, 300.0
    L = _face(cx, cy, wf)
    lm = np.c_[L, np.ones(68, np.float32)].astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    base = 150 + 40 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 260.0 ** 2))
    img = np.dstack([base + 30, base, base - 20]) + rs.normal(0, 4, (H, W, 3))
    # hair strands and a drawn line over the face and neck
    for k in range(6):
        x0 = cx - 120 + 45 * k
        cv2.line(img, (int(x0), int(cy - 200)), (int(x0 + 70), int(cy + 260)), (60, 45, 35), 2)
    cv2.line(img, (int(cx - 80), int(cy + 60)), (int(cx + 20), int(cy + 90)), (70, 60, 150), 3)
    cv2.line(img, (int(cx - 90), int(cy + 330)), (int(cx + 90), int(cy + 335)), (120, 110, 100), 2)
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    return rgb, lm


def test_soft_paint_and_prior_roi_same():
    for seed in (0, 1):
        rgb, lm = _scene(seed)
        model = (np.array([150.0, 115.0]), np.eye(2) * 0.02, 160.0)
        out = {}
        for fl in (False, True):
            SK.PAINT_ROI = SK.PRIOR_ROI = fl
            try:
                out[fl] = (SK.soft_paint(rgb, lm), SK.face_prior(lm, rgb, model))
            finally:
                SK.PAINT_ROI = SK.PRIOR_ROI = True
        (pa, fa), (pb, fb) = out[False], out[True]
        assert pa is not None and float(pa.max()) > 0.1
        assert np.array_equal(pa, pb)
        assert float(fa.max()) > 0.5 and np.array_equal(fa, fb)
