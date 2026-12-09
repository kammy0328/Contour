"""(12/05) the skin mask made on the face's region: the same as over the whole picture (a matte with a hole, a cover, body regions)."""
import numpy as np, cv2
from contour.retouch import skin as SK


def _face(cx, cy, w):
    # a rough 68-point face: jaw, brows, nose, eyes, lips
    j = np.linspace(0, np.pi, 17)
    jaw = np.c_[cx - w / 2 * np.cos(j), cy + 0.55 * w * np.sin(j) - 0.05 * w]
    br = np.c_[np.r_[np.linspace(cx - 0.4 * w, cx - 0.1 * w, 5), np.linspace(cx + 0.1 * w, cx + 0.4 * w, 5)], np.full(10, cy - 0.25 * w)]
    nose = np.c_[np.r_[np.full(4, cx), np.linspace(cx - 0.1 * w, cx + 0.1 * w, 5)], np.r_[np.linspace(cy - 0.2 * w, cy + 0.05 * w, 4), np.full(5, cy + 0.12 * w)]]
    def eye(ex):
        a = np.linspace(0, 2 * np.pi, 7)[:6]
        return np.c_[ex - 0.09 * w * np.cos(a), cy - 0.12 * w + 0.03 * w * np.sin(a)]
    ey = np.vstack([eye(cx - 0.2 * w), eye(cx + 0.2 * w)])
    a = np.linspace(0, 2 * np.pi, 21)[:20]
    lips = np.c_[cx - 0.18 * w * np.cos(a), cy + 0.28 * w + 0.06 * w * np.sin(a)]
    return np.vstack([jaw, br, nose, ey, lips]).astype(np.float32)


def test_skin_mask_roi_same():
    H, W = 1440, 2560
    sx = sy = 2560 / 3840.0
    rs = np.random.RandomState(3)
    cx, cy, wf = 1300.0, 600.0, 240.0
    L = _face(cx, cy, wf)
    face = np.c_[L / sx, np.ones(68, np.float32)].astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    prob = np.clip(1.2 - np.hypot(xx - cx, (yy - cy) * 0.8) / 200.0 + rs.normal(0, 0.05, (H, W)), 0, 1).astype(np.float32)
    rgb = np.clip(np.dstack([prob * 180 + 40] * 3) + rs.normal(0, 5, (H, W, 3)), 0, 255).astype(np.uint8)
    alpha = (np.hypot(xx - cx, (yy - cy) * 0.6) < 420).astype(np.float32)
    cv2.circle(alpha, (int(cx + 50), int(cy + 20)), 30, 0, -1)
    parse = {"skin": np.clip(prob * 1.1, 0, 1), "hair": np.clip(1 - 2 * prob, 0, 1), "neck": np.zeros((H, W), np.float32),
             "cover": np.ones((H, W), np.float32), "trust": 0.85}
    cover = np.zeros((H, W), np.float32)
    cv2.circle(cover, (int(L[3, 0]), int(L[3, 1])), 25, 1.0, -1)
    body = ((np.abs(xx - cx) < 90) & (yy > cy + 120) & (yy < cy + 380)).astype(np.float32)
    job = SK.SkinJob(0, 0.7, 0.3, "face,neck", face, 1.0, 1500.0)
    old = SK.MASK_ROI
    try:
        for b_ in (None, body):
            SK.MASK_ROI = 0.0
            a = SK.skin_mask(job, rgb, sx, sy, alpha, None, parse, b_, cover, prob0=prob)
            SK.MASK_ROI = 1.0
            assert SK._skin_roi(job, rgb, sx, sy, alpha, None, parse, b_, cover, prob) is not None
            b = SK.skin_mask(job, rgb, sx, sy, alpha, None, parse, b_, cover, prob0=prob)
            assert float(a.max()) > 0.1
            # (1.38.1: the blurs and the morphology over the box round what is not 0 only, gpuops: the same numbers to float rounding)
            assert float(np.abs(a.astype(np.float64) - b).max()) < 1e-6
    finally:
        SK.MASK_ROI = old
