"""(12/04) the tone mask with body regions made on the face's and the regions' box: the same as over the whole picture."""
import numpy as np
from contour.retouch import engine as EN


def _face(cx, cy, w):
    t = np.linspace(0, np.pi, 17)
    jaw = np.c_[cx - w / 2 * np.cos(t), cy + 0.2 * w * np.sin(t)]
    rest = np.c_[cx + np.random.RandomState(0).uniform(-0.3, 0.3, 51) * w, cy + np.random.RandomState(1).uniform(-0.35, 0.1, 51) * w]
    return np.vstack([jaw, rest]).astype(np.float32)


def test_tone_mask_roi_body_same():
    H, W = 720, 1280
    lm = _face(600, 300, 160)
    yy, xx = np.mgrid[0:H, 0:W]
    prob = np.clip(1 - np.hypot(xx - 600, yy - 330) / 260.0, 0, 1).astype(np.float32)
    body = ((np.abs(xx - 600) < 70) & (yy > 360) & (yy < 520)).astype(np.float32)
    old = EN.MASK_ROI_BODY
    try:
        EN.MASK_ROI_BODY = 0.0
        a = EN.tone_mask(lm, (H, W), prob, None, "face,neck", 160.0, 1.5, body)
        EN.MASK_ROI_BODY = 1.0
        b = EN.tone_mask(lm, (H, W), prob, None, "face,neck", 160.0, 1.5, body)
    finally:
        EN.MASK_ROI_BODY = old
    assert a.shape == b.shape and float(a.max()) > 0
    assert float(np.abs(a.astype(np.float64) - b).max()) < 1e-6


def _neck_inputs(seed=0, turn=0.0):
    from contour.retouch import engine as E
    S = E.S
    rs = np.random.RandomState(seed)
    H, W = 1440, 2560
    cx, cy, wf = 1200.0, 500.0, 260.0
    lm = _face(cx, cy, wf)
    lm[:17, 0] += turn * wf * np.linspace(0, 1, 17)
    yy, xx = np.mgrid[0:H, 0:W]
    prob = np.clip(1 - np.hypot(xx - cx, (yy - cy - 200) * 0.6) / 420.0 + rs.normal(0, 0.05, (H, W)), 0, 1).astype(np.float32)
    rgb = np.clip(np.dstack([prob * 200 + 30, prob * 150 + 40, prob * 120 + 50]) + rs.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
    nk = ((np.abs(xx - cx) < 110) & (yy > cy + 40) & (yy < cy + 330)).astype(np.float32)
    parse = {"neck": nk, "skin": np.clip(prob - nk, 0, 1), "cover": np.ones((H, W), np.float32), "trust": 0.8}
    kp = np.full((33, 3), np.nan, np.float32)
    sx = sy = 2560 / 3840.0
    kp[S.L_SH, :2] = [(cx + 300) / sx, (cy + 380) / sy]; kp[S.R_SH, :2] = [(cx - 300) / sx, (cy + 380) / sy]
    kp[S.L_WR, :2] = [(cx + 60) / sx, (cy + 300) / sy]; kp[S.L_EL, :2] = [(cx + 330) / sx, (cy + 620) / sy]
    hands = np.full((21, 3), np.nan, np.float32)
    hands[:, :2] = np.c_[(cx + 40 + rs.uniform(0, 90, 21)) / sx, (cy + 230 + rs.uniform(0, 110, 21)) / sy]
    protect = (rs.uniform(0, 1, (H, W)) > 0.999).astype(np.float32)
    return lm, kp, (H, W), sx, sy, prob, rgb, hands, parse, protect


def test_neck_mask_roi_same():
    from contour.retouch import engine as E
    old = E.MASK_ROI_NECK
    try:
        for seed, turn in ((0, 0.0), (1, 0.35)):
            lm, kp, shape, sx, sy, prob, rgb, hands, parse, protect = _neck_inputs(seed, turn)
            for hd in (None, hands):
                E.MASK_ROI_NECK = 0.0
                a = E.neck_mask(lm, kp, None, shape, sx, sy, prob, prob, 1.5, rgb, hd, parse, protect)
                E.MASK_ROI_NECK = 1.0
                assert E._neck_roi(lm, kp, None, shape, sx, sy, prob, prob, 1.5, rgb, hd, parse, protect) is not None
                b = E.neck_mask(lm, kp, None, shape, sx, sy, prob, prob, 1.5, rgb, hd, parse, protect)
                assert float(a.max()) > 0.1
                assert float(np.abs(a.astype(np.float64) - b).max()) == 0.0, (seed, turn, hd is None)
    finally:
        E.MASK_ROI_NECK = old
