"""NOSE_SHADE_KEEP (12/08, IZNA IWALY 1207 SEBI_#2): the shade beside the nose wings keeps its shape, the broad tone and the fine texture work stay."""
import numpy as np
import cv2

from contour.retouch import engine as RE


class _J:
    def __init__(self, L):
        self.face = L
        self.wf_src = float(np.hypot(*(L[16, :2] - L[0, :2])))


def _face(w=400.0, cx=300.0, cy=300.0):
    L = np.full((68, 3), np.nan, np.float32)
    L[0, :2] = [cx - w / 2, cy]
    L[16, :2] = [cx + w / 2, cy]
    L[33, :2] = [cx, cy + 40]
    L[31, :2] = [cx - 30, cy + 35]
    L[35, :2] = [cx + 30, cy + 35]
    return L


def _run(Y, Y_in, L):
    w = RE._nose_shade_zone(_J(L), Y.shape, 1.0)
    return Y - w * RE._shade_band(Y - Y_in, w, float(np.hypot(*(L[16, :2] - L[0, :2])))), w


def test_off_by_default():
    assert RE.NOSE_SHADE_KEEP is None


def test_shade_kept_tone_kept(monkeypatch):
    monkeypatch.setattr(RE, "NOSE_SHADE_KEEP", (0.035, 0.075, 0.003, 0.06))
    L = _face()
    h, w = 600, 600
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # the shade beside the left wing: a dark crescent-like blob 10 px wide
    c = L[31, :2] + (L[31, :2] - L[33, :2]) / np.hypot(*(L[31, :2] - L[33, :2])) * 14
    shade = -0.06 * np.exp(-(((xx - c[0]) / 5.0) ** 2 + ((yy - c[1]) / 12.0) ** 2))
    Y_in = (0.5 + shade).astype(np.float32)
    # the stages: the shade lifted away, the whole face 0.01 brighter
    Y = (0.51 + 0.0 * shade).astype(np.float32)
    out, wz = _run(Y, Y_in, L)
    i, j = int(round(c[1])), int(round(c[0]))
    # the shade's depth against its surroundings is back (within 20 %)
    depth_in = Y_in[i, j] - Y_in[i, j + 40]
    depth_out = out[i, j] - out[i, j + 40]
    assert abs(depth_out - depth_in) < 0.2 * abs(depth_in)
    # the broad tone stays: far from the zone nothing changes, and inside the zone the mean level keeps the +0.01
    assert np.allclose(out[50:100, 50:100], Y[50:100, 50:100])
    assert abs(float(out[i - 60:i + 60, j - 60:j + 60].mean() - Y_in[i - 60:i + 60, j - 60:j + 60].mean()) - 0.01) < 0.004


def test_fine_texture_work_stays(monkeypatch):
    monkeypatch.setattr(RE, "NOSE_SHADE_KEEP", (0.035, 0.075, 0.003, 0.06))
    L = _face()
    rng = np.random.default_rng(0)
    Y_in = (0.5 + 0.01 * rng.standard_normal((600, 600))).astype(np.float32)
    Y = cv2.GaussianBlur(Y_in, (0, 0), 1.5)          # a texture smoothing
    out, wz = _run(Y, Y_in, L)
    sel = wz > 0.9
    hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 3)
    # the smoothed texture is not given back to the source's grain (most of the fine change stays)
    assert hp(out)[sel].std() < 0.6 * hp(Y_in)[sel].std()


def test_eye_white_dered_off_by_default_and_takes_red_down(monkeypatch):
    assert RE.EYE_WHITE_V2_DERED == 0.0
    rng = np.random.default_rng(1)
    h, w = 60, 80
    Y = np.full((h, w), 0.8, np.float32)
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = (0.01 + 0.004 * rng.standard_normal((h, w))).astype(np.float32)
    Cr[:, 30:40] += 0.03                       # a soft wide red line
    m = np.zeros((h, w), np.float32); m[10:50, 10:70] = 1.0
    a = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED", 1.0)
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    line = (slice(10, 50), slice(30, 40))
    assert float(b[2][line].mean()) < float(a[2][line].mean()) - 0.02
    assert np.allclose(b[0], a[0])                                   # the luma is not touched
    assert np.allclose(b[2][0:10], a[2][0:10])                       # outside the white nothing changes


def test_eye_white_dered_keeps_the_lid(monkeypatch):
    h, w = 60, 80
    Y = np.full((h, w), 0.8, np.float32)
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = np.full((h, w), 0.01, np.float32)
    Y[44:50] = 0.55; Cr[44:50] = 0.08                # the waterline inside the soft edge: darker, much redder
    m = np.zeros((h, w), np.float32); m[10:50, 10:70] = 1.0
    a = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED", 1.0)
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    assert np.allclose(b[2][44:50], a[2][44:50], atol=1e-4)


def _lm_one_eye():
    lm = np.full((68, 2), np.nan, np.float32)
    lm[36] = (10, 30); lm[37] = (25, 12); lm[38] = (55, 12); lm[39] = (70, 30); lm[40] = (55, 48); lm[41] = (25, 48)
    return lm


def test_eye_white_dered_keeps_the_lower_lid_band(monkeypatch):
    # the white's pink rim along the lower lid stays (taken to the white's level it went grey); the same red higher up comes down
    h, w = 60, 80
    Y = np.full((h, w), 0.8, np.float32)
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = np.full((h, w), 0.01, np.float32); Cr[44:50] = 0.03; Cr[16:28, 30:50] = 0.03
    m = np.zeros((h, w), np.float32); m[10:50, 10:70] = 1.0
    a = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0, lm=_lm_one_eye())
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED", 1.0)
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0, lm=_lm_one_eye())
    assert np.allclose(b[2][45:49, 30:50], a[2][45:49, 30:50], atol=1e-3)
    assert float(b[2][18:26, 32:48].mean()) < float(a[2][18:26, 32:48].mean()) - 0.01


def test_eye_white_dered_takes_a_corner_vein_keeps_the_white_tint(monkeypatch):
    # a soft red line from the white's corner (touching its edge) comes down; the white's own even tint does not move (no greying of the whole white)
    h, w = 60, 80
    Y = np.full((h, w), 0.8, np.float32)
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = np.full((h, w), 0.02, np.float32)
    Cr[28:33, 10:45] = 0.05                                          # from the left edge of the white inwards, 5 px wide
    m = np.zeros((h, w), np.float32); m[10:50, 10:70] = 1.0
    a = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED", 1.0)
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    assert float(b[2][29:32, 20:40].mean()) < float(a[2][29:32, 20:40].mean()) - 0.015
    assert np.allclose(b[2][40:48, 20:60], a[2][40:48, 20:60], atol=1e-3)     # the white's own tint


def test_eye_white_dered_wider_mask_reaches_the_corner_and_keeps_the_caruncle(monkeypatch):
    h, w = 60, 80
    Y = np.full((h, w), 0.8, np.float32)
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = np.full((h, w), 0.01, np.float32)
    Cr[26:34, 12:20] = 0.035                                         # red at the outer corner (36 at x 10)
    Cr[26:34, 62:70] = 0.035                                         # pink at the inner corner (39 at x 70)
    m = np.zeros((h, w), np.float32); m[14:46, 22:58] = 1.0           # the vein fill's (shrunk) white: the corners outside it
    m2 = np.zeros((h, w), np.float32); m2[12:48, 10:72] = 1.0         # DERED's own white
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED", 1.0)
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0, lm=_lm_one_eye(), mC2=m2)
    assert float(b[2][27:33, 14:19].mean()) < 0.025                   # the outer corner's red comes down
    assert float(b[2][28:32, 66:70].mean()) > 0.033                   # the caruncle stays


def test_face_keep_spot_switch_exists():
    assert RE.FACE_KEEP_SPOT is None


def test_eye_white_dered_ygate_off_by_default_keeps_the_iris_rim(monkeypatch):
    assert RE.EYE_WHITE_V2_DERED_YGATE is None
    h, w = 60, 120
    Y = np.full((h, w), 0.8, np.float32)
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = np.full((h, w), 0.01, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    iris = np.hypot(xx - 40, yy - 30) < 14
    Y[iris] = 0.35; Cr[iris] = 0.045                 # brown iris, redder than the white
    Cr[:, 95:99] += 0.03                             # a soft red line far from the iris
    m = np.zeros((h, w), np.float32); m[5:55, 5:115] = 1.0
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED", 1.0)
    a = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    assert float(a[2][iris].mean()) < 0.045 - 0.01                  # without the gate the iris loses its red (went grey)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED_YGATE", (0.72, 0.85))
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    assert np.allclose(b[2][iris], a[2][iris] * 0 + Cr[iris], atol=2e-3)    # the iris keeps its colour
    line = (slice(10, 50), slice(95, 99))
    assert float(b[2][line].mean()) < float(Cr[line].mean()) - 0.02         # the vein away from it still goes


def _eyes_img():
    h, w = 120, 400
    rgb = np.full((h, w, 3), (0.62, 0.48, 0.40), np.float32)           # skin
    lm = np.full((68, 2), np.nan, np.float32)
    lm[0] = (0, 60); lm[16] = (400, 60)
    for base, cx in ((36, 100), (42, 300)):
        pts = np.array([(cx - 60, 60), (cx - 30, 35), (cx + 30, 35), (cx + 60, 60), (cx + 30, 85), (cx - 30, 85)], np.float32)
        lm[base:base + 6] = pts
        m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        rgb[m > 0] = (0.86, 0.82, 0.80)                                   # the white
        cv2.circle(rgb, (cx, 60), 22, (0.30, 0.24, 0.16), -1)              # the iris
        cv2.circle(rgb, (cx - 18, 52), 4, (0.97, 0.97, 0.97), -1)          # a catchlight on its rim
    rgb = rgb + 0.02 * np.random.default_rng(3).standard_normal(rgb.shape).astype(np.float32)
    return np.clip(rgb, 0, 1), lm


def test_eye_white_iris_out_and_corner_only(monkeypatch):
    assert RE.EYE_WHITE_V2_CORNER_ONLY == 0.0 and RE.EYE_WHITE_V2_IRIS_OUT == 0.0 and RE.EYE_WHITE_V2_WIDE_FILL is False
    rgb, lm = _eyes_img()
    a = RE._eye_white_mask_v2(lm, rgb, 0.98)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_CORNER_ONLY", 0.3)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_IRIS_OUT", 0.02)
    b = RE._eye_white_mask_v2(lm, rgb, 0.98)
    for cx in (100, 300):
        side = (slice(50, 70), slice(cx - 50, cx - 38))
        assert float(b[side].mean()) > 0.8 * float(a[side].mean()) > 0.1          # the white beside the iris stays
        assert float(a[50:55, cx - 20:cx - 15].max()) > 0.8                       # without the switches the catchlight was white
        assert float(b[50:55, cx - 20:cx - 15].max()) < 0.1                       # now it is out


def test_eye_white_rim_all_keeps_the_lower_edge_everywhere(monkeypatch):
    assert RE.EYE_WHITE_V2_RIM_ALL is False
    lm = _lm_one_eye()
    h, w = 60, 80
    Y = np.full((h, w), 0.8, np.float32)
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = np.full((h, w), 0.01, np.float32)
    Y[44:46, 22:30] = 0.70; Cr[44:46, 22:30] = 0.05     # the white's dark pink lower edge, near the outer corner (36)
    m = np.zeros((h, w), np.float32); m[14:47, 12:68] = 1.0
    monkeypatch.setattr(RE, "EYE_WHITE_V2_DERED", 1.0)
    a = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0, lm=lm)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_RIM_ALL", True)
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0, lm=lm)
    edge = (slice(44, 46), slice(22, 30))
    assert np.allclose(b[0][edge], Y[edge], atol=2e-3) and np.allclose(b[2][edge], Cr[edge], atol=2e-3)
    assert not (np.allclose(a[0][edge], Y[edge], atol=2e-3) and np.allclose(a[2][edge], Cr[edge], atol=2e-3))


def test_eye_white_ysmooth_evens_dots_keeps_outside(monkeypatch):
    assert RE.EYE_WHITE_V2_YSMOOTH == 0.0
    rng = np.random.default_rng(5)
    h, w = 60, 80
    Y = np.full((h, w), 0.8, np.float32)
    Y[20:40, 20:60] += 0.03 * rng.standard_normal((20, 40)).astype(np.float32)     # dotted white
    Cb = np.full((h, w), -0.01, np.float32)
    Cr = np.full((h, w), 0.01, np.float32)
    m = np.zeros((h, w), np.float32); m[15:45, 15:65] = 1.0
    a = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    monkeypatch.setattr(RE, "EYE_WHITE_V2_YSMOOTH", 0.9)
    b = RE._eye_white_apply_v2(Y.copy(), Cb.copy(), Cr.copy(), m, m, 400.0, 1.0, 1.0)
    core = (slice(22, 38), slice(22, 58))
    assert float(b[0][core].std()) < 0.6 * float(a[0][core].std())
    assert np.allclose(b[0][0:10], a[0][0:10])
