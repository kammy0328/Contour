"""(12/03, LNGSHOT WANNA GO main) engine.SKIN_CAST (a shaved beard's grey skin given its colour back along the skin's own hue) and engine.TONE_MARKS
(a patch of tone evened by hand, anchored on the face's landmarks). Both off (None) by default: nothing of them runs and the result is the same
bit for bit."""
from collections import defaultdict

import cv2
import numpy as np
import pytest

from baseline_util import face68

H = W = 520
WF = 220.0


@pytest.fixture()
def consts():
    from contour.retouch import engine as RE
    yield RE
    RE.use_consts({})


def _scene(RE, grey_chin=True, dark_patch=None):
    """A face of even skin colour (texture on it) on a grey ground; the skin below the mouth greyer (a beard's shade) when grey_chin; dark_patch
    (x, y, r): a soft darker disk on the cheek. Returns rgb 0..1, the frame, the landmarks."""
    rng = np.random.default_rng(3)
    lm = face68(260.0, 170.0, WF).astype(np.float32)
    L = lm[:, :2]
    c = L.mean(0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    face = np.clip((0.62 * WF - np.hypot(xx - c[0], yy - c[1])) / 3.0 + 0.5, 0, 1)
    neck = np.zeros((H, W), np.float32)
    neck[int(c[1]):int(c[1] + 1.2 * WF), int(c[0] - 0.3 * WF):int(c[0] + 0.3 * WF)] = 1.0
    skin = np.clip(np.maximum(face, neck), 0, 1)
    tex = 0.02 * cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 1.2)
    lum = 0.55 + tex - 0.15 * np.clip((yy - c[1]) / WF, 0, 1)             # darker down the face (a shade under the chin)
    col = np.array([0.20, 0.0, -0.14], np.float32)                         # skin: r up, b down, about the luma
    k = np.ones((H, W), np.float32)
    mouth_y = float((L[62, 1] + L[66, 1]) * 0.5)
    if grey_chin:
        k = 1.0 - 0.6 * np.clip((yy - mouth_y) / 12.0, 0, 1)             # 40 % of the colour left below the mouth
    rgb = lum[..., None] * (1.0 + k[..., None] * col[None, None, :])
    if dark_patch is not None:
        px, py, pr = dark_patch
        rgb = rgb * (1.0 - 0.12 * np.clip((pr - np.hypot(xx - px, yy - py)) / (0.4 * pr) + 0.5, 0, 1))[..., None]
    rgb = np.where(skin[..., None] > 0.5, rgb, 0.5)
    v = defaultdict(float)                                                  # every slider at 0: only the two stages can move anything
    masks = {"skin": skin.copy(), "skinx": skin.copy(), "neck": neck * (1.0 - face)}
    from contour.retouch import skin as SK
    job = RE.Job(p=0, pid=0, v=v, keep=0.3, scope="face,neck", grain_size=1.0, face=lm, face_w=1.0, scale=1500.0, masks=masks, wf_src=WF)
    job.skin = SK.SkinJob(0, 0.0, 0.3, "face,neck", lm, 1.0, 1500.0, None)
    return np.clip(rgb, 0, 1).astype(np.float32), RE.RetouchFrame(t=0, jobs=[job], proxy_wh=(W, H), src_wh=(W, H)), lm, skin


def _work(RE, rgb, rf):
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    return RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0), (Y, Cb, Cr)


def test_off_by_default():
    from contour.retouch import engine as RE
    assert RE.SKIN_CAST is None and RE.TONE_MARKS is None


def test_skin_cast_gives_the_grey_chin_its_colour_and_leaves_the_rest(consts):
    RE = consts
    rgb, rf, lm, skin = _scene(RE)
    (y0, cb0, cr0), (Y, Cb, Cr) = _work(RE, rgb, rf)
    assert np.array_equal(cb0, Cb) and np.array_equal(cr0, Cr) and np.array_equal(y0, Y), "off: nothing moves (every slider is at 0)"
    rgb, rf, lm, skin = _scene(RE)
    RE.use_consts({"SKIN_CAST": {"0": {"k": 1.0, "zone": ["jaw", "neck"], "edge": None}}})
    (y1, cb1, cr1), _ = _work(RE, rgb, rf)
    L = lm[:, :2]
    c = L.mean(0)
    chin = (slice(int(L[57, 1] + 0.06 * WF), int(L[8, 1] - 0.03 * WF)), slice(int(c[0] - 0.12 * WF), int(c[0] + 0.12 * WF)))
    cheek = (slice(int(L[30, 1] - 0.05 * WF), int(L[30, 1] + 0.05 * WF)), slice(int(L[30, 0] + 0.2 * WF), int(L[30, 0] + 0.3 * WF)))
    r_cheek = float((Cr[cheek] / Y[cheek]).mean())
    assert float((Cr[chin] / Y[chin]).mean()) < 0.55 * r_cheek, "the scene: the chin has less than half the cheek's colour"
    assert float((cr1[chin] / y1[chin]).mean()) > 0.9 * r_cheek, "with the stage it has the cheek's colour for its brightness"
    assert np.array_equal(y1, Y), "the brightness is not touched"
    assert float(np.abs(cr1 - Cr)[cheek].max()) < 1e-4 and float(np.abs(cb1 - Cb)[cheek].max()) < 1e-4, "the cheek, coloured as it should be, stays"
    out = skin < 0.25
    assert float(np.abs(cr1 - Cr)[out].max()) == 0.0, "nothing off the skin"
    # another person's number: nothing
    rgb, rf, lm, skin = _scene(RE)
    RE.use_consts({"SKIN_CAST": {"7": {}}})
    (y2, cb2, cr2), _ = _work(RE, rgb, rf)
    assert np.array_equal(cr2, Cr) and np.array_equal(cb2, Cb)


def test_skin_cast_only_adds_colour(consts):
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    RE.use_consts({"SKIN_CAST": {"*": {"k": 1.0, "zone": ["face"], "edge": None}}})
    (y1, cb1, cr1), (Y, Cb, Cr) = _work(RE, rgb, rf)
    sat0 = np.hypot(Cb, Cr)
    sat1 = np.hypot(cb1, cr1)
    assert float((sat0 - sat1).max()) < 1e-6, "no pixel loses colour"
    assert float(np.abs(sat1 - sat0)[skin > 0.99].mean()) < 0.004, "and an evenly coloured face hardly moves"


def test_tone_mark_evens_a_dark_patch_inside_its_ellipse_only(consts):
    RE = consts
    lm0 = face68(260.0, 170.0, WF).astype(np.float32)
    px, py, pr = float(lm0[30, 0] + 0.27 * WF), float(lm0[30, 1] + 0.02 * WF), 0.06 * WF
    rgb, rf, lm, skin = _scene(RE, grey_chin=False, dark_patch=(px, py, pr))
    m = RE.tone_mark_make(lm, px, py, 1.5 * pr, 1.5 * pr, 0.0, y_k=1.0, c_k=0.0, lean=1)
    assert m is not None and m["kind"] == "tone" and len(m["tri"]) == 3 and abs(sum(m["bary"]) - 1.0) < 1e-4
    pl = RE.tone_mark_place(lm, m)
    assert abs(pl[0] - px) < 0.5 and abs(pl[1] - py) < 0.5 and abs(pl[2] - 1.5 * pr) < 0.5, "the mark lies where it was made"
    RE.use_consts({"TONE_MARKS": {"0": [m]}})
    (y1, cb1, cr1), (Y, Cb, Cr) = _work(RE, rgb, rf)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot(xx - px, yy - py)
    core = d < 0.5 * pr
    ring = (d > 2.2 * pr) & (d < 2.8 * pr) & (skin > 0.99)
    dip0 = float(Y[ring].mean() - Y[core].mean())
    dip1 = float(y1[ring].mean() - y1[core].mean())
    assert dip0 > 0.04, "the scene: the patch is darker than the skin round it"
    assert dip1 < 0.35 * dip0, "the mark takes most of it to the skin round it"
    far = d > 1.5 * pr * (1.0 + 2.5 * RE.TONE_MARK_SOFT) + 12
    assert float(np.abs(y1 - Y)[far].max()) == 0.0, "nothing outside the ellipse and its soft edge"
    assert np.array_equal(cb1, Cb) and np.array_equal(cr1, Cr), "c 0: the colour stays"
    hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 1.0)                     # (finer than the membrane's grid: 6 cells across the radius)
    assert float(np.abs(hp(y1) - hp(Y))[core].mean()) < 0.2 * float(np.abs(hp(Y))[core].mean()), "the skin's fine texture in the patch stays"
    # the frames it is on
    m2 = dict(m, t0=5, t1=9)
    rgb, rf, lm, skin = _scene(RE, grey_chin=False, dark_patch=(px, py, pr))
    RE.use_consts({"TONE_MARKS": {"0": [m2]}})
    (y2, _, _), _ = _work(RE, rgb, rf)
    assert np.array_equal(y2, Y), "frame 0 is not in 5..9"


def test_tone_mark_follows_the_face(consts):
    RE = consts
    lm = face68(260.0, 170.0, WF).astype(np.float32)
    m = RE.tone_mark_make(lm, float(lm[30, 0] + 40.0), float(lm[30, 1] + 10.0), 20.0, 10.0, 15.0)
    lm2 = lm.copy()
    lm2[:, :2] = (lm[:, :2] - lm[30, :2]) * 1.5 + lm[30, :2] + np.array([30.0, -20.0], np.float32)     # the face larger and moved
    a, b = RE.tone_mark_place(lm, m), RE.tone_mark_place(lm2, m)
    assert abs(b[0] - (lm2[30, 0] + 60.0)) < 0.6 and abs(b[1] - (lm2[30, 1] + 15.0)) < 0.6
    assert abs(b[2] - 1.5 * a[2]) < 0.2 and abs(b[3] - 1.5 * a[3]) < 0.2 and abs(b[4] - a[4]) < 1e-4


def _hue(Cb, Cr, w):
    return float(np.degrees(np.arctan2(float(Cr[w].mean()), -float(Cb[w].mean()))))


def test_tone_mark_on_the_lip_evens_a_pale_patch_there(consts):
    """A TONE_MARKS mark with "on": "lip": a pale patch on the lip is taken to the lip round it; without it the same mark does nothing there (the
    lips are no skin of the masks); the skin beside the lips stays."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lips = np.zeros((H, W), np.uint8)
    cv2.fillPoly(lips, [np.round(L[48:60]).astype(np.int32)], 1)
    opening = np.zeros((H, W), np.uint8)
    cv2.fillPoly(opening, [np.round(L[60:68]).astype(np.int32)], 1)
    lipm = (lips > 0) & (opening == 0)
    assert int(lipm.sum()) > 300, "the scene: the lips have an area"
    for k in ("skin", "skinx"):
        rf.jobs[0].masks[k][lips > 0] = 0.0                                # the masks hold no lips
    rgb = rgb.copy()
    rgb[lipm] = rgb[lipm] * np.array([1.0, 0.72, 0.78], np.float32)        # the lips: redder than the skin
    c = 0.5 * (L[51] + L[62])                                              # the upper lip's middle
    patch = np.clip((0.022 * WF - np.hypot((xx - c[0]) * 0.6, yy - c[1])) / 2.0 + 0.5, 0, 1) * lipm
    rgb = np.clip(rgb * (1.0 + 0.22 * patch[..., None]), 0, 1).astype(np.float32)   # the patch: paler
    core = patch > 0.9
    ring = lipm & (patch < 0.05) & (np.hypot(xx - c[0], yy - c[1]) < 0.09 * WF)
    assert int(core.sum()) > 20 and int(ring.sum()) > 40
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    gap0 = float(Y[core].mean() - Y[ring].mean())
    assert gap0 > 0.05, "the scene: the patch is paler than the lip round it"
    P = L[[48, 54, 51]].astype(np.float64)
    A = np.array([[P[0][0], P[1][0], P[2][0]], [P[0][1], P[1][1], P[2][1]], [1.0, 1.0, 1.0]])
    bary = np.linalg.solve(A, np.array([c[0], c[1], 1.0]))
    mark = dict(id="lip", kind="tone", tri=[48, 54, 51], bary=[float(v) for v in bary], t0=0, t1=-1, rx=0.06, ry=0.03, ang=0.0, y=1.0, c=1.0, lean=-1)
    RE.use_consts({"TONE_MARKS": {"0": [mark]}})
    y0, cb0, cr0 = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert np.array_equal(y0[core], Y[core]), "a mark not laid on the lips leaves the lips (no mask of the skin holds them)"
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, on="lip")]}})
    y1, cb1, cr1 = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    gap1 = float(y1[core].mean() - y1[ring].mean())
    assert gap1 < 0.6 * gap0, "on the lips the patch is taken towards the lip round it (%.3f -> %.3f)" % (gap0, gap1)
    off = cv2.dilate(lips, np.ones((7, 7), np.uint8)) == 0                 # (the lips' own soft edge: a pixel or two)
    assert np.array_equal(y1[off], Y[off]) and np.array_equal(cb1[off], Cb[off]), "nothing off the lips"
    near = (lips == 0) & ~off
    assert float(np.abs(y1[near] - Y[near]).max()) < 0.25 * gap0, "and next to nothing on their very edge"
    # "upper_lip": the same on the upper lip, and the lower lip is no part of it
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, on="upper_lip")]}})
    y2, cb2, cr2 = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert float(y2[core].mean() - y2[ring].mean()) < 0.6 * gap0
    low = np.zeros((H, W), np.uint8)
    cv2.fillPoly(low, [np.round(np.vstack([L[48][None], 0.5 * (L[61] + L[67])[None], 0.5 * (L[62] + L[66])[None], 0.5 * (L[63] + L[65])[None], L[54:60]])).astype(np.int32)], 1)
    low = cv2.erode(low, np.ones((7, 7), np.uint8)) > 0
    assert int(low.sum()) > 50 and np.array_equal(y2[low], Y[low]), "the lower lip is left by a mark on the upper"
    # the lips by what they look like: a dark opening inside the outer lips is no lip (the inner landmarks sit off the real edge)
    wf_ = float(np.hypot(*(L[16] - L[0])))
    Yd = Y.copy()
    hole_ = cv2.dilate(opening, np.ones((9, 9), np.uint8)) > 0             # the real opening: wider than the inner landmarks say
    Yd[hole_] = 0.02
    zl = RE._lips_only(L, (H, W), wf_, Yd, Cb, Cr, "lip")
    zg = RE._lips_only(L, (H, W), wf_, None, None, None, "lip")
    edge_ = hole_ & (opening == 0) & (cv2.erode(lips, np.ones((5, 5), np.uint8)) > 0)
    assert int(edge_.sum()) > 20
    assert float(zl[edge_].mean()) < 0.2 < float(zg[edge_].mean()), "the dark margin is out with the planes given, in by the landmarks alone"


def test_skin_hue_turns_a_red_nose_back_and_leaves_the_cheek(consts):
    """SKIN_HUE: the nose's skin, redder in hue than the face's, is turned back to within the tolerance; the brightness and the cheek stay. The
    nose is where the landmarks put it (their hull up to between the eyes) when the part layer holds none."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nose = np.clip((0.07 * WF - np.hypot(xx - L[29, 0], yy - L[29, 1])) / 3.0 + 0.5, 0, 1)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    # a pink nose: its colour turned 12 degrees towards red (Cb up), the same strength
    a = np.radians(12.0) * nose
    Cb2 = Cb * np.cos(a) + Cr * np.sin(a)
    Cr2 = Cr * np.cos(a) - Cb * np.sin(a)
    core = nose > 0.9
    cheek = (np.hypot(xx - (L[30, 0] + 0.28 * WF), yy - L[30, 1]) < 0.05 * WF)
    h_cheek = _hue(Cb2, Cr2, cheek)
    assert _hue(Cb2, Cr2, core) > h_cheek + 10.0, "the scene: the nose is 12 degrees redder"
    RE.use_consts({"SKIN_HUE": {"0": {"zone": ["nose"], "k": 1.0, "tol": 2.0, "edge": None}}})
    y1, cb1, cr1 = RE.process_ycc(Y.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb1, cr1, core) < h_cheek + 3.0, "the nose is within the tolerance of the face's hue"
    assert np.array_equal(y1, Y), "the brightness is not touched"
    assert np.array_equal(cb1[cheek], Cb2[cheek]) and np.array_equal(cr1[cheek], Cr2[cheek]), "the cheek is not in the zone"
    far = skin < 0.25
    assert np.array_equal(cb1[far], Cb2[far]) and np.array_equal(cr1[far], Cr2[far]), "nothing off the skin"


def test_skin_hue_root_reaches_the_hollow_beside_the_nose_and_leaves_the_eye(consts):
    """SKIN_HUE's zone "root" (037, 060: "the pimple between the brows" is a red patch in the hollow between a brow's inner end and the eye's
    inner corner): the hollow is skin there even where the masks keep it out with the eyes and the brows; the eye's own opening stays."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # the masks keep a block round each eye and brow out (as the part layer's do): from the brow down to under the eye, in to the nose's side
    job = rf.jobs[0]
    for a_, b_, br, left in ((36, 42, slice(17, 22), True), (42, 48, slice(22, 27), False)):
        pts = np.vstack([L[a_:b_], L[br]])
        x0_, x1_ = int(pts[:, 0].min() - 0.03 * WF), int(pts[:, 0].max() + 0.03 * WF)
        if left:
            x1_ = int(L[27, 0] - 0.04 * WF)
        else:
            x0_ = int(L[27, 0] + 0.04 * WF)
        y0_, y1_ = int(pts[:, 1].min() - 0.03 * WF), int(pts[:, 1].max() + 0.04 * WF)
        for k in ("skin", "skinx"):
            job.masks[k][y0_:y1_, x0_:x1_] = 0.0
    # the patch: in from the line of the left brow's inner end and the left eye's inner corner, halfway to the root
    c = 0.5 * (L[21] + L[39]) + 0.5 * (L[27] - 0.5 * (L[21] + L[39]))
    patch = np.clip((0.035 * WF - np.hypot(xx - c[0], yy - c[1])) / 3.0 + 0.5, 0, 1)
    eye = np.zeros((H, W), np.float32)
    cv2.fillConvexPoly(eye, np.round(L[36:42]).astype(np.int32), 1.0)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    a = np.radians(12.0) * np.maximum(patch, eye)                        # the patch and the eye's opening: 12 degrees redder
    Cb2 = Cb * np.cos(a) + Cr * np.sin(a)
    Cr2 = Cr * np.cos(a) - Cb * np.sin(a)
    core = patch > 0.9
    assert float(job.masks["skin"][core].max()) == 0.0, "the scene: the patch lies where the masks hold no skin"
    cheek = (np.hypot(xx - (L[30, 0] + 0.28 * WF), yy - L[30, 1]) < 0.05 * WF)
    h_cheek = _hue(Cb2, Cr2, cheek)
    assert _hue(Cb2, Cr2, core) > h_cheek + 10.0
    RE.use_consts({"SKIN_HUE": {"0": {"zone": ["glabella"], "k": 1.0, "tol": 1.0}}})
    y0, cb0, cr0 = RE.process_ycc(Y.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb0, cr0, core) > h_cheek + 8.0, "between the brows alone the hollow is not reached"
    RE.use_consts({"SKIN_HUE": {"0": {"zone": ["glabella", "root"], "k": 1.0, "tol": 1.0}}})
    y1, cb1, cr1 = RE.process_ycc(Y.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb1, cr1, core) < h_cheek + 2.5, "with the root the patch has the face's hue"
    assert np.array_equal(y1, Y), "the brightness is not touched"
    inner = cv2.erode(eye, np.ones((3, 3), np.uint8)) > 0.5
    moved = float(max(np.abs(cb1 - Cb2)[inner].max(), np.abs(cr1 - Cr2)[inner].max()))
    assert moved < 1e-5 and float(np.abs(cb1 - Cb2)[core].mean()) > 0.005, "the eye's own opening is left (%.6f)" % moved
    assert np.array_equal(cb1[cheek], Cb2[cheek]) and np.array_equal(cr1[cheek], Cr2[cheek]), "the cheek is not in the zone"


def test_skin_hue_by_turns_the_whole_face(consts):
    """SKIN_HUE with `by` and the zone "face": a face red all over (nothing of its own to go by) is turned by that many degrees."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    face = skin > 0.9
    h0 = _hue(Cb, Cr, face)
    RE.use_consts({"SKIN_HUE": {"0": {"zone": ["face"], "by": -6.0, "tol": 1.0, "k": 1.0, "cap": 0.05, "edge": None}}})
    y1, cb1, cr1 = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    h1 = _hue(cb1, cr1, face)
    assert h0 - 5.5 < h1 < h0 - 4.0, "turned by 6 degrees less the tolerance of 1 (%.1f -> %.1f)" % (h0, h1)
    assert np.array_equal(y1, Y)
    RE.use_consts({"SKIN_HUE": {"1": {"zone": ["face"], "by": -6.0}}})
    y2, cb2, cr2 = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert np.array_equal(cb2, Cb) and np.array_equal(cr2, Cr), "another person's setting moves nothing here"


def test_red_spots_take_a_scab_off_the_ridge_and_a_red_dot_off_the_wing(consts):
    """RED_SPOTS: on the nose a dark scab on the ridge is lifted to the skin round it and a red dot beside it loses its red; a nostril (far
    darker) and the slope of a shade stay; off (None) nothing moves."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    root = 0.5 * (L[39] + L[42])
    scab = root + 0.55 * (L[30] - root)
    dot = L[30] + np.array([0.06 * WF, -0.05 * WF], np.float32)
    nostril = L[33] + np.array([-0.045 * WF, 0.0], np.float32)
    blob = lambda p, r: np.clip((r - np.hypot(xx - p[0], yy - p[1])) / 1.5 + 0.5, 0, 1)
    ms, md, mn = blob(scab, 0.012 * WF), blob(dot, 0.012 * WF), blob(nostril, 0.02 * WF)
    Y2 = Y * (1.0 - 0.13 * ms) * (1.0 - 0.75 * mn)                             # the scab 13 % down, the nostril far darker
    Y2 = Y2 * (1.0 - 0.25 * np.clip((xx - L[30, 0]) / (0.25 * WF), 0, 1) * (np.abs(yy - L[29, 1]) < 0.1 * WF))      # a shade's slope beside the nose
    a = np.radians(14.0) * md
    Cb2 = Cb * np.cos(a) + Cr * np.sin(a)
    Cr2 = (Cr * np.cos(a) - Cb * np.sin(a)) * (1.0 + 0.25 * md)                # the dot: redder and more of it
    Y2, Cb2, Cr2 = Y2.astype(np.float32), Cb2.astype(np.float32), Cr2.astype(np.float32)
    y0, cb0, cr0 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert np.array_equal(y0, Y2) and np.array_equal(cr0, Cr2), "off: nothing moves"
    RE.use_consts({"RED_SPOTS": {"0": {"lift_red": 0.0}}})
    y1, cb1, cr1 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    cs, cd, cn = ms > 0.9, md > 0.9, mn > 0.9
    ring = (blob(scab, 0.03 * WF) > 0.9) & (ms < 0.05)
    assert float(Y2[cs].mean()) < 0.9 * float(Y2[ring].mean()), "the scene: the scab is dark"
    assert float(y1[cs].mean()) > 0.95 * float(y1[ring].mean()), "the scab is lifted to the skin round it"
    assert float((y1 - Y2).min()) > -1e-6, "nothing is darkened"
    ringd = (blob(dot, 0.03 * WF) > 0.9) & (md < 0.05)
    assert _hue(Cb2, Cr2, cd) > _hue(Cb2, Cr2, ringd) + 10.0, "the scene: the dot is red"
    assert _hue(cb1, cr1, cd) < _hue(cb1, cr1, ringd) + 5.0, "the dot is near the colour of the skin round it (14 degrees off before)"
    assert np.array_equal(y1[cn], Y2[cn]) and np.array_equal(cr1[cn], Cr2[cn]), "the nostril stays"
    slope = (np.abs(yy - L[29, 1]) < 0.08 * WF) & (xx > L[30, 0] + 0.16 * WF) & (xx < L[30, 0] + 0.22 * WF)
    assert np.array_equal(y1[slope], Y2[slope]), "a shade's slope is no spot"
    far = skin < 0.25
    assert np.array_equal(y1[far], Y2[far]) and np.array_equal(cr1[far], Cr2[far])
    RE.use_consts({"RED_SPOTS": {"3": {}}})
    y2, cb2, cr2 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert np.array_equal(y2, Y2) and np.array_equal(cr2, Cr2), "another person's setting moves nothing here"


def test_red_spots_outline_takes_a_red_dot_on_the_face_s_edge_against_a_brim(consts):
    """RED_SPOTS `outline`: a red dot on the nose's ridge where the face ends against a cap's dark brim (above) and the sky (below): the masks
    of the skin fade out before the outline and the brim's dark takes a nostril's margin, so by default the dot stays; with `outline` it loses
    its red, and the brim and the sky stay as they are."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    xo = float(L[30, 0] + 0.02 * WF)                                         # the outline: a line down the ridge's side
    out_ = np.clip((xx - xo) / 1.5 + 0.5, 0, 1)                              # 1 off the face (a soft, 1.5 px edge)
    brim = yy < float(L[29, 1] + 0.02 * WF)
    bg_y = np.where(brim, 0.12, 0.9).astype(np.float32)                      # the brim's dark above, the sky below: both colourless
    dot = np.array([xo - 0.014 * WF, float(L[28, 1] + 0.3 * (L[29, 1] - L[28, 1]))], np.float32)      # on the skin, right at the outline, under the brim
    md = np.clip((0.012 * WF - np.hypot(xx - dot[0], yy - dot[1])) / 1.5 + 0.5, 0, 1)
    a = np.radians(14.0) * md
    Cb2 = Cb * np.cos(a) + Cr * np.sin(a)
    Cr2 = (Cr * np.cos(a) - Cb * np.sin(a)) * (1.0 + 0.25 * md)
    Y2 = Y * (1.0 - 0.08 * md)
    Y2 = (Y2 * (1.0 - out_) + bg_y * out_).astype(np.float32)
    Cb2 = (Cb2 * (1.0 - out_)).astype(np.float32)
    Cr2 = (Cr2 * (1.0 - out_)).astype(np.float32)
    fade = np.clip((xo - 0.03 * WF - xx) / (0.03 * WF), 0, 1)                # the masks: out within 0.03 face widths of the outline
    for k in ("skin", "skinx"):
        rf.jobs[0].masks[k] = (rf.jobs[0].masks[k] * fade).astype(np.float32)
    cd = md > 0.9
    ringd = (np.hypot(xx - dot[0], yy - dot[1]) < 0.035 * WF) & (md < 0.05) & (xx < xo - 3) & (yy > dot[1] - 0.02 * WF)
    assert int(cd.sum()) > 8 and int(ringd.sum()) > 30
    assert _hue(Cb2, Cr2, cd) > _hue(Cb2, Cr2, ringd) + 10.0, "the scene: the dot is red"
    RE.use_consts({"RED_SPOTS": {"0": {}}})
    y0, cb0, cr0 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb0, cr0, cd) > _hue(cb0, cr0, ringd) + 8.0, "by default the dot on the outline stays"
    RE.use_consts({"RED_SPOTS": {"0": {"outline": True}}})
    y1, cb1, cr1 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb1, cr1, cd) < _hue(cb1, cr1, ringd) + 5.0, "with `outline` it is near the colour of the skin round it"
    off = xx > xo + 4
    assert np.array_equal(y1[off], Y2[off]) and np.array_equal(cb1[off], Cb2[off]) and np.array_equal(cr1[off], Cr2[off]), "the brim and the sky stay"


def test_red_spots_at_holds_a_faint_spot_and_find_off_leaves_the_others(consts):
    """RED_SPOTS `at`: a red dot too faint to be found (a pimple smeared by a move) is still taken where the frame's `at` says it is, and only
    on that frame; with `find`: False a dot that would be found elsewhere is left and the held one is still taken. Without `at` and with
    `find` as it is nothing changes."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    faint = L[30] + np.array([0.06 * WF, -0.05 * WF], np.float32)               # on the wing
    strong = L[30] + np.array([-0.07 * WF, -0.04 * WF], np.float32)             # on the other
    blob = lambda p, r: np.clip((r - np.hypot(xx - p[0], yy - p[1])) / 1.5 + 0.5, 0, 1)
    mf, ms = blob(faint, 0.012 * WF), blob(strong, 0.012 * WF)
    a = np.radians(3.0) * mf + np.radians(14.0) * ms
    Cb2 = (Cb * np.cos(a) + Cr * np.sin(a)).astype(np.float32)
    Cr2 = ((Cr * np.cos(a) - Cb * np.sin(a)) * (1.0 + 0.05 * mf + 0.25 * ms)).astype(np.float32)
    Y2 = Y.astype(np.float32)
    cf, cs_ = mf > 0.9, ms > 0.9
    ringf = (blob(faint, 0.03 * WF) > 0.9) & (mf < 0.05)
    rings = (blob(strong, 0.03 * WF) > 0.9) & (ms < 0.05)
    h0 = _hue(Cb2, Cr2, cf) - _hue(Cb2, Cr2, ringf)
    assert 2.0 < h0 < 8.0, "the scene: the faint dot is a little red"
    RE.use_consts({"RED_SPOTS": {"0": {}}})
    y0, cb0, cr0 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb0, cr0, cf) - _hue(cb0, cr0, ringf) > 0.8 * h0, "too faint to be found: it stays"
    assert _hue(cb0, cr0, cs_) < _hue(cb0, cr0, rings) + 5.0, "the strong one is found and taken"
    at = {"0": [[float(faint[0]), float(faint[1]), 0.02 * WF]]}
    RE.use_consts({"RED_SPOTS": {"0": {"at": at}}})
    y1, cb1, cr1 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb1, cr1, cf) - _hue(cb1, cr1, ringf) < 0.4 * h0, "held: the faint dot is taken"
    assert _hue(cb1, cr1, cs_) < _hue(cb1, cr1, rings) + 5.0, "and the found one as before"
    far = np.hypot(xx - faint[0], yy - faint[1]) > 0.25 * WF
    assert np.array_equal(y1[far], y0[far]) and np.array_equal(cr1[far], cr0[far]), "away from the held place: as without it"
    assert float(np.abs(cr1 - cr0)[cs_].max()) < 2e-3 and float(np.abs(y1 - y0)[cs_].max()) < 2e-3, "the found one beside it: as good as the same"
    RE.use_consts({"RED_SPOTS": {"0": {"at": {"7": at["0"]}}}})
    y2, cb2, cr2 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert np.array_equal(y2, y0) and np.array_equal(cr2, cr0) and np.array_equal(cb2, cb0), "a place of another frame: nothing of it here"
    RE.use_consts({"RED_SPOTS": {"0": {"at": at, "find": False}}})
    y3, cb3, cr3 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb3, cr3, cf) - _hue(cb3, cr3, ringf) < 0.4 * h0, "find off: the held one is taken"
    assert np.array_equal(cr3[cs_], Cr2[cs_]) and np.array_equal(y3[cs_], Y2[cs_]), "and the other is left"
    RE.use_consts({"RED_SPOTS": {"0": {"find": False}}})
    y4, cb4, cr4 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert np.array_equal(y4, Y2) and np.array_equal(cr4, Cr2), "find off and no place: nothing moves"
    # the planes as a person's piece of the picture (APPLY_ROI): the place is given in the whole picture's px
    rf.piece_xy = (40, 25)
    at_p = {"0": [[float(faint[0]) + 40.0, float(faint[1]) + 25.0, 0.02 * WF]]}
    RE.use_consts({"RED_SPOTS": {"0": {"at": at_p, "find": False}}})
    y5, cb5, cr5 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert np.array_equal(y5, y3) and np.array_equal(cr5, cr3) and np.array_equal(cb5, cb3), "laid by the piece's corner"


def test_red_spots_at_side_keeps_a_held_place_s_lift_off_the_brim(consts):
    """RED_SPOTS `at` on the face's outline against a dark brim that is coloured like dark skin (so `outline` takes it for skin): the held
    place's disc lies half on the brim and the brim's edge is lifted with the dot; with `at_side` the brim stays as it is and the dot is
    still taken."""
    RE = consts
    rgb, rf, lm, skin = _scene(RE, grey_chin=False)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    xo = float(L[30, 0] + 0.02 * WF)                                         # the outline: a line down the ridge's side
    out_ = np.clip((xx - xo) / 1.5 + 0.5, 0, 1)                              # 1 off the face
    dot = np.array([xo - 0.012 * WF, float(L[28, 1] + 0.3 * (L[29, 1] - L[28, 1]))], np.float32)
    md = np.clip((0.012 * WF - np.hypot(xx - dot[0], yy - dot[1])) / 1.5 + 0.5, 0, 1)
    a = np.radians(14.0) * md
    Cb2 = Cb * np.cos(a) + Cr * np.sin(a)
    Cr2 = (Cr * np.cos(a) - Cb * np.sin(a)) * (1.0 + 0.25 * md)
    Y2 = Y * (1.0 - 0.08 * md)
    k_ = 0.45                                                                 # the brim: the skin's own colour at 0.45 of its brightness (a brown)
    Y2 = (Y2 * (1.0 - out_) + k_ * Y * out_).astype(np.float32)
    Cb2 = (Cb2 * (1.0 - out_) + k_ * Cb * out_).astype(np.float32)
    Cr2 = (Cr2 * (1.0 - out_) + k_ * Cr * out_).astype(np.float32)
    fade = np.clip((xo - 0.03 * WF - xx) / (0.03 * WF), 0, 1)                # the masks: out within 0.03 face widths of the outline
    for k in ("skin", "skinx"):
        rf.jobs[0].masks[k] = (rf.jobs[0].masks[k] * fade).astype(np.float32)
    cd = md > 0.9
    ringd = (np.hypot(xx - dot[0], yy - dot[1]) < 0.035 * WF) & (md < 0.05) & (xx < xo - 3)
    brim = (xx > xo + 2) & (np.hypot(xx - dot[0], yy - dot[1]) < 0.06 * WF)
    assert int(cd.sum()) > 8 and int(brim.sum()) > 30
    at = {"0": [[float(dot[0] + 0.006 * WF), float(dot[1]), 0.025 * WF]]}
    cfg = {"outline": True, "far": [0.3, 0.4], "at": at, "find": False, "cap": 0.14}
    RE.use_consts({"RED_SPOTS": {"0": cfg}})
    y1, cb1, cr1 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert _hue(cb1, cr1, cd) < _hue(cb1, cr1, ringd) + 5.0, "the held dot is taken"
    assert float((y1 - Y2)[brim].max()) > 0.02, "and without `at_side` the brim's edge is lifted with it"
    RE.use_consts({"RED_SPOTS": {"0": dict(cfg, at_side=True)}})
    y2, cb2, cr2 = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    assert float(np.abs(y2 - Y2)[brim].max()) < 0.004, "with `at_side` the brim stays"
    assert _hue(cb2, cr2, cd) < _hue(cb2, cr2, ringd) + 5.0, "and the dot is still taken"


def test_tone_mark_cover_goes_off_when_something_covers_its_ellipse(consts):
    """A TONE_MARKS mark with "cover": on as before while its ellipse is the person's skin; off when a share of it is not (a hand before the
    face: the masks leave it out)."""
    RE = consts
    lm0 = face68(260.0, 170.0, WF).astype(np.float32)
    cx_ = float(lm0[:, 0].mean())
    patch = (float(lm0[2, 0] + 0.2 * WF * np.sign(cx_ - lm0[2, 0])), float(lm0[2, 1]), 0.05 * WF)      # on the cheek, in from the jaw's line
    rgb, rf, lm, skin = _scene(RE, grey_chin=False, dark_patch=patch)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    assert float(skin[int(patch[1]), int(patch[0])]) > 0.9
    mark = RE.tone_mark_make(L, patch[0], patch[1], 0.08 * WF, 0.08 * WF, y_k=1.0, c_k=0.0, lean=1)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    RE.use_consts({"TONE_MARKS": {"0": [mark]}})
    y0, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=[0.85, 0.97])]}})
    y1, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert float(np.abs(y0 - Y).max()) > 0.02 and np.array_equal(y1, y0), "its ellipse all skin: the mark with `cover` is the mark without"
    # a hand over a third of the ellipse: no skin of the masks there
    hand = (xx < patch[0] - 0.02 * WF) & (np.hypot(xx - patch[0], yy - patch[1]) < 0.2 * WF)
    for k in ("skin", "skinx"):
        rf.jobs[0].masks[k] = np.where(hand, 0.0, rf.jobs[0].masks[k]).astype(np.float32)
    RE.use_consts({"TONE_MARKS": {"0": [mark]}})
    y2, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=[0.85, 0.97])]}})
    y3, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert float(np.abs(y2 - Y).max()) > 0.01, "without `cover` the half covered mark still works on what skin is left"
    assert np.array_equal(y3, Y), "with `cover` it is off"


def test_tone_mark_cover_layer_goes_off_under_a_sleeve_the_old_masks_hold(consts):
    """A TONE_MARKS mark while the part layer's masks are in use (the masks before the layer's kept on the job): a sleeve over the mark is "skin"
    to the masks before the layer's, so "cover" alone leaves the mark on and it evens the sleeve; with "cover_layer" the share is counted on
    the layer's skin and the mark is off. On a clean cheek the mark with "cover_layer" is the mark without."""
    RE = consts
    lm0 = face68(260.0, 170.0, WF).astype(np.float32)
    cx_ = float(lm0[:, 0].mean())
    patch = (float(lm0[2, 0] + 0.2 * WF * np.sign(cx_ - lm0[2, 0])), float(lm0[2, 1]), 0.05 * WF)      # on the cheek, in from the jaw's line
    rgb, rf, lm, skin = _scene(RE, grey_chin=False, dark_patch=patch)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mark = RE.tone_mark_make(L, patch[0], patch[1], 0.08 * WF, 0.08 * WF, y_k=1.0, c_k=0.0, lean=1)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    job = rf.jobs[0]
    job._part_old = skin.copy()                           # the masks before the layer's: the whole face
    cov = [0.85, 0.97]
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=cov)]}})
    y0, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=cov, cover_layer=[0.6, 0.85])]}})
    y1, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert float(np.abs(y0 - Y).max()) > 0.02 and np.array_equal(y1, y0), "a clean cheek: the mark with `cover_layer` is the mark without"
    # a sleeve over the mark: the layer's skin leaves it out, the masks before the layer's still hold it
    sleeve = np.hypot(xx - patch[0], yy - patch[1]) < 0.2 * WF
    for k in ("skin", "skinx"):
        job.masks[k] = np.where(sleeve, 0.0, job.masks[k]).astype(np.float32)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=cov)]}})
    y2, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=cov, cover_layer=[0.6, 0.85])]}})
    y3, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert float(np.abs(y2 - Y).max()) > 0.01, "`cover` alone: the mark is on, on what the old masks call skin"
    assert np.array_equal(y3, Y), "with `cover_layer` it is off"
    # without the masks before the layer's (no part layer in use) `cover_layer` says nothing
    job._part_old = None
    for k in ("skin", "skinx"):
        job.masks[k] = skin.copy()
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=cov)]}})
    y4, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, cover=cov, cover_layer=[0.6, 0.85])]}})
    y5, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert np.array_equal(y4, y5)


def test_tone_mark_like_keeps_a_brim_s_colour_out_of_the_skin(consts):
    """A TONE_MARKS mark whose ellipse reaches a cap's brim (teal) that the skin's masks hold: without "like" the membrane takes the brim for
    skin round the ellipse and lays its colour on the skin; with it the skin's colour stays its own, the dark patch is still evened, and
    the brim itself is left as it is. On skin alone the mark with "like" is the mark without."""
    RE = consts
    lm0 = face68(260.0, 170.0, WF).astype(np.float32)
    cx_ = float(lm0[:, 0].mean())
    patch = (float(lm0[2, 0] + 0.2 * WF * np.sign(cx_ - lm0[2, 0])), float(lm0[2, 1]), 0.04 * WF)      # on the cheek, in from the jaw's line
    rgb, rf, lm, skin = _scene(RE, grey_chin=False, dark_patch=patch)
    L = lm[:, :2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mark = RE.tone_mark_make(L, patch[0], patch[1], 0.07 * WF, 0.07 * WF, y_k=1.0, c_k=1.0, lean=1)
    Y, Cb, Cr = RE.rgb_to_ycc(rgb)
    RE.use_consts({"TONE_MARKS": {"0": [mark]}})
    a = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, like=True)]}})
    b = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    assert float(np.abs(a[0] - Y).max()) > 0.02
    assert float(np.abs(b[0] - a[0]).max()) < 0.004 and float(np.abs(b[2] - a[2]).max()) < 0.004, "all skin round it: nothing changes with `like`"
    # a teal brim over the ellipse's upper third; the masks still call it skin (their soft edge)
    brim = yy < patch[1] - 0.025 * WF
    rgb2 = np.where(brim[..., None], np.array([0.05, 0.42, 0.45], np.float32)[None, None, :], rgb).astype(np.float32)
    rgb2 = cv2.GaussianBlur(rgb2, (0, 0), 1.0)
    Y2, Cb2, Cr2 = RE.rgb_to_ycc(rgb2)
    below = (np.hypot(xx - patch[0], yy - patch[1]) < 0.05 * WF) & (yy > patch[1] - 0.025 * WF + 4) & (skin > 0.9)      # the skin in the ellipse
    onbrim = (np.hypot(xx - patch[0], yy - patch[1]) < 0.06 * WF) & (yy < patch[1] - 0.025 * WF - 4)
    RE.use_consts({"TONE_MARKS": {"0": [mark]}})
    c = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    RE.use_consts({"TONE_MARKS": {"0": [dict(mark, like=True)]}})
    d = RE.process_ycc(Y2.copy(), Cb2.copy(), Cr2.copy(), rf, 1.0)
    lv = 224.0
    bleed0 = float((Cr2 - c[2])[below].max()) * lv           # how much red the skin lost (towards the brim's teal), levels
    bleed1 = float((Cr2 - d[2])[below].max()) * lv
    assert bleed0 > 4.0, "without `like` the brim's colour comes onto the skin (%.1f levels)" % bleed0
    assert bleed1 < 1.5, "with `like` the skin keeps its colour (%.1f levels)" % bleed1
    assert float(np.abs(d[2] - Cr2)[onbrim].max()) * lv < 1.0 and float(np.abs(d[0] - Y2)[onbrim].max()) < 0.004, "the brim is left as it is"
    assert float(np.abs(c[2] - Cr2)[onbrim].max()) * lv > 3.0, "(without `like` the brim took the skin's colour)"
    core = np.hypot(xx - patch[0], yy - patch[1]) < 0.5 * patch[2]
    assert float((d[0] - Y2)[core & below].mean()) > 0.02, "the dark patch is still evened"
