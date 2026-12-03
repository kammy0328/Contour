"""(12/03, MG SUNRISE second feedback) engine.PART_MASKS / PART_FREE and track.partlayer: the skin's and the neck's masks made from the parts SAM 3.1's
finder found round a face (skin, face, hair, clothing, hand, lips, nose, ear, eye, eyebrow). Off (None) by default: nothing reads the layer and a
job that carries the layer's masks is worked exactly as one that does not."""
from collections import defaultdict

import cv2
import numpy as np
import pytest

from baseline_util import face68

H = W = 520
WF = 220.0


def _disk(c, r, soft=2.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot(xx - c[0], yy - c[1])
    return np.clip((r - d) / soft + 0.5, 0, 1).astype(np.float32)


def _parts(lm):
    """A head: skin (face and neck), the face, hair over the top, clothing below, lips, nose, an ear at the side, a second skin blob far off."""
    L = lm[:, :2]
    c = L.mean(0)
    face = _disk(c, 0.62 * WF)
    neck = np.zeros((H, W), np.float32)
    neck[int(c[1]):int(c[1] + 1.2 * WF), int(c[0] - 0.3 * WF):int(c[0] + 0.3 * WF)] = 1.0
    hair = np.zeros((H, W), np.float32)
    hair[:int(c[1] - 0.42 * WF)] = 1.0
    cloth = np.zeros((H, W), np.float32)
    cloth[int(c[1] + 0.95 * WF):] = 1.0
    other = _disk((60.0, 440.0), 30.0)          # a hand away from the face, skin too
    skin = np.clip(np.maximum(np.maximum(face, neck), other), 0, 1)
    lips = _disk(L[48:68].mean(0), 0.10 * WF)
    nose = _disk(L[27:36].mean(0), 0.11 * WF)
    ear = _disk((c[0] - 0.62 * WF, c[1]), 0.07 * WF)
    z = np.zeros((H, W), np.float32)
    return dict(skin=skin, face=face, hair=hair, clothing=cloth, hand=z.copy(), lips=lips, nose=nose, ear=ear, eye=z.copy(), eyebrow=z.copy())


@pytest.fixture()
def consts():
    from contour.retouch import engine as RE
    yield RE
    RE.use_consts({})


def test_off_by_default():
    from contour.retouch import engine as RE
    assert RE.PART_MASKS is None and RE.PART_FREE is None


def test_the_masks_are_this_faces_skin_without_what_is_not_skin(consts):
    RE = consts
    RE.use_consts({"PART_MASKS": {}})
    lm = face68(260.0, 150.0, WF).astype(np.float32)
    P = _parts(lm)
    pk = RE.part_masks(P, lm, (H, W))
    assert pk is not None and set(pk) == {"p_ok", "p_face", "p_nose", "p_hold", "p_out"}
    ok = pk["p_ok"]
    c = lm[:, :2].mean(0)
    assert ok[int(c[1] + 0.45 * WF), int(c[0] + 0.3 * WF)] > 0.9, "the cheek"
    assert ok[int(c[1] + 0.8 * WF), int(c[0])] > 0.9, "the neck"
    assert float(ok[P["hair"] > 0.5].max()) < 0.05, "no hair"
    assert float(ok[P["clothing"] > 0.5].max()) < 0.05, "no clothing"
    assert float(ok[P["lips"] > 0.5].max()) < 0.05, "no lips"
    assert float(ok[P["ear"] > 0.5].max()) < 0.05, "no ear"
    assert float(ok[400:480, 20:100].max()) == 0.0, "skin that is not joined to this face is not this face's"
    le = lm[36:42, :2].mean(0)
    assert ok[int(le[1]), int(le[0])] < 0.05, "the eyes stay out where the landmarks put them"
    # the no-spot zone: the nose, the lips, the ear and a margin round each
    assert pk["p_hold"][int(lm[33, 1] + 0.03 * WF), int(lm[33, 0])] > 0.9


def test_no_skin_joined_to_the_face_gives_no_masks(consts):
    RE = consts
    RE.use_consts({"PART_MASKS": {}})
    lm = face68(260.0, 150.0, WF).astype(np.float32)
    P = _parts(lm)
    P["skin"] = _disk((60.0, 440.0), 30.0)
    assert RE.part_masks(P, lm, (H, W)) is None


def test_a_face_without_landmarks_takes_its_skin_from_the_seed(consts):
    RE = consts
    RE.use_consts({"PART_MASKS": {}})
    lm = face68(260.0, 150.0, WF).astype(np.float32)
    P = _parts(lm)
    c = lm[:, :2].mean(0)
    pk = RE.part_masks(P, None, (H, W), seed=(float(c[0]), float(c[1]), WF))
    assert pk is not None and pk["p_ok"][int(c[1] + 0.45 * WF), int(c[0] + 0.3 * WF)] > 0.9
    assert RE._free_values({"skin": 0.6, "nasolabial": 0.5, "neck_lines": 1.0, "blemish": 1.0}) == {"skin": 0.6, "nasolabial": 0.0, "neck_lines": 0.0, "blemish": 1.0}


def _scene(with_parts: bool):
    from contour.retouch import engine as RE
    lm = face68(260.0, 150.0, WF).astype(np.float32)
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rgb = np.empty((H, W, 3), np.float32)
    rgb[..., 0] = 0.62
    rgb[..., 1] = 0.45
    rgb[..., 2] = 0.38
    rgb += 0.03 * cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 1.2)[..., None]       # skin texture everywhere
    v = defaultdict(float, skin=0.8, blemish=0.6, neck_lines=0.8, neck_bumps=0.5)
    masks = {"skin": np.ones((H, W), np.float32), "skinx": np.ones((H, W), np.float32), "neck": np.ones((H, W), np.float32)}
    P = _parts(lm)
    if with_parts:
        RE.use_consts({"PART_MASKS": {}})
        masks.update(RE.part_masks(P, lm, (H, W)))
        RE.use_consts({})
    from contour.retouch import skin as SK
    job = RE.Job(p=0, pid=0, v=v, keep=0.3, scope="face,neck", grain_size=1.0, face=lm, face_w=1.0, scale=1500.0, masks=masks, wf_src=WF)
    job.skin = SK.SkinJob(0, 0.8, 0.3, "face,neck", lm, 1.0, 1500.0, None)
    return np.clip(rgb, 0, 1), RE.RetouchFrame(t=0, jobs=[job], proxy_wh=(W, H), src_wh=(W, H)), P


def _work(RE, rgb, rf):
    """The luma after the retouch and before it (float)."""
    Y, Cb, Cr = RE.rgb_to_ycc(rgb.astype(np.float32))
    Y1, _, _ = RE.process_ycc(Y.copy(), Cb.copy(), Cr.copy(), rf, 1.0)
    return Y1, Y


def test_off_a_job_with_the_layers_masks_is_worked_as_one_without(consts):
    RE = consts
    rgb, rf0, _ = _scene(False)
    _, rf1, _ = _scene(True)
    a, _ = _work(RE, rgb, rf0)
    b, _ = _work(RE, rgb, rf1)
    assert np.array_equal(a, b)


def test_on_nothing_changes_outside_the_faces_skin(consts):
    RE = consts
    rgb, rf0, P = _scene(False)
    _, rf1, _ = _scene(True)
    a, y0 = _work(RE, rgb, rf0)
    old = np.abs(a - y0)
    RE.use_consts({"PART_MASKS": {}})
    b, _ = _work(RE, rgb, rf1)
    new = np.abs(b - y0)
    out = (P["hair"] > 0.5) | (P["clothing"] > 0.5) | (P["lips"] > 0.5)
    out = cv2.erode(out.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert float(old[out].max()) > 0.004, "the scene: the old masks reach the hair, the clothing and the lips"
    assert float(new[out].max()) < 1e-4, "with the layer nothing is changed there"
    lm = rf1.jobs[0].face
    c = lm[:, :2].mean(0)
    cheek = (slice(int(c[1] + 0.3 * WF), int(c[1] + 0.5 * WF)), slice(int(c[0] + 0.15 * WF), int(c[0] + 0.4 * WF)))
    neck = (slice(int(c[1] + 0.7 * WF), int(c[1] + 0.85 * WF)), slice(int(c[0] - 0.15 * WF), int(c[0] + 0.15 * WF)))
    assert float(new[cheek].mean()) > 0.5 * float(old[cheek].mean()) > 0, "the cheek is still smoothed"
    assert float(new[neck].mean()) > 0.002, "and so is the neck"


class _Store:
    def __init__(self, face, present):
        self.face = face
        self.present = present
        self.pids = np.arange(face.shape[0])
        self.has_face = True


def test_the_layers_face_boxes_fill_gaps_and_drop_a_size_gone_wrong():
    from contour.track import partlayer as PL
    N = 40
    F = np.full((1, N, 68, 3), np.nan, np.float32)
    for t in range(N):
        F[0, t] = face68(200.0 + 3.0 * t, 150.0, 100.0)
    F[0, 10:16] = np.nan                                    # a gap of six frames
    F[0, 25] = face68(275.0, 150.0, 12.0)                   # the landmarks shrunk on one frame
    st = _Store(F, np.ones((1, N), bool))
    c, s = PL.face_boxes(st, 0, (1.0, 1.0))
    assert np.isfinite(s).all()
    assert abs(float(c[12, 0]) - 0.5 * float(c[9, 0] + c[16, 0])) < 6.0, "the gap lies on the line between its ends"
    assert 0.8 < float(s[25]) / float(s[24]) < 1.25, "the shrunk frame takes the size of the frames round it"
    F[0, 10:30] = np.nan                                    # a gap longer than GAP stays empty
    c, s = PL.face_boxes(_Store(F, np.ones((1, N), bool)), 0, (1.0, 1.0))
    assert not np.isfinite(s[15])


def test_the_layers_parts_come_back_where_they_were_found():
    from contour.track import partlayer as PL
    m = np.zeros((len(PL.PHRASES), PL.KEEP, PL.KEEP), np.uint8)
    m[PL.PHRASES.index("skin"), 100:200, 50:150] = 255
    out = PL.spread((40, 20, 576), m, (700, 900))
    assert set(out) == set(PL.PHRASES) | {"inside"}
    sk = out["skin"]
    assert sk[20 + 300, 40 + 200] > 0.99 and sk[20 + 100, 40 + 400] == 0.0 and sk[10, 10] == 0.0
    box = PL.region_of(np.array([450.0, 300.0]), 100.0, 900, 700)
    assert box is not None and box[2] == 300 and 0 <= box[0] <= 900 - 300 and 0 <= box[1] <= 700 - 300
    assert PL.DATA_FILE.is_file()
    d = np.load(str(PL.DATA_FILE))
    assert all((ph + "__text") in d.files for ph in PL.PHRASES)


def test_blob_spots_leave_a_line_beside_the_spot(consts):
    """FRAME_SPOTS_BLOB_MAX (017 f193, f262: the jaw's shadow line beside a pimple was lifted with it): off, a dark line within the search radius is
    lifted as the spot is; on, the spot alone."""
    RE = consts
    yy, xx = np.mgrid[0:240, 0:240].astype(np.float32)
    Y = np.full((240, 240), 600.0, np.float32)
    Y -= 60 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 4.0 ** 2))          # the spot
    Y -= 60 * np.exp(-((yy - 130) ** 2) / (2 * 2.5 ** 2))                           # a line 30 px below it
    planes = [Y.astype(np.uint16), np.full((240, 240), 512, np.uint16), np.full((240, 240), 512, np.uint16)]

    def lifts(mx):
        RE.use_consts({"FRAME_SPOTS": {"0": [[100, 100, 6, 30]]}, "FRAME_SPOTS_BLOB_MAX": mx})
        o = RE.frame_spots([p.copy() for p in planes], None, 1023.0, "yuv444p10le", 0)
        d = o[0].astype(np.float32) - planes[0].astype(np.float32)
        return float(d[100, 100]), float(max(d[127:134, 60:140].max(), d[117:124, 20:180].max()))

    assert RE.FRAME_SPOTS_BLOB_MAX is None
    spot, line = lifts(None)
    assert spot > 30 and line > 30
    spot, line = lifts(1.2)
    assert spot > 30 and line < 2
    # a deep line right beside the spot, the two one dark piece: the spot alone is still lifted
    Y2 = np.full((240, 240), 600.0, np.float32)
    Y2 -= 30 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 4.0 ** 2))
    Y2 -= 90 * np.exp(-((yy - 120) ** 2) / (2 * 3.0 ** 2))
    planes[0] = Y2.astype(np.uint16)
    spot, line = lifts(1.2)
    assert spot > 8 and line < 2
    spot, line = lifts(None)
    assert spot > 8 and line > 30


def test_free_faces_gaps_are_filled_and_a_face_far_off_is_dropped(tmp_path):
    """partlayer._fill_free (009: the face lost behind a dog for a few frames between frames where it was found, the dog's head taken for it on
    two): a gap between faces is filled along the line between them, a found face far off its neighbours is dropped and filled the same way, past
    the last face it holds for FREE_HOLD frames, and only where the crop has skin."""
    from contour.track import partlayer as PL
    N = 40
    cs = np.full((N, 2), np.nan, np.float32)
    ss = np.full(N, np.nan, np.float32)
    cs[0:5] = (200.0, 200.0)
    ss[0:5] = 60.0
    lack = {t: [(7, 0)] for t in range(5, 30)}
    found = {8: (210, 200, 60), 9: (212, 200, 60), 12: (500, 420, 60), 13: (220, 200, 60), 14: (222, 200, 60), 15: (224, 200, 60)}
    blank = np.zeros((len(PL.PHRASES), PL.KEEP, PL.KEEP), np.uint8)
    for t in range(5, 30):
        row = {"n7": np.zeros(1, np.uint8)}
        if t in found:
            row.update(f7=np.array(found[t], np.float32), b7=np.array((0, 0, 180), np.int32), m7=blank)
        np.savez_compressed(str(PL._file(tmp_path, t)), **row)

    class Px:
        def frame(self, t):
            return np.zeros((480, 640, 3), np.uint8)

    class Finder:
        def __init__(self, skin):
            self.skin, self.calls = skin, []

        def parts(self, rgb, box):
            self.calls.append(tuple(int(v) for v in box))
            m = blank.copy()
            if self.skin:
                m[PL.PHRASES.index("skin"), 100:200, 100:200] = 255
            return m

    fd = Finder(True)
    n = PL._fill_free(tmp_path, Px(), fd, {0: (cs, ss)}, lack, 640, 480)
    rows = {t: dict(np.load(str(PL._file(tmp_path, t)))) for t in range(5, 30)}
    filled = sorted(t for t, r in rows.items() if "g7" in r)
    assert filled == [5, 6, 7, 10, 11, 12] + list(range(16, 16 + PL.FREE_HOLD)) and n == len(filled)
    assert abs(float(rows[6]["f7"][0]) - 205.0) < 0.01                      # between the landmarks' face (f4: 200) and the found one (f8: 210)
    assert abs(float(rows[12]["f7"][0]) - 218.0) < 0.01 and float(rows[12]["f7"][1]) == 200.0      # the far one, put between f9 and f13
    assert all(k in rows[8] for k in ("f7", "m7")) and "g7" not in rows[8]
    assert "f7" not in rows[25]
    assert PL._fill_free(tmp_path, Px(), Finder(True), {0: (cs, ss)}, lack, 640, 480) == 0          # done once: not again
    # no skin where the face would be: nothing is filled, the far one is still dropped
    for t in range(5, 30):
        row = {"n7": np.zeros(1, np.uint8)}
        if t in found:
            row.update(f7=np.array(found[t], np.float32), b7=np.array((0, 0, 180), np.int32), m7=blank)
        np.savez_compressed(str(PL._file(tmp_path, t)), **row)
    assert PL._fill_free(tmp_path, Px(), Finder(False), {0: (cs, ss)}, lack, 640, 480) == 0
    rows = {t: dict(np.load(str(PL._file(tmp_path, t)))) for t in range(5, 30)}
    assert not any("g7" in r for r in rows.values()) and "f7" not in rows[12] and "f7" in rows[13]


def test_skin_running_past_the_crop_fades_at_the_crops_edge(consts):
    """(001 f210, 002 f15: the skin part ended on the crop's straight edge) spread's "inside" falls to 0 at the crop's edges, not at an edge that
    is the picture's own, and part_masks' skin follows it."""
    from contour.track import partlayer as PL
    RE = consts
    m = np.zeros((len(PL.PHRASES), PL.KEEP, PL.KEEP), np.uint8)
    m[PL.PHRASES.index("skin")] = 255                       # skin all over the crop
    m[PL.PHRASES.index("face")] = 255
    box = (0, 100, 300)                                     # its left side is the picture's own edge
    P = PL.spread(box, m, (500, 600))
    ins = P["inside"]
    assert ins[250, 0] == 1.0 and ins[250, 150] == 1.0                          # the picture's edge, the middle
    assert ins[250, 299] < 0.05 and ins[100, 150] < 0.05 and ins[399, 150] < 0.05 and ins[250, 320] == 0.0
    fw = int(PL.EDGE_FADE * 300)
    assert ins[250, 299 - fw - 1] == 1.0 and 0.3 < ins[250, 299 - fw // 2] < 0.7
    # a crop as tall as the picture (a big face): both of its sides up and down are the picture's own edges
    P2 = PL.spread((100, 0, 300), m, (300, 600))
    assert P2["inside"][0, 250] == 1.0 and P2["inside"][299, 250] == 1.0 and P2["inside"][150, 100] < 0.05 and P2["inside"][150, 399] < 0.05
    P3 = PL.spread((0, 0, 300), m, (300, 300))
    assert float(P3["inside"].min()) == 1.0
    pk = RE.part_masks(P, None, (500, 600), seed=(150.0, 250.0, 100.0))
    ok = pk["p_ok"]
    assert ok[250, 150] > 0.95 and ok[250, 2] > 0.95
    assert ok[250, 298] < 0.05 and ok[102, 150] < 0.05 and ok[397, 150] < 0.05
    d = np.abs(np.diff(ok[250, 200:300]))
    assert d.max() < 0.15                                    # no step: a slope


def test_part_not_takes_the_skin_inside_a_polygon_out(consts):
    """PART_NOT (011: a pale thing behind the collar was skin to the layer): the skin inside the frame's polygons is not the face's; off, and on
    other frames, the masks are as they were."""
    RE = consts
    ok = np.ones((100, 200), np.float32)
    pk = {"p_ok": ok.copy(), "p_out": ok.copy(), "p_face": ok.copy()}
    assert RE.PART_NOT is None and RE._part_not(pk, (100, 200), 5, 0.5, 0.5) is pk
    RE.use_consts({"PART_NOT": {"5": [[[200, 40], [320, 40], [320, 160], [200, 160]]]}})          # source px; the masks are half that size
    out = RE._part_not(pk, (100, 200), 5, 0.5, 0.5)
    assert out["p_ok"][50, 130] == 0.0 and out["p_out"][50, 130] == 0.0 and out["p_face"][50, 130] == 1.0
    assert out["p_ok"][50, 20] == 1.0 and out["p_ok"][5, 130] == 1.0
    assert 0.0 < out["p_ok"][50, 99] < 1.0                                    # the polygon's edge: a slope
    assert RE._part_not(pk, (100, 200), 6, 0.5, 0.5) is pk
