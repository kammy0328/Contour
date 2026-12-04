"""spotcut: spots found over a whole shot (12/04). Synthetic faces: a skin-coloured field, 68 landmarks moving with it."""
import cv2
import numpy as np

from contour.retouch import spotcut as SC

W = H = 240
WF = 200.0


def _land(dx, dy):
    L = np.zeros((68, 2), np.float32)
    L[0], L[16] = (20, 110), (20 + WF, 110)
    for i, (x, y) in enumerate([(120, 70), (120, 85), (120, 100), (120, 115), (100, 128), (110, 131), (120, 133), (130, 131), (140, 128)]):
        L[27 + i] = (x, y)
    L[1:16] = np.linspace(L[0], L[16], 17)[1:16] + np.float32([0, 60])
    L[17:27] = np.linspace((40, 50), (200, 50), 10)
    L[36:68] = (120, 150)
    L[36], L[45] = (80, 80), (160, 80)
    return L + np.float32([dx, dy])


def _frame(t, dx=0.0, dy=0.0, spot=(118.0, 95.0), blur=0.0, fleck=None, nostril=True, strength=1.0):
    rng = np.random.default_rng(100 + t)
    im = np.zeros((H, W, 3), np.float32)
    im[:] = (120, 150, 200)                                    # BGR skin
    im += rng.normal(0, 1.2, im.shape).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def dot(cx, cy, r, d):
        g = np.exp(-((xx - cx - dx) ** 2 + (yy - cy - dy) ** 2) / (2 * r * r))[..., None]
        im[:] += g * np.float32(d)

    if spot is not None:
        dot(spot[0], spot[1], 2.5, (0 * strength, -40 * strength, -22 * strength))     # a dark red dot
    if fleck is not None:
        dot(fleck[0], fleck[1], 2.5, (0, -40, -22))
    if nostril:
        for cx in (108.0, 132.0):
            dot(cx, 124.0, 5.0, (-110, -140, -185))                                     # two black holes above the nose's base
    im = np.clip(im, 0, 255).astype(np.uint8)
    if blur > 0:
        im = cv2.GaussianBlur(im, (0, 0), blur)
    return SC.Frame(t, im, 0.0, 0.0, 1.0, _land(dx, dy), np.ones((H, W), np.float32))


def test_a_spot_is_held_through_the_blurred_frames_at_its_own_place():
    fr = [_frame(t, dx=2.0 * t, dy=1.0 * t, blur=(3.0 if t in (4, 5) else 0.0)) for t in range(10)]
    info = {}
    at = SC.cut_spots(fr, None, info)
    assert sorted(int(t) for t in at) == list(range(10))                # every frame, the blurred ones too
    for t in range(10):
        near = [p for p in at[str(t)] if np.hypot(p[0] - (118.0 + 2.0 * t), p[1] - (95.0 + 1.0 * t)) < 3.0]
        assert len(near) == 1, (t, at[str(t)])
        assert abs(near[0][2] - 0.034 * WF) < 0.2
    assert not info["sharp"][4] and not info["sharp"][5] and info["sharp"][0]


def test_a_nostril_and_its_rim_are_no_spot():
    fr = [_frame(t, dx=1.0 * t) for t in range(8)]
    at = SC.cut_spots(fr)
    for t in range(8):
        for x, y, r in at[str(t)]:
            for cx in (108.0, 132.0):
                assert np.hypot(x - (cx + t), y - 124.0) > 9.0, (t, x, y)
    # and without the pimple there is nothing at all
    assert SC.cut_spots([_frame(t, dx=1.0 * t, spot=None) for t in range(8)]) == {}


def test_what_one_frame_alone_shows_is_no_spot():
    fr = [_frame(t, spot=None, nostril=False, fleck=((126.0, 104.0) if t == 3 else None)) for t in range(8)]
    assert SC.cut_spots(fr) == {}
    # (and with every frame counted as sharp: the run of one frame is dropped by its length)
    info = {}
    assert SC.cut_spots(fr, dict(sharp=0.0), info) == {}
    assert len(info["dropped"]) >= 1


def test_what_only_a_blurred_frame_shows_begins_nothing():
    fr = [_frame(t, spot=None, nostril=False, blur=(3.0 if t >= 5 else 0.0), fleck=((126.0, 104.0) if t >= 5 else None)) for t in range(10)]
    assert SC.cut_spots(fr) == {}


def test_places_are_in_the_picture_s_px_whatever_the_crop():
    a = SC.cut_spots([_frame(t, dx=1.0 * t) for t in range(6)])
    fr = []
    for t in range(6):
        f = _frame(t, dx=1.0 * t)
        big = cv2.resize(f.bgr, (2 * W, 2 * H), interpolation=cv2.INTER_CUBIC)
        fr.append(SC.Frame(t, big, 500.0, 300.0, 2.0, f.L + np.float32([500.0, 300.0]), np.ones((2 * H, 2 * W), np.float32)))
    b = SC.cut_spots(fr)
    assert sorted(a) == sorted(b)
    for t in a:
        pa = min(a[t], key=lambda p: np.hypot(p[0] - (118.0 + int(t)), p[1] - 95.0))
        pb = min(b[t], key=lambda p: np.hypot(p[0] - (618.0 + int(t)), p[1] - 395.0))
        assert abs(pa[0] + 500.0 - pb[0]) < 1.5 and abs(pa[1] + 300.0 - pb[1]) < 1.5


def test_red_alone_or_dark_alone_is_no_spot():
    def fr(delta):
        out = []
        for t in range(8):
            f = _frame(t, spot=None, nostril=False)
            im = f.bgr.astype(np.float32)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            im += np.exp(-((xx - 118) ** 2 + (yy - 95) ** 2) / (2 * 2.5 * 2.5))[..., None] * np.float32(delta)
            out.append(SC.Frame(t, np.clip(im, 0, 255).astype(np.uint8), 0.0, 0.0, 1.0, f.L, f.skin))
        return out
    assert SC.cut_spots(fr((0, -14, 10))) == {}             # a flush: redder, no darker
    assert SC.cut_spots(fr((-30, -30, -30))) == {}          # a shade: darker, no redder
    assert len(SC.cut_spots(fr((0, -40, -22)))) == 8        # a pimple: both


def test_tone_marks_a_mark_a_frame_at_the_spot_s_own_place():
    fr = [_frame(t, dx=2.0 * t, dy=1.0 * t) for t in range(6)]
    info = {}
    SC.cut_spots(fr, None, info)
    ms = SC.tone_marks(info, face_turn=lambda L: 0.0, smooth=False)
    assert len(ms) == 6 and sorted(m["t0"] for m in ms) == list(range(6)) and all(m["t0"] == m["t1"] and m["kind"] == "tone" and m["like"] for m in ms)
    for m in ms:
        L = fr[m["t0"]].L
        pt = sum(b * L[i] for b, i in zip(m["bary"], m["tri"]))
        assert np.hypot(pt[0] - (118.0 + 2.0 * m["t0"]), pt[1] - (95.0 + 1.0 * m["t0"])) < 2.5


def test_constants_too_long_for_a_variable_go_through_a_file():
    """102: 144 marks a frame's worth made CONTOUR_ENGINE_CONST longer than Windows' 32767 characters and the render's start raised."""
    import json, os, subprocess, sys
    from contour.retouch import engine as EN
    before = os.environ.get("CONTOUR_ENGINE_CONST")
    try:
        short = {"TONE_MARKS": {"0": [dict(id="a", kind="tone")]}}
        EN.use_consts(short)
        assert os.environ["CONTOUR_ENGINE_CONST"] == json.dumps(dict(EN.ENV_CONSTS, **short))        # as it always was
        big = {"TONE_MARKS": {"0": [dict(id="m%04d" % i, kind="tone", tri=[36, 45, 8], bary=[0.123456789, 0.2, 0.3], t0=i, t1=i) for i in range(600)]}}
        EN.use_consts(big)
        v = os.environ["CONTOUR_ENGINE_CONST"]
        assert v.startswith("@") and len(v) < 400 and EN.TONE_MARKS == big["TONE_MARKS"]
        # a process started now reads the same constants
        code = "from contour.retouch import engine as EN; print(len(EN.TONE_MARKS['0']), EN.TONE_MARKS['0'][599]['id'])"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        assert r.stdout.split() == ["600", "m0599"], r.stderr[-400:]
    finally:
        EN.use_consts({})
        if before is None:
            os.environ.pop("CONTOUR_ENGINE_CONST", None)
        else:
            os.environ["CONTOUR_ENGINE_CONST"] = before


def test_a_faint_spot_is_kept_only_where_a_seed_points_at_it():
    fr = [_frame(t, dx=1.0 * t, strength=0.3) for t in range(8)]
    assert SC.cut_spots(fr) == {}                                      # too faint for the search's own bar
    info = {}
    at = SC.cut_spots(fr, None, info, seeds=[(2, 120.0, 95.0)])
    assert sorted(int(t) for t in at) == list(range(8)) and info["runs"][0]["seed"] == 0
    for t in range(8):
        assert np.hypot(at[str(t)][0][0] - (118.0 + t), at[str(t)][0][1] - 95.0) < 3.0
    # a seed elsewhere does not keep it
    assert all(np.hypot(p[0] - (118.0 + int(t)), p[1] - 95.0) > 10 for t, v in SC.cut_spots(fr, seeds=[(2, 60.0, 180.0)]).items() for p in v)
