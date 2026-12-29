"""12/16 (the user: "일단 자동으로 지우고 나중에 살릴 수도 있게해줘", "엔진으로 옮겨"): spots found and followed through the shot by the engine
(retouch.autospots). A spot seen on most frames inside the skin becomes a removed track; a place on the skin's edge (a hairline strand) or seen
on a few frames only (a shadow's edge) does not; a mole is kept; the operator's choice of a track wins and is carried to a new look."""
from types import SimpleNamespace

import cv2
import numpy as np

from contour.retouch import autospots as AS


H, W, N = 360, 480, 12


def _face(t):
    # a plain 68-point face, 200 px wide, moving 6 px a frame to the right
    L = np.zeros((68, 2), np.float64)
    cx, cy = 200 + 6 * t, 180
    ang = np.linspace(np.pi * 0.9, np.pi * 0.1, 17)
    L[:17, 0], L[:17, 1] = cx - 100 * np.cos(ang), cy + 100 * np.sin(ang) - 40
    rng = np.random.default_rng(0)
    L[17:, 0] = cx + rng.uniform(-60, 60, 51)
    L[17:, 1] = cy + rng.uniform(-60, 50, 51)
    # a plain face's middle: the nose, the eyes, the lips and the chin where they belong (the cheek's spot is clear of the folds)
    L[27:31, 0], L[27:31, 1] = cx, np.linspace(cy - 50, cy - 10, 4)
    L[31:36, 0], L[31:36, 1] = np.linspace(cx - 18, cx + 18, 5), cy
    L[36:42, 0], L[36:42, 1] = cx - 40 + 12 * np.cos(np.linspace(0, 2 * np.pi, 6, endpoint=False)), cy - 50 + 4 * np.sin(np.linspace(0, 2 * np.pi, 6, endpoint=False))
    L[42:48, 0], L[42:48, 1] = cx + 40 + 12 * np.cos(np.linspace(0, 2 * np.pi, 6, endpoint=False)), cy - 50 + 4 * np.sin(np.linspace(0, 2 * np.pi, 6, endpoint=False))
    a_ = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    L[48:60, 0], L[48:60, 1] = cx - 30 * np.cos(a_), cy + 40 + 10 * np.sin(a_)
    L[60:68, 0], L[60:68, 1] = cx - 20 * np.cos(np.linspace(0, 2 * np.pi, 8, endpoint=False)), cy + 40
    L[8] = (cx, cy + 90)
    return L


def _frames(cloth=False, bright=False):
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W + 200)).astype(np.float32), (0, 0), 1.6)
    out = []
    for t in range(N):
        y = 600.0 + 25.0 * tex[:, 6 * t:6 * t + W]
        yy, xx = np.mgrid[0:H, 0:W]
        y -= (-1.0 if bright else 1.0) * 160.0 * np.exp(-((xx - (262 + 6 * t)) ** 2 + (yy - 165) ** 2) / (2 * 3.0 ** 2))     # the spot, on the cheek
        cb, cr = np.full((H, W), 512, np.uint16), np.full((H, W), 512, np.uint16)
        if cloth:                                          # a turquoise thing where the spot is (the skin mask holds it all the same)
            cb[140:190, 235 + 6 * t:290 + 6 * t], cr[140:190, 235 + 6 * t:290 + 6 * t] = 640, 380
        out.append([y.astype(np.uint16), cb, cr])
    return out


class _Store:
    def __init__(self):
        self.face = np.stack([np.stack([_face(t) for t in range(N)])])
        self.has_face = True

    def index(self, pid):
        return 0


def _rf(t, hair_peak=True, mole=0.0, blink=False):
    dark = np.zeros((H, W), np.uint8)
    if not (blink and t % 3):
        cv2.circle(dark, (262 + 6 * t, 165), 4, 255, -1)
    if hair_peak:
        cv2.circle(dark, (140 + 6 * t, 110), 4, 255, -1)       # on the skin's edge
    sk = np.zeros((H, W), np.float32)
    cv2.circle(sk, (200 + 6 * t, 190), 90, 1.0, -1)
    sk[:118, :] = 0.0                                          # the hairline
    mo = np.zeros((H, W), np.uint8)
    if mole:
        cv2.circle(mo, (262 + 6 * t, 165), 5, int(mole * 255), -1)
    det = dict(box=(0.0, 0.0, float(W), float(H)), maps={"dark": dark, "bump": np.zeros_like(dark), "mole": mo})
    job = SimpleNamespace(pid=0, det=det, wf_src=200.0, masks={"skinx": sk})
    return SimpleNamespace(jobs=[job], proxy_wh=(W, H))


def _scan(cloth=False, bright=False, **kw):
    cut = SimpleNamespace(info=SimpleNamespace(width=W, height=H))
    import tempfile
    d_ = tempfile.mkdtemp()
    tracker = SimpleNamespace(store=_Store(), project=SimpleNamespace(cache_dir=lambda c: d_), cut=None)
    fr = iter(_frames(cloth, bright))
    return AS.scan(cut, tracker, lambda: next(fr, None), "yuv444p10le", 0, N, lambda t: _rf(t, **kw))


def test_a_spot_on_the_cheek_is_a_removed_track_and_the_hairline_is_not():
    d = _scan()
    assert len(d["tracks"]) == 1
    tr = d["tracks"][0]
    assert AS.removed(tr) and not tr["mole"]
    assert tr["frames"] >= 10
    x, y = tr["path"]["5"][:2]
    assert abs(x - 292) <= 5 and abs(y - 165) <= 5            # (the seed is the first pixel of the score disk's top)


def test_a_mole_is_kept_and_a_choice_wins():
    d = _scan(hair_peak=False, mole=0.9)
    assert len(d["tracks"]) == 1 and d["tracks"][0]["mole"] and not AS.removed(d["tracks"][0])
    d["tracks"][0]["choice"] = "remove"
    assert AS.removed(d["tracks"][0])
    new = AS.keep_choices(d, _scan(hair_peak=False, mole=0.9))
    assert new["tracks"][0]["choice"] == "remove"
    # (12/26) a cut analysed again may number its people otherwise: the choice stays with the place
    again = _scan(hair_peak=False, mole=0.9)
    again["tracks"][0]["pid"] = 5
    assert AS.keep_choices(d, again)["tracks"][0]["choice"] == "remove"
    # ... and a spot somewhere else takes no choice from it
    far = _scan(hair_peak=False, mole=0.9)
    far["tracks"][0]["pid"] = 5
    for k in far["tracks"][0]["path"]:
        far["tracks"][0]["path"][k] = [far["tracks"][0]["path"][k][0] + 60, far["tracks"][0]["path"][k][1]]
    assert AS.keep_choices(d, far)["tracks"][0].get("choice") is None


def test_marks_are_put_and_given_back():
    d = _scan(hair_peak=False)
    pp = SimpleNamespace(face_marks=[{"id": "hand", "kind": "remove"}])
    cut = SimpleNamespace(params_for=lambda pid: pp)
    back = AS.put_marks(cut, SimpleNamespace(store=_Store()), d)
    assert len(pp.face_marks) == 2 and pp.face_marks[1]["path"] and pp.face_marks[1]["kind"] == "remove"
    AS.restore(back)
    assert pp.face_marks == [{"id": "hand", "kind": "remove"}]


def test_current_follows_range_people_and_settings(monkeypatch):
    d = _scan(hair_peak=False)
    assert AS.current(d, 0, N, [0])
    assert not AS.current(d, 0, N + 1, [0]) and not AS.current(d, 0, N, [0, 1])
    monkeypatch.setattr(AS, "SKIN_MIN", 0.5)
    assert not AS.current(d, 0, N, [0])


def test_no_jump_and_a_broad_shade_or_the_lips_are_no_spot(monkeypatch):
    # a path that leaps 120 px on one frame is cut there
    lm = lambda t: _face(t)
    path = {str(t): [262.0 + 6 * t, 165.0, 1.0] for t in range(N)}
    path["8"] = [262.0 + 6 * 8 + 120, 165.0, 1.0]
    out = AS._no_jumps(path, lm, 3)
    assert sorted(int(q) for q in out) == list(range(0, 8))
    # the size: a score blob wider than SIZE_MAX is no spot
    monkeypatch.setattr(AS, "SIZE_MAX", 0.02)
    assert _scan(hair_peak=False)["tracks"] == []
    monkeypatch.undo()
    # the lips: a place within LIP_GAP of the lips' outline is no spot
    monkeypatch.setattr(AS, "LIP_GAP", 0.4)
    assert _scan(hair_peak=False)["tracks"] == []


def test_a_turning_cheek_keeps_its_path_where_the_landmarks_drift_or_are_missing():
    # c038: the cheek spot runs 40 px a frame while the landmarks hardly move, and frames 5..7 have no landmarks
    lm = lambda t: None if t in (5, 6, 7) else _face(0)
    path = {str(t): [200.0 + 40 * t, 165.0 + 4 * t, 1.0] for t in range(N)}
    out = AS._no_jumps(path, lm, 9)
    assert sorted(int(q) for q in out) == sorted(int(q) for q in path)
    # a leap away from that steady run is still cut
    path["11"] = [200.0 + 40 * 11 - 150, 165.0 + 44 + 90, 1.0]
    out = AS._no_jumps(path, lm, 9)
    assert max(int(q) for q in out) == 10


def test_the_face_s_own_shading_is_no_spot(monkeypatch):
    monkeypatch.setattr(AS, "FOLD_MAX", -1.0)
    assert _scan(hair_peak=False)["tracks"] == []


def test_a_place_not_of_the_skin_s_colour_is_no_spot():
    d = _scan(cloth=True, hair_peak=False)
    assert d["tracks"] == [] and any("colour" in x["why"] for x in d["dropped"])


def test_on_by_default():
    assert AS.AUTO_SPOTS is True


def test_a_bright_bump_or_a_place_by_the_nose_is_no_spot_to_heal(monkeypatch):
    # ILLIT c027 (12/17): a raised bump brighter than its skin, beside the nose wing, healed into a pale patch
    d = _scan(bright=True, hair_peak=False)
    assert d["tracks"] == [] and any("dark" in x["why"] for x in d["dropped"])
    monkeypatch.setattr(AS, "NOSE_GAP", 0.5)
    d = _scan(hair_peak=False)
    assert d["tracks"] == [] and any("nose" in x["why"] for x in d["dropped"])
    monkeypatch.undo()
    tr = _scan(hair_peak=False)["tracks"][0]
    assert tr["dark"] > AS.DARK_MIN and tr["nose"] >= AS.NOSE_GAP


def test_a_crease_is_no_spot():
    # (12/17, beep c020: the crease under the eye by the nose was healed into a smooth gap) a dark line is longer than it is wide; a dot is not
    rng = np.random.default_rng(0)
    face = np.zeros((68, 2))
    face[0], face[16] = (0, 100), (250, 100)
    yy, xx = np.mgrid[0:200, 0:200]
    dot = 600 + 6 * rng.standard_normal((200, 200)) - 60 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / 18.0)
    line = 600 + 6 * rng.standard_normal((200, 200)) - 60 * np.exp(-((yy - 100 - 0.3 * (xx - 100)) ** 2) / 8.0)
    p = {"0": [100.0, 100.0, 1.0]}
    dk, ln = AS._darkness(lambda q: dot, lambda q: face, p)
    assert dk > AS.DARK_MIN and ln < AS.LINE_MAX
    dk, ln = AS._darkness(lambda q: line, lambda q: face, p)
    assert dk > AS.DARK_MIN and ln > AS.LINE_MAX


def test_a_mole_is_put_on_as_a_keep_mark_held_on_every_frame():
    d = _scan(hair_peak=False, mole=0.9)
    pp = SimpleNamespace(face_marks=[])
    cut = SimpleNamespace(params_for=lambda pid: pp)
    AS.put_marks(cut, SimpleNamespace(store=_Store()), d)
    assert len(pp.face_marks) == 1 and pp.face_marks[0]["kind"] == "keep"
    assert all(len(v) == 3 and v[2] == 1.0 for v in pp.face_marks[0]["path"].values())


def test_a_spot_followed_over_part_of_the_face_s_time_is_left(monkeypatch):
    # ILLIT c040 (12/20): a neck dot followed f7..f28 of a face seen f0..f35 went away in the middle of the shot
    from contour.retouch import marktrack as MT
    real = MT.follow

    def part(*a, **k):
        p = real(*a, **k)
        t0 = int(a[2])                                         # (lost after f7, 4 frames before the face goes; the frame it was found on stays)
        return {q: v for q, v in p.items() if int(q) <= 7 or int(q) == t0}
    monkeypatch.setattr(MT, "follow", part)
    d = _scan(hair_peak=False)
    assert d["tracks"] == [] and any("cover" in x["why"] for x in d["dropped"])


def test_following_side_by_side_and_skipping_dropped_paths_give_the_same_tracks(monkeypatch):
    # (12/23) FOLLOW_THREADS and SEEN_SKIP are for speed only
    def strip(d):
        return [(tr["pid"], tr["seed"], tr["path"], tr["mole"]) for tr in d["tracks"]]
    monkeypatch.setattr(AS, "FOLLOW_THREADS", 1)
    monkeypatch.setattr(AS, "SEEN_SKIP", False)
    ref = [strip(_scan()), strip(_scan(cloth=True))]
    monkeypatch.setattr(AS, "FOLLOW_THREADS", 4)
    monkeypatch.setattr(AS, "SEEN_SKIP", True)
    assert [strip(_scan()), strip(_scan(cloth=True))] == ref


def test_the_frames_brightness_in_memory_or_in_the_file_gives_the_same_tracks(monkeypatch):
    """(12/26) since 12/25 the look keeps the frames' brightness in memory where there is plenty and in a file otherwise (_fits): which one a
    computer takes is for speed only. No test ran the one in memory on a computer with less than RAM_LEFT_GB free."""
    def strip(d):
        return [(tr["pid"], tr["seed"], tr["path"], tr["mole"]) for tr in d["tracks"]]
    used = []
    from contour.core import proxy as PX

    class Seen(PX.FrameArray):
        def __init__(self, *a, **k):
            used.append("file")
            super().__init__(*a, **k)
    monkeypatch.setattr(PX, "FrameArray", Seen)             # (the look takes it from core.proxy when it needs the file)
    monkeypatch.setattr(AS, "_fits", lambda need: False)
    in_file = [strip(_scan()), strip(_scan(cloth=True)), strip(_scan(mole=1.0))]
    assert used, "the look did not use the file"
    n_file = len(used)
    monkeypatch.setattr(AS, "_fits", lambda need: True)
    in_memory = [strip(_scan()), strip(_scan(cloth=True)), strip(_scan(mole=1.0))]
    assert len(used) == n_file, "the look used the file with room in memory"
    assert in_memory == in_file and in_file[0]


def test_a_side_spot_that_comes_into_view_with_a_turn_is_taken_out(monkeypatch):
    # (12/23, LNGSHOT BEEP c038: a pimple on the side of the cheek seen from the head's profile on, the face frontal before it)
    from contour.retouch import engine as RE
    frames = _frames()
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W + 200)).astype(np.float32), (0, 0), 1.6)
    for t in range(4):                                         # f0..f3: the spot out of view
        frames[t][0] = (600.0 + 25.0 * tex[:, 6 * t:6 * t + W]).astype(np.uint16)

    def scan(**kw):
        cut = SimpleNamespace(info=SimpleNamespace(width=W, height=H))
        import tempfile
        d_ = tempfile.mkdtemp()
        tracker = SimpleNamespace(store=_Store(), project=SimpleNamespace(cache_dir=lambda c: d_), cut=None)
        fr = iter([list(f) for f in frames])

        def rf(t):
            r = _rf(t)
            if t < 4:
                r.jobs[0].det["maps"]["dark"][:] = 0
                cv2.circle(r.jobs[0].det["maps"]["dark"], (140 + 6 * t, 110), 4, 255, -1)
            return r
        return AS.scan(cut, tracker, lambda: next(fr, None), "yuv444p10le", 0, N, rf)
    monkeypatch.setattr(AS, "THERE_SHARE", 0.3)
    monkeypatch.setattr(RE, "face_turn", lambda lm: 0.05 if float(np.asarray(lm)[30, 0]) < 200 + 6 * 3.5 else 0.6)
    monkeypatch.setattr(AS, "COVER_TURN", None)
    d0 = scan()
    assert not any(AS.removed(tr) for tr in d0["tracks"]) and any(x.get("why") == ["cover"] for x in d0["dropped"])
    monkeypatch.setattr(AS, "COVER_TURN", (0.25, 0.15))
    d1 = scan()
    assert any(AS.removed(tr) for tr in d1["tracks"])
    monkeypatch.setattr(RE, "face_turn", lambda lm: 0.05)    # the same pose all along: it went away on a still face, left
    d2 = scan()
    assert not any(AS.removed(tr) for tr in d2["tracks"])


def test_a_spot_that_comes_into_view_out_of_a_fast_move_is_taken_out(monkeypatch):
    # (12/23, LNGSHOT BEEP c038: the head whips into the shot, 60..180 px a frame, the pimple a smear the finder does not see, then still)
    from contour.retouch import engine as RE
    frames = _frames()
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W + 200)).astype(np.float32), (0, 0), 1.6)
    for t in range(4):                                         # f0..f3: the spot not seen
        frames[t][0] = (600.0 + 25.0 * tex[:, 6 * t:6 * t + W]).astype(np.uint16)

    def scan(step):
        cut = SimpleNamespace(info=SimpleNamespace(width=W, height=H))
        import tempfile
        d_ = tempfile.mkdtemp()
        st = _Store()
        for t in range(4):                                     # f0..f3: the face coming in from the left, `step` px a frame
            st.face[0][t][:, 0] -= step * (4 - t)
        tracker = SimpleNamespace(store=st, project=SimpleNamespace(cache_dir=lambda c: d_), cut=None)
        fr = iter([list(f) for f in frames])

        def rf(t):
            r = _rf(t)
            if t < 4:
                r.jobs[0].det["maps"]["dark"][:] = 0
            return r
        return AS.scan(cut, tracker, lambda: next(fr, None), "yuv444p10le", 0, N, rf)
    monkeypatch.setattr(AS, "THERE_SHARE", 0.3)
    monkeypatch.setattr(RE, "face_turn", lambda lm: 0.05)
    monkeypatch.setattr(AS, "COVER_FAST", None)
    d0 = scan(30)
    assert not any(AS.removed(tr) for tr in d0["tracks"]) and any(x.get("why") == ["cover"] for x in d0["dropped"])
    monkeypatch.setattr(AS, "COVER_FAST", 0.08)
    d1 = scan(30)
    assert any(AS.removed(tr) for tr in d1["tracks"])
    d2 = scan(4)                                               # a slow move: it went away on a face in view, left
    assert not any(AS.removed(tr) for tr in d2["tracks"])
