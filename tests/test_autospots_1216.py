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
    return L


def _frames():
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W + 200)).astype(np.float32), (0, 0), 1.6)
    out = []
    for t in range(N):
        y = 600.0 + 25.0 * tex[:, 6 * t:6 * t + W]
        yy, xx = np.mgrid[0:H, 0:W]
        y -= 160.0 * np.exp(-((xx - (230 + 6 * t)) ** 2 + (yy - 200) ** 2) / (2 * 3.0 ** 2))     # the spot, on the cheek
        out.append([y.astype(np.uint16), np.full((H, W), 512, np.uint16), np.full((H, W), 512, np.uint16)])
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
        cv2.circle(dark, (230 + 6 * t, 200), 4, 255, -1)
    if hair_peak:
        cv2.circle(dark, (140 + 6 * t, 110), 4, 255, -1)       # on the skin's edge
    sk = np.zeros((H, W), np.float32)
    cv2.circle(sk, (200 + 6 * t, 190), 90, 1.0, -1)
    sk[:118, :] = 0.0                                          # the hairline
    mo = np.zeros((H, W), np.uint8)
    if mole:
        cv2.circle(mo, (230 + 6 * t, 200), 5, int(mole * 255), -1)
    det = dict(box=(0.0, 0.0, float(W), float(H)), maps={"dark": dark, "bump": np.zeros_like(dark), "mole": mo})
    job = SimpleNamespace(pid=0, det=det, wf_src=200.0, masks={"skinx": sk})
    return SimpleNamespace(jobs=[job], proxy_wh=(W, H))


def _scan(**kw):
    cut = SimpleNamespace(info=SimpleNamespace(width=W, height=H))
    import tempfile
    d_ = tempfile.mkdtemp()
    tracker = SimpleNamespace(store=_Store(), project=SimpleNamespace(cache_dir=lambda c: d_), cut=None)
    fr = iter(_frames())
    return AS.scan(cut, tracker, lambda: next(fr, None), "yuv444p10le", 0, N, lambda t: _rf(t, **kw))


def test_a_spot_on_the_cheek_is_a_removed_track_and_the_hairline_is_not():
    d = _scan()
    assert len(d["tracks"]) == 1
    tr = d["tracks"][0]
    assert AS.removed(tr) and not tr["mole"]
    assert tr["frames"] >= 10
    x, y = tr["path"]["5"][:2]
    assert abs(x - 260) <= 5 and abs(y - 200) <= 5            # (the seed is the first pixel of the score disk's top)


def test_a_mole_is_kept_and_a_choice_wins():
    d = _scan(hair_peak=False, mole=0.9)
    assert len(d["tracks"]) == 1 and d["tracks"][0]["mole"] and not AS.removed(d["tracks"][0])
    d["tracks"][0]["choice"] = "remove"
    assert AS.removed(d["tracks"][0])
    new = AS.keep_choices(d, _scan(hair_peak=False, mole=0.9))
    assert new["tracks"][0]["choice"] == "remove"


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


def test_off_by_default():
    assert AS.AUTO_SPOTS is False
