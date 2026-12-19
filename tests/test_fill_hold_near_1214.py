"""(12/14) a filled frame's masks are held by what the tracked frames near cover, not by the face models' small polygon
(LNGSHOT BEEP c038 f45..f48: the retouch was a disk on the cheek)."""
import types
import numpy as np, cv2
from contour.retouch import engine as E


def _scene():
    rng = np.random.default_rng(4)
    g = cv2.GaussianBlur(rng.normal(0, 1, (360, 480)).astype(np.float32), (0, 0), 3)
    return np.clip(g / np.abs(g).max() * 110 + 128, 0, 255).astype(np.uint8)


def _setup():
    shp = (360, 480)
    yy, xx = np.mgrid[0:360, 0:480]
    face = (np.hypot(xx - 240, yy - 180) < 90).astype(np.float32)          # the face as the tracked frame's mask has it
    pendant = (np.hypot(xx - 380, yy - 300) < 14).astype(np.float32)       # something the filled frame's own mask took in
    small = (np.hypot(xx - 240, yy - 180) < 40).astype(np.float32)         # the face models' polygon: far too small
    L = np.zeros((68, 3), np.float32)
    L[:, 0] = np.linspace(170, 310, 68)
    L[:, 1] = np.linspace(110, 250, 68)
    st = types.SimpleNamespace(face=np.stack([L, np.full_like(L, np.nan)])[None].copy(), present=np.ones((1, 2), bool), connected=lambda a, b: True)
    nb = types.SimpleNamespace(pid=7, p=0, face=L, masks={"skin": face.copy()})
    own = types.SimpleNamespace(pid=7, p=0, face=L, masks={"skin": np.maximum(face, pendant) * small},
                                unheld={"skin": np.maximum(face, pendant).astype(np.float16)})
    raws = {0: types.SimpleNamespace(jobs=[nb])}
    return shp, st, own, raws, face, pendant, small, L


def test_the_face_keeps_its_whole_mask_and_what_the_tracked_frame_never_had_stays_out(monkeypatch):
    monkeypatch.setattr(E, "FACE_RAW_FILL_NEAR", True)
    shp, st, own, raws, face, pendant, small, L = _setup()
    g = _scene()
    E._fill_hold_near(np.array([1.0, 1.0]), st, own, 1, 2, raws, lambda s: g, L[:, :2], shp)
    m = own.masks["skin"]
    ring = (face > 0) & (small == 0)
    assert float(m[ring].mean()) > 0.95                       # (as it was: 0 outside the small polygon)
    assert float(m[pendant > 0].max()) < 0.05
    assert float(m[small > 0].min()) > 0.99


def test_no_tracked_frame_whose_picture_lands_here_leaves_the_polygon_hold(monkeypatch):
    monkeypatch.setattr(E, "FACE_RAW_FILL_NEAR", True)
    shp, st, own, raws, face, pendant, small, L = _setup()
    a, b = _scene(), cv2.flip(_scene(), 1)
    before = own.masks["skin"].copy()
    E._fill_hold_near(np.array([1.0, 1.0]), st, own, 1, 2, raws, lambda s: a if s == 1 else b, L[:, :2], shp)
    assert np.array_equal(own.masks["skin"], before)


def test_the_nearest_tracked_frames_are_asked_for_a_filled_job_only(monkeypatch):
    monkeypatch.setattr(E, "FACE_RAW_FILL_NEAR", True)
    T = 12
    face = np.zeros((1, T, 68, 3), np.float32)
    face[0, 4:8] = np.nan
    st = types.SimpleNamespace(face=face, present=np.ones((1, T), bool), connected=lambda a, b: True)
    assert E._fill_near(st, types.SimpleNamespace(p=0, unheld={"skin": 1}), 6, T) == [3, 8]
    assert E._fill_near(st, types.SimpleNamespace(p=0), 6, T) == []
