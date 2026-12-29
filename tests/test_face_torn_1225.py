"""BEEP c044 f0 (12/25): the eyes' and brows' landmarks 0.59 face widths off the nose's and mouth's, the retouch over a cap and a shirt."""
from types import SimpleNamespace

import cv2
import numpy as np

from contour.retouch import engine as E

R = np.random.default_rng(3)


def _face():
    a = np.linspace(np.pi, 0, 17)
    jaw = np.stack([100 * np.cos(a), 110 * np.sin(a)], 1)
    brow = np.concatenate([np.stack([np.linspace(-75, -20, 5), np.full(5, -40.0)], 1), np.stack([np.linspace(20, 75, 5), np.full(5, -40.0)], 1)])
    nose = np.concatenate([np.stack([np.zeros(4), np.linspace(-20, 25, 4)], 1), np.stack([np.linspace(-15, 15, 5), np.full(5, 35.0)], 1)])
    eye = np.stack([15 * np.cos(np.arange(6)), 6 * np.sin(np.arange(6))], 1)
    b = np.arange(20)
    mouth = np.stack([30 * np.cos(b), 65 + 10 * np.sin(b)], 1)
    return np.concatenate([jaw, brow, nose, eye + [-45, -20], eye + [45, -20], mouth])


def _scene(torn):
    L = _face()
    tex = cv2.GaussianBlur(R.normal(0, 1, (260, 260)).astype(np.float32), (0, 0), 3)
    tex = np.clip(128 + 60 * tex / tex.std(), 0, 255).astype(np.uint8)
    at = [np.array([420.0, 300.0]), np.array([480.0, 310.0]), np.array([540.0, 320.0])]
    pics, faces = [], []
    for c in at:
        im = np.full((600, 900), 90, np.uint8)
        x, y = (c - 130).astype(int)
        im[y:y + 260, x:x + 260] = tex
        pics.append(np.dstack([im] * 3))
        faces.append(np.concatenate([L + c, np.zeros((68, 1))], 1))
    F = np.array(faces, np.float32)[None]
    if torn is not None:
        F[0, 0][torn, :2] += [-118, -10]
    st = SimpleNamespace(face=F, present=np.ones((1, 3), bool), has_face=True, connected=lambda a, b: True)
    return st, SimpleNamespace(sx=1.0, sy=1.0, frame=lambda t: pics[t]), L + at[0]


EYES = np.r_[0:2, 16:27, 36:48]


def test_torn_landmarks_are_mended_on_the_side_the_picture_shows():
    st, px, true = _scene(EYES)
    out = E._face_torn(st, 0, 0, px)
    assert out is not None and np.abs(out[:, :2] - true).max() < 2.0
    st, px, true = _scene(np.setdiff1d(np.arange(68), EYES))           # the nose, mouth and jaw flung off instead (the greater part of the points)
    out = E._face_torn(st, 0, 0, px)
    assert out is not None and np.abs(out[:, :2] - true).max() < 2.0


def test_whole_landmarks_and_an_opening_mouth_stay():
    st, px, _ = _scene(None)
    assert all(E._face_torn(st, 0, t, px) is None for t in range(3))
    st, px, _ = _scene(EYES)
    assert E._face_torn(st, 0, 1, px) is None and E._face_torn(st, 0, 2, px) is None      # the frames beside the torn one
    st, px, _ = _scene(None)
    st.face[0, 0][np.r_[5:12, 54:60, 64:68], 1] += 45                  # a jaw dropped in one frame
    assert E._face_torn(st, 0, 0, px) is None
