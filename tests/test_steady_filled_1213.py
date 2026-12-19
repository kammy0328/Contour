"""(12/13) the steadying counts a frame whose landmarks the render fills (LNGSHOT BEEP c038: f44, next to the gap f45..f48, was not steadied)."""
import numpy as np
from contour.retouch import engine as E


class St:
    has_face = True

    def __init__(self, T=12, gap=(5, 6, 7, 8)):
        self.present = np.ones((1, T), bool)
        base = np.stack([np.linspace(100, 300, 68), np.linspace(50, 350, 68), np.ones(68)], 1).astype(np.float32)
        self.face = np.stack([base + np.float32([2 * t, t, 0]) for t in range(T)])[None].copy()
        self.face_vis = np.ones((1, T), np.float32)
        self.face_raw = self.face.copy()
        self.face_raw[..., 2] = 9.0                  # (the body model's score: FACE_RAW_FILL asks 5)
        self.face106_raw = np.concatenate([self.face, self.face[:, :, :38]], 2).copy()
        for t in gap:
            self.face[0, t] = np.nan

    def connected(self, a, b):
        return True


class J:
    p = 0


def test_a_raw_filled_frame_is_usable_for_the_steadying(monkeypatch):
    st = St()
    assert E._face_raw_fill(st, 0, 5) is not None
    assert E._steady_usable(st, J(), 5, 4, 12)
    assert E._steady_asks(st, J(), 4, 12) == [3, 5, 2, 6]
    monkeypatch.setattr(E, "STEADY_FILLED", False)
    assert not E._steady_usable(st, J(), 5, 4, 12)
    assert E._steady_asks(st, J(), 4, 12) == []


def test_a_frame_nobody_can_fill_stays_unusable(monkeypatch):
    st = St()
    st.face_raw[0, 5] = np.nan                      # the face models do not see it there either
    monkeypatch.setattr(E, "FACE_GAP_BRIDGE", 2)
    assert not E._steady_usable(st, J(), 5, 4, 12)   # (the gap is four frames: no bridge)
    assert E._steady_asks(st, J(), 4, 12) == []


def test_a_frame_with_its_own_landmarks_is_as_before():
    st = St(gap=())
    assert E._steady_asks(st, J(), 4, 12) == [3, 5, 2, 6]
    st.present[0, 5] = False
    assert E._steady_asks(st, J(), 4, 12) == []
