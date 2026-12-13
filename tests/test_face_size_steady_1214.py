"""(12/14) the size the retouch's stages go by is steady through a turn (LNGSHOT BEEP c038: 303, 230, 260, 323, 212 px on five frames)."""
import numpy as np
from contour.retouch import engine as E


class St:
    def __init__(self, widths):
        T = len(widths)
        self.present = np.ones((1, T), bool)
        self.face = np.zeros((1, T, 68, 3), np.float32)
        for t, w in enumerate(widths):
            if w is None:
                self.face[0, t] = np.nan
            else:
                self.face[0, t, 16, 0] = w

    def connected(self, a, b):
        return True


W = [304, 305, 303, 230, 260, 323, None, None, None, None, 245, 254, 255, 287, 294, 301, 307]


def test_a_width_that_jumps_on_one_frame_takes_the_frames_round_it():
    st = St(W)
    got = [E._face_size_steady(st, 0, t, float(W[t]), 3) for t in (2, 3, 4, 5)]
    assert got == [303.5, 303.5, 303.0, 281.5]
    steps = np.abs(np.diff(got)) / np.array(got[:-1])
    assert steps.max() < 0.15                                      # (as it was: 0.24, 0.13, 0.24 from frame to frame)


def test_a_face_that_grows_evenly_keeps_its_own_size_and_few_frames_change_nothing():
    st = St(list(range(200, 300, 10)))
    assert all(E._face_size_steady(st, 0, t, 200.0 + 10 * t, 3) == 200.0 + 10 * t for t in range(3, 7))
    st2 = St([300, 200])
    assert E._face_size_steady(st2, 0, 1, 200.0, 3) == 200.0      # (one neighbour: no middle to take)


def test_a_filled_frame_counts_its_own_width_among_the_frames_round_it():
    st = St(W)
    assert E._face_size_steady(st, 0, 6, 212.0, 3) == 245.0        # (f45: its own 212 with 230, 260, 323 before and 245 after the gap)
