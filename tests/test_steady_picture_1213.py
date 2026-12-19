"""(12/13) the steadying's motion set right by the picture (LNGSHOT BEEP c038: the landmarks of f42 and f44 sat 30 px off the other frames')."""
import numpy as np, cv2
from contour.retouch import engine as E


def scene(shift=(0, 0), seed=3):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(0, 1, (480, 640)).astype(np.float32), (0, 0), 4)
    g = (np.clip(g / np.abs(g).max() * 110 + 128, 0, 255)).astype(np.uint8)
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(g, M, (640, 480), borderMode=cv2.BORDER_REFLECT)


LT = np.stack([np.linspace(240, 400, 68), np.linspace(160, 320, 68)], 1)
EYE = np.float32([[1, 0, 0], [0, 1, 0]])


def test_landmarks_that_agree_with_the_picture_keep_their_motion():
    g = scene()
    A, m = E._motion_by_picture(g, g, EYE, LT, (480, 640))
    assert np.array_equal(A, EYE) and m > 0.95


def test_a_motion_the_landmarks_got_wrong_is_moved_to_where_the_picture_lands():
    gt, gs = scene(), scene((21, -13))                  # the neighbour's picture really sits 21 right, 13 up of this frame's
    A, m = E._motion_by_picture(gt, gs, EYE, LT, (480, 640))
    assert m > 0.8 and abs(A[0, 2] + 21) <= 1 and abs(A[1, 2] - 13) <= 1
    back = cv2.warpAffine(gs, np.float32(A), (640, 480))
    assert np.abs(back[100:380, 150:490].astype(int) - gt[100:380, 150:490]).mean() < 6


def test_a_picture_that_matches_nowhere_leaves_the_motion_and_says_so():
    A, m = E._motion_by_picture(scene(seed=3), scene(seed=11), EYE, LT, (480, 640))
    assert np.array_equal(A, EYE) and m < E.STEADY_PICTURE[1]


def test_off_gives_the_landmarks_motion(monkeypatch):
    monkeypatch.setattr(E, "STEADY_PICTURE", None)
    A, m = E._motion_by_picture(scene(), scene((21, -13)), EYE, LT, (480, 640))
    assert np.array_equal(A, EYE) and m is None
