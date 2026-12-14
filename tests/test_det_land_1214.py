"""12/14 (beep c038 f58, the user: "F58에 다시 여드름 생겨났는데"): on a fast turn the landmarks' motion put a neighbour's spot
32 px beside this frame's; the neighbour said "no spot here" and the real spot's score went down. The neighbour's own
picture is set on this frame's before its scores are carried."""
import numpy as np
import cv2

from contour.retouch import engine as E


def _det(shift=(0, 0), spot=True, seed=5):
    rng = np.random.default_rng(seed)
    H, W = 480, 440
    base = cv2.GaussianBlur(rng.normal(0, 1, (H + 200, W + 200)).astype(np.float32), (0, 0), 9.0)
    base = 0.5 + 0.25 * base / np.abs(base).max()
    dx, dy = shift
    Y = base[100 - dy:100 - dy + H, 100 - dx:100 - dx + W]
    dark = np.zeros((H, W), np.uint8)
    if spot:
        cv2.circle(dark, (220 + dx, 240 + dy), 7, 255, -1)
    th = cv2.resize(Y, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    return dict(box=(0.0, 0.0, float(W), float(H)), maps={"dark": dark}, thumb=(np.clip(th, 0, 1) * 255 + 0.5).astype(np.uint8), wf=300.0)


I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


def test_a_neighbour_carried_beside_the_spot_is_set_on_the_picture(monkeypatch):
    monkeypatch.setattr(E, "DET_LAND", (0.22, 0.30, 0.10))
    own = _det()
    nb = [(1.0, _det((32, 10)), I), (1.0, _det((-28, 6)), I)]      # the landmarks' motion is off by a spot's width and more
    out = E._det_fuse(own, nb)["maps"]["dark"]
    assert out[240, 220] > 230
    assert out[250, 252] < 40 and out[246, 192] < 40                 # and no score where the error would have put it


def test_without_it_the_spot_is_taken_down(monkeypatch):
    monkeypatch.setattr(E, "DET_LAND", None)
    own = _det()
    nb = [(1.0, _det((32, 10)), I), (1.0, _det((-28, 6)), I)]
    out = E._det_fuse(own, nb)["maps"]["dark"]
    assert out[240, 220] < 150


def test_right_landmarks_change_nothing(monkeypatch):
    monkeypatch.setattr(E, "DET_LAND", (0.22, 0.30, 0.10))
    own = _det()
    nb = [(1.0, _det(seed=5), I), (1.0, _det(seed=5), I)]
    a = E._det_fuse(own, nb)["maps"]["dark"]
    monkeypatch.setattr(E, "DET_LAND", None)
    b = E._det_fuse(own, nb)["maps"]["dark"]
    assert np.array_equal(a, b)


def test_another_picture_is_not_moved(monkeypatch):
    monkeypatch.setattr(E, "DET_LAND", (0.22, 0.30, 0.10))
    own = _det()
    nb = [(1.0, _det(seed=11), I)]
    a = E._det_fuse(own, nb)["maps"]["dark"]
    monkeypatch.setattr(E, "DET_LAND", None)
    b = E._det_fuse(own, nb)["maps"]["dark"]
    assert np.array_equal(a, b)
