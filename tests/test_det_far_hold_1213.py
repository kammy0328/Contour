"""(12/13, the user: "프레임간 잡티 추적 계속 되어야하고 보정 풀리는 거 없어야해") a spot the detector loses for longer than the near window
(STEADY_R) is held from the frames before: engine._det_hold."""
import numpy as np

from contour.retouch import engine as E


def _det(spots, shift=(0, 0), bright=0.5, hw=(120, 160)):
    h, w = hw
    m = np.zeros((h, w), np.uint8)
    for (x, y, v) in spots:
        m[y - 2:y + 3, x - 2:x + 3] = int(v * 255)
    th = np.full((h // 4, w // 4), int(bright * 255), np.uint8)
    # the detection's box on the analysis picture: the face moved by `shift` there
    return dict(box=(100 + shift[0], 50 + shift[1], 100 + shift[0] + w, 50 + shift[1] + h), maps={"spot": m, "protect": np.zeros_like(m)}, thumb=th, wf=300.0)


def _lm(shift=(0, 0)):
    rng = np.random.RandomState(3)
    return (rng.rand(68, 2) * [160, 120] + [100, 50] + shift).astype(np.float32)


def test_a_spot_found_on_two_frames_before_is_held():
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.8)]), _lm()), (_det([]), _lm())]
    out = E._det_hold(own, far, _lm())
    assert out["maps"]["spot"][60, 80] >= int(0.88 * 255)          # the surest of them (seen on two)
    assert out["maps"]["spot"][20, 20] == 0


def test_found_on_one_frame_only_it_is_not_held():
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([]), _lm()), (_det([]), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["spot"].max() == 0


def test_it_only_raises():
    own = _det([(40, 30, 0.7)])
    far = [(_det([]), _lm()), (_det([]), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["spot"][30, 40] == own["maps"]["spot"][30, 40]


def test_the_place_follows_the_face():
    own = _det([])
    far = [(_det([(80, 60, 0.9)], shift=(-14, 6)), _lm((-14, 6))), (_det([(80, 60, 0.9)], shift=(-10, 4)), _lm((-10, 4)))]
    out = E._det_hold(own, far, _lm())
    assert out["maps"]["spot"][60, 80] > 200 and out["maps"]["spot"][54, 94] == 0


def test_another_picture_there_has_no_say():
    """(a hand over the skin on the frames before, a turn into shade) the carried brightness differs: nothing is held from them."""
    own = _det([], bright=0.5)
    far = [(_det([(80, 60, 0.9)], bright=0.8), _lm()), (_det([(80, 60, 0.9)], bright=0.8), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["spot"].max() < 5


def test_protect_is_held_too():
    own = _det([])
    f = _det([])
    f["maps"]["protect"][58:63, 78:83] = 255
    out = E._det_hold(own, [(f, _lm()), (f, _lm())], _lm())
    assert out["maps"]["protect"][60, 80] > 200


def test_the_strength_is_the_tracks_surest_frame():
    """(c038 f41: this frame's own 146 fused down to 117, the frame after next 255) half a score here, sure on another frame: held at the sure one."""
    own = _det([(80, 60, 0.46)])
    raw = _det([(80, 60, 0.57)])
    far = [(_det([(80, 60, 0.53)]), _lm()), (_det([(80, 60, 1.0)]), _lm())]
    out = E._det_hold(own, far, _lm(), raw)
    assert out["maps"]["spot"][60, 80] >= 250


def test_the_frames_own_sure_detection_is_not_taken_down_when_another_frame_has_it():
    own = _det([(80, 60, 0.65)])                  # (the near fuse took 1.0 down)
    raw = _det([(80, 60, 1.0)])
    far = [(_det([(80, 60, 0.5)]), _lm())]
    assert E._det_hold(own, far, _lm(), raw)["maps"]["spot"][60, 80] >= 250
    # ... but alone (grain on this frame only) it stays as the fuse left it
    assert E._det_hold(own, [(_det([]), _lm()), (_det([]), _lm())], _lm(), raw)["maps"]["spot"][60, 80] == own["maps"]["spot"][60, 80]


def test_a_weak_second_sighting_does_not_confirm():
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.06)]), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["spot"].max() < 10


def test_off(monkeypatch):
    monkeypatch.setattr(E, "DET_FAR_MIN", 0)
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.9)]), _lm())]
    assert E._det_hold(own, far, _lm()) is own
