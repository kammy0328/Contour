"""(12/13, the user: "프레임간 잡티 추적 계속 되어야하고 보정 풀리는 거 없어야해") a spot the detector loses for longer than the near window
(STEADY_R) is held from the frames before: engine._det_hold."""
import numpy as np
import pytest

from contour.retouch import engine as E


@pytest.fixture(autouse=True)
def _two(monkeypatch):
    monkeypatch.setattr(E, "DET_FAR_MIN", 2)       # the rule's cases below are written for "seen on two"; the default is tested apart


def _det(spots, shift=(0, 0), bright=0.5, hw=(120, 160), key="dark"):
    h, w = hw
    m = np.zeros((h, w), np.uint8)
    for (x, y, v) in spots:
        m[y - 2:y + 3, x - 2:x + 3] = int(v * 255)
    th = np.full((h // 4, w // 4), int(bright * 255), np.uint8)
    # the detection's box on the analysis picture: the face moved by `shift` there
    return dict(box=(100 + shift[0], 50 + shift[1], 100 + shift[0] + w, 50 + shift[1] + h), maps={key: m, "line": np.zeros_like(m), "protect": np.zeros_like(m)}, thumb=th, wf=300.0)


def _lm(shift=(0, 0)):
    rng = np.random.RandomState(3)
    return (rng.rand(68, 2) * [160, 120] + [100, 50] + shift).astype(np.float32)


def test_a_spot_found_on_two_frames_before_is_held():
    own = _det([(80, 60, 0.12)])                   # a trace of it here
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.8)]), _lm()), (_det([]), _lm())]
    out = E._det_hold(own, far, _lm())
    assert out["maps"]["dark"][60, 80] >= int(0.88 * 255)          # the surest of them (seen on two)
    assert out["maps"]["dark"][20, 20] == 0


def test_found_on_one_frame_only_it_is_not_held():
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([]), _lm()), (_det([]), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["dark"].max() == 0


def test_it_only_raises():
    own = _det([(40, 30, 0.7)])
    far = [(_det([]), _lm()), (_det([]), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["dark"][30, 40] == own["maps"]["dark"][30, 40]


def test_the_place_follows_the_face():
    own = _det([(80, 60, 0.12)])
    far = [(_det([(80, 60, 0.9)], shift=(-14, 6)), _lm((-14, 6))), (_det([(80, 60, 0.9)], shift=(-10, 4)), _lm((-10, 4)))]
    out = E._det_hold(own, far, _lm())
    assert out["maps"]["dark"][60, 80] > 200 and out["maps"]["dark"][54, 94] == 0


def test_another_picture_there_has_no_say():
    """(a hand over the skin on the frames before, a turn into shade) the carried brightness differs: nothing is held from them."""
    own = _det([], bright=0.5)
    far = [(_det([(80, 60, 0.9)], bright=0.8), _lm()), (_det([(80, 60, 0.9)], bright=0.8), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["dark"].max() < 5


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
    assert out["maps"]["dark"][60, 80] >= 250


def test_the_frames_own_sure_detection_is_not_taken_down_when_another_frame_has_it():
    own = _det([(80, 60, 0.65)])                  # (the near fuse took 1.0 down)
    raw = _det([(80, 60, 1.0)])
    far = [(_det([(80, 60, 0.5)]), _lm())]
    assert E._det_hold(own, far, _lm(), raw)["maps"]["dark"][60, 80] >= 250
    # ... but alone (grain on this frame only) it stays as the fuse left it
    assert E._det_hold(own, [(_det([]), _lm()), (_det([]), _lm())], _lm(), raw)["maps"]["dark"][60, 80] == own["maps"]["dark"][60, 80]


def test_a_weak_second_sighting_does_not_confirm():
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.06)]), _lm())]
    assert E._det_hold(own, far, _lm())["maps"]["dark"].max() < 10


def test_off(monkeypatch):
    monkeypatch.setattr(E, "DET_FAR_MIN", 0)
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.9)]), _lm())]
    assert E._det_hold(own, far, _lm()) is own


def test_nothing_here_nothing_held():
    """(sunrise_c017_nose f143) two other frames have a score at the carried place, this frame's own detection has nothing there: not held."""
    own = _det([])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.9)]), _lm())]
    assert E._det_hold(own, far, _lm(), _det([]))["maps"]["dark"].max() == 0


def test_lines_are_not_held():
    def ln(v):
        d = _det([])
        d["maps"]["line"][58:63, 78:83] = int(v * 255)
        return d
    out = E._det_hold(ln(0.2), [(ln(0.9), _lm()), (ln(0.9), _lm())], _lm(), ln(0.2))
    assert out["maps"]["line"][60, 80] == int(0.2 * 255)


def test_by_default_three_sightings_are_asked(monkeypatch):
    """(12/13) two sure frames of eleven let shading edges through (c020 f49, sunrise c017); with three, c038's pimple still has no lapse and
    half as many pixels change beside it. Four brought two lapse frames back."""
    monkeypatch.setattr(E, "DET_FAR_MIN", 3)
    own = _det([(80, 60, 0.12)])
    two = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.8)]), _lm()), (_det([]), _lm())]
    assert E._det_hold(own, two, _lm())["maps"]["dark"][60, 80] == own["maps"]["dark"][60, 80]
    three = two[:2] + [(_det([(80, 60, 0.7)]), _lm())]
    assert E._det_hold(own, three, _lm())["maps"]["dark"][60, 80] >= int(0.88 * 255)


def test_what_is_protected_is_not_raised_by_the_hold():
    """(12/13 sunrise_c004 f77) a score on what the protect map keeps (the hair's edge beside the cheek) stays the frame's own."""
    own = _det([(80, 60, 0.12)])
    far = [(_det([(80, 60, 0.9)]), _lm()), (_det([(80, 60, 0.8)]), _lm())]
    free = E._det_hold(own, far, _lm())["maps"]["dark"][60, 80]
    assert free >= int(0.85 * 255)
    own["maps"]["protect"] = np.full_like(own["maps"]["dark"], 255)
    for d, _ in far:
        d["maps"]["protect"] = np.full_like(d["maps"]["dark"], 255)
    held = E._det_hold(own, far, _lm())["maps"]["dark"][60, 80]
    assert held == own["maps"]["dark"][60, 80]
