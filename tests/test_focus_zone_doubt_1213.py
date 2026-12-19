"""(12/13) the focus zone takes away by how doubtful the face is (LNGSHOT BEEP c038: a hole in the cheek on the frames with a visibility of 0.93)."""
import numpy as np
from contour.retouch import engine as E


def strength(fw):
    lo, hi = E.FOCUS_ZONE_DOUBT
    return float(np.clip((hi - fw) / (hi - lo), 0.0, 1.0))


def test_a_face_that_is_nearly_sure_keeps_its_cheek():
    assert strength(0.93) == 0.0 and strength(0.97) == 0.0


def test_a_doubtful_face_has_the_whole_zone_and_the_way_between_is_even():
    assert strength(0.57) == 1.0 and strength(0.3) == 1.0
    assert abs(strength(0.75) - 0.5) < 1e-6
    v = [strength(x) for x in np.linspace(0.5, 1.0, 26)]
    assert all(a >= b for a, b in zip(v, v[1:]))


def test_the_source_takes_the_zone_by_that_strength():
    import inspect
    src = inspect.getsource(E)
    assert "fz = (1.0 - (1.0 - fz) * fzd_)" in src and "fw_doubt and lm is not None and fw > 0.3 and fzd_ > 0.0" in src
