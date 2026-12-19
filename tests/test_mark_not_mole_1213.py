"""(12/13, LNGSHOT BEEP c038 f41, the user's mark on a cheek dot: "아직도 안 지워진 것처럼 보여") a spot under a "remove" mark is no mole: the spot
step's mole keep and the last step's mole give-back leave it out."""
import numpy as np

from baseline_util import face68

from contour.retouch import engine as E


class _Job:
    def __init__(self, marks):
        self.face = face68(200.0, 200.0, 220.0)[:, :2].astype(np.float32)
        self.fmarks = marks


def _at():
    return _Job(None).face[[1, 29, 41]].mean(0)       # on the cheek, under the eye


def _mark():
    c = _at()
    return E.face_mark_make(_Job(None).face, float(c[0]), float(c[1]), 8.0, 0, "m1")


def test_no_marks_no_mask():
    assert E._marks_not_mole(_Job(None), (400, 400), 1.0, 220.0) is None
    assert E._marks_not_mole(_Job([]), (400, 400), 1.0, 220.0) is None


def test_a_remove_mark_covers_its_spot_and_little_else():
    m = _mark()
    assert m is not None
    d = E._marks_not_mole(_Job([m]), (400, 400), 1.0, 220.0)
    c = _at()
    x, y = int(round(c[0])), int(round(c[1]))
    assert d is not None and d.shape == (400, 400)
    assert d[y, x] > 0.95
    assert d[y, x + 40] < 0.05 and d[y - 40, x] < 0.05


def test_the_rule_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(E, "FACE_MARK_NOT_MOLE", None)
    assert E._marks_not_mole(_Job([_mark()]), (400, 400), 1.0, 220.0) is None
